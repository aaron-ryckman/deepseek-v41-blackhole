"""Logical cache serialization must not expose retained allocation history."""

from types import SimpleNamespace as NS
import sys

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.compressed_cache import AppendCache
from models.demos.blackhole.deepseek_v41.tt.generation_state import capture_drive, restore_drive


@pytest.fixture
def drive(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        NS(
            synchronize_device=lambda mesh: None,
            get_device_tensors=lambda ring: [ring, ring.clone()],
            to_torch=lambda ring: ring,
        ),
    )
    kv, keys = AppendCache(512), AppendCache(128)
    owner = NS(key_store=keys, keys=None)
    state = NS(
        compressors={},
        kv={2: kv},
        indexers={2: owner},
        _ensure_frequencies=lambda position: None,
        _indexer=lambda layer: owner,
    )
    for name in ("next_positions", "source_positions", "index_positions", "selections", "last_ids"):
        setattr(state, name, {})
    state.candidates = state.candidate_position = None
    attention = NS(cache=torch.zeros(1, 1, 4, 512, dtype=torch.bfloat16))
    attention.copy_host = lambda host, target: target.copy_(host)

    def reset():
        kv.reset()
        keys.reset()
        owner.keys = None
        attention.cache.zero_()

    return NS(
        mesh=None,
        model=NS(blocks=[NS(attention=attention)]),
        compressed_state=state,
        next_position=0,
        hash_state=None,
        reset_sequence=reset,
        context_capacity=8192,
    )


def test_empty_cache_capture_is_independent_of_prior_allocation(drive):
    before = capture_drive(drive)
    kv = drive.compressed_state.kv[2]
    keys = drive.compressed_state.indexers[2].key_store
    kv.append(torch.ones(1, 3, 512, dtype=torch.bfloat16))
    keys.append(torch.ones(1, 3, 128, dtype=torch.bfloat16))
    drive.reset_sequence()
    assert kv.storage is not None and keys.storage is not None
    after = capture_drive(drive)
    assert after["compressed"]["kv"] == before["compressed"]["kv"] == {2: None}
    assert after["compressed"]["keys"] == before["compressed"]["keys"] == {2: None}
    restore_drive(drive, before)
    restored = capture_drive(drive)
    assert restored["compressed"]["kv"] == {2: None}
    assert restored["compressed"]["keys"] == {2: None}
    assert kv.storage is not None and keys.storage is not None


def test_nonempty_capture_preserves_exact_rows_and_has_no_storage_alias(drive):
    state = drive.compressed_state
    kv = torch.arange(1024, dtype=torch.float32).reshape(1, 2, 512).bfloat16()
    keys = torch.arange(256, dtype=torch.float32).reshape(1, 2, 128).bfloat16()
    state.kv[2].append(kv)
    state.indexers[2].keys = state.indexers[2].key_store.append(keys)
    saved = capture_drive(drive)
    assert torch.equal(saved["compressed"]["kv"][2], kv)
    assert torch.equal(saved["compressed"]["keys"][2], keys)
    state.kv[2].storage.zero_()
    state.indexers[2].key_store.storage.zero_()
    restore_drive(drive, saved)
    assert torch.equal(state.kv[2].view(), kv)
    assert torch.equal(state.indexers[2].key_store.view(), keys)
    assert state.indexers[2].keys.data_ptr() == state.indexers[2].key_store.view().data_ptr()
