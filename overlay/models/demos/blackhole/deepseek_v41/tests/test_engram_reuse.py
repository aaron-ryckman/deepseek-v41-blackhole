"""Exact context reuse on synthetic tables; no checkpoint, helper build or device."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt import engram


class Checkpoint:
    def __init__(self, packed=False, offset=0):
        self.weight = torch.arange(64).reshape(16, 4) + offset
        self.weight = self.weight.to(torch.uint8) if packed else self.weight.float().to(torch.float8_e4m3fn)
        self.scale = torch.tensor([[0.5, 0.25]] * 16)

    def tensor(self, name):
        return self.scale if name.endswith("scale") else self.weight


def reader(monkeypatch, *, enabled=True, packed=False, offset=0, layer=1):
    monkeypatch.setenv("QWEN38_DS41_ENGRAM_REUSE", "1" if enabled else "0")
    monkeypatch.delenv("QWEN38_DS41_ENGRAM_GATHER", raising=False)
    monkeypatch.setattr(engram, "advise_random", lambda _: None)
    monkeypatch.setattr(engram, "_gather_lib", lambda: None)
    monkeypatch.setattr(engram, "_advisory_lib", lambda: None, raising=False)
    calls = []
    monkeypatch.setattr(engram, "schedule_rows", lambda *args: None)
    monkeypatch.setattr(
        engram, "schedule_rows_batched", lambda w, s, rows: calls.append(tuple(rows)) or 0, raising=False
    )

    def gather(tensor, rows):
        if tensor.dtype == torch.float8_e4m3fn:
            return tensor.view(torch.uint8)[rows].view(tensor.dtype)
        return tensor[rows]

    monkeypatch.setattr(engram, "gather_rows", gather)
    return engram.EngramRows(Checkpoint(packed, offset), layer), calls


@pytest.mark.parametrize("packed", [False, True])
def test_full_hash_context_dedup_is_exact_and_output_owned(monkeypatch, packed):
    baseline, _ = reader(monkeypatch, enabled=False, packed=packed)
    cached, calls = reader(monkeypatch, packed=packed)
    ids = torch.tensor([[[1, 2, 1], [1, 2, 1], [1, 2, 3]]])
    want = baseline.lookup(ids)
    actual = cached.lookup(ids)
    assert torch.equal(actual, want)
    assert calls == [(1, 2, 3)]  # one batch, distinct physical table rows
    actual.fill_(99)
    assert torch.equal(cached.lookup(ids), want)
    assert len(calls) == 1
    changed = torch.tensor([[[1, 2, 4]]])
    assert torch.equal(cached.lookup(changed), baseline.lookup(changed))
    assert calls[-1] == (1, 2, 4)  # same prefix is not the complete context
    assert cached.reuse_stats["context_hits"] > 0
    assert cached.reuse_stats["context_duplicates"] > 0
    assert cached.reuse_stats["table_rows"] == 6


def test_cache_bounds_eviction_oversize_and_layer_ownership(monkeypatch):
    one, calls = reader(monkeypatch)
    two, _ = reader(monkeypatch, offset=16, layer=14)
    one.reuse_cache.limit = 900  # one 2-hash payload + conservative key charge
    one.reuse_cache.max_entries = 1
    a, b = torch.tensor([[[1, 2]]]), torch.tensor([[[2, 3]]])
    first = one.lookup(a)
    assert not torch.equal(two.lookup(a), first)
    one.lookup(b)
    assert one.reuse_cache.bytes <= 900 and len(one.reuse_cache.entries) == 1
    one.lookup(a)
    assert one.reuse_stats["native_advice_calls"] == 3 and one.reuse_cache.evictions == 2
    one.reuse_cache.limit = 1
    one.reuse_cache.entries.clear()
    one.reuse_cache.bytes = 0
    assert torch.equal(one.lookup(a), first)
    assert torch.equal(one.lookup(a), first)
    assert not one.reuse_cache.entries and one.reuse_cache.bytes == 0


def test_off_retains_duplicates_and_empty_validation(monkeypatch):
    off, calls = reader(monkeypatch, enabled=False)
    assert off.lookup(torch.tensor([1, 1, 2])).shape == (3, 4)
    assert calls == [] and off.reuse_cache is None
    on, calls = reader(monkeypatch)
    assert on.lookup(torch.empty(2, 0, 3, dtype=torch.int64)).shape == (2, 0, 3, 4)
    assert on.lookup(torch.empty(1, 2, 0, dtype=torch.int64)).shape == (1, 2, 0, 4)
    assert calls == []
    with pytest.raises(IndexError):
        on.lookup(torch.tensor([16]))
    with pytest.raises(ValueError):
        on.lookup(torch.tensor([1.0]))


def test_same_reader_concurrent_calls_publish_one_owned_entry(monkeypatch):
    on, calls = reader(monkeypatch)
    ids = torch.tensor([[[1, 2, 3]]])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(on.lookup, [ids] * 4))
    assert len(calls) == 1
    results[0].zero_()
    assert torch.equal(results[1], results[2]) and results[1].count_nonzero()
    assert len(on.reuse_cache.entries) == 1


def test_batched_advisory_passes_both_live_owners_and_ids(monkeypatch):
    weight = torch.zeros((8, 4), dtype=torch.uint8)
    scale = torch.zeros((8, 2), dtype=torch.float32)
    calls = []

    def advise(w, wb, s, sb, rows, count, page):
        selected = ctypes.cast(rows, ctypes.POINTER(ctypes.c_int64))
        calls.append((w.value, wb.value, s.value, sb.value, [selected[i] for i in range(count.value)], page.value))
        return 2

    monkeypatch.setattr(engram, "_advisory_lib", lambda: SimpleNamespace(engram_advise=advise), raising=False)
    assert engram.schedule_rows_batched(weight, scale, [7, 2, 0]) == 2
    assert calls == [(weight.data_ptr(), 4, scale.data_ptr(), 8, [7, 2, 0], engram.PAGE_BYTES)]
    assert engram.schedule_rows_batched(weight, scale, []) == 0 and len(calls) == 1


def test_scalar_hash_shape_and_stale_native_helper(monkeypatch):
    on, _ = reader(monkeypatch)
    assert on.lookup(torch.tensor(2)).shape == (4,)
    assert on.lookup(torch.tensor(2)).shape == (4,)
    monkeypatch.setattr(engram, "_gather_lib", lambda: SimpleNamespace())
    with pytest.raises(RuntimeError, match="Stale Engram helper"):
        # Bypass this fixture's fake advisory resolver.
        REAL_ADVISORY_LIB()


REAL_ADVISORY_LIB = engram._advisory_lib


def test_evicted_hit_stays_owned_until_batch_is_assembled(monkeypatch):
    baseline, _ = reader(monkeypatch, enabled=False)
    on, _ = reader(monkeypatch)
    on.reuse_cache.max_entries = 1
    on.lookup(torch.tensor([[[1, 2]]]))
    ids = torch.tensor([[[2, 3], [1, 2], [3, 4], [1, 2]]])
    assert torch.equal(on.lookup(ids), baseline.lookup(ids))
    assert len(on.reuse_cache.entries) == 1 and on.reuse_cache.evictions == 2
    assert on.reuse_stats["context_hits"] == 1


def test_locked_tables_reuse_without_any_advisory_or_native_copy(monkeypatch):
    monkeypatch.setattr(engram.EngramRows, "locked", True)
    on, calls = reader(monkeypatch)
    ids = torch.tensor([[[1, 2]]])
    first = on.lookup(ids)
    assert torch.equal(on.lookup(ids), first)
    assert not on.gather and not on.batch_advice and not calls
    assert on.reuse_stats["context_hits"] == 1


def test_lock_installed_after_reader_creation_skips_native_misses(monkeypatch):
    on, calls = reader(monkeypatch)
    on.locked = True  # model builder installs the admitted memory lock later
    first = on.lookup(torch.tensor([[[1, 2]]]))
    assert torch.equal(on.lookup(torch.tensor([[[1, 2]]])), first)
    assert not calls and on.reuse_stats["native_advice_calls"] == 0
    assert on.reuse_stats["context_hits"] == 1
