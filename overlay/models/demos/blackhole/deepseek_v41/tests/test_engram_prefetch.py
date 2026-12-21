"""Current-token CPU row lookup overlap and exact preparation contracts."""

from threading import Event, get_ident
from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.engram import EngramRowPrefetch, EngramRows


def test_two_current_hash_snapshots_run_concurrently_and_exactly():
    main = get_ident()
    started = [Event(), Event()]
    release = Event()
    ids = {1: torch.tensor([[[1, 2]]]), 14: torch.tensor([[[3, 4]]])}
    original = {key: value.clone() for key, value in ids.items()}

    def reader(index):
        def lookup(value):
            assert get_ident() != main and value.device.type == "cpu"
            started[index].set()
            assert release.wait(3)
            return value.clone()

        return NS(lookup=lookup)

    pool = EngramRowPrefetch({1: reader(0), 14: reader(1)})
    try:
        with pool.batch(ids) as pending:
            assert all(event.wait(3) for event in started)
            for value in ids.values():
                value.fill_(999)
            release.set()
            for layer in ids:
                rows, work_ms, wait_ms = pending.result(layer)
                assert torch.equal(rows, original[layer])
                assert work_ms >= 0 and wait_ms >= 0
            stats = pending.stats()
            assert stats["engram_lookup_ms"] >= stats["engram_lookup_parallel_wall_ms"]
            assert 0 <= stats["engram_lookup_overlap_ms"] <= stats["engram_lookup_parallel_wall_ms"]
    finally:
        release.set()
        pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        with pool.batch(ids):
            pass


def test_failure_drains_other_lookup_and_pool_can_close():
    started, release, finished = Event(), Event(), Event()

    def fail(ids):
        assert started.wait(3)
        raise ValueError("lookup failure")

    def slow(ids):
        started.set()
        assert release.wait(3)
        finished.set()
        return ids

    pool = EngramRowPrefetch({1: NS(lookup=fail), 14: NS(lookup=slow)})
    try:
        with pytest.raises(ValueError, match="lookup failure"):
            with pool.batch({1: torch.ones(1, dtype=torch.int64), 14: torch.ones(1, dtype=torch.int64)}) as pending:
                assert started.wait(3)
                release.set()
                pending.result(1)
        assert finished.is_set()
    finally:
        release.set()
        pool.close()


def test_prefetch_matches_real_fp8_row_lookup_bitwise():
    reader = EngramRows.__new__(EngramRows)
    reader.weight = torch.arange(32).reshape(8, 4).float().to(torch.float8_e4m3fn)
    reader.scale = torch.tensor([[0.5, 0.25]] * 8)
    reader.gather = False
    reader.packed = False
    ids = torch.tensor([[[7, 2, 2, 0]]], dtype=torch.int64)
    expected = reader.lookup(ids)
    reference = reader.weight.float()[ids] * reader.scale[ids].repeat_interleave(2, dim=-1)
    assert torch.equal(expected, reference.bfloat16())
    pool = EngramRowPrefetch({1: reader})
    try:
        with pool.batch({1: ids}) as pending:
            rows, _, _ = pending.result(1)
            assert torch.equal(rows, expected) and rows.dtype == torch.bfloat16
    finally:
        pool.close()


@pytest.mark.parametrize("lookup_failure", [False, True])
def test_drive_submits_current_hash_jobs_before_embedding_and_preserves_uploads(monkeypatch, lookup_failure):
    import sys
    from pathlib import Path
    from models.demos.blackhole.deepseek_v41.reference import loader
    from models.demos.blackhole.deepseek_v41.tt.drive import DecodeDrive

    main = get_ident()
    started, finished = [Event(), Event()], [Event(), Event()]
    release = Event()
    rows_uploaded, hashes_seen, events = {}, [], []
    hash_output = [None]

    class Hash:
        cache = torch.zeros(1, 32, dtype=torch.int64)

        def __call__(self, token, position):
            assert get_ident() == main
            hashes_seen.append((int(token.item()), position))
            self.cache[:, position] = token.item()
            hash_output[0] = torch.tensor([[[[token.item()], [token.item() + 14]]]], dtype=torch.int64)
            return hash_output[0]

    def row_reader(index):
        def lookup(ids):
            assert get_ident() != main
            started[index].set()
            try:
                assert release.wait(3)
                if lookup_failure and index == 0:
                    raise ValueError("actual row failure")
                return ids.unsqueeze(-1).expand(*ids.shape, 4).bfloat16().clone()
            finally:
                finished[index].set()

        return NS(lookup=lookup)

    stream = object()

    def embedding(token):
        assert get_ident() == main
        assert all(event.wait(3) for event in started)
        # The submitted views must already have private immutable snapshots.
        hash_output[0].fill_(999)
        events.append("embedding-overlap")
        release.set()
        return stream

    buffers = {1: object(), 14: object()}

    def engram(layer):
        def upload(rows, *, output_tensor):
            assert get_ident() == main
            assert output_tensor is buffers[layer]
            rows_uploaded[layer] = rows.clone()
            return output_tensor

        return NS(upload_rows=upload)

    def attention_prepare(position, frequency):
        assert get_ident() == main and position == 0
        events.append("attention")

    def frequencies(*args):
        assert get_ident() == main
        return torch.zeros(32, 1)

    monkeypatch.setattr(loader, "upstream_model", lambda: NS(precompute_freqs_cis=frequencies))
    monkeypatch.setitem(sys.modules, "ttnn", NS())
    drive = DecodeDrive.__new__(DecodeDrive)
    drive.context_capacity, drive.next_position, drive.live_generation_ready = 32, 0, True
    drive.weights, drive.hash_state = NS(directory=Path("unused")), Hash()
    drive.values = dict(
        engram_layer_ids=[1, 14],
        original_seq_len=32,
        compress_rope_theta=1,
        rope_theta=1,
        rope_factor=1,
        beta_fast=1,
        beta_slow=1,
    )
    drive.model = NS(
        embedding=NS(prepare=embedding),
        engrams={layer: engram(layer) for layer in (1, 14)},
        blocks=[NS(attention=NS(prepare=attention_prepare)) for _ in range(15)],
        config=NS(compress_ratios=[0] * 15, rope_head_dim=2),
    )
    drive.row_readers = {1: row_reader(0), 14: row_reader(1)}
    drive.engram_prefetch = EngramRowPrefetch(drive.row_readers)
    drive.engram_buffers = dict(buffers)
    try:
        if lookup_failure:
            with pytest.raises(ValueError, match="actual row failure"):
                drive.prepare_live(7, 0)
            assert drive.next_position == 0
        else:
            assert drive.prepare_live(7, 0) is stream
            assert drive.next_position == 1
            assert torch.equal(rows_uploaded[1], torch.full((1, 1, 1, 4), 7, dtype=torch.bfloat16))
            assert torch.equal(rows_uploaded[14], torch.full((1, 1, 1, 4), 21, dtype=torch.bfloat16))
            assert drive.engram_buffers == buffers
            assert drive.last_prepare_stats["engram_prefetch_jobs"] == 2
            assert set(drive.last_prepare_stats["engram_lookup_by_layer_ms"]) == {"1", "14"}
            assert drive.last_prepare_stats["engram_lookup_wait_ms"] >= 0
        assert hashes_seen == [(7, 0)]
        assert all(event.is_set() for event in finished)
        assert events[0] == "embedding-overlap"
    finally:
        release.set()
        drive.close_engram_prefetch()


def test_lookup_metrics_distinguish_parallel_work_and_foreground_wait():
    from models.demos.blackhole.deepseek_v41.tt.engram import _EngramRowBatch

    batch = _EngramRowBatch({1: NS(result=lambda: (None, 1.0, 3.0)), 14: NS(result=lambda: (None, 2.0, 4.0))})
    batch.waits = [(2.5, 3.5)]
    stats = batch.stats()
    assert stats["engram_lookup_ms"] == 4000
    assert stats["engram_lookup_parallel_wall_ms"] == 3000
    assert stats["engram_lookup_wait_ms"] == 1000
    assert stats["engram_lookup_overlap_ms"] == 2000


def test_reuses_bounded_executor_for_successive_current_token_batches():
    from threading import Barrier

    barrier = Barrier(2)
    threads = set()

    def lookup(ids):
        threads.add(get_ident())
        barrier.wait(timeout=3)
        return ids.clone()

    pool = EngramRowPrefetch({1: NS(lookup=lookup), 14: NS(lookup=lookup)})
    try:
        executor = None
        for token in (7, 8, 9):
            with pool.batch({layer: torch.tensor([token]) for layer in (1, 14)}) as pending:
                assert all(pending.result(layer)[0].item() == token for layer in (1, 14))
            if executor is None:
                executor = pool._executor
            assert pool._executor is executor
        assert len(threads) == 2
    finally:
        pool.close()


def test_interrupted_wait_still_drains_the_live_job_before_return():
    class Future:
        calls = 0

        def result(self):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt
            return None

        def done(self):
            return self.calls > 1

    future = Future()
    pool = EngramRowPrefetch({1: NS(lookup=lambda ids: ids)})
    pool._executor = NS(submit=lambda *args: future, shutdown=lambda **kwargs: None)
    try:
        with pytest.raises(KeyboardInterrupt):
            with pool.batch({1: torch.ones(1, dtype=torch.int64)}):
                pass
        assert future.calls == 2
    finally:
        pool.close()


def test_packed_rows_decode_low_nibble_first():
    import torch

    from models.demos.blackhole.deepseek_v41.reference.loader import dequantize_weight
    from models.demos.blackhole.deepseek_v41.tt.engram import EngramRows

    weight = torch.randint(0, 256, (5, 128), dtype=torch.uint8)
    scale = torch.tensor([2.0, 4.0]).repeat_interleave(4).repeat(5, 1)

    class Tables:
        def tensor(self, name):
            return weight if name.endswith("weight") else scale

    rows = EngramRows(None, 1, Tables()).lookup(torch.tensor([3, 1], dtype=torch.int64))
    expected = dequantize_weight(weight[[3, 1]].view(torch.float4_e2m1fn_x2), scale[[3, 1]])
    assert rows.equal(expected.bfloat16())
