"""Full snapshot CPU preparation, without accelerator imports or payload scale."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt import streaming_support as support
from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPageStore


def fixture(root):
    for layer in range(40):
        for owner in range(4):
            directory = root / f"layer-{layer:02d}" / f"die-{owner}-fixture"
            directory.mkdir(parents=True)
            payload = bytes([owner + 1]) * (8 * 96 * 576)
            item = dict(shape=[8, 1, 96, 1, 32, 32], bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            (directory / "manifest.json").write_text(
                json.dumps(
                    dict(
                        format_version=1,
                        identity=dict(
                            layer=layer, die=owner, ring_size=8, slots=list(range(owner * 96, (owner + 1) * 96))
                        ),
                        payloads=dict(w0_w1=item, w2=item),
                    )
                )
            )
            if layer < 2:
                for name in ("w0_w1", "w2"):
                    (directory / f"{name}.bin").write_bytes(payload)


def test_parallel_full_matches_serial_retained_bytes_and_transfers_owner(tmp_path, monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(support, "source_store_identity", lambda *args: {})
    monkeypatch.setattr(
        support,
        "canonical_page_directories",
        lambda root, layer, *args: sorted((root / f"layer-{layer:02d}").glob("die-*")),
    )
    _, stores = support.prepare_file_source_stores(
        SimpleNamespace(directory=tmp_path), tmp_path, 2, 2, retain_experts=range(384), available_bytes=64 * 1024**3
    )
    for layer, store in stores.items():
        serial = ExpertPageStore(
            sorted((tmp_path / f"layer-{layer:02d}").glob("die-*")), layer=layer, ring_size=8, retain_experts=range(384)
        )
        assert len(store._experts) == 384
        for expert in range(384):
            assert store(expert) == serial(expert)
        assert not store._closed
        serial.close()
        store.close()
        store.close()
        assert store._experts == {}


def test_full_memory_refuses_before_identity_workers_or_store_reads(tmp_path, monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(
        support, "source_store_identity", lambda *args: pytest.fail("identity/workers started before memory admission")
    )
    with pytest.raises(MemoryError, match="Insufficient"):
        support.prepare_file_source_stores(None, tmp_path, 2, 2, retain_experts=range(384), available_bytes=1)
    for workers in (1, 5, True):
        with pytest.raises(ValueError, match="two to four"):
            support.parallel_retained_preflight(tmp_path, workers, available_bytes=64 * 1024**3)
    with pytest.raises(ValueError, match="384"):
        support.prepare_file_source_stores(None, tmp_path, 2, 2, retain_experts=range(383))


def test_transient_memory_must_fit_existing_headroom(monkeypatch):
    monkeypatch.setattr(
        support,
        "retained_store_preflight",
        lambda *args, **kwargs: dict(largest_payload_bytes=5 * 1024**3, headroom_bytes=32 * 1024**3),
    )
    with pytest.raises(MemoryError, match="transient"):
        support.parallel_retained_preflight("unused", 4)


def test_worker_failure_waits_and_closes_every_success_even_if_close_fails(monkeypatch):
    import threading
    import time
    from models.demos.blackhole.deepseek_v41.tt import moe_paging

    active, closed = [], []
    lock = threading.Lock()
    monkeypatch.setattr(support, "source_store_identity", lambda *args: {})
    monkeypatch.setattr(support, "canonical_page_directories", lambda root, layer, *args: [layer])

    class Store:
        def __init__(self, paths, *, layer, **kwargs):
            self.layer = layer
            with lock:
                active.append(layer)
            try:
                time.sleep(0.02 if layer == 0 else 0.005)
                if layer == 0:
                    raise ValueError("admission failure")
                self.open_timings_ms = {}
            finally:
                with lock:
                    active.remove(layer)

        def close(self):
            closed.append(self.layer)
            if self.layer == 1:
                raise OSError("close failure")

    monkeypatch.setattr(moe_paging, "ExpertPageStore", Store)
    with pytest.raises(ValueError, match="admission failure"):
        support.prepare_file_source_stores(SimpleNamespace(directory="checkpoint"), "root", 4, 4)
    assert not active and sorted(closed) == [1, 2, 3] and len(set(closed)) == len(closed)


def test_failed_model_prepared_cleanup_deduplicates_and_keeps_closing_after_error():
    closed = []
    first = SimpleNamespace(close=lambda: closed.append("first"))

    def fail():
        closed.append("failed")
        raise OSError("close failure")

    second = SimpleNamespace(close=fail)
    owners = {0: first, 1: first, 2: second}
    support.close_prepared_stores(owners)
    support.close_prepared_stores(owners)
    assert closed == ["first", "failed"] and owners == {}


def test_admission_failure_cancels_queued_work_and_waits_for_active_owner(monkeypatch):
    import threading
    import time
    from models.demos.blackhole.deepseek_v41.tt import moe_paging

    started, completed, closed = [], [], []
    lock = threading.Lock()
    monkeypatch.setattr(support, "source_store_identity", lambda *args: {})
    monkeypatch.setattr(support, "canonical_page_directories", lambda root, layer, *args: [layer])

    class Store:
        def __init__(self, paths, *, layer, **kwargs):
            self.layer = layer
            with lock:
                started.append(layer)
            if layer == 0:
                time.sleep(0.01)
                raise ValueError("source failed")
            time.sleep(0.05)
            self.open_timings_ms = {}
            with lock:
                completed.append(layer)

        def close(self):
            closed.append(self.layer)

    monkeypatch.setattr(moe_paging, "ExpertPageStore", Store)
    with pytest.raises(ValueError, match="source failed"):
        support.prepare_file_source_stores(SimpleNamespace(directory="checkpoint"), "root", 20, 2)
    assert len(started) < 20
    assert sorted(closed) == sorted(completed) and len(closed) == len(set(closed))
