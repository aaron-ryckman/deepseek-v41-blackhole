"""Cold/warm admission and mutation checks for the canonical source store."""

import hashlib
import json
import os

import pytest

from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPageStore


def fixture(tmp_path):
    directory = tmp_path / "owner"
    directory.mkdir()
    payload = b"a" * 576 + b"b" * 576 + b"c" * 576 + b"d" * 576
    metadata = dict(shape=[2, 1, 2, 1, 32, 32], bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    for name in ("w0_w1", "w2"):
        (directory / f"{name}.bin").write_bytes(payload)
    manifest = dict(
        format_version=1,
        identity=dict(layer=5, die=0, ring_size=2, slots=[3, 7]),
        payloads=dict(w0_w1=metadata, w2=metadata),
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory, manifest, payload


def store(directory):
    return ExpertPageStore([directory], layer=5, ring_size=2)


def test_cold_and_unchanged_restart_metrics_and_bank_reads(tmp_path):
    directory, _, payload = fixture(tmp_path)
    with store(directory) as cold:
        assert cold.open_timings_ms["cache_hits"] == 0
        assert cold.open_timings_ms["bytes_hashed"] == 2 * len(payload)
        assert cold(7)["w2"] == b"b" * 576 + b"d" * 576
    with store(directory) as warm:
        assert warm.open_timings_ms["cache_hits"] == 2
        assert warm.open_timings_ms["bytes_hashed"] == 0
        assert warm.open_timings_ms["open_ms"] >= 0
        assert warm(3)["w0_w1"] == b"a" * 576 + b"c" * 576
    with pytest.raises(ValueError, match="closed"):
        warm(3)


def test_explicit_cache_off_full_verifies_each_restart(tmp_path, monkeypatch):
    directory, _, payload = fixture(tmp_path)
    with store(directory):
        pass
    monkeypatch.setenv("DS41_PAGE_VERIFY_CACHE", "off")
    with store(directory) as opened:
        assert opened.open_timings_ms["cache_hits"] == 0
        assert opened.open_timings_ms["bytes_hashed"] == 2 * len(payload)


def test_warm_corruption_and_replacement_after_admission_refuse(tmp_path):
    directory, _, payload = fixture(tmp_path)
    with store(directory):
        pass
    path = directory / "w2.bin"
    previous = path.stat()
    path.write_bytes(b"!" * len(payload))
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    with pytest.raises(ValueError, match="digest"):
        store(directory)
    path.write_bytes(payload)
    with store(directory) as opened:
        replacement = directory / "replacement"
        replacement.write_bytes(payload)
        replacement.replace(path)
        with pytest.raises(ValueError, match="changed"):
            opened(3)


def test_whole_manifest_binds_stamp_and_invalid_geometry_still_refuses(tmp_path):
    directory, manifest, payload = fixture(tmp_path)
    with store(directory):
        pass
    manifest["description"] = "different validated metadata"
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with store(directory) as changed:
        assert changed.open_timings_ms["bytes_hashed"] == 2 * len(payload)
    manifest["payloads"]["w2"]["shape"][-1] = 31
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="geometry"):
        store(directory)


def test_constructor_failure_closes_prior_verified_descriptors(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import page_verification

    directory, manifest, _ = fixture(tmp_path)
    manifest["payloads"]["w2"] = dict(manifest["payloads"]["w2"], sha256="0" * 64)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    seen = []
    original = page_verification.verify_source

    def record(*args, **kwargs):
        handle = original(*args, **kwargs)
        seen.append(handle)
        return handle

    monkeypatch.setattr(page_verification, "verify_source", record)
    with pytest.raises(ValueError, match="digest"):
        store(directory)
    assert seen and all(handle.closed for handle in seen)


def test_bounded_wrapper_close_releases_underlying_verified_handles(tmp_path):
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import BoundedSourcePages

    directory, _, _ = fixture(tmp_path)
    opened = store(directory)
    handles = list(opened._verified_sources)
    bounded = BoundedSourcePages(opened, 1024 * 1024)
    bounded(3)
    bounded.close()
    bounded.close()
    assert all(handle.closed for handle in handles)
    assert bounded.resident_bytes == 0
    with pytest.raises(ValueError, match="closed"):
        bounded(3)


def test_parallel_page_reads_keep_bank_offsets_independent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    directory, _, _ = fixture(tmp_path)
    with store(directory) as opened:

        def read(expert):
            return expert, opened(expert)["w2"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(read, [3, 7] * 20))
        for expert, payload in results:
            assert payload == (b"a" * 576 + b"c" * 576 if expert == 3 else b"b" * 576 + b"d" * 576)


def test_parallel_admission_failure_closes_successful_worker_stores(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from threading import Event
    from models.demos.blackhole.deepseek_v41.tt import moe_paging, streaming_support

    ready, seen = Event(), []

    class FakeStore:
        def __init__(self, directories, *, layer, **kwargs):
            if layer:
                assert ready.wait(2)
                raise ValueError("failed worker")
            self.closed = False
            seen.append(self)
            ready.set()

        def close(self):
            self.closed = True

    monkeypatch.setattr(moe_paging, "ExpertPageStore", FakeStore)
    monkeypatch.setattr(streaming_support, "source_store_identity", lambda *args: {})
    monkeypatch.setattr(streaming_support, "canonical_page_directories", lambda *args: [])
    with pytest.raises(ValueError, match="failed worker"):
        streaming_support.prepare_file_source_stores(SimpleNamespace(directory=tmp_path), tmp_path, 2, 2)
    assert seen and all(opened.closed for opened in seen)


def test_retained_snapshot_reuses_stamp_and_remains_immutable_after_close(tmp_path, monkeypatch):
    directory, _, payload = fixture(tmp_path)

    def retained():
        return ExpertPageStore([directory], layer=5, ring_size=2, retain_experts={3, 7})

    cold = retained()
    expected = cold(7)
    assert cold.open_timings_ms["bytes_hashed"] == 2 * len(payload)
    cold.close()
    warm = retained()
    assert warm.open_timings_ms["cache_hits"] == 2 and warm.open_timings_ms["bytes_hashed"] == 0
    assert warm(7) == expected
    (directory / "w2.bin").write_bytes(b"!" * len(payload))
    assert warm(7) == expected
    warm.close()
    assert warm._experts == {} and expected["w2"] == b"b" * 576 + b"d" * 576
    with pytest.raises(ValueError, match="digest"):
        retained()
    (directory / "w2.bin").write_bytes(payload)
    for stamp in (directory / ".verified").iterdir():
        stamp.write_text("corrupt")
    with retained() as corrupt:
        assert corrupt.open_timings_ms["cache_hits"] == 0
        assert corrupt.open_timings_ms["bytes_hashed"] == 2 * len(payload)
    monkeypatch.setenv("DS41_PAGE_VERIFY_CACHE", "off")
    with retained() as disabled:
        assert disabled.open_timings_ms["cache_hits"] == 0
        assert disabled.open_timings_ms["bytes_hashed"] == 2 * len(payload)


@pytest.mark.parametrize("replacement", [False, True])
def test_retained_snapshot_refuses_source_change_between_verification_and_read(tmp_path, monkeypatch, replacement):
    from models.demos.blackhole.deepseek_v41.tt.page_verification import VerifiedSource

    directory, _, payload = fixture(tmp_path)
    original = VerifiedSource.read_snapshot

    def changed(source, offset, length):
        if replacement:
            other = directory / "replacement"
            other.write_bytes(payload)
            other.replace(source.path)
        else:
            source.path.write_bytes(b"!" * len(payload))
        return original(source, offset, length)

    monkeypatch.setattr(VerifiedSource, "read_snapshot", changed)
    with pytest.raises(ValueError, match="changed"):
        ExpertPageStore([directory], layer=5, ring_size=2, retain_experts={3, 7})


def test_retained_and_file_backed_select_distinct_guarded_read_paths(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.page_verification import VerifiedSource

    directory, _, _ = fixture(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(
            VerifiedSource, "read_snapshot", lambda *args, **kwargs: pytest.fail("file-backed path used snapshot read")
        )
        with store(directory) as opened:
            assert opened(3)["w2"] == b"a" * 576 + b"c" * 576
    with monkeypatch.context() as patch:
        patch.setattr(
            VerifiedSource, "read_at", lambda *args, **kwargs: pytest.fail("retained path used generic chunked read")
        )
        with ExpertPageStore([directory], layer=5, ring_size=2, retain_experts={3, 7}) as retained:
            assert retained(3)["w2"] == b"a" * 576 + b"c" * 576
