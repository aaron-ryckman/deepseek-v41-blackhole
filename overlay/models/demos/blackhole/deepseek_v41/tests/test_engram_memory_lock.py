"""Lease-owned page locking tests use fake syscalls, never actual mlock."""

import os
from pathlib import Path

import pytest

from models.demos.blackhole.deepseek_v41.tt import engram_memory_lock as locking


def test_combined_budget_and_limit(tmp_path):
    paths = [tmp_path / str(i) for i in range(2)]
    for path in paths:
        path.write_bytes(bytes(4097))
    plan = locking.plan_memory(paths, 100, 20, 16504, 16384, 4096)
    assert plan["locked_page_bytes"] == 16384
    assert plan["memory_admitted"] and plan["memlock_admitted"]
    assert not locking.plan_memory(paths, 100, 20, 16503, 16384, 4096)["memory_admitted"]
    assert not locking.plan_memory(paths, 100, 20, 16504, 16383, 4096)["memlock_admitted"]


def test_second_lock_failure_rolls_back_partial_range_and_fds(tmp_path):
    paths = [tmp_path / str(i) for i in range(2)]
    for path in paths:
        path.write_bytes(bytes(4097))
    events = []

    class Calls:
        def mmap(self, fd, size):
            address = 4096 if not events else 8192
            events.append(("map", address))
            return address

        def mlock(self, address, size):
            events.append(("lock", address))
            if address == 8192:
                raise OSError("injected lock failure")

        def munlock(self, address, size):
            events.append(("unlock", address))

        def munmap(self, address, size):
            events.append(("unmap", address))

    owner = locking.MemoryLocker(Calls())
    with pytest.raises(OSError):
        owner.lock(paths)
    fds = [row[0] for row in owner.regions]
    assert owner.close() == []
    assert owner.close() == []
    assert events[-4:] == [("unlock", 8192), ("unmap", 8192), ("unlock", 4096), ("unmap", 4096)]
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_lease_refused_before_checkpoint_or_syscalls(monkeypatch):
    monkeypatch.delenv("DS41_HW_LEASE", raising=False)
    with pytest.raises(RuntimeError, match="lease"):
        locking.EngramMemoryLock.acquire(Path("nonexistent"), source_bytes=1, headroom_bytes=1)


def test_close_drains_before_unlock_and_refuses_failed_drain():
    from types import SimpleNamespace

    events = []
    owner = SimpleNamespace(close=lambda: events.append("unlock"))
    drive = SimpleNamespace(engram_memory_lock=owner, close_engram_prefetch=lambda: events.append("drain"))
    locking.close_engram_memory_lock(drive)
    locking.close_engram_memory_lock(drive)
    assert events == ["drain", "unlock"]

    def fail():
        events.append("failed-drain")
        raise RuntimeError("busy")

    drive.close_engram_prefetch = fail
    drive.engram_memory_lock = owner
    with pytest.raises(RuntimeError):
        locking.close_engram_memory_lock(drive)
    assert drive.engram_memory_lock is owner
    assert events[-1] == "failed-drain"


def test_factory_lock_false_has_no_lock_preflight(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import drive

    marker = object()
    monkeypatch.setattr(drive, "_build_decode_model_unlocked", lambda *a, **kw: marker)
    assert drive.build_decode_model("checkpoint", "cache", None) is marker


def test_factory_lock_policy_refuses_before_build(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import drive

    monkeypatch.setattr(drive, "_build_decode_model_unlocked", lambda *a, **kw: pytest.fail("model constructed"))
    for options in [
        dict(lock_engram=1),
        dict(lock_engram=True),
        dict(lock_engram=True, ffn_backend="streaming", source_cache_mode="bounded"),
    ]:
        with pytest.raises(ValueError):
            drive.build_decode_model("checkpoint", "cache", None, **options)


def test_factory_lock_ownership_and_failure_cleanup(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt import drive, streaming_support

    (tmp_path / "FULL-STORE-READY").write_text('{"identity":{"weight_rounding":"bf2"}}')
    events = []
    owner = SimpleNamespace(proof={"status": "LOCKED"}, close=lambda: events.append("unlock"))
    monkeypatch.setattr(
        streaming_support,
        "retained_store_preflight",
        lambda *a, **k: dict(source_bytes=100, source_mode="all-384-retained"),
    )
    monkeypatch.setattr(locking.EngramMemoryLock, "acquire", lambda *a, **k: (events.append(("lock", k)) or owner))

    def build(*a, **kw):
        events.append("build")
        return SimpleNamespace()

    monkeypatch.setattr(drive, "_build_decode_model_unlocked", build)
    opts = dict(lock_engram=True, ffn_backend="streaming", source_cache_mode="full", page_store_root=tmp_path)
    result = drive.build_decode_model("checkpoint", "cache", None, **opts)
    assert result.engram_memory_lock is owner
    assert result.engram_lock_proof["status"] == owner.proof["status"]
    assert result.engram_lock_proof["requested_policy"] == "required"
    assert result.engram_lock_proof["elapsed_ms"] >= 0
    assert result.engram_lock_proof is not owner.proof
    assert events[0][0] == "lock" and events[1] == "build"

    def fail(*a, **kw):
        raise RuntimeError("build failed")

    monkeypatch.setattr(drive, "_build_decode_model_unlocked", fail)
    with pytest.raises(RuntimeError, match="build failed"):
        drive.build_decode_model("checkpoint", "cache", None, **opts)
    assert events[-1] == "unlock"


def checkpoint_fixture(tmp_path):
    import json

    for name in ("a", "b"):
        (tmp_path / name).write_bytes(bytes(4097))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x.engram.embed.weight": "a", "y.engram.embed.scale": "b"}})
    )
    return tmp_path


def test_success_proves_all_pages_and_close_is_idempotent(monkeypatch, tmp_path):
    checkpoint_fixture(tmp_path)
    monkeypatch.setenv("DS41_HW_LEASE", "1")
    monkeypatch.setattr(locking, "EXPECTED_ENGRAM_BYTES", 8194)
    monkeypatch.setattr(locking.resource, "getrlimit", lambda _: (1 << 30, 1 << 30))
    events = []

    class Calls:
        def mmap(self, fd, size):
            events.append("map")
            return len(events) * 4096

        def mlock(self, address, size):
            events.append("lock")

        def munlock(self, address, size):
            events.append("unlock")

        def munmap(self, address, size):
            events.append("unmap")

        def resident_pages(self, address, size, page):
            return (2, 2)

    monkeypatch.setattr(locking, "LinuxCalls", Calls)
    values = iter([0, 16384, 0])
    monkeypatch.setattr(locking, "vm_locked_bytes", lambda: next(values))
    owner = locking.EngramMemoryLock.acquire(tmp_path, source_bytes=100, headroom_bytes=20)
    assert owner.proof["status"] == "LOCKED" and owner.proof["vm_locked_bytes"] == 16384
    assert len(owner.proof["rows"]) == 2
    assert all(row["resident_pages"] == row["pages"] == 2 for row in owner.proof["rows"])
    owner.close()
    owner.close()
    assert owner.proof["status"] == "CLOSED" and owner.proof["remaining_locked_bytes"] == 0
    assert events.count("unlock") == 2


def test_source_replacement_is_refused_during_lock(tmp_path):
    path = tmp_path / "table"
    path.write_bytes(b"original")
    events = []

    class Calls:
        def mmap(self, fd, size):
            return 4096

        def mlock(self, address, size):
            path.unlink()
            path.write_bytes(b"replaced")

        def munlock(self, address, size):
            events.append("unlock")

        def munmap(self, address, size):
            events.append("unmap")

    owner = locking.MemoryLocker(Calls())
    with pytest.raises(ValueError, match="changed"):
        owner.lock([path])
    assert owner.close() == [] and events == ["unlock", "unmap"]


def test_combined_budget_refused_before_mapping(monkeypatch, tmp_path):
    checkpoint_fixture(tmp_path)
    monkeypatch.setenv("DS41_HW_LEASE", "1")
    monkeypatch.setattr(locking, "EXPECTED_ENGRAM_BYTES", 8194)
    monkeypatch.setattr(locking, "plan_memory", lambda *a: dict(memory_admitted=False, memlock_admitted=True))
    monkeypatch.setattr(locking, "LinuxCalls", lambda: pytest.fail("mapping attempted"))
    with pytest.raises(MemoryError):
        locking.EngramMemoryLock.acquire(tmp_path, source_bytes=100, headroom_bytes=20)


def test_server_close_orders_drain_unlock_loaders():
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.server.device_engine import close_source_loaders

    events = []
    loader = SimpleNamespace(close=lambda: events.append("loader"))
    drive = SimpleNamespace(
        close_engram_prefetch=lambda: events.append("drain"),
        close_engram_memory_lock=lambda: events.append("unlock"),
        model=SimpleNamespace(blocks=[SimpleNamespace(ffn=SimpleNamespace(pager=SimpleNamespace(loader=loader)))]),
    )
    close_source_loaders(drive)
    assert events == ["drain", "unlock", "loader"]


@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_plan_refuses_invalid_headroom(tmp_path, value):
    paths = [tmp_path / str(i) for i in range(2)]
    for path in paths:
        path.write_bytes(b"x")
    with pytest.raises(ValueError):
        locking.plan_memory(paths, 100, value, 10000, 10000, 4096)


def test_failed_unmap_retains_address_and_fd_for_retry(tmp_path):
    path = tmp_path / "table"
    path.write_bytes(b"data")

    class Calls:
        fail = True

        def mmap(self, fd, size):
            return 4096

        def mlock(self, address, size):
            pass

        def munlock(self, address, size):
            pass

        def munmap(self, address, size):
            if self.fail:
                raise OSError("injected unmap failure")

    calls = Calls()
    owner = locking.MemoryLocker(calls)
    owner.lock([path])
    fd = owner.regions[0][0]
    assert owner.close() and owner.regions and os.fstat(fd)
    calls.fail = False
    assert owner.close() == [] and owner.regions == []
    with pytest.raises(OSError):
        os.fstat(fd)


def test_ready_reports_actual_physical_capacity_and_lock_proof():
    from types import SimpleNamespace as NS
    from models.demos.blackhole.deepseek_v41.server.device_engine import resolved_device_options

    proof = {"status": "LOCKED", "vm_locked_bytes": 203073081344}
    blocks = [
        NS(
            attn_hc=NS(fused_stages=True),
            ffn_hc=NS(fused_stages=False),
            ffn=NS(backend=NS(slot_ids=[[None] * 58 for _ in range(4)], residency_bias_metadata={"epsilon": 0.0})),
        )
        for _ in range(40)
    ]
    drive = NS(model=NS(blocks=blocks), engram_lock_proof=proof)
    result = resolved_device_options(drive, {"expert_slots": 58}, "fused")
    assert result["resolved_expert_slots"] == [[58] * 4 for _ in range(40)]
    assert result["engram_lock_proof"] is proof
    del blocks[0].ffn
    assert resolved_device_options(drive, {}, "fused")["resolved_expert_slots"] is None


def test_incomplete_residency_proof_rolls_back_without_owner(monkeypatch, tmp_path):
    checkpoint_fixture(tmp_path)
    monkeypatch.setenv("DS41_HW_LEASE", "1")
    monkeypatch.setattr(locking, "EXPECTED_ENGRAM_BYTES", 8194)
    monkeypatch.setattr(locking.resource, "getrlimit", lambda _: (1 << 30, 1 << 30))
    events = []

    class Calls:
        def mmap(self, fd, size):
            events.append("map")
            return len(events) * 4096

        def mlock(self, address, size):
            events.append("lock")

        def munlock(self, address, size):
            events.append("unlock")

        def munmap(self, address, size):
            events.append("unmap")

        def resident_pages(self, address, size, page):
            return (1, 2)

    monkeypatch.setattr(locking, "LinuxCalls", Calls)
    monkeypatch.setattr(locking, "vm_locked_bytes", lambda: 0)
    with pytest.raises(ValueError, match="fully resident"):
        locking.EngramMemoryLock.acquire(tmp_path, source_bytes=100, headroom_bytes=20)
    assert events.count("unlock") == events.count("unmap") == 2


def test_failed_build_unlock_retains_owner_for_retry(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt import drive, streaming_support

    (tmp_path / "FULL-STORE-READY").write_text('{"identity":{"weight_rounding":"bf2"}}')

    def failclose():
        raise RuntimeError("unlock failed")

    owner = SimpleNamespace(close=failclose, proof={"status": "LOCKED"})
    monkeypatch.setattr(locking.EngramMemoryLock, "acquire", lambda *a, **k: owner)
    monkeypatch.setattr(streaming_support, "retained_store_preflight", lambda *a, **k: dict(source_bytes=100))

    def failbuild(**kw):
        raise RuntimeError("build failed")

    monkeypatch.setattr(drive, "_build_decode_model_unlocked", failbuild)
    with pytest.raises(RuntimeError, match="unlock failed"):
        drive.build_decode_model(
            "checkpoint",
            "cache",
            None,
            lock_engram=True,
            ffn_backend="streaming",
            source_cache_mode="full",
            page_store_root=tmp_path,
        )
    assert any(value is owner for value in locking._FAILED_LOCK_OWNERS)
    locking._FAILED_LOCK_OWNERS.remove(owner)


def test_auto_admission_refusal_continues_unlocked_but_required_fails(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt import drive, streaming_support

    (tmp_path / "FULL-STORE-READY").write_text('{"identity":{"weight_rounding":"bf2"}}')
    monkeypatch.setattr(streaming_support, "retained_store_preflight", lambda *a, **k: dict(source_bytes=100))

    def refuse(*a, **kw):
        raise locking.LockAdmissionRefused("insufficient-memory", {"source_bytes": 100})

    monkeypatch.setattr(locking.EngramMemoryLock, "acquire", refuse)
    monkeypatch.setattr(drive, "_build_decode_model_unlocked", lambda **kw: SimpleNamespace())
    opts = dict(ffn_backend="streaming", source_cache_mode="full", page_store_root=tmp_path)
    result = drive.build_decode_model("checkpoint", "cache", None, engram_lock_mode="auto", **opts)
    assert result.engram_memory_lock is None
    assert result.engram_lock_proof["status"] == "UNLOCKED"
    assert result.engram_lock_proof["vm_locked_bytes"] == 0
    assert result.engram_lock_proof["remaining_locked_bytes"] == 0
    assert result.engram_lock_proof["rows"] == []
    assert result.engram_lock_proof["requested_policy"] == "auto"
    assert result.engram_lock_proof["reason"] == "insufficient-memory"
    assert result.engram_lock_proof["plan"] == {"source_bytes": 100}
    with pytest.raises(locking.LockAdmissionRefused):
        drive.build_decode_model("checkpoint", "cache", None, engram_lock_mode="required", **opts)


@pytest.mark.parametrize("failure", [OSError("unknown"), RuntimeError("cleanup uncertain"), MemoryError("untyped")])
def test_auto_does_not_hide_unknown_failure(monkeypatch, tmp_path, failure):
    from models.demos.blackhole.deepseek_v41.tt import drive, streaming_support

    (tmp_path / "FULL-STORE-READY").write_text('{"identity":{"weight_rounding":"bf2"}}')
    monkeypatch.setattr(streaming_support, "retained_store_preflight", lambda *a, **k: dict(source_bytes=100))

    def fail(*a, **kw):
        raise failure

    monkeypatch.setattr(locking.EngramMemoryLock, "acquire", fail)
    monkeypatch.setattr(drive, "_build_decode_model_unlocked", lambda **kw: pytest.fail("model built"))
    with pytest.raises(type(failure)):
        drive.build_decode_model(
            "checkpoint",
            "cache",
            None,
            engram_lock_mode="auto",
            ffn_backend="streaming",
            source_cache_mode="full",
            page_store_root=tmp_path,
        )


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_mlock_enomem_fallback_requires_complete_rollback(monkeypatch, tmp_path, cleanup_fails):
    import errno

    checkpoint_fixture(tmp_path)
    monkeypatch.setenv("DS41_HW_LEASE", "1")
    monkeypatch.setattr(locking, "EXPECTED_ENGRAM_BYTES", 8194)
    monkeypatch.setattr(locking.resource, "getrlimit", lambda _: (1 << 30, 1 << 30))
    monkeypatch.setattr(locking, "vm_locked_bytes", lambda: 0)
    events = []

    class Calls:
        def mmap(self, fd, size):
            events.append("map")
            return 4096

        def mlock(self, address, size):
            raise OSError(errno.ENOMEM, "injected admission refusal")

        def munlock(self, address, size):
            events.append("unlock")

        def munmap(self, address, size):
            events.append("unmap")
            if cleanup_fails:
                raise OSError("injected uncertain cleanup")

    monkeypatch.setattr(locking, "LinuxCalls", Calls)
    if cleanup_fails:
        with pytest.raises(RuntimeError, match="did not fully release"):
            locking.EngramMemoryLock.acquire(tmp_path, source_bytes=100, headroom_bytes=20)
        retained = locking._FAILED_LOCK_OWNERS[-1]
        assert retained.regions
        # Fake mappings only: release fixture FDs after asserting retained ownership.
        for fd, *_ in retained.regions:
            os.close(fd)
        locking._FAILED_LOCK_OWNERS.remove(retained)
    else:
        with pytest.raises(locking.LockAdmissionRefused) as error:
            locking.EngramMemoryLock.acquire(tmp_path, source_bytes=100, headroom_bytes=20)
        assert error.value.reason == "mlock-enomem" and error.value.plan["engram_bytes"] == 8194
    assert events == ["map", "unlock", "unmap"]
