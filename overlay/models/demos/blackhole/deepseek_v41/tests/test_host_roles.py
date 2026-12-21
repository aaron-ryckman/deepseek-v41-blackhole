"""Host role policy uses separate physical cores and never repins native workers."""

from types import SimpleNamespace as NS

import pytest


def topology():
    return {
        cpu: dict(siblings={cpu % 32, cpu % 32 + 32}, l3=frozenset(range(cpu % 32 // 4 * 4, cpu % 32 // 4 * 4 + 4)))
        for cpu in range(64)
    }


def test_layout_excludes_dispatch_l3_and_smt_siblings():
    from models.demos.blackhole.deepseek_v41.tt.host_roles import plan_roles

    layout = plan_roles(set(range(64)), topology(), {4, 12, 20, 28})
    assert layout == dict(token=[0], pager=[8], engram=[16, 24], prepare=[17])
    chosen = [cpu for values in layout.values() for cpu in values]
    assert len(set(chosen)) == 5
    for cpu in chosen:
        assert not topology()[cpu]["siblings"].intersection({4, 12, 20, 28})
        assert topology()[cpu]["l3"].isdisjoint({4, 12, 20, 28})
    with pytest.raises(ValueError, match="physical cores"):
        plan_roles({0, 32, 4, 36}, topology(), {4, 12, 20, 28})


def test_disabled_role_hooks_make_no_affinity_or_torch_calls(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles

    monkeypatch.delenv("QWEN38_DS41_HOST_ROLES", raising=False)
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda *a: pytest.fail("off syscall"))
    assert roles.worker_kwargs("engram") == {}
    with roles.role_scope("token"):
        pass


def test_configuration_keeps_main_mask_and_token_scope_restores_after_error(monkeypatch, capsys):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles

    monkeypatch.setenv("QWEN38_DS41_HOST_ROLES", "1")
    monkeypatch.setattr(roles, "_layout", None)
    monkeypatch.setattr(roles, "_logged", set())
    monkeypatch.setattr(roles, "read_topology", lambda allowed: topology())
    mask = [set(range(64))]
    calls = []
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda tid: set(mask[0]))

    def pin(tid, value):
        assert tid == 0
        mask[0] = set(value)
        calls.append(set(value))

    monkeypatch.setattr(roles.os, "sched_setaffinity", pin)
    torch = NS(
        set_num_threads=lambda n: calls.append(("torch", n)),
        get_num_threads=lambda: 1,
        get_num_interop_threads=lambda: 8,
    )
    roles.configure(torch)
    assert calls == [("torch", 1)] and mask[0] == set(range(64))
    with pytest.raises(ValueError):
        with roles.role_scope("token"):
            assert mask[0] == {0}
            raise ValueError("cancelled")
    assert mask[0] == set(range(64))
    kwargs = roles.worker_kwargs("engram")
    kwargs["initializer"]()
    assert mask[0] in ({16}, {24})
    log = capsys.readouterr().out
    assert "host_roles" in log and "host_role_thread" in log and "interop_threads" in log


def test_pager_affinity_failure_poison_wakes_waiters(monkeypatch):
    from threading import Condition
    from models.demos.blackhole.deepseek_v41.tt import host_roles
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager

    monkeypatch.setenv("QWEN38_DS41_HOST_ROLES", "1")

    def fail(role):
        raise OSError("unavailable CPU")

    monkeypatch.setattr(host_roles, "pin_current", fail)
    pager = ZeroStallPager.__new__(ZeroStallPager)
    pager._condition, pager._poisoned, pager._error = Condition(), False, None
    pager._queue, pager._ordered_layers, pager._ordered_meta = [], [], {}
    pager._work()
    assert pager._poisoned and isinstance(pager._error, OSError)


def test_pager_affinity_failure_discards_pending_work_before_quiesce(monkeypatch):
    from collections import deque
    from threading import Condition
    from models.demos.blackhole.deepseek_v41.tt import host_roles
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager

    monkeypatch.setenv("QWEN38_DS41_HOST_ROLES", "1")

    def fail(role):
        raise OSError("unavailable CPU")

    monkeypatch.setattr(host_roles, "pin_current", fail)
    pager = ZeroStallPager.__new__(ZeroStallPager)
    pager._condition, pager._poisoned, pager._error = Condition(), False, None
    pager._queue, pager._ordered_layers, pager._ordered_meta = deque([(0, [])]), [0], {0: []}
    pager._writing, pager._running, pager.backends = False, False, []
    pager._work()
    assert not pager._queue and not pager._ordered_layers and not pager._ordered_meta
    with pytest.raises(RuntimeError, match="inactive write failed"):
        pager.quiesce()
