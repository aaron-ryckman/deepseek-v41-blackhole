"""Prompt write timing and host CPU affinity during decode."""

from collections import deque
from threading import Condition, Lock
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    active_flags,
    stats_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan

WRITE = "QWEN38_DS41_PROMPT_WRITE_EARLY"
ROLES = "QWEN38_DS41_HOST_ROLES"
DECODE = "QWEN38_DS41_HOST_ROLES_DECODE"
STATS = "QWEN38_DS41_FID_STATS"


def _clear(monkeypatch):
    for name in (WRITE, ROLES, DECODE, STATS):
        monkeypatch.delenv(name, raising=False)


def _replay(prefill, gap, ordered):
    holds = []
    pager = SimpleNamespace(
        replay_gap=gap,
        order_gap=ordered,
        spare_gap=False,
        hold_writes=lambda held: holds.append(bool(held)),
        open_ordered_prepare=lambda: holds.append("open"),
        flush_ordered_writes=lambda: holds.append("flush"),
    )
    native = SimpleNamespace(
        run=lambda pipeline_b=False: None,
        last_trace_replays=1,
        last_trace_completions=1,
        last_host_callbacks=2,
        last_miss_callbacks=0,
        last_hits=0,
        last_trace_wall_ns=[0],
    )

    def finish_live(**kwargs):
        holds.append(("finish", holds[-1] if holds else None))
        return "out", {}

    plan = SimpleNamespace(
        prefill=prefill,
        budget={},
        drive=SimpleNamespace(),
        begin_live=lambda stream: "boundary",
        finish_live=finish_live,
    )
    owner = NativeZeroPlan.__new__(NativeZeroPlan)
    owner._lifecycle = Lock()
    owner.closed = owner.poisoned = False
    owner._verify = lambda: None
    owner.plan = plan
    owner.pager = pager
    owner.fuse = False
    owner.early = False
    owner.native = native
    owner.native_count = 1
    owner.capabilities = {}
    output, _stats = owner.replay_live(None)
    return holds, output


def test_prompt_write_early_off_matches_decode_and_ordered(monkeypatch):
    _clear(monkeypatch)
    off = _replay(prefill=True, gap=True, ordered=False)
    assert off[0] == [True, False, True, True, ("finish", True)]
    assert off[1] == "out"
    monkeypatch.setenv(WRITE, "0")
    assert _replay(prefill=True, gap=True, ordered=False)[0] == off[0]
    monkeypatch.setenv(WRITE, "1")
    # Decode and ordered packing stay on the held path.
    assert _replay(prefill=False, gap=True, ordered=False)[0] == off[0]
    ordered = _replay(prefill=True, gap=True, ordered=True)
    assert ordered[0] == [True, "open", "flush", True, ("finish", True)]
    # No gap means no hold either way.
    monkeypatch.delenv(WRITE, raising=False)
    assert _replay(prefill=True, gap=False, ordered=False)[0] == [("finish", None)]
    monkeypatch.setenv(WRITE, "1")
    assert _replay(prefill=True, gap=False, ordered=False)[0] == [("finish", None)]


def test_prompt_write_early_releases_after_the_prompt_replay(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(WRITE, "1")
    holds, output = _replay(prefill=True, gap=True, ordered=False)
    assert output == "out"
    assert holds == [True, False, True, False, ("finish", False)]


def test_prompt_write_early_counter_is_hidden_until_the_switch_is_on(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    assert stats_enabled()
    before = COUNTERS.dispatch_prompt_write_early
    assert "dispatch_prompt_write_early" not in COUNTERS.as_dict()
    assert WRITE not in active_flags()
    _replay(prefill=True, gap=True, ordered=False)
    assert COUNTERS.dispatch_prompt_write_early == before
    monkeypatch.setenv(WRITE, "1")
    _replay(prefill=True, gap=True, ordered=False)
    assert COUNTERS.dispatch_prompt_write_early == before + 1
    assert COUNTERS.as_dict()["dispatch_prompt_write_early"] == before + 1
    assert active_flags()[WRITE] == "1"
    # A decode pass with the switch on does not count a prompt release.
    _replay(prefill=False, gap=True, ordered=False)
    assert COUNTERS.dispatch_prompt_write_early == before + 1
    monkeypatch.delenv(STATS, raising=False)
    assert not stats_enabled()
    _replay(prefill=True, gap=True, ordered=False)
    assert COUNTERS.dispatch_prompt_write_early == before + 1


def test_decode_roles_off_does_not_pin_or_enable_full_roles(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles

    _clear(monkeypatch)
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda *args: pytest.fail("off syscall"))
    monkeypatch.setattr(roles.os, "sched_setaffinity", lambda *args: pytest.fail("off syscall"))
    assert roles.decode_roles_on() is False
    assert roles.worker_kwargs("pager") == {}
    with roles.decode_window():
        assert roles.pager_pin_if_decode() is None
    with roles.role_scope("token"):
        pass
    monkeypatch.setenv(DECODE, "0")
    assert roles.decode_roles_on() is False
    with roles.decode_window():
        pass
    # Full roles still own the request. Decode-only must not run beside them.
    monkeypatch.setenv(ROLES, "1")
    monkeypatch.setenv(DECODE, "1")
    assert roles.decode_roles_on() is False
    with roles.decode_window():
        assert roles.pager_pin_if_decode() is None


def test_decode_window_pins_token_and_pager_only_while_open(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles

    _clear(monkeypatch)
    monkeypatch.setenv(DECODE, "1")
    roles._layout = dict(token=[0], pager=[8], engram=[16, 24], prepare=[17])
    roles._logged = set()
    roles._indices = {}
    roles._decode_depth = 0
    mask = [set(range(64))]
    calls = []
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda tid: set(mask[0]))

    def pin(tid, value):
        assert tid == 0
        mask[0] = set(value)
        calls.append(set(value))

    monkeypatch.setattr(roles.os, "sched_setaffinity", pin)
    try:
        assert roles.pager_pin_if_decode() is None and calls == []
        with roles.decode_window():
            assert mask[0] == {0} and roles._decode_depth == 1
            previous = roles.pager_pin_if_decode()
            assert previous == {0} and mask[0] == {8}
            roles.restore_affinity(previous)
            assert mask[0] == {0}
        assert mask[0] == set(range(64)) and roles._decode_depth == 0
        assert calls[0] == {0} and {8} in calls
    finally:
        roles._layout = None
        roles._decode_depth = 0
        roles._logged = set()
        roles._indices = {}


def test_decode_pin_failure_restores_and_does_not_stick(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles

    _clear(monkeypatch)
    monkeypatch.setenv(DECODE, "1")
    roles._layout = dict(token=[0], pager=[8], engram=[16, 24], prepare=[17])
    roles._logged = set()
    roles._indices = {}
    roles._decode_depth = 0
    mask = [set(range(64))]
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda tid: set(mask[0]))

    def pin(tid, value):
        mask[0] = set(value)

    monkeypatch.setattr(roles.os, "sched_setaffinity", pin)

    def fail(role):
        raise OSError("unavailable CPU")

    monkeypatch.setattr(roles, "pin_current", fail)
    try:
        with pytest.raises(OSError, match="unavailable"):
            with roles.decode_window():
                pass
        assert mask[0] == set(range(64)) and roles._decode_depth == 0
        roles._decode_depth = 1
        assert roles.pager_pin_if_decode() is None
        assert mask[0] == set(range(64))
    finally:
        roles._layout = None
        roles._decode_depth = 0
        roles._logged = set()
        roles._indices = {}


def test_configure_layout_does_not_pin_or_touch_torch_threads(monkeypatch, capsys):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles
    from models.demos.blackhole.deepseek_v41.tests.test_host_roles import topology

    _clear(monkeypatch)
    monkeypatch.setenv(DECODE, "1")
    roles._layout = None
    monkeypatch.setattr(roles, "read_topology", lambda allowed: topology())
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda tid: set(range(64)))
    monkeypatch.setattr(roles.os, "sched_setaffinity", lambda *args: pytest.fail("layout must not pin"))
    try:
        allowed, error = roles.configure_layout()
        assert error is None and allowed == set(range(64))
        assert roles._layout["token"] == [0] and roles._layout["pager"] == [8]
        assert "host_roles_decode" in capsys.readouterr().out
    finally:
        roles._layout = None


def test_pager_work_item_pins_only_during_decode(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import host_roles as roles
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager

    _clear(monkeypatch)
    monkeypatch.setenv(DECODE, "1")
    roles._layout = dict(token=[0], pager=[8], engram=[16, 24], prepare=[17])
    roles._logged = set()
    roles._indices = {}
    roles._decode_depth = 0
    mask = [set(range(64))]
    pins = []
    monkeypatch.setattr(roles.os, "sched_getaffinity", lambda tid: set(mask[0]))

    def pin(tid, value):
        mask[0] = set(value)
        pins.append(set(value))

    monkeypatch.setattr(roles.os, "sched_setaffinity", pin)
    seen = []

    def stage(assignments, cq_id, submit=True):
        seen.append(set(mask[0]))
        pager._closing = True

    pager = ZeroStallPager.__new__(ZeroStallPager)
    pager._condition = Condition()
    pager._poisoned = False
    pager._error = None
    pager._closing = False
    pager._writes_held = False
    pager._queue = deque([(0, [(0, 5)])])
    pager._running = False
    pager.cq_id = 1
    pager.order_gap = False
    pager._ordered_prepare = False
    pager.publication_mode = "boundary"
    pager.loads_completed = 0
    pager._writing = False
    pager._ready = {}
    pager._ordered_layers = []
    pager._ordered_meta = {}
    pager.backends = [SimpleNamespace(_zero_inactive_slots={0: 1}, stage_inactive=stage)]
    pager.loaders = [lambda expert: expert]
    pager._fid_prefetch = False  # Match the constructor default for idle prefetch.
    pager._history = None
    try:
        pager._work()
        assert seen == [set(range(64))] and pins == [] and pager.loads_completed == 1
        pager._closing = False
        pager._queue.append((0, [(0, 7)]))
        roles._decode_depth = 1
        pager._work()
        assert seen[-1] == {8} and pins[0] == {8} and mask[0] == set(range(64))
        assert pager.loads_completed == 2 and not pager._poisoned
    finally:
        roles._layout = None
        roles._decode_depth = 0
        roles._logged = set()
        roles._indices = {}


def test_observe_counts_decode_roles_on_decode_only(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

    _clear(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    plan = RowPlan.__new__(RowPlan)
    plan.prefill = False
    plan._fid_late = lambda: []
    before = COUNTERS.dispatch_host_roles_decode
    plan._fid_observe([], [], None)
    assert COUNTERS.dispatch_host_roles_decode == before
    assert "dispatch_host_roles_decode" not in COUNTERS.as_dict()
    assert DECODE not in active_flags()
    monkeypatch.setenv(DECODE, "1")
    plan._fid_observe([], [], None)
    assert COUNTERS.dispatch_host_roles_decode == before + 1
    assert active_flags()[DECODE] == "1"
    plan.prefill = True
    plan._fid_observe([], [], None)
    assert COUNTERS.dispatch_host_roles_decode == before + 1
    monkeypatch.delenv(STATS, raising=False)
    plan.prefill = False
    plan._fid_observe([], [], None)
    assert COUNTERS.dispatch_host_roles_decode == before + 1
