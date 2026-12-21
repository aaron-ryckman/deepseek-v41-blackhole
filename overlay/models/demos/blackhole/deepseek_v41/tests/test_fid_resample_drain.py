"""DSML resample rebuilds must keep the stall watchdog alive and drain in-flight work.

A device engine has no rewind hook, so a rejected DSML reply resets and prefills
the prompt again. That prefill has to poll, and the reset has to finish a CQ1
wait, an engram future, and a pager write before it clears sequence state.
Resample off never takes the rebuild path.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event, Lock, Thread
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tests.test_dsml_constrain import BAD, BROKEN, STOP, _Pieces
from models.demos.blackhole.deepseek_v41.tt.live_trace import LiveDecodeTrace
from models.demos.blackhole.deepseek_v41.tt.session_lcp import rollback
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager


class _Recording(StubEngine):
    """Device-shaped stub: no rewind hook, and a record of whether prefill polled."""

    rewind_extension = None

    def __init__(self, script):
        self.resets = 0
        self.polled = []
        super().__init__(script, capacity=32)

    def reset(self):
        self.resets += 1
        super().reset()

    def prefill(self, token_ids, on_event=None):
        self.polled.append(on_event is not None)
        super().prefill(token_ids, on_event=on_event)


def test_resample_rebuild_polls_the_stall_watchdog(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE_MAX", "2")
    engine = _Recording([BAD, STOP])
    engine.resets = 0
    session = DS41Session(_Pieces({BAD: BROKEN}), engine)
    result = session.complete([1], 4, stop_ids=(STOP,))
    assert result.token_ids == [BAD]
    assert len(engine.prefill_calls) == 3
    assert engine.polled == [True, True, True]


def test_resample_off_does_not_reset_or_rebuild(monkeypatch):
    monkeypatch.delenv("QWEN38_DS41_DSML_RESAMPLE", raising=False)
    monkeypatch.delenv("QWEN38_DS41_DSML_RESAMPLE_MAX", raising=False)
    engine = _Recording([BAD, STOP])
    engine.resets = 0
    session = DS41Session(_Pieces({BAD: BROKEN}), engine)
    result = session.complete([1], 4, stop_ids=(STOP,))
    assert result.token_ids == [BAD]
    # A cold session resets once. Resample off adds no second reset and no rebuild.
    assert engine.resets == 1
    assert engine.prefill_calls == [[1]]
    assert engine.polled == [True]


def _plan(order):
    plan = SimpleNamespace(
        _cq1_armed=False,
        mesh=None,
        ahead=None,
        _lookup_job=None,
        _layer_lookup=None,
        _prompt_inputs=None,
        cards=SimpleNamespace(carry_row=7),
        ahead_pool=None,
    )

    def drain_layer_lookup():
        pending, plan._layer_lookup = plan._layer_lookup, None
        if pending is not None:
            pending.close()

    def clear_prompt_inputs():
        if plan._prompt_inputs is not None:
            plan._prompt_inputs.close()

    plan.drain_layer_lookup = drain_layer_lookup
    plan.clear_prompt_inputs = clear_prompt_inputs
    plan._join_cq1 = lambda: order.append("joined-unarmed")
    return plan


def _trace(plan, pager, soft_reset):
    trace = LiveDecodeTrace.__new__(LiveDecodeTrace)
    trace._lifecycle = Lock()
    trace.closed = trace.poisoned = False
    trace._capture_modes = None
    trace.engine = plan
    trace.prefill_engine = SimpleNamespace(plan=plan)
    trace.row_engines = {2: trace.prefill_engine}
    trace.drive = SimpleNamespace(soft_reset=soft_reset, zero_stall=False)
    trace._zero_pager = pager
    return trace


def _arm_cq1(plan, order):
    """A CQ1 finish that holds a lock until the plan joins it."""
    lock, release, started = Lock(), Event(), Event()

    def hold():
        lock.acquire()
        started.set()
        release.wait(timeout=2)
        lock.release()

    thread = Thread(target=hold)
    thread.start()
    assert started.wait(timeout=2)
    plan._cq1_armed = True

    def join():
        release.set()
        thread.join(timeout=2)
        if thread.is_alive():
            raise RuntimeError("cq1 join timed out")
        plan._cq1_armed = False
        order.append("cq1-joined")

    plan._join_cq1 = join
    return thread, release, lock


def test_reset_drains_cq1_lookup_and_pager_before_soft_reset():
    order = []
    plan = _plan(order)
    thread, release, lock = _arm_cq1(plan, order)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram-ahead")
    plan.ahead_pool = pool

    def lookup():
        time.sleep(0.08)
        order.append("lookup-done")

    plan._lookup_job = pool.submit(lookup)
    done = pool.submit(lambda: "rows")
    # The ahead future shares the one worker, so it runs after the lookup.
    # Drain must finish both and leave the pool able to take more work.
    plan.ahead = ((9, (1,)), done)
    plan._layer_lookup = SimpleNamespace(close=lambda: order.append("layer-closed"))
    plan._prompt_inputs = SimpleNamespace(close=lambda: order.append("prompt-cleared"))

    def wait_inflight():
        time.sleep(0.04)
        order.append("pager-idle")

    def soft_reset():
        if not lock.acquire(timeout=0.3):
            order.append("blocked-on-cq1")
            return
        lock.release()
        order.append("soft-reset")

    trace = _trace(plan, SimpleNamespace(wait_inflight=wait_inflight), soft_reset)
    try:
        trace.reset_sequence()
        assert "blocked-on-cq1" not in order
        assert order.index("soft-reset") > order.index("cq1-joined")
        assert order.index("soft-reset") > order.index("lookup-done")
        assert order.index("soft-reset") > order.index("pager-idle")
        assert order.index("soft-reset") > order.index("layer-closed")
        assert order.index("soft-reset") > order.index("prompt-cleared")
        assert plan.ahead is None and plan._lookup_job is None and plan._cq1_armed is False
        assert plan.cards.carry_row == 0
        assert not trace.poisoned
        probe = []
        pool.submit(lambda: probe.append("alive")).result(timeout=1)
        assert probe == ["alive"]
    finally:
        release.set()
        thread.join(timeout=2)
        pool.shutdown(wait=True, cancel_futures=True)


def test_idle_reset_does_not_join_cq1_or_block():
    order = []
    plan = _plan(order)
    calls = []
    plan._join_cq1 = lambda: calls.append("joined")

    def wait_inflight():
        order.append("pager-idle")

    def soft_reset():
        order.append("soft-reset")

    trace = _trace(plan, SimpleNamespace(wait_inflight=wait_inflight), soft_reset)
    started = time.perf_counter()
    trace.reset_sequence()
    assert time.perf_counter() - started < 0.2
    assert calls == []
    assert order == ["pager-idle", "soft-reset"]
    assert plan.cards.carry_row == 0
    assert not trace.poisoned


def test_lookup_failure_during_drain_poisons_and_skips_soft_reset():
    order = []
    plan = _plan(order)
    thread, release, lock = _arm_cq1(plan, order)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram-ahead")
    plan.ahead_pool = pool

    started = Event()

    def boom():
        started.set()
        raise RuntimeError("lookup failed")

    plan._lookup_job = pool.submit(boom)
    assert started.wait(timeout=2)

    def wait_inflight():
        order.append("pager-idle")

    def soft_reset():
        order.append("soft-reset")

    trace = _trace(plan, SimpleNamespace(wait_inflight=wait_inflight), soft_reset)
    try:
        with pytest.raises(RuntimeError, match="lookup failed"):
            trace.reset_sequence()
        assert trace.poisoned
        assert "cq1-joined" in order
        assert "pager-idle" in order
        assert "soft-reset" not in order
        assert not lock.locked()
    finally:
        release.set()
        thread.join(timeout=2)
        pool.shutdown(wait=True, cancel_futures=True)


def _bare_pager():
    pager = ZeroStallPager.__new__(ZeroStallPager)
    pager._condition = Condition()
    pager._running = pager._closing = pager._closed = False
    pager._writing = pager._poisoned = False
    return pager


def test_pager_wait_inflight_waits_only_for_an_idle_write():
    pager = _bare_pager()
    started = time.perf_counter()
    pager.wait_inflight()
    assert time.perf_counter() - started < 0.2

    pager._writing = True

    def finish():
        time.sleep(0.05)
        with pager._condition:
            pager._writing = False
            pager._condition.notify_all()

    Thread(target=finish).start()
    pager.wait_inflight()
    assert pager._writing is False

    pager._running = True
    pager._writing = True
    started = time.perf_counter()
    pager.wait_inflight()
    assert time.perf_counter() - started < 0.2
    assert pager._writing is True

    pager._running = False
    pager._poisoned = True
    pager.wait_inflight()


def _ring_engine(order, *, blocks, trace):
    drive = SimpleNamespace(
        model=SimpleNamespace(blocks=blocks),
        next_position=6,
        compressed_state=None,
        device_compressed=None,
        shared_attention_inputs=None,
    )
    config = SimpleNamespace(window_size=128, ring_size=160)
    if blocks:
        blocks[0].attention = SimpleNamespace(config=config)
    engine = SimpleNamespace(
        _usable=lambda: None,
        pending=None,
        drive=drive,
        position=6,
        prediction="old",
        poisoned=False,
        trace=trace,
    )
    return engine, drive


def test_rollback_drains_before_rewinding_the_ring():
    seen = []
    state = {}

    def drain():
        seen.append(state["drive"].next_position)

    engine, drive = _ring_engine(
        seen, blocks=[SimpleNamespace()], trace=SimpleNamespace(drain_inflight=drain)
    )
    state["drive"] = drive
    assert rollback(engine, 4) == 4
    assert seen == [6]
    assert drive.next_position == 4
    assert engine.position == 4
    assert engine.prediction is None


def test_rollback_without_a_trace_or_a_target_does_not_drain():
    drained = []
    engine, drive = _ring_engine(
        drained, blocks=[SimpleNamespace()], trace=SimpleNamespace(drain_inflight=lambda: drained.append("drain"))
    )
    engine.trace = None
    assert rollback(engine, 4) == 4
    assert drained == []
    assert drive.next_position == 4

    skipped = []
    bare, _drive = _ring_engine(
        skipped, blocks=[], trace=SimpleNamespace(drain_inflight=lambda: skipped.append("drain"))
    )
    assert rollback(bare, 4) == 0
    assert skipped == []
