"""Heavy misses load first, and a pass may wait a bounded time for those pages.

The flag is off unless the test sets it. With it unset, the queued expert is the
first miss in row and rank order.
"""

import importlib.util
import os
from threading import Event, Thread, Timer
from time import perf_counter, sleep
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server import speculative_engine as engine_mod
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import Backend, make
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, RANK_WEIGHTS
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager

RESIDENT = [1, 2, 3, 4, 5, 6]


def _timeout(seconds):
    """Use pytest-timeout when the plugin is installed. A watchdog still bounds the wait."""
    if importlib.util.find_spec("pytest_timeout") is None:
        return lambda test: test
    return pytest.mark.timeout(seconds)


@pytest.fixture(autouse=True)
def _restore_counters():
    before = COUNTERS.as_dict()
    yield
    for name, value in before.items():
        setattr(COUNTERS, name, value)


def _clear_fid(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_") or key == "QWEN38_DS41_QKPV_NATIVE_N4":
            monkeypatch.delenv(key, raising=False)


def _shutdown(pager):
    pager._segment = None
    pager._writes_held = False
    try:
        with pager._condition:
            pager._condition.notify_all()
    except Exception:
        pass
    if pager._running:
        try:
            pager.abandon_token()
        except RuntimeError:
            try:
                pager.abort_token(RuntimeError("test cleanup"))
            except Exception:
                pass
    try:
        pager.close()
    except Exception:
        with pager._condition:
            pager._poisoned = True
            pager._closing = True
            pager._queue.clear()
            pager._condition.notify_all()
        pager._worker.join(2)


def _snapshot(pager):
    with pager._condition:
        return {
            "queue": [(layer, list(rows)) for layer, rows in pager._queue],
            "heats": [dict(layer) for layer in pager._heats],
            "ages": [dict(layer) for layer in pager._ages],
            "outstanding": set(pager._outstanding),
            "hot": set(pager._fid_hot),
            "cand": [dict(layer) for layer in pager._fid_cand],
        }


def _freeze_residents(pager, heat=5.0):
    """Make every resident hotter than one fresh miss, so the heat gate stays shut."""
    for layer, backend in enumerate(pager.backends):
        pager._heats[layer] = {
            expert: (heat, pager._clock)
            for owner in backend.slot_ids
            for expert in owner
            if expert is not None
        }


def _drive(pager, true_rows, selected_rows, weights=None, *, prompt=False):
    pager.hold_writes(True)
    pager.begin_token()
    return pager.end_token_rows(true_rows, selected_rows, prompt=prompt, weights=weights)


def _layer_pass(rows):
    """One layer. ``rows`` is a list of (true picks, weight row). Selected picks are resident."""
    return (
        [[true for true, _weights in rows]],
        [[RESIDENT for _true, _weights in rows]],
        [[weights for _true, weights in rows]],
    )


class _Watch:
    """Fail the test if ``fid_wait`` is still inside the pager after ``seconds``."""

    def __init__(self, pager, seconds):
        self.pager = pager
        self.seconds = seconds
        self.tripped = False
        self.timer = None

    def __enter__(self):
        def trip():
            self.tripped = True
            with self.pager._condition:
                self.pager._poisoned = True
                self.pager._error = RuntimeError("fid_wait watchdog")
                self.pager._condition.notify_all()

        self.timer = Timer(self.seconds, trip)
        self.timer.daemon = True
        self.timer.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.timer.cancel()
        self.timer.join()
        if self.tripped and exc_type is None:
            pytest.fail("fid_wait did not return before the watchdog")
        return False


def test_priority_off_keeps_the_first_miss(monkeypatch):
    _clear_fid(monkeypatch)
    before_bypass = COUNTERS.bypass_requests
    before_priority = COUNTERS.priority_requests
    _backend, pager = make()
    try:
        _drive(pager, *_layer_pass([
            ([32, 33, 1, 2, 3, 4], [0.05, 0.20, 0.20, 0.20, 0.20, 0.15]),
            ([32, 33, 1, 2, 3, 4], [0.05, 0.40, 0.15, 0.15, 0.15, 0.10]),
        ]))
        seen = _snapshot(pager)
    finally:
        _shutdown(pager)
    # 33 carries more gate weight. With the flag unset the first miss still wins.
    assert seen["queue"] == [(0, [(0, 32)])]
    assert seen["outstanding"] == {0}
    assert seen["hot"] == set()
    assert seen["cand"] == [{}]
    assert COUNTERS.bypass_requests == before_bypass
    assert COUNTERS.priority_requests == before_priority


def test_priority_picks_the_heaviest_summed_miss(monkeypatch):
    rows = [
        ([32, 33, 1, 2, 3, 4], [0.05, 0.20, 0.20, 0.20, 0.20, 0.15]),
        ([32, 33, 1, 2, 3, 4], [0.05, 0.40, 0.15, 0.15, 0.15, 0.10]),
    ]
    _clear_fid(monkeypatch)
    _backend, plain = make()
    try:
        _drive(plain, *_layer_pass(rows))
        before = _snapshot(plain)
    finally:
        _shutdown(plain)

    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    before_priority = COUNTERS.priority_requests
    before_bypass = COUNTERS.bypass_requests
    _backend, pager = make()
    try:
        _drive(pager, *_layer_pass(rows))
        seen = _snapshot(pager)
        priority = pager._fid_prio[0]
    finally:
        _shutdown(pager)
    # Same heats and ages. The owner keeps 33 (0.60) instead of the first miss 32 (0.10).
    assert seen["heats"] == before["heats"]
    assert seen["ages"] == before["ages"]
    assert seen["outstanding"] == {0}
    assert seen["queue"] == [(0, [(0, 33)])]
    assert seen["cand"] == [{}]
    assert priority == pytest.approx(0.60)
    assert seen["hot"] == {0}
    assert COUNTERS.priority_requests == before_priority + 1
    assert COUNTERS.bypass_requests == before_bypass


def test_equal_weight_prefers_the_lower_expert_id(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    _backend, pager = make()
    try:
        # Leave the coldest resident untouched, so both misses still clear the heat gate.
        _drive(pager, *_layer_pass([
            ([33, 7, 8, 9, 10, 11], [0.30, 0.14, 0.14, 0.14, 0.14, 0.14]),
            ([32, 7, 8, 9, 10, 11], [0.30, 0.14, 0.14, 0.14, 0.14, 0.14]),
        ]))
        seen = _snapshot(pager)
    finally:
        _shutdown(pager)
    assert seen["queue"] == [(0, [(0, 32)])]


def test_heavy_miss_bypasses_an_unmet_heat_gate(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    before = COUNTERS.bypass_requests
    _backend, pager = make()
    try:
        _freeze_residents(pager)
        _drive(pager, *_layer_pass([
            ([32, 1, 2, 3, 4, 5], [0.30, 0.14, 0.14, 0.14, 0.14, 0.14]),
        ]))
        seen = _snapshot(pager)
    finally:
        _shutdown(pager)
    assert seen["queue"] == [(0, [(0, 32)])]
    assert seen["hot"] == {0}
    assert COUNTERS.bypass_requests == before + 1


def test_light_miss_stays_behind_the_heat_gate(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    before_bypass = COUNTERS.bypass_requests
    before_priority = COUNTERS.priority_requests
    _backend, pager = make()
    try:
        _freeze_residents(pager)
        _drive(pager, *_layer_pass([
            ([32, 1, 2, 3, 4, 5], [0.10, 0.18, 0.18, 0.18, 0.18, 0.18]),
        ]))
        seen = _snapshot(pager)
    finally:
        _shutdown(pager)
    assert seen["queue"] == []
    assert seen["hot"] == set()
    assert seen["outstanding"] == set()
    assert COUNTERS.bypass_requests == before_bypass
    assert COUNTERS.priority_requests == before_priority


def test_rank_table_bypasses_a_rank_zero_miss_when_the_weight_is_absent(monkeypatch):
    _clear_fid(monkeypatch)
    _backend, heavy = make()
    heavy.fid_force_priority = True
    try:
        _freeze_residents(heavy)
        _drive(heavy, [[[32, 1, 2, 3, 4, 5]]], [[RESIDENT]])
        queued = _snapshot(heavy)["queue"]
    finally:
        _shutdown(heavy)
    assert queued == [(0, [(0, 32)])]
    assert RANK_WEIGHTS[0] >= 0.25

    _backend, light = make()
    light.fid_force_priority = True
    try:
        _freeze_residents(light)
        _drive(light, [[[1, 2, 3, 4, 5, 32]]], [[RESIDENT]])
        quiet = _snapshot(light)["queue"]
    finally:
        _shutdown(light)
    assert quiet == []
    assert RANK_WEIGHTS[5] < 0.25


def test_a_raised_min_gate_keeps_the_heat_gate(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_MIN_GATE", "0.5")
    _backend, pager = make()
    try:
        _freeze_residents(pager)
        _drive(pager, *_layer_pass([
            ([32, 1, 2, 3, 4, 5], [0.30, 0.14, 0.14, 0.14, 0.14, 0.14]),
        ]))
        seen = _snapshot(pager)
    finally:
        _shutdown(pager)
    assert seen["queue"] == []
    assert pager._fid_min_gate == pytest.approx(0.5)


def test_queue_order_follows_priority_and_age_lifts_a_starved_layer(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    layers = 26
    backends = [Backend() for _ in range(layers)]
    pager = ZeroStallPager(backends, [lambda expert: {"expert": expert} for _ in backends], cq_id=1)
    try:
        pager.hold_writes(True)

        def token(up_to):
            trues, selected, weights = [], [], []
            for layer in range(layers):
                if layer <= up_to:
                    # Expert 1 stays the cold resident, so a light miss still clears the heat gate.
                    weight = 0.10 if layer == 0 else 0.30
                    rest = (1.0 - weight) / 5.0
                    trues.append([[32, 7, 8, 9, 10, 11]])
                    selected.append([RESIDENT])
                    weights.append([[weight] + [rest] * 5])
                else:
                    trues.append([RESIDENT])
                    selected.append([RESIDENT])
                    weights.append([[1.0 / 6.0] * 6])
            pager.begin_token()
            pager.end_token_rows(trues, selected, weights=weights)

        token(0)
        assert [layer for layer, _rows in _snapshot(pager)["queue"]] == [0]
        token(1)
        assert [layer for layer, _rows in _snapshot(pager)["queue"]] == [1, 0]
        for up_to in range(2, layers):
            token(up_to)
        order = [layer for layer, _rows in _snapshot(pager)["queue"]]
    finally:
        _shutdown(pager)
    # Layer 0 is the light miss. After enough later tokens its age puts it ahead of
    # the newest heavy layer, and the heavy layer that has waited with it stays ahead.
    assert order.index(1) < order.index(0) < order.index(layers - 1)


def test_prompt_rows_do_not_take_the_priority_choice(monkeypatch):
    rows = _layer_pass([
        ([32, 33, 1, 2, 3, 4], [0.05, 0.20, 0.20, 0.20, 0.20, 0.15]),
        ([32, 33, 1, 2, 3, 4], [0.05, 0.40, 0.15, 0.15, 0.15, 0.10]),
    ])
    _clear_fid(monkeypatch)
    _backend, plain = make()
    try:
        _drive(plain, *rows, prompt=True)
        before = _snapshot(plain)["queue"]
    finally:
        _shutdown(plain)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    _backend, pager = make()
    try:
        _drive(pager, *rows, prompt=True)
        seen = _snapshot(pager)
    finally:
        _shutdown(pager)
    assert seen["queue"] == before
    assert seen["hot"] == set()


def test_boundary_publish_drops_the_hot_layer(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    _backend, pager = make()
    try:
        pager.begin_token()
        true_rows, selected_rows, weights = _layer_pass([
            ([32, 1, 2, 3, 4, 5], [0.30, 0.14, 0.14, 0.14, 0.14, 0.14]),
        ])
        pager.end_token_rows(true_rows, selected_rows, weights=weights)
        with pager._condition:
            assert pager._condition.wait_for(lambda: bool(pager._ready) and not pager._writing, timeout=2)
            assert 0 in pager._fid_hot
            assert 0 in pager._outstanding
        stats = pager.begin_token()
        assert stats["published"] >= 1
        assert 0 not in pager._outstanding
        assert 0 not in pager._fid_hot
        pager.abandon_token()
    finally:
        _shutdown(pager)


def test_fid_wait_returns_at_once_when_it_cannot_run(monkeypatch):
    _clear_fid(monkeypatch)
    _backend, pager = make()
    try:
        pager.hold_writes(False)
        assert pager._writes_held is False
        pager._outstanding.add(0)
        assert pager.fid_wait(500) == {"ms": 0.0, "pages": 0, "timeout": False}
        assert pager._writes_held is False

        pager._outstanding.clear()
        pager._fid_hot.add(0)
        assert pager.fid_wait(500) == {"ms": 0.0, "pages": 0, "timeout": False}

        pager._outstanding.add(0)
        assert pager.fid_wait(0) == {"ms": 0.0, "pages": 0, "timeout": False}
        assert pager.fid_wait(-3) == {"ms": 0.0, "pages": 0, "timeout": False}

        pager.hold_writes(True)
        pager._segment = (object(), frozenset(), frozenset())
        started = perf_counter()
        assert pager.fid_wait(500) == {"ms": 0.0, "pages": 0, "timeout": False}
        assert perf_counter() - started < 0.02
        assert pager._writes_held is True
        pager._segment = None

        pager.begin_token()
        started = perf_counter()
        assert pager.fid_wait(500) == {"ms": 0.0, "pages": 0, "timeout": False}
        assert perf_counter() - started < 0.02
        assert pager._writes_held is True
        pager.abandon_token()
    finally:
        _shutdown(pager)


def _finish_hot_layer(pager, released, delay):
    """Return once the wait has dropped the write hold, then complete layer 0 after ``delay``."""
    deadline = perf_counter() + 2
    while pager._writes_held and perf_counter() < deadline:
        sleep(0.001)
    released.set()
    if delay:
        sleep(delay)
    with pager._condition:
        pager.loads_completed += 1
        pager._outstanding.discard(0)
        pager._condition.notify_all()


@_timeout(2)
def test_fid_wait_collects_a_hot_page_inside_the_budget():
    _backend, pager = make()
    thread = None
    try:
        pager.hold_writes(True)
        prior = pager._writes_held
        pager._fid_hot.add(0)
        pager._outstanding.add(0)
        released = Event()
        thread = Thread(target=_finish_hot_layer, args=(pager, released, 0.003), daemon=True)
        thread.start()
        with _Watch(pager, 2):
            started = perf_counter()
            out = pager.fid_wait(50)
            wall_ms = (perf_counter() - started) * 1000.0
        thread.join(1)
        assert released.is_set()
        assert out["pages"] >= 1
        assert out["timeout"] is False
        assert wall_ms <= 50 + 5, wall_ms
        assert out["ms"] <= 50 + 5
        assert pager._writes_held is prior
    finally:
        if thread is not None:
            thread.join(1)
        _shutdown(pager)


@_timeout(2)
def test_fid_wait_times_out_and_restores_the_hold():
    _backend, pager = make()
    thread = None
    try:
        pager.hold_writes(True)
        prior = pager._writes_held
        pager._fid_hot.add(0)
        pager._outstanding.add(0)
        released = Event()

        def never_finishes():
            deadline = perf_counter() + 2
            while perf_counter() < deadline:
                if not pager._writes_held:
                    released.set()
                    return
                sleep(0.001)

        thread = Thread(target=never_finishes, daemon=True)
        thread.start()
        budget = 30.0
        with _Watch(pager, 2):
            started = perf_counter()
            out = pager.fid_wait(budget)
            wall_ms = (perf_counter() - started) * 1000.0
        thread.join(1)
        assert released.is_set()
        assert out["timeout"] is True
        assert out["pages"] == 0
        assert wall_ms <= budget + 5, wall_ms
        assert out["ms"] <= budget + 5
        assert pager._writes_held is prior
    finally:
        if thread is not None:
            thread.join(1)
        _shutdown(pager)


class _Taps:
    def __getitem__(self, index):
        return self


def _engine(fid_wait=None, *, plan_pager=True):
    base = SimpleNamespace(
        capacity=64,
        vocab_size=100,
        position=10,
        pending=20,
        prediction=20,
        logical_position=11,
        drive=SimpleNamespace(next_position=10),
        poisoned=False,
        trace=None,
    )
    base._room = lambda count: None
    drafter = SimpleNamespace(device=None, commit=lambda *args, **kwargs: None)

    def verify(tokens, position, candidates=False):
        return SimpleNamespace(logits=None, predictions=[21] * len(tokens), candidates=None)

    def commit(count):
        base.drive.next_position = base.position + count

    if plan_pager:
        pager = SimpleNamespace()
        if fid_wait is not None:
            pager.fid_wait = fid_wait
        plan = SimpleNamespace(pager=pager)
    else:
        plan = None
    verifier = SimpleNamespace(
        plan=plan,
        prepare=lambda position: (plan, 0.0),
        verify=verify,
        commit=commit,
        taps=lambda count: _Taps(),
        head=None,
    )
    owner = DSparkDeviceEngine(base, drafter, verifier)
    owner._seeded = True
    owner._latest_taps = object()
    return owner


def test_priority_logs_once_and_does_not_wait_at_budget_zero(monkeypatch, capsys):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    engine_mod._FID_PRIORITY_LOGGED = False
    calls = []
    owner = _engine(lambda budget: calls.append(budget))
    owner.decode_batch(1)
    first = capsys.readouterr().out
    assert first.count('"event": "fid_priority"') == 1
    assert '"min_gate": 0.25' in first
    assert '"wait_ms": 0.0' in first
    assert calls == []
    _engine(lambda budget: calls.append(budget)).decode_batch(1)
    assert '"event": "fid_priority"' not in capsys.readouterr().out


def test_decode_waits_before_verify_and_records_the_counters(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_WAIT_MS", "6")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    engine_mod._FID_PRIORITY_LOGGED = False
    calls = []

    def fid_wait(budget):
        calls.append(budget)
        return {"ms": 1.5, "pages": 2, "timeout": False}

    before = COUNTERS.as_dict()
    owner = _engine(fid_wait)
    owner.decode_batch(1)
    assert calls == [6.0]
    assert COUNTERS.wait_count == before["wait_count"] + 1
    assert COUNTERS.wait_ms == pytest.approx(before["wait_ms"] + 1.5)
    assert COUNTERS.wait_pages == before["wait_pages"] + 2
    assert COUNTERS.wait_timeouts == before["wait_timeouts"]
    owner._fid_wait_override = 2.0
    owner.decode_batch(1)
    assert calls == [6.0, 2.0]
    owner._fid_wait_override = 0
    owner.decode_batch(1)
    assert calls == [6.0, 2.0]


def test_wait_without_stats_still_waits_and_skips_the_counters(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_WAIT_MS", "4")
    calls = []
    before = COUNTERS.as_dict()
    owner = _engine(lambda budget: calls.append(budget) or {"ms": 1.0, "pages": 1, "timeout": True})
    owner.decode_batch(1)
    assert calls == [4.0]
    assert COUNTERS.as_dict() == before


def test_a_missing_pager_skips_the_wait(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_WAIT_MS", "4")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.wait_count
    owner = _engine(plan_pager=False)
    owner.decode_batch(1)
    assert COUNTERS.wait_count == before
