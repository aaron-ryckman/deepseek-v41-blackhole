"""CPU checks for the default-off runaway thinking guard."""

from types import SimpleNamespace
import math

import pytest

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.runaway_guard import (
    HOST_THRESHOLD,
    MARKUP_CLOSE_PREFIX,
    MARKUP_OPEN,
    NUDGE_TEXT,
    GuardModel,
    RunawayGuard,
    closeness,
    load_guard,
    load_model,
    note_from_verify,
    signal_from_pool,
)
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    CLOSE_TOKEN,
    COUNTERS,
    active_flags,
    guard_enabled,
    stats_enabled,
)

NUDGE = (201, 202, 203)
_GUARD_ATTRS = (
    "guard_checks",
    "guard_fires",
    "guard_fire_think_tokens",
    "guard_suppressed_by_loop",
    "guard_source",
    "guard_score_last",
)
_GUARD_KEYS = (
    "QWEN38_DS41_GUARD",
    "QWEN38_DS41_GUARD_MIN_TOKENS",
    "QWEN38_DS41_GUARD_EVERY",
    "QWEN38_DS41_GUARD_PATIENCE",
    "QWEN38_DS41_GUARD_MODEL",
)


@pytest.fixture(autouse=True)
def _quiet_guard(monkeypatch):
    for key in _GUARD_KEYS:
        monkeypatch.delenv(key, raising=False)
    saved = {name: getattr(COUNTERS, name) for name in _GUARD_ATTRS}
    yield
    for name, value in saved.items():
        setattr(COUNTERS, name, value)


def _encode(text, add_special_tokens=False):
    assert text == NUDGE_TEXT and add_special_tokens is False
    return list(NUDGE)


def _template(**extra):
    fields = dict(think_end_id=99, think_start_id=7, encode=_encode)
    fields.update(extra)
    return SimpleNamespace(**fields)


def _guard_on(monkeypatch, minimum=4, every=2, patience=2, model=""):
    monkeypatch.setenv("QWEN38_DS41_GUARD", "1")
    monkeypatch.setenv("QWEN38_DS41_GUARD_MIN_TOKENS", str(minimum))
    monkeypatch.setenv("QWEN38_DS41_GUARD_EVERY", str(every))
    monkeypatch.setenv("QWEN38_DS41_GUARD_PATIENCE", str(patience))
    if model:
        monkeypatch.setenv("QWEN38_DS41_GUARD_MODEL", model)
    else:
        monkeypatch.delenv("QWEN38_DS41_GUARD_MODEL", raising=False)


def _sigmoid(logit):
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    z = math.exp(logit)
    return z / (1.0 + z)


class SignalEngine(StubEngine):
    """Every decoded token looks like a rank-1 close."""

    def decode_next(self):
        token = super().decode_next()
        self.guard_last = {"rank": 1, "prob": 0.9, "top_prob": 0.9, "entropy": 0.1}
        return token


class BudgetEngine(StubEngine):
    def __init__(self, token_ids, **kwargs):
        super().__init__(token_ids, **kwargs)
        self.budgets = []

    def decode_batch(self, max_tokens, stop_ids=()):
        self.budgets.append(max_tokens)
        result = []
        for _ in range(min(3, max_tokens)):
            result.append(self.decode_next())
            if result[-1] in stop_ids:
                break
        return result


class SnapEngine(StubEngine):
    def fidelity_snapshot(self):
        if not stats_enabled():
            return None
        return dict(COUNTERS.as_dict())


def test_host_score_matches_the_rank_contract():
    guard = RunawayGuard(min_tokens=4, every=2, patience=4)
    guard.tokens = 4
    assert guard.host_score() == pytest.approx(1.0)
    guard._window_best = 1.0
    guard.running_max = 1.0
    assert guard.host_score() == pytest.approx(0.0)
    guard._window_best = 1.0 / 3.0
    guard._prev_window_best = 1.0 / 3.0
    guard.running_max = 1.0 / 3.0
    assert guard.host_score() == pytest.approx(0.3 + 0.2 * (2.0 / 3.0))
    guard._window_best = 0.25
    guard._prev_window_best = 0.25
    guard.running_max = 0.25
    assert guard.host_score() == pytest.approx(0.575)
    assert closeness(1, 0.01) == pytest.approx(1.0)
    assert closeness(4, 0.9) == pytest.approx(0.9)
    assert closeness(None, None) == 0.0


def test_patience_fires_on_the_nth_weak_check_and_markup_keeps_the_streak():
    guard = RunawayGuard(min_tokens=4, every=2, patience=2)
    for token in range(4):
        guard.note_token(token)
    assert guard.due() and guard.tokens_until_check() == 0
    assert guard.evaluate() is False
    assert guard.tokens_until_check() == 2
    guard.note_token(4)
    guard.note_token(5)
    assert guard.due() and guard.evaluate() is True
    assert guard.resolve(loop=False, markup=True) == "markup"
    assert guard.fired is False and guard.streak == 2
    assert guard.resolve(loop=True, markup=False) == "suppress"
    assert guard.fired is False
    assert guard.resolve(loop=False, markup=False) == "fire"
    assert guard.fired and guard.due() is False
    assert guard.tokens == 6


def test_markup_text_sticks_until_the_close_prefix():
    guard = RunawayGuard(min_tokens=4, every=2, patience=2)
    guard.note_token(1)
    assert guard.refresh_markup(lambda ids: "xx" + MARKUP_OPEN + "yy") is True
    guard.note_token(2)
    assert guard.refresh_markup(lambda ids: "xxxx") is True
    guard.note_token(3)
    assert guard.refresh_markup(lambda ids: "a" + MARKUP_CLOSE_PREFIX + " calls>") is False
    guard.note_token(4)
    assert guard.refresh_markup(lambda ids: MARKUP_CLOSE_PREFIX + MARKUP_OPEN) is True


def test_pool_signal_and_logits_are_read_only_when_wanted():
    sig = signal_from_pool([2.0, 0.0], [10, CLOSE_TOKEN], CLOSE_TOKEN)
    assert sig["rank"] == 2
    assert sig["prob"] == pytest.approx(math.exp(-2.0) / (1.0 + math.exp(-2.0)))
    assert signal_from_pool([], [], CLOSE_TOKEN) is None
    absent = signal_from_pool([3.0], [10], CLOSE_TOKEN)
    assert absent["rank"] is None and absent["prob"] == 0.0
    row = [0.0] * (CLOSE_TOKEN + 1)
    row[3] = 5.0
    row[CLOSE_TOKEN] = 4.0
    noted = note_from_verify(
        SimpleNamespace(logits=[row], candidates=None, predictions=None),
        want=True,
        read_pool=lambda: (_ for _ in ()).throw(AssertionError("pool read")),
    )
    assert noted["rank"] == 2 and noted["prob"] is None

    class Boom:
        def __getitem__(self, index):
            raise AssertionError("logits walked")

    assert (
        note_from_verify(
            SimpleNamespace(logits=Boom(), candidates=None, predictions=[CLOSE_TOKEN]),
            want=False,
            read_pool=lambda: (_ for _ in ()).throw(AssertionError("pool read")),
        )
        == {"rank": 1, "prob": None}
    )


def test_model_file_uses_its_own_weights_and_not_a_calibration_wrapper(tmp_path):
    path = tmp_path / "guard.json"
    path.write_text(
        '{"model": {"mean": [0.0], "scale": [1.0], "coefficient": [20.0], "intercept": -10.0,'
        ' "features": ["window_best"], "polarity": "close"},'
        ' "validation_only_calibration": {"mean": [0.0], "scale": [1.0], "coefficient": [1.0],'
        ' "intercept": 100.0}}',
        encoding="utf-8",
    )
    model = load_model(str(path))
    guard = RunawayGuard(min_tokens=4, every=2, patience=1, model=model)
    guard.tokens = 4
    assert model.runaway_score(guard) == pytest.approx(1.0 - _sigmoid(-10.0))
    guard._window_best = 1.0
    assert model.runaway_score(guard) == pytest.approx(1.0 - _sigmoid(10.0))
    guard._window_best = 0.0
    zero_scale = GuardModel([0.0], [0.0], [1.0], 0.0, ["window_best"], "close", None)
    assert zero_scale.runaway_score(guard) == pytest.approx(0.5)
    runaway = GuardModel([0.0], [1.0], [20.0], -10.0, ["window_best"], "runaway", None)
    guard._window_best = 0.0
    assert runaway.runaway_score(guard) == pytest.approx(_sigmoid(-10.0))
    hidden = load_model_width(tmp_path / "hidden.json", 65)
    assert hidden.hidden is True
    guard.model = hidden
    guard.hidden = None
    assert hidden.applies(guard) is False


def load_model_width(path, width):
    body = {
        "mean": [0.0] * width,
        "scale": [1.0] * width,
        "coefficient": [0.0] * width,
        "intercept": -10.0,
    }
    path.write_text(__import__("json").dumps(body), encoding="utf-8")
    return load_model(str(path))


def test_off_switch_is_inert_and_does_not_publish_counters(monkeypatch):
    assert guard_enabled() is False
    assert "guard_checks" not in COUNTERS.as_dict()
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    engine = SnapEngine([11, 12, 13, 14], capacity=32)
    session = DS41Session(SimpleNamespace(think_end_id=99), engine)
    result = session.complete([1], 4, think_budget=1)
    assert result.token_ids == [11, 99, 12, 13]
    assert engine.prefill_calls == [[1], [99]]
    assert result.fidelity is not None
    assert not any(key.startswith("guard_") for key in result.fidelity)
    monkeypatch.setenv("QWEN38_DS41_GUARD", "0")
    monkeypatch.setenv("QWEN38_DS41_GUARD_MODEL", "/no/such/guard-model")
    again = DS41Session(_template(), StubEngine([11, 12], capacity=32))
    assert again.complete([1], 2).token_ids == [11, 12]
    assert again.engine.prefill_calls == [[1]]


def test_bad_interval_or_nudge_fails_before_prefill(monkeypatch):
    _guard_on(monkeypatch, every=0)
    session = DS41Session(SimpleNamespace(think_end_id=99), StubEngine([11], capacity=32))
    with pytest.raises(ValueError):
        session.complete([1], 1, think_budget=1)
    assert session.engine.prefill_calls == []
    _guard_on(monkeypatch)
    bare = DS41Session(SimpleNamespace(think_end_id=99), StubEngine([11], capacity=32))
    with pytest.raises(ValueError):
        bare.complete([5], 1)
    assert bare.engine.prefill_calls == []
    monkeypatch.setenv("QWEN38_DS41_GUARD_MODEL", "/no/such/guard-model")
    missing = DS41Session(_template(), StubEngine([11], capacity=32))
    with pytest.raises(ValueError):
        missing.complete([5], 1)
    assert missing.engine.prefill_calls == []


def test_dead_think_forces_close_then_the_nudge_and_continues(monkeypatch):
    _guard_on(monkeypatch)
    script = [11, 12, 13, 14, 15, 16, 31, 32]
    engine = StubEngine(script, capacity=64)
    session = DS41Session(_template(), engine)
    result = session.complete([1], 12, think_budget=100)
    forced = [99, *NUDGE]
    assert result.token_ids == [11, 12, 13, 14, 15, 16, *forced, 31, 32]
    assert engine.prefill_calls == [[1], [99], [201], [202], [203]]
    assert engine.tokens == session.committed == [1, *result.token_ids]
    assert COUNTERS.guard_fires == 1
    assert COUNTERS.guard_fire_think_tokens == 6
    assert COUNTERS.guard_checks == 2
    assert COUNTERS.guard_source == 1
    assert COUNTERS.guard_suppressed_by_loop == 0
    assert COUNTERS.guard_score_last == pytest.approx(1.0)
    assert HOST_THRESHOLD == 0.5


def test_unbudgeted_open_think_fires_and_a_closed_prompt_does_not(monkeypatch):
    _guard_on(monkeypatch)
    script = [11, 12, 13, 14, 15, 16, 31, 32]
    open_think = DS41Session(_template(), StubEngine(script, capacity=64))
    opened = open_think.complete([7, 1], 12)
    assert opened.token_ids[6:10] == [99, *NUDGE]
    assert COUNTERS.guard_fires == 1
    closed = DS41Session(_template(), StubEngine(script, capacity=64))
    assert closed.complete([7, 99, 1], 8).token_ids == script
    assert closed.engine.prefill_calls == [[7, 99, 1]]
    assert COUNTERS.guard_fires == 0
    plain = DS41Session(_template(), StubEngine([11, 12, 13, 14], capacity=32))
    assert plain.complete([1], 4).token_ids == [11, 12, 13, 14]
    assert COUNTERS.guard_checks == 0


def test_natural_close_markup_and_a_latched_loop_do_not_fire(monkeypatch):
    _guard_on(monkeypatch)
    natural = DS41Session(_template(), StubEngine([11, 12, 99, 13, 14, 15, 16], capacity=32))
    assert natural.complete([1], 7, think_budget=100).token_ids == [11, 12, 99, 13, 14, 15, 16]
    assert natural.engine.prefill_calls == [[1]]
    assert COUNTERS.guard_fires == 0

    def decode(ids, skip_special_tokens=False):
        if list(ids) == list(NUDGE):
            return NUDGE_TEXT
        return MARKUP_OPEN if 11 in list(ids) else "x"

    marked_script = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    marked = DS41Session(_template(decode=decode), StubEngine(marked_script, capacity=32))
    assert marked.complete([1], 10, think_budget=100).token_ids == marked_script
    assert marked.engine.prefill_calls == [[1]]
    assert COUNTERS.guard_fires == 0 and COUNTERS.guard_suppressed_by_loop == 0
    assert COUNTERS.guard_checks == 3

    looped = StubEngine([11, 12, 13, 14, 15, 16, 17], capacity=32)
    looped.guard_loop_latched = True
    session = DS41Session(_template(), looped)
    assert session.complete([1], 7, think_budget=100).token_ids == [11, 12, 13, 14, 15, 16, 17]
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_suppressed_by_loop == 1
    assert COUNTERS.guard_checks == 2


def test_rank_one_does_not_fire_and_a_batch_lands_on_the_check(monkeypatch):
    _guard_on(monkeypatch)
    signal = SignalEngine([11, 12, 13, 14, 15, 16, 17, 18], capacity=32)
    session = DS41Session(_template(), signal)
    assert session.complete([1], 8, think_budget=100).token_ids == [11, 12, 13, 14, 15, 16, 17, 18]
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_score_last < 0.5
    assert signal.prefill_calls == [[1]]

    _guard_on(monkeypatch, minimum=4, every=4, patience=1)
    batch = BudgetEngine([11, 12, 13, 14], capacity=32)
    fired = DS41Session(_template(), batch).complete([1], 8, think_budget=100)
    assert batch.budgets == [4, 1]
    assert fired.token_ids == [11, 12, 13, 14, 99, *NUDGE]
    assert COUNTERS.guard_fire_think_tokens == 4
    assert COUNTERS.guard_checks == 1


def test_think_budget_still_closes_without_the_nudge(monkeypatch):
    _guard_on(monkeypatch, minimum=4, every=2, patience=1)
    engine = StubEngine([11, 12, 13, 14, 15], capacity=32)
    result = DS41Session(_template(), engine).complete([1], 6, think_budget=4)
    assert result.token_ids == [11, 12, 13, 14, 99, 15]
    assert engine.prefill_calls == [[1], [99]]
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_checks == 0


def test_model_score_fires_and_hidden_without_a_row_falls_back(monkeypatch, tmp_path):
    host = tmp_path / "host.json"
    host.write_text(
        '{"mean": [0.0], "scale": [1.0], "coefficient": [20.0], "intercept": -10.0,'
        ' "features": ["window_best"], "polarity": "close"}',
        encoding="utf-8",
    )
    _guard_on(monkeypatch, model=str(host))
    dead = StubEngine([11, 12, 13, 14, 15, 16, 31, 32], capacity=64)
    fired = DS41Session(_template(), dead).complete([1], 12, think_budget=100)
    assert fired.token_ids[6:10] == [99, *NUDGE]
    assert COUNTERS.guard_source == 2 and COUNTERS.guard_fires == 1
    held = SignalEngine([11, 12, 13, 14, 15, 16, 17, 18], capacity=32)
    assert DS41Session(_template(), held).complete([1], 8, think_budget=100).token_ids[:8] == [
        11, 12, 13, 14, 15, 16, 17, 18
    ]
    assert COUNTERS.guard_fires == 0 and COUNTERS.guard_source == 2

    hidden = tmp_path / "hidden.json"
    hidden.write_text(
        '{"mean": [0.0, 0.0], "scale": [1.0, 1.0], "coefficient": [20.0, 0.0], "intercept": -10.0,'
        ' "features": ["hidden"], "polarity": "close"}',
        encoding="utf-8",
    )
    _guard_on(monkeypatch, model=str(hidden))

    class HiddenEngine(StubEngine):
        def __init__(self, script, row):
            super().__init__(script, capacity=64)
            self._row = row

        def guard_hidden_row(self):
            return self._row

    zeros = HiddenEngine([11, 12, 13, 14, 15, 16, 31, 32], [0.0, 0.0])
    assert DS41Session(_template(), zeros).complete([1], 12, think_budget=100).token_ids[6] == 99
    assert COUNTERS.guard_source == 2 and COUNTERS.guard_fires == 1
    calm = HiddenEngine([11, 12, 13, 14, 15, 16, 17, 18], [1.0, 0.0])
    assert DS41Session(_template(), calm).complete([1], 8, think_budget=100).token_ids == [
        11, 12, 13, 14, 15, 16, 17, 18
    ]
    assert COUNTERS.guard_fires == 0 and COUNTERS.guard_source == 2
    fallback = HiddenEngine([11, 12, 13, 14, 15, 16, 31, 32], None)
    assert DS41Session(_template(), fallback).complete([1], 12, think_budget=100).token_ids[6] == 99
    assert COUNTERS.guard_source == 1 and COUNTERS.guard_fires == 1

    wide = tmp_path / "wide.json"
    load_model_width(wide, 65)
    _guard_on(monkeypatch, model=str(wide))
    plain = StubEngine([11, 12, 13, 14, 15, 16, 31, 32], capacity=64)
    assert DS41Session(_template(), plain).complete([1], 12, think_budget=100).token_ids[6] == 99
    assert COUNTERS.guard_source == 1


def test_fidelity_delta_hides_the_guard_until_the_switch_is_on(monkeypatch):
    monkeypatch.delenv("QWEN38_DS41_FID_STATS", raising=False)
    quiet = SnapEngine([11, 12], capacity=16)
    assert DS41Session(_template(), quiet).complete([1], 2).fidelity is None
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    stats = SnapEngine([11, 12], capacity=16)
    shown = DS41Session(SimpleNamespace(think_end_id=99), stats).complete([1], 2)
    assert shown.fidelity is not None
    assert not any(key.startswith("guard_") for key in shown.fidelity)
    monkeypatch.setenv("QWEN38_DS41_GUARD", "1")
    assert stats_enabled() is True
    assert "guard_checks" in COUNTERS.as_dict()
    assert "QWEN38_DS41_GUARD" not in active_flags()
    _guard_on(monkeypatch)
    live = SnapEngine([11, 12, 13, 14, 15, 16, 31, 32], capacity=64)
    result = DS41Session(_template(), live).complete([1], 12, think_budget=100)
    assert result.fidelity["guard_fires"] == 1
    assert result.fidelity["guard_checks"] == 2
    assert result.fidelity["guard_fire_think_tokens"] == 6
    assert result.fidelity["guard_suppressed_by_loop"] == 0
    assert result.fidelity["guard_source"] == 1
    assert result.fidelity["guard_score_last"] == pytest.approx(1.0)
    assert type(result.fidelity["guard_checks"]) is int
    assert type(result.fidelity["guard_score_last"]) is float


def _device():
    base = SimpleNamespace(
        capacity=8,
        vocab_size=32,
        position=1,
        pending=1,
        prediction=1,
        logical_position=1,
        drive=SimpleNamespace(next_position=1),
        poisoned=False,
        trace=None,
    )
    base.begin_turn = lambda cold: None
    base.reset = lambda: None
    drafter = SimpleNamespace(device=None, reset=lambda: None)
    return DSparkDeviceEngine(base, drafter, SimpleNamespace(plan=None))


def test_repeat_check_latches_and_the_hidden_row_must_already_be_on_the_host():
    owner = _device()
    assert owner.guard_loop_latched is False
    owner.exact_on_doubt = True
    owner._recent = [1, 2, 3, 4, 5, 6, 7, 8]
    repeated = SimpleNamespace(predictions=[1, 2, 3, 4, 5, 6, 7, 8], candidates=None, logits=None)
    owner._exact_reason([1, 2, 3, 4, 5, 6, 7, 8], repeated)
    assert owner.guard_loop_latched is True
    owner.begin_turn(False)
    assert owner.guard_loop_latched is False and owner.guard_watch is False
    owner.exact_on_doubt = False
    owner._exact_reason([1, 2, 3, 4, 5, 6, 7, 8], repeated)
    assert owner.guard_loop_latched is False
    assert owner.guard_hidden_row() is None
    owner.verifier.plan = SimpleNamespace(store={"probe_final_normalized": [1.5, 2]})
    assert owner.guard_hidden_row() == [1.5, 2.0]
    owner.verifier.plan = SimpleNamespace(store={"probe_final_normalized": object()})
    assert owner.guard_hidden_row() is None
    owner.guard_watch = True
    owner._guard_note_close(SimpleNamespace(candidates=[([4.0, 0.0], [CLOSE_TOKEN, 3])], logits=None, predictions=None))
    assert owner.guard_last["rank"] == 1
    assert owner.guard_last["prob"] > 0.5
    owner.guard_watch = False
    owner.guard_want_close = True
    owner._guard_note_close(SimpleNamespace(candidates=None, logits=None, predictions=[CLOSE_TOKEN]))
    assert owner.guard_last == {"rank": 1, "prob": None}
    assert owner.guard_want_close is False
    assert load_guard() is None
