"""A guard fire must not pin the rest of the reply to one row.

The accept rule is unchanged: a draft is kept only when it equals that row's
draw. A budget of 1 proposes nothing. A forced prefill moves the target and
not the drafter; the session resyncs before the next pass. A reply that hits
max_tokens, or that a guard stopped, is not drawn again.
"""

from types import SimpleNamespace

import torch

from models.demos.blackhole.deepseek_v41.server.dsml_grammar import DsmlGrammar
from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.protocol import CALLS_START
from models.demos.blackhole.deepseek_v41.server.sampling import DS41Sampler
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tests.test_dsml_constrain import BAD, BROKEN, GOOD, STOP, _Pieces
from models.demos.blackhole.deepseek_v41.tests.test_dsml_constrain import render_call
from models.demos.blackhole.deepseek_v41.tests.test_fid_guard_act import (
    NOOP,
    NUDGE,
    OPENER,
    PERIOD,
    Codec,
    _act_on,
    _sampling,
    _strict_template,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, stats_enabled, visible_fields

_FIELDS = (
    "draft_proposals_zero_passes",
    "draft_position_resyncs",
    "passes",
    "dsml_constrained_tokens",
    "dsml_resamples",
    "dsml_parse_failures",
    "guard_loop_breaks",
    "guard_fires",
    "guard_act_forced_calls",
)


def setup_function():
    setup_function.saved = {name: getattr(COUNTERS, name) for name in _FIELDS}


def teardown_function():
    for name, value in setup_function.saved.items():
        setattr(COUNTERS, name, value)


class Taps:
    def __getitem__(self, index):
        return self


def _logits(predictions, count):
    logits = torch.zeros(count, 100)
    logits[torch.arange(count), torch.tensor(predictions[:count])] = 1.0
    return logits


def _engine(predictions, **options):
    base = SimpleNamespace(
        capacity=64,
        vocab_size=100,
        position=10,
        pending=20,
        prediction=20,
        logical_position=11,
        drive=SimpleNamespace(next_position=10),
        poisoned=False,
        trace=SimpleNamespace(),
        blocking_left=0,
    )
    base._room = lambda count: None
    drafted = []

    def draft(*args, count, head, overlap=None):
        drafted.append(count)
        return [21, 22, 23, 24, 25][:count]

    drafter = SimpleNamespace(draft=draft, commit=lambda *args, **kwargs: None, device=None, reset=lambda: None, prefill=lambda taps: None)
    commits = []
    rows = []

    def verify(tokens, position, candidates=False):
        rows.append(list(tokens))
        count = len(tokens)
        logits = _logits(predictions, count)
        pools = [(logits[row], torch.arange(100)) for row in range(count)]
        return SimpleNamespace(logits=logits, predictions=None, candidates=pools)

    def commit(count):
        commits.append(count)
        base.drive.next_position = base.position + count

    verifier = SimpleNamespace(
        prepare=lambda position: (None, 0.0), head=None, verify=verify, commit=commit, taps=lambda count: Taps()
    )
    owner = DSparkDeviceEngine(base, drafter, verifier, **options)
    owner._seeded, owner._latest_taps = True, Taps()
    return owner, base, rows, commits, drafted


class _Batch(StubEngine):
    """Drafts match the script only while the drafter cursor is on the target.

    A forced prefill moves the target and leaves a hole. resync_draft closes it.
    drop_one returns a single row even when the budget could have kept a draft,
    which is the unequal-draw rule.
    """

    sampling_ready = True

    def __init__(self, script, *, drop_one=False):
        super().__init__(script, capacity=128)
        self.drop_one = drop_one
        self.prompted = False
        self.hole = 0
        self.resyncs = 0
        self.misaligned = 0
        self.budgets = []
        self.lengths = []
        self.post_lengths = []
        self.saw_constraint = []
        self.unequal = 0
        self.sampler = None

    def set_sampler(self, sampler):
        self.sampler = sampler

    def prefill(self, token_ids, on_event=None):
        super().prefill(token_ids, on_event=on_event)
        if self.prompted:
            self.hole += len(list(token_ids))
        else:
            self.prompted = True

    def resync_draft(self):
        self.hole = 0
        self.resyncs += 1

    def fidelity_snapshot(self):
        if not stats_enabled():
            return None
        return dict(COUNTERS.as_dict())

    def decode_batch(self, max_tokens, stop_ids=()):
        self.budgets.append(int(max_tokens))
        grammar = None if self.sampler is None else getattr(self.sampler, "dsml", None)
        self.saw_constraint.append(bool(grammar is not None and grammar.constraining()))
        if self.hole:
            self.misaligned += 1
        if self.cursor >= len(self.script):
            raise RuntimeError("StubEngine scripted output exhausted")
        take = 1
        if self.hole == 0 and max_tokens > 1 and not self.drop_one:
            take = min(int(max_tokens), len(self.script) - self.cursor)
        if self.drop_one:
            self.drop_one = False
            self.unequal += 1
            take = 1
        out = []
        for _ in range(take):
            token = super().decode_next()
            out.append(token)
            if token in stop_ids:
                break
        if self.resyncs:
            self.post_lengths.append(len(out))
        self.lengths.append(len(out))
        return out


def test_draft_counters_stay_in_the_fidelity_block(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    shown = visible_fields()
    assert "draft_proposals_zero_passes" in shown
    assert "draft_position_resyncs" in shown


def test_one_token_budget_counts_a_zero_proposal_pass(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    owner, _base, rows, _commits, drafted = _engine([21])
    before = COUNTERS.draft_proposals_zero_passes
    assert owner.decode_batch(1) == [21]
    assert rows == [[20]] and drafted == []
    assert COUNTERS.draft_proposals_zero_passes == before + 1
    owner.decode_batch(4)
    assert drafted == [3]
    assert COUNTERS.draft_proposals_zero_passes == before + 1


def test_an_off_argmax_draw_does_not_stop_the_next_draft(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")

    class Fixed:
        def choose(self, values, tokens, earlier=()):
            return 50

    owner, base, rows, commits, drafted = _engine([21, 22, 23, 24, 25, 26])
    owner.sampling_ready = True
    owner.set_sampler(Fixed())
    assert owner.decode_batch(4) == [50]
    assert commits == [1] and base.pending == 50
    assert owner.decode_batch(4) == [50]
    assert drafted == [3, 3]
    assert all(len(checked) > 1 for checked in rows)
    # The second pass still proposed drafts, so the zero-proposal counter did not move.
    assert COUNTERS.draft_proposals_zero_passes == setup_function.saved["draft_proposals_zero_passes"]


def test_a_rejected_row_does_not_pin_later_budgets():
    engine = _Batch([11, 12, 13, 14, 15, 16], drop_one=True)
    result = DS41Session(_strict_template(), engine).complete([1], 6)
    assert result.token_ids == [11, 12, 13, 14, 15, 16]
    assert engine.unequal == 1
    assert engine.lengths[0] == 1 and engine.budgets[0] > 1
    assert engine.lengths[1] > 1 and engine.budgets[1] > 1


def test_guard_fire_keeps_drafting_and_feeds_the_grammar(monkeypatch):
    _act_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    codec = Codec()
    script = [11, 12, 13, 14, *range(31, 60)]
    engine = _Batch(script)
    session = DS41Session(codec.template(), engine)
    result = session.complete([1], 20, think_budget=100, tools=[NOOP], sampling=_sampling())
    assert engine.misaligned == 0
    assert engine.resyncs >= 5
    assert engine.post_lengths and max(engine.post_lengths) > 1
    assert True in engine.saw_constraint
    assert engine.saw_constraint[0] is False
    assert result.token_ids[:8] == [11, 12, 13, 14, 99, *NUDGE]
    assert OPENER in result.token_ids
    assert 31 in result.token_ids and 32 in result.token_ids
    assert "draft_position_resyncs" in result.fidelity
    assert "draft_proposals_zero_passes" in result.fidelity


def test_a_repeated_block_in_one_pass_is_still_trimmed(monkeypatch):
    _act_on(monkeypatch)
    script = [11, 12, 13, 14, *(PERIOD * 4)]
    engine = _Batch(script)
    result = DS41Session(_strict_template(), engine).complete([1], 40, think_budget=100)
    assert result.finish_reason == "stop"
    assert result.token_ids == [11, 12, 13, 14, 99, *NUDGE]
    assert PERIOD[0] not in result.token_ids
    assert max(engine.budgets) > 1
    assert engine.tokens == [1, *result.token_ids]
    assert COUNTERS.guard_loop_breaks == setup_function.saved["guard_loop_breaks"] + 1


def test_length_and_guard_stops_are_not_resampled(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.dsml_resamples

    class Counted(StubEngine):
        def __init__(self, script):
            self.resets = 0
            super().__init__(script, capacity=64)

        def reset(self):
            self.resets += 1
            super().reset()

    engine = Counted([5, 5])
    engine.resets = 0
    session = DS41Session(_Pieces({5: CALLS_START + "nope"}), engine)
    result = session.complete([1], 2)
    assert result.finish_reason == "length"
    assert result.token_ids == [5, 5]
    assert COUNTERS.dsml_resamples == before
    assert engine.resets == 1
    assert engine.prefill_calls == [[1]]

    _act_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    fired = Counted([11, 12, 13, 14, *range(31, 50)])
    fired.resets = 0
    guarded = DS41Session(Codec().template(), fired)
    guarded_result = guarded.complete([1], 12, think_budget=100, tools=[NOOP])
    assert guarded_result.finish_reason == "length"
    assert OPENER in guarded_result.token_ids
    assert COUNTERS.dsml_resamples == before
    assert fired.resets == 1
    assert [1] in fired.prefill_calls
    assert fired.prefill_calls.count([1]) == 1


def test_a_self_stopped_block_rewinds_to_the_reply_start(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")

    class Stay(StubEngine):
        def __init__(self, script):
            self.resets = 0
            self.position = 0
            self.rewinds = []
            super().__init__(script, capacity=32)

        def reset(self):
            self.resets += 1
            self.position = 0
            super().reset()

        def prefill(self, token_ids, on_event=None):
            super().prefill(token_ids, on_event=on_event)
            self.position = len(self.tokens)

        def decode_next(self):
            token = super().decode_next()
            self.position = len(self.tokens)
            return token

        def rewind_extension(self, length):
            super().rewind_extension(length)
            self.position = len(self.tokens)
            self.rewinds.append(self.position)
            return True

    good = render_call("bash", {"command": "ls"})
    engine = Stay([BAD, STOP, GOOD, STOP])
    engine.resets = 0
    session = DS41Session(_Pieces({BAD: BROKEN, GOOD: good}), engine)
    result = session.complete([1, 2], 4, stop_ids=(STOP,))
    assert result.token_ids == [GOOD]
    assert result.finish_reason == "stop"
    assert engine.rewinds == [2]
    assert engine.position != 0
    assert engine.resets == 1
    assert engine.prefill_calls == [[1, 2]]


def test_a_rewind_that_returns_false_still_rebuilds(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE_MAX", "1")

    class Refuse(StubEngine):
        def __init__(self, script):
            self.resets = 0
            self.rewinds = []
            super().__init__(script, capacity=32)

        def reset(self):
            # Keep the script cursor. A real rebuild prefills the prompt and
            # then draws the next reply, which is what a truncate would do.
            self.resets += 1
            self.tokens = []
            if not hasattr(self, "cursor"):
                self.cursor = 0

        def rewind_extension(self, length):
            self.rewinds.append(length)
            return False

    good = render_call("bash", {"command": "ls"})
    engine = Refuse([BAD, STOP, GOOD, STOP])
    engine.resets = 0
    session = DS41Session(_Pieces({BAD: BROKEN, GOOD: good}), engine)
    result = session.complete([1, 2], 4, stop_ids=(STOP,))
    assert result.token_ids == [GOOD]
    assert engine.rewinds == [2]
    assert engine.resets == 2
    assert len(engine.prefill_calls) == 2


def test_prompt_taps_let_a_rewind_stay_off_position_zero():
    base = SimpleNamespace(
        capacity=32,
        vocab_size=100,
        position=0,
        pending=None,
        prediction=None,
        logical_position=0,
        poisoned=False,
        trace=SimpleNamespace(),
        blocking_left=1,
    )

    def base_prefill(ids, on_event=None):
        base.position = int(base.position) + len(list(ids))
        base.prediction = 42
        base.pending = None

    def base_rollback(keep):
        base.position = int(keep)
        base.prediction = None
        base.pending = None
        return int(keep)

    base.prefill = base_prefill
    base.rollback = base_rollback
    prefills = []
    drafter = SimpleNamespace(
        device=None,
        reset=lambda: None,
        prefill=lambda taps: prefills.append(tuple(taps.shape)),
        commit=lambda *args, **kwargs: None,
        draft=lambda *args, count, head, overlap=None: [],
    )
    owner = DSparkDeviceEngine(base, drafter, SimpleNamespace())
    owner._prefill_taps = [torch.zeros(1, 2, 8), torch.zeros(1, 2, 8)]
    owner.prefill([1, 2, 3, 4])
    owner.tokens.extend([8, 9])
    base.position = 20
    base.prediction = 7
    assert owner.rewind_extension(4) is True
    assert base.position == 4
    assert base.prediction == 42
    assert owner.tokens == [1, 2, 3, 4]
    assert prefills[-1] == (1, 4, 8)
    assert owner._seeded is True


def test_a_device_prefill_without_prompt_taps_does_not_pretend_to_rewind():
    base = SimpleNamespace(
        capacity=32,
        vocab_size=100,
        position=0,
        pending=None,
        prediction=None,
        logical_position=0,
        poisoned=False,
        trace=SimpleNamespace(prefill_rows=32),
        blocking_left=1,
        drive=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(window_size=128))),
    )

    def base_prefill(ids, on_event=None):
        base.position += len(list(ids))
        base.prediction = 42

    base.prefill = base_prefill
    base.rollback = lambda keep: 0
    drafter = SimpleNamespace(device=SimpleNamespace(queued=[1]), reset=lambda: None)
    owner = DSparkDeviceEngine(base, drafter, SimpleNamespace())
    owner.prefill([1, 2, 3, 4])
    kept = object()
    owner._latest_taps = kept
    owner.prefill([9])
    assert owner._latest_taps is kept
    base.position = 20
    assert owner.rewind_extension(4) is False
    assert base.position == 20


def test_an_illegal_prefill_prediction_is_forced_inside_the_block(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    from models.demos.blackhole.deepseek_v41.server.dsml_grammar import INVOKE_OPEN

    owner, base, rows, _commits, drafted = _engine([21, 22, 23, 24, 25, 26])
    base.pending = None
    base.prediction = 50

    def decode_next():
        token = base.prediction
        base.pending = token
        return token

    base.decode_next = decode_next
    grammar = DsmlGrammar()
    assert grammar.feed(CALLS_START) is True
    assert grammar.constraining() is True

    def decode(token):
        token = int(token)
        if token == 77:
            return INVOKE_OPEN
        return "zzz"

    def encode(text, add_special_tokens=False):
        assert text == INVOKE_OPEN
        return [77]

    sampler = DS41Sampler(
        _sampling().parameters,
        torch.Generator().manual_seed(0),
        decode=decode,
        dsml=grammar,
        encode=encode,
    )
    owner.sampling_ready = True
    owner.set_sampler(sampler)
    before = COUNTERS.dsml_constrained_tokens
    zeros = COUNTERS.draft_proposals_zero_passes
    assert owner.decode_batch(4) == [77]
    assert base.pending == 77
    assert COUNTERS.dsml_constrained_tokens == before + 1
    assert COUNTERS.draft_proposals_zero_passes == zeros + 1
    owner.decode_batch(4)
    assert drafted == [3]
    assert len(rows[0]) > 1
    assert COUNTERS.draft_proposals_zero_passes == zeros + 1
