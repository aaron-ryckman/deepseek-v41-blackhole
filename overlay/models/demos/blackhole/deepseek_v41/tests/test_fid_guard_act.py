"""CPU checks for a guard fire that must end in a tool call.

QWEN38_DS41_GUARD_ACT defaults off. On, a fire with tools also forces the V4.1
calls opener, and a repeated block after the close is cut off.
"""

import json
from types import SimpleNamespace

import torch

from models.demos.blackhole.deepseek_v41.server.dsml_grammar import INVOKE_CLOSE, INVOKE_OPEN
from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.protocol import CALLS_END, CALLS_START, parse_dsml_calls
from models.demos.blackhole.deepseek_v41.server.runaway_guard import NUDGE_TEXT, repetition_start
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, stats_enabled, visible_fields

NUDGE = (201, 202, 203)
OPENER = 50
CLOSER = 51
LOOP_ID = 7
PERIOD = (21, 22, 23, 24, 25, 26, 27, 28)
NOOP = {
    "type": "function",
    "function": {
        "name": "noop",
        "parameters": {"type": "object", "properties": {}},
    },
}
_KEYS = (
    "QWEN38_DS41_GUARD",
    "QWEN38_DS41_GUARD_MIN_TOKENS",
    "QWEN38_DS41_GUARD_EVERY",
    "QWEN38_DS41_GUARD_PATIENCE",
    "QWEN38_DS41_GUARD_MODEL",
    "QWEN38_DS41_GUARD_ACT",
    "QWEN38_DS41_DSML_CONSTRAIN",
    "QWEN38_DS41_DSML_RESAMPLE",
    "QWEN38_DS41_DSML_RESAMPLE_MAX",
    "QWEN38_DS41_FID_STATS",
)
_ATTRS = (
    "guard_checks",
    "guard_fires",
    "guard_fire_think_tokens",
    "guard_suppressed_by_loop",
    "guard_source",
    "guard_score_last",
    "guard_act_forced_calls",
    "guard_loop_breaks",
    "dsml_constrained_tokens",
    "dsml_mask_rejects",
    "dsml_resamples",
    "dsml_parse_failures",
)


def setup_function():
    saved = {name: getattr(COUNTERS, name) for name in _ATTRS}
    setup_function.saved = saved


def teardown_function():
    for name, value in setup_function.saved.items():
        setattr(COUNTERS, name, value)


def _clear(monkeypatch):
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)


def _guard_on(monkeypatch, minimum=4, every=4, patience=1):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_GUARD", "1")
    monkeypatch.setenv("QWEN38_DS41_GUARD_MIN_TOKENS", str(minimum))
    monkeypatch.setenv("QWEN38_DS41_GUARD_EVERY", str(every))
    monkeypatch.setenv("QWEN38_DS41_GUARD_PATIENCE", str(patience))


def _act_on(monkeypatch):
    _guard_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_GUARD_ACT", "1")


def _strict_encode(text, add_special_tokens=False):
    assert text == NUDGE_TEXT and add_special_tokens is False
    return list(NUDGE)


def _strict_template():
    return SimpleNamespace(think_end_id=99, think_start_id=7, encode=_strict_encode)


class Codec:
    """Round-trips the nudge and the calls opener. Any other literal is one new id."""

    def __init__(self, prompt_text=None, prompt_ids=(8,)):
        self.prompt_text = prompt_text
        self.prompt_ids = list(prompt_ids)
        self.pieces = {
            11: "x",
            12: "x",
            13: "x",
            14: "x",
            99: "t",
            201: "I will take the next concrete step now.",
            202: "",
            203: "\n",
            OPENER: CALLS_START,
            CLOSER: CALLS_END,
            LOOP_ID: "NO",
        }
        self.by_text = {CALLS_START: OPENER, CALLS_END: CLOSER, "NO": LOOP_ID}
        self.next_id = 400

    def encode(self, text, add_special_tokens=False):
        if text == NUDGE_TEXT:
            return list(NUDGE)
        found = self.by_text.get(text)
        if found is not None:
            return [found]
        token = self.next_id
        self.next_id += 1
        self.by_text[text] = token
        self.pieces[token] = text
        return [token]

    def decode(self, ids, skip_special_tokens=False):
        ids = [int(token) for token in ids]
        if self.prompt_text is not None and ids == self.prompt_ids:
            return self.prompt_text
        if ids == list(NUDGE):
            return NUDGE_TEXT
        return "".join(self.pieces.get(token, "x") for token in ids)

    def template(self):
        return SimpleNamespace(
            think_end_id=99,
            think_start_id=7,
            encode=self.encode,
            decode=self.decode,
        )


class SignalEngine(StubEngine):
    """Every decoded token looks like a rank-1 close, so the guard does not fire."""

    def decode_next(self):
        token = super().decode_next()
        self.guard_last = {"rank": 1, "prob": 0.9, "top_prob": 0.9, "entropy": 0.1}
        return token

    def fidelity_snapshot(self):
        if not stats_enabled():
            return None
        return dict(COUNTERS.as_dict())


class SnapEngine(StubEngine):
    def fidelity_snapshot(self):
        if not stats_enabled():
            return None
        return dict(COUNTERS.as_dict())


class GrammarEngine(StubEngine):
    """Inside a calls block, draw from a pool that prefers an illegal token.

    The grammar has to reject that token and force the tag, or keep the closer.
    """

    sampling_ready = True

    def set_sampler(self, sampler):
        self.sampler = sampler

    def decode_next(self):
        sampler = getattr(self, "sampler", None)
        grammar = None if sampler is None else getattr(sampler, "dsml", None)
        if grammar is not None and grammar.constraining():
            values = torch.tensor([8.0, 1.0], dtype=torch.float64)
            tokens = torch.tensor([LOOP_ID, CLOSER], dtype=torch.int64)
            token = int(sampler.choose(values, tokens))
            if len(self.tokens) >= self.capacity:
                raise ValueError("engine capacity exceeded")
            self.tokens.append(token)
            return token
        return super().decode_next()

    def fidelity_snapshot(self):
        if not stats_enabled():
            return None
        return dict(COUNTERS.as_dict())


def _sampling():
    return SimpleNamespace(
        parameters=SimpleNamespace(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
        ),
        generator=torch.Generator().manual_seed(0),
    )


def test_repetition_start_cuts_at_the_first_copy():
    block = list(PERIOD)
    assert repetition_start(block * 3) == 0
    assert repetition_start(block * 5) == 0
    assert repetition_start([1, 2, 3, *block, *block, *block]) == 3
    assert repetition_start(block * 2) is None
    assert repetition_start([7] * 21) is None
    sentence = [9, 8, 7, 6, 5, 4, 3, 2]
    assert repetition_start(sentence * 3) == 0
    assert repetition_start([1, 1, 1, *sentence, *sentence]) is None


def test_act_fields_follow_the_switch(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    monkeypatch.setenv("QWEN38_DS41_GUARD", "1")
    assert "guard_checks" in visible_fields()
    assert "guard_act_forced_calls" not in visible_fields()
    assert "guard_loop_breaks" not in visible_fields()
    monkeypatch.setenv("QWEN38_DS41_GUARD_ACT", "1")
    shown = visible_fields()
    assert "guard_act_forced_calls" in shown
    assert "guard_loop_breaks" in shown
    monkeypatch.delenv("QWEN38_DS41_GUARD", raising=False)
    assert "guard_act_forced_calls" in visible_fields()


def test_looping_nudge_is_forced_into_a_parseable_call(monkeypatch):
    _act_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    codec = Codec()
    # The script after the think is the nudge on repeat. The opener has to win.
    script = [11, 12, 13, 14, *NUDGE * 12]
    engine = GrammarEngine(script, capacity=64)
    session = DS41Session(codec.template(), engine)
    seen = []
    result = session.complete(
        [1],
        14,
        think_budget=100,
        tools=[NOOP],
        sampling=_sampling(),
        on_token=seen.append,
    )
    assert result.finish_reason == "length"
    assert result.token_ids[:8] == [11, 12, 13, 14, 99, *NUDGE]
    assert result.token_ids[8] == OPENER
    assert result.token_ids[-1] == CLOSER
    assert seen == result.token_ids
    text = codec.decode(result.token_ids)
    body = text[text.find(CALLS_START) + len(CALLS_START) : text.rfind(CALLS_END)]
    calls = parse_dsml_calls(body)
    assert calls == [
        {"type": "function", "function": {"name": "noop", "arguments": "{}"}}
    ]
    assert INVOKE_OPEN + "noop" in text
    assert INVOKE_CLOSE in text
    assert COUNTERS.guard_fires == 1
    assert COUNTERS.guard_act_forced_calls == 1
    assert COUNTERS.guard_loop_breaks == 0
    assert result.fidelity["guard_act_forced_calls"] == 1
    assert result.fidelity["guard_loop_breaks"] == 0
    assert engine.tokens == session.committed == [1, *result.token_ids]


def test_loop_breaker_trims_the_tail_and_does_not_stream_it(monkeypatch):
    _act_on(monkeypatch)
    script = [11, 12, 13, 14, *(PERIOD * 4)]
    engine = StubEngine(script, capacity=64)
    session = DS41Session(_strict_template(), engine)
    seen = []
    result = session.complete([1], 36, think_budget=100, on_token=seen.append)
    assert result.finish_reason == "stop"
    assert result.token_ids == [11, 12, 13, 14, 99, *NUDGE]
    assert seen == result.token_ids
    assert PERIOD[0] not in seen
    assert COUNTERS.guard_loop_breaks == 1
    assert COUNTERS.guard_act_forced_calls == 0
    assert engine.tokens == session.committed == [1, *result.token_ids]
    assert engine.prefill_calls == [[1], [99], [201], [202], [203]]


def test_two_repeats_are_not_a_loop(monkeypatch):
    _act_on(monkeypatch)
    script = [11, 12, 13, 14, *(PERIOD * 2)]
    engine = StubEngine(script, capacity=64)
    result = DS41Session(_strict_template(), engine).complete([1], 24, think_budget=100)
    assert result.finish_reason == "length"
    assert result.token_ids == [11, 12, 13, 14, 99, *NUDGE, *(PERIOD * 2)]
    assert COUNTERS.guard_loop_breaks == 0
    assert COUNTERS.guard_act_forced_calls == 0


def test_off_switch_keeps_v1_and_hides_the_counters(monkeypatch):
    _guard_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    script = [11, 12, 13, 14, 31, 32]
    engine = SnapEngine(script, capacity=32)
    result = DS41Session(_strict_template(), engine).complete([1], 10, think_budget=100, tools=[NOOP])
    assert result.token_ids == [11, 12, 13, 14, 99, *NUDGE, 31, 32]
    assert engine.prefill_calls == [[1], [99], [201], [202], [203]]
    assert COUNTERS.guard_act_forced_calls == 0
    assert COUNTERS.guard_loop_breaks == 0
    assert "guard_act_forced_calls" not in result.fidelity
    assert "guard_loop_breaks" not in result.fidelity
    assert result.fidelity["guard_fires"] == 1


def test_no_fire_does_not_change_the_reply(monkeypatch):
    _act_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    script = list(PERIOD * 3)
    codec = Codec()
    engine = SignalEngine(script, capacity=64)
    result = DS41Session(codec.template(), engine).complete([1], len(script), think_budget=100, tools=[NOOP])
    assert result.token_ids == script
    assert result.finish_reason == "length"
    assert OPENER not in result.token_ids
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_act_forced_calls == 0
    assert COUNTERS.guard_loop_breaks == 0
    assert result.fidelity["guard_act_forced_calls"] == 0
    assert result.fidelity["guard_loop_breaks"] == 0


def test_think_budget_stays_close_only(monkeypatch):
    _act_on(monkeypatch)
    codec = Codec()
    engine = StubEngine([11, 12, 13, 14, 15], capacity=32)
    result = DS41Session(codec.template(), engine).complete([1], 6, think_budget=4, tools=[NOOP])
    assert result.token_ids == [11, 12, 13, 14, 99, 15]
    assert engine.prefill_calls == [[1], [99]]
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_act_forced_calls == 0


def test_prompt_schemas_force_the_opener(monkeypatch):
    _act_on(monkeypatch)
    prompt = (
        "### Available Tool Schemas\n\n"
        + json.dumps(NOOP["function"])
        + "\n\nYou MUST strictly follow the schema.\n"
    )
    codec = Codec(prompt_text=prompt, prompt_ids=(8,))
    script = [11, 12, 13, 14, 31, 32, 33]
    engine = StubEngine(script, capacity=32)
    result = DS41Session(codec.template(), engine).complete([8], 12, think_budget=100)
    assert result.token_ids == [11, 12, 13, 14, 99, *NUDGE, OPENER, 31, 32, 33]
    assert COUNTERS.guard_act_forced_calls == 1
    assert engine.prefill_calls == [[8], [99], [201], [202], [203], [OPENER]]


def test_loop_that_drops_the_opener_forces_it_once(monkeypatch):
    _act_on(monkeypatch)
    codec = Codec()
    script = [11, 12, 13, 14, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
    engine = StubEngine(script, capacity=64)
    session = DS41Session(codec.template(), engine)
    state = {"used": False}

    def fake(tokens, min_period=8, repeats=3):
        if not state["used"] and len(list(tokens)) >= 8:
            state["used"] = True
            return 0
        return None

    monkeypatch.setattr(
        "models.demos.blackhole.deepseek_v41.server.session.repetition_start",
        fake,
    )
    seen = []
    result = session.complete([1], 20, think_budget=100, tools=[NOOP], on_token=seen.append)
    assert result.finish_reason == "length"
    assert result.token_ids == [11, 12, 13, 14, 99, OPENER, 31, 32, 33, 34, 35, 36]
    assert seen == result.token_ids
    assert 201 not in result.token_ids
    assert COUNTERS.guard_act_forced_calls == 2
    assert COUNTERS.guard_loop_breaks == 1
    assert engine.tokens == session.committed == [1, *result.token_ids]


def test_unclosed_call_after_a_loop_is_not_redrawn(monkeypatch):
    _act_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    codec = Codec()
    script = [11, 12, 13, 14, *(PERIOD * 4)]
    engine = StubEngine(script, capacity=64)
    seen = []
    before = COUNTERS.dsml_resamples
    result = DS41Session(codec.template(), engine).complete(
        [1], 40, think_budget=100, tools=[NOOP], on_token=seen.append
    )
    assert result.finish_reason == "stop"
    assert result.token_ids == [11, 12, 13, 14, 99, *NUDGE, OPENER]
    assert seen == result.token_ids
    assert COUNTERS.guard_loop_breaks == 1
    assert COUNTERS.guard_act_forced_calls == 1
    assert COUNTERS.dsml_resamples == before
    assert engine.tokens == [1, *result.token_ids]
