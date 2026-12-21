"""DSML syntax mask and resample. Both switches default off."""

import json
from types import SimpleNamespace

import torch

from models.demos.blackhole.deepseek_v41.reference.deepseek.encoding import (
    dsml_token,
    encode_arguments_to_dsml,
    encode_messages,
    tool_call_tag_name,
    tool_calls_block_name,
    tool_call_template,
    tool_calls_template,
)
from models.demos.blackhole.deepseek_v41.server.dsml_grammar import (
    DsmlGrammar,
    dsml_block_failed,
    normalize_tools,
    tools_from_prompt,
)
from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.protocol import CALLS_END, CALLS_START, DSML, parse_dsml_calls
from models.demos.blackhole.deepseek_v41.server.sampling import DS41Sampler, draft_matches
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags, stats_enabled

SCHEMA = {
    "bash": {"command": True, "timeout": False},
    "read": {"path": True},
    "noop": {},
}
BROKEN = (
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ parameter="bash">\n'
    "<description>Search smarty tests for angled quotes default and options</｜DSML｜ parameter></｜DSML｜ parameter>\n"
    '<command>grep -n "angled\\|smart_quotes\\|smart_dashes\\|smart_ellipses\\|substitutions\\|<<\\|>>" '
    "tests/test_syntax/extensions/test_smarty.py | head -80; echo '---'; "
    "wc -l tests/test_syntax/extensions/test_smarty.py</｜DSML｜>\n"
    "</invoke>\n"
    "</｜DSML｜ calls>"
)
STOP = 2
BAD = 3
GOOD = 4


def parameters(**fields):
    base = dict(
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
    )
    return SimpleNamespace(**{**base, **fields})


def render_call(name, arguments):
    args = encode_arguments_to_dsml({"name": name, "arguments": arguments})
    invoke = tool_call_template.format(
        dsml_token=dsml_token,
        tool_call_tag_name=tool_call_tag_name,
        name=name,
        arguments=args,
    )
    return tool_calls_template.format(
        dsml_token=dsml_token,
        tc_block_name=tool_calls_block_name,
        tool_calls=invoke,
    )


def render_calls(calls):
    invokes = []
    for name, arguments in calls:
        invokes.append(
            tool_call_template.format(
                dsml_token=dsml_token,
                tool_call_tag_name=tool_call_tag_name,
                name=name,
                arguments=encode_arguments_to_dsml({"name": name, "arguments": arguments}),
            )
        )
    return tool_calls_template.format(
        dsml_token=dsml_token,
        tc_block_name=tool_calls_block_name,
        tool_calls="\n".join(invokes),
    )


def _body(text):
    start = text.rfind(CALLS_START)
    end = text.rfind(CALLS_END)
    return text[start + len(CALLS_START) : end]


def _clear_dsml(monkeypatch):
    for name in (
        "QWEN38_DS41_DSML_CONSTRAIN",
        "QWEN38_DS41_DSML_RESAMPLE",
        "QWEN38_DS41_DSML_RESAMPLE_MAX",
        "QWEN38_DS41_FID_STATS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_encoder_calls_match_the_grammar_and_the_parser():
    samples = [
        render_call("bash", {"command": "ls", "timeout": 1}),
        render_call("read", {"path": "a < b\nline"}),
        render_call("bash", {}),
        render_call("noop", {}),
        render_calls([("bash", {"command": "pwd"}), ("read", {"path": "x"})]),
    ]
    swapped = (
        f'{CALLS_START}\n<{DSML} invoke name="bash">\n'
        f'<{DSML} parameter name="timeout" string="false">2</{DSML} parameter>\n'
        f'<{DSML} parameter name="command" string="true">ls</{DSML} parameter>\n'
        f"</{DSML} invoke>\n{CALLS_END}"
    )
    samples.append(swapped)
    for text in samples:
        grammar = DsmlGrammar(SCHEMA)
        assert grammar.feed(text), text
        assert not grammar.in_block and not grammar.failed
        parse_dsml_calls(_body(text))
        compact = text.replace("\n", "")
        assert DsmlGrammar(SCHEMA).feed(compact)
        parse_dsml_calls(_body(compact))
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "bash", "arguments": {"command": "ls", "timeout": 1}}},
                {"function": {"name": "read", "arguments": {"path": "a < b"}}},
            ],
        },
    ]
    prompt = encode_messages(messages, thinking_mode="chat")
    assert DsmlGrammar(SCHEMA).feed(prompt)
    parse_dsml_calls(_body(prompt))


def test_broken_call_fails_at_the_first_structural_slip():
    opener = "<｜DSML｜ calls>\n<｜DSML｜ "
    assert BROKEN.startswith(opener)
    assert BROKEN[len(opener)] == "p"
    grammar = DsmlGrammar(SCHEMA)
    failed = None
    for index, char in enumerate(BROKEN):
        if not grammar.feed(char):
            failed = index
            break
    assert failed == len(opener)
    grammar = DsmlGrammar(SCHEMA)
    assert grammar.feed("<｜DSML｜ calls>\n")
    assert grammar.constraining()
    assert grammar.allows('<｜DSML｜ parameter="bash">') is False
    assert grammar.allows('<｜DSML｜ invoke name="') is True
    assert grammar.allows('<｜DSML｜ invoke name="') is True
    assert dsml_block_failed(BROKEN) is True
    assert dsml_block_failed("plain text < not a call") is False
    assert dsml_block_failed("mentions <｜DSML｜ with no call") is True
    good = render_call("bash", {"command": "ls"})
    assert dsml_block_failed(good) is False
    assert dsml_block_failed("note\n" + good + "\nthanks") is False
    assert dsml_block_failed(good + BROKEN) is True


def test_schema_narrows_names_and_string_flags():
    grammar = DsmlGrammar(SCHEMA)
    assert grammar.feed(f'{CALLS_START}\n<{DSML} invoke name="')
    assert grammar.allows("bash")
    assert grammar.allows('bash"')
    assert grammar.allows("nope") is False
    grammar = DsmlGrammar({"bash": {}, "bash_extra": {}})
    assert grammar.feed(f'{CALLS_START}\n<{DSML} invoke name="')
    assert grammar.allows("bash") and grammar.allows('bash"') and grammar.allows("bash_e")
    grammar = DsmlGrammar({"noop": {}})
    assert grammar.feed(f'{CALLS_START}\n<{DSML} invoke name="noop">')
    assert grammar.allows(f'\n<{DSML} parameter name="') is False
    assert grammar.allows(f"\n</{DSML} invoke>") is True
    grammar = DsmlGrammar(SCHEMA)
    opened = f'{CALLS_START}\n<{DSML} invoke name="bash">\n<{DSML} parameter name="command"'
    assert grammar.feed(opened)
    assert grammar.allows(' string="true">') is True
    assert grammar.allows(' string="false">') is False
    grammar = DsmlGrammar(None)
    free = f'{CALLS_START}<{DSML} invoke name="anything"></{DSML} invoke>{CALLS_END}'
    assert grammar.feed(free)


def test_constrain_replaces_a_sampler_that_wants_the_broken_tag(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    good = render_call("bash", {"command": "ls", "timeout": 1})
    pieces = {index + 1: char for index, char in enumerate(good)}
    broken_id, no_id = 5000, 5001
    pieces[broken_id] = '<｜DSML｜ parameter="bash">'
    pieces[no_id] = "NO"

    def decode(token):
        return pieces[int(token)]

    grammar = DsmlGrammar(SCHEMA)
    sampler = DS41Sampler(parameters(), torch.Generator().manual_seed(0), decode=decode, dsml=grammar)
    before_tokens, before_rejects = COUNTERS.dsml_constrained_tokens, COUNTERS.dsml_mask_rejects
    text = ""
    for index, char in enumerate(good):
        token = index + 1
        if sampler.dsml.constraining():
            values = torch.tensor([8.0, 1.0, 4.0])
            tokens = torch.tensor([broken_id, token, no_id])
        else:
            values = torch.tensor([8.0])
            tokens = torch.tensor([token])
        assert sampler.choose(values, tokens) == token
        sampler.emitted(token)
        text += char
    assert text == good
    assert not sampler.dsml.failed and not sampler.dsml.in_block
    fresh = DsmlGrammar(SCHEMA)
    assert fresh.feed(text)
    parse_dsml_calls(_body(text))
    assert COUNTERS.dsml_constrained_tokens > before_tokens
    assert COUNTERS.dsml_mask_rejects > before_rejects


def test_missing_structural_token_is_forced_and_falls_open_without_encode():
    grammar = DsmlGrammar(SCHEMA)
    assert grammar.feed("<｜DSML｜ calls>\n")
    broken_id, forced_id = 3, 9

    def decode(token):
        return {broken_id: '<｜DSML｜ parameter="bash">', forced_id: "<"}[int(token)]

    def encode(text, add_special_tokens=False):
        assert "invoke name=" in text
        return [forced_id]

    sampler = DS41Sampler(
        parameters(), torch.Generator().manual_seed(0), decode=decode, dsml=grammar, encode=encode
    )
    assert sampler.choose(torch.tensor([8.0]), torch.tensor([broken_id])) == forced_id
    sampler.encode = None
    assert sampler.choose(torch.tensor([8.0]), torch.tensor([broken_id])) == broken_id


def test_outside_a_block_the_grammar_does_not_change_the_draw():
    def boom(_token):
        raise AssertionError("decoded outside a block")

    pool = (torch.tensor([2.0, 1.0, 0.0, -1.0]), torch.tensor([7, 3, 11, 5]))
    constrained = DS41Sampler(
        parameters(), torch.Generator().manual_seed(5), decode=boom, dsml=DsmlGrammar(SCHEMA)
    )
    plain = DS41Sampler(parameters(), torch.Generator().manual_seed(5))
    assert [constrained.choose(*pool) for _ in range(20)] == [plain.choose(*pool) for _ in range(20)]
    prose = DsmlGrammar(SCHEMA)
    assert prose.feed("if (a < b) { return 1 }\n")
    assert not prose.constraining()


def test_an_illegal_draft_is_rejected_like_a_mismatch(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    grammar = DsmlGrammar(SCHEMA)
    assert grammar.feed("<｜DSML｜ calls>\n")
    broken_id, legal_id = 3, 9

    def decode(token):
        return {broken_id: '<｜DSML｜ parameter="bash">', legal_id: "<"}[int(token)]

    sampler = DS41Sampler(parameters(), torch.Generator().manual_seed(0), decode=decode, dsml=grammar)
    before = COUNTERS.dsml_mask_rejects
    assert draft_matches(broken_id, broken_id, sampler) is False
    assert COUNTERS.dsml_mask_rejects == before + 1
    assert draft_matches(legal_id, legal_id, sampler) is True
    assert COUNTERS.dsml_mask_rejects == before + 1
    assert draft_matches(legal_id, broken_id, sampler) is False
    assert COUNTERS.dsml_mask_rejects == before + 1
    plain = DS41Sampler(parameters(), torch.Generator().manual_seed(0))
    assert draft_matches(5, 5, plain) is True
    assert draft_matches(5, 6, plain) is False


class _RowTaps:
    def __getitem__(self, index):
        return self


def _value_lengths(sequence, pieces, grammar, start, stop):
    """Accepted-row counts on the fake engine. Each pool is the true next id, so the draw equals the draft."""
    from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine

    base = SimpleNamespace(
        capacity=len(sequence) + 8,
        vocab_size=max(sequence) + 10,
        position=start,
        pending=sequence[start - 1],
        prediction=sequence[start - 1],
        logical_position=start,
        drive=SimpleNamespace(next_position=start),
        poisoned=False,
        trace=None,
    )
    base._room = lambda count: None
    cursor = {"i": start}

    def draft(seed, taps, position, count, head=None, overlap=None):
        begin = cursor["i"]
        return list(sequence[begin : begin + count])

    def verify(tokens, position, candidates=False):
        pools = []
        for row in range(len(tokens)):
            nxt = sequence[cursor["i"] + row]
            pools.append((torch.tensor([6.0]), torch.tensor([int(nxt)])))
        return SimpleNamespace(logits=None, predictions=None, candidates=pools)

    def commit(count):
        base.drive.next_position = base.position + count

    drafter = SimpleNamespace(
        draft=draft,
        commit=lambda *args, **kwargs: None,
        device=None,
        last_confidence=None,
        last_alts=None,
    )
    verifier = SimpleNamespace(
        prepare=lambda position: (None, 0.0),
        head=None,
        verify=verify,
        commit=commit,
        taps=lambda count: _RowTaps(),
    )
    engine = DSparkDeviceEngine(base, drafter, verifier, drafts=4)
    engine.sampling_ready = True
    engine._seeded = True
    engine._latest_taps = _RowTaps()
    sampler = DS41Sampler(
        parameters(),
        torch.Generator().manual_seed(0),
        decode=lambda token: pieces[int(token)],
        dsml=grammar,
    )
    engine.set_sampler(sampler)
    engine.tokens = list(sequence[:start])
    if grammar is not None:
        for token in sequence[:start]:
            sampler.emitted(token)
        assert grammar.phase == "value" and grammar.constraining() is False and grammar.failed is False
    lengths = []
    while cursor["i"] < stop:
        before = cursor["i"]
        out = engine.decode_batch(min(8, stop - before))
        for token in out:
            sampler.emitted(token)
        cursor["i"] = before + len(out)
        lengths.append(len(out))
        if not out:
            break
    if grammar is not None:
        assert grammar.phase == "value" and grammar.constraining() is False and grammar.failed is False
    return lengths


def test_value_position_drafts_match_the_unconstrained_mean(monkeypatch):
    """Equal drafts inside a parameter value are kept. Only structural positions may reject."""
    _clear_dsml(monkeypatch)
    for name in (
        "QWEN38_DS41_FID_ESCALATE",
        "QWEN38_DS41_FID_ESC_TRIGGER",
        "QWEN38_DS41_FID_SAMPLE_EVERY",
    ):
        monkeypatch.delenv(name, raising=False)
    value = (
        "def hello():\n"
        "    if a < b and c > d:\n"
        "        return 'x < y'\n"
        "    # </ not a closer\n"
        "    text = \"quote <tag>\"\n"
    ) * 8
    assert "｜DSML｜" not in value
    call = render_call("bash", {"command": value})
    marker = 'name="command" string="true">'
    value_from = call.find(marker)
    assert value_from > 0
    value_from += len(marker)
    chunk = 4
    pieces = {}
    ids = []
    for offset in range(0, len(call) - (len(call) % chunk), chunk):
        token = 1000 + offset
        ids.append(token)
        pieces[token] = call[offset : offset + chunk]
    start = next(index for index, token in enumerate(ids) if token - 1000 >= value_from)
    stop = start + 40
    assert stop < len(ids)
    window = "".join(pieces[token] for token in ids[start:stop])
    assert "<" in window and "｜DSML｜" not in window
    grammar = DsmlGrammar(SCHEMA)
    assert grammar.feed("".join(pieces[token] for token in ids[:start]))
    assert grammar.phase == "value" and grammar.in_block is True and grammar.structural is False
    for token in ids[start:stop]:
        assert grammar.allows(pieces[token]) is True
        assert grammar.feed(pieces[token]) is True
        assert grammar.constraining() is False and grammar.phase == "value"
    constrained = _value_lengths(ids, pieces, DsmlGrammar(SCHEMA), start, stop)
    plain = _value_lengths(ids, pieces, None, start, stop)
    assert constrained == plain == [5] * 8


def test_switches_are_hidden_until_one_is_on(monkeypatch):
    _clear_dsml(monkeypatch)
    assert stats_enabled() is False
    assert "dsml_constrained_tokens" not in COUNTERS.as_dict()
    assert "QWEN38_DS41_DSML_CONSTRAIN" not in active_flags()
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    assert stats_enabled() is False
    assert "dsml_constrained_tokens" in COUNTERS.as_dict()
    assert active_flags()["QWEN38_DS41_DSML_CONSTRAIN"] == "1"
    monkeypatch.delenv("QWEN38_DS41_DSML_CONSTRAIN")
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    assert "dsml_resamples" in COUNTERS.as_dict()
    assert active_flags()["QWEN38_DS41_DSML_RESAMPLE"] == "1"


def test_prompt_schemas_round_trip():
    tool = {
        "name": "bash",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "count": {"type": "integer"}},
        },
    }
    text = "before\n### Available Tool Schemas\n\n" + json.dumps(tool) + "\n\nYou MUST strictly follow the schema.\n"
    assert tools_from_prompt(text) == {"bash": {"command": True, "count": False}}
    assert tools_from_prompt("no schemas here") is None
    openai = [{"type": "function", "function": tool}]
    assert normalize_tools(openai)["bash"]["command"] is True
    assert normalize_tools({"bash": ["command"]})["bash"]["command"] is None
    assert normalize_tools(()) is None


class _Pieces:
    think_end_id = 99

    def __init__(self, pieces):
        self.pieces = pieces
        self.decoded = 0

    def decode(self, ids, skip_special_tokens=False):
        self.decoded += 1
        return "".join(self.pieces.get(int(token), "") for token in ids)

    def encode(self, text, **kwargs):
        return [1]


def _session(script, pieces):
    return DS41Session(_Pieces(pieces), StubEngine(script, capacity=32))


def test_resample_draws_again_until_the_call_parses(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    good = render_call("bash", {"command": "ls"})
    session = _session([BAD, STOP, GOOD, STOP], {BAD: BROKEN, GOOD: good})
    seen = []
    failures, resamples = COUNTERS.dsml_parse_failures, COUNTERS.dsml_resamples
    result = session.complete([1, 2], 4, stop_ids=(STOP,), on_token=seen.append)
    assert result.token_ids == [GOOD]
    assert result.finish_reason == "stop"
    assert seen == [GOOD]
    assert session.committed == session.engine.tokens == [1, 2, GOOD, STOP]
    assert BAD not in session.engine.tokens
    assert session.engine.prefill_calls == [[1, 2]]
    assert session.requests_served == 1
    assert COUNTERS.dsml_resamples == resamples + 1
    assert COUNTERS.dsml_parse_failures == failures + 1


def test_resample_returns_the_last_reply_at_the_default_cap(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    session = _session([BAD, STOP, BAD, STOP, BAD, STOP], {BAD: BROKEN})
    seen = []
    failures, resamples = COUNTERS.dsml_parse_failures, COUNTERS.dsml_resamples
    result = session.complete([1], 4, stop_ids=(STOP,), on_token=seen.append)
    assert result.token_ids == [BAD]
    assert seen == [BAD]
    assert COUNTERS.dsml_resamples == resamples + 2
    assert COUNTERS.dsml_parse_failures == failures + 3
    assert len(session.engine.prefill_calls) == 1


def test_resample_rebuilds_when_the_engine_cannot_truncate(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE_MAX", "2")

    class NoRewind(StubEngine):
        rewind_extension = None

        def __init__(self, script):
            self.resets = 0
            super().__init__(script, capacity=32)

        def reset(self):
            self.resets += 1
            super().reset()

    engine = NoRewind([BAD, STOP])
    engine.resets = 0
    session = DS41Session(_Pieces({BAD: BROKEN}), engine)
    result = session.complete([1], 4, stop_ids=(STOP,))
    assert result.token_ids == [BAD]
    assert engine.resets == 3
    assert len(engine.prefill_calls) == 3


def test_resample_off_returns_the_broken_reply(monkeypatch):
    _clear_dsml(monkeypatch)
    session = _session([BAD, STOP, GOOD, STOP], {BAD: BROKEN, GOOD: render_call("bash", {"command": "ls"})})
    seen = []
    failures, resamples = COUNTERS.dsml_parse_failures, COUNTERS.dsml_resamples
    result = session.complete([1], 4, stop_ids=(STOP,), on_token=seen.append)
    assert result.token_ids == [BAD]
    assert seen == [BAD]
    assert session.committed == [1, BAD, STOP]
    assert session.engine.prefill_calls == [[1]]
    assert COUNTERS.dsml_parse_failures == failures
    assert COUNTERS.dsml_resamples == resamples
    assert "dsml_resamples" not in COUNTERS.as_dict()


def test_negative_resample_cap_does_not_retry(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE_MAX", "-3")
    session = _session([BAD, STOP, GOOD, STOP], {BAD: BROKEN, GOOD: render_call("bash", {"command": "ls"})})
    result = session.complete([1], 4, stop_ids=(STOP,))
    assert result.token_ids == [BAD]
    assert session.engine.prefill_calls == [[1]]


def test_constrain_reads_tools_from_the_argument_or_the_prompt(monkeypatch):
    _clear_dsml(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_CONSTRAIN", "1")
    tool = {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }

    class Recording(StubEngine):
        sampling_ready = True

        def set_sampler(self, sampler):
            self.sampler = sampler

    class Silent(_Pieces):
        def decode(self, ids, **kwargs):
            raise AssertionError("prompt was decoded")

    sampling = SimpleNamespace(parameters=parameters(), generator=torch.Generator().manual_seed(0))
    engine = Recording([STOP], capacity=32)
    session = DS41Session(Silent({}), engine)
    session.complete([7], 1, stop_ids=(STOP,), sampling=sampling, tools=[tool])
    assert engine.sampler.dsml.tools["bash"]["command"] is True

    prompt = (
        "### Available Tool Schemas\n\n"
        + json.dumps(tool["function"])
        + "\n\nYou MUST strictly follow the schema.\n"
    )

    class Prompt(_Pieces):
        def decode(self, ids, **kwargs):
            self.decoded += 1
            return prompt

    engine = Recording([STOP], capacity=32)
    template = Prompt({})
    session = DS41Session(template, engine)
    session.complete([7], 1, stop_ids=(STOP,), sampling=sampling)
    assert template.decoded == 1
    assert engine.sampler.dsml.tools["bash"]["command"] is True

    monkeypatch.delenv("QWEN38_DS41_DSML_CONSTRAIN")
    engine = Recording([STOP], capacity=32)
    session = DS41Session(Silent({}), engine)
    session.complete([7], 1, stop_ids=(STOP,), sampling=sampling, tools=[tool])
    assert engine.sampler.dsml is None
