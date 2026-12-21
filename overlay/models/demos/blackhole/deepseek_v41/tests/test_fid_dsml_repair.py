# SPDX-License-Identifier: Apache-2.0
"""Tolerant DSML parameter closes. The switch defaults off and the off path is inert."""

import json
import os

import pytest

from models.demos.blackhole.deepseek_v41.server.protocol import (
    CALLS_END,
    CALLS_START,
    DSML,
    parse_dsml_calls,
    parse_marked_calls,
    repair_dsml_block,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    active_flags,
    delta,
    dsml_repair_enabled,
    stats_enabled,
)

SWITCH = "QWEN38_DS41_DSML_REPAIR"
STATS = "QWEN38_DS41_FID_STATS"

# Pin the malformed argument lengths to catch accidental fixture edits.
RECEIVED_1 = "Search meta tests for dash keys and three-dot end delimiter</｜DSML｜ parameter"
CMD_1 = (
    'grep -n "\\.\\.\\.\\|-{3}\\|dash\\|hyphen\\|base_url\\|blank-value\\|YAML" '
    "tests/test_syntax/extensions/test_meta.py tests/test_meta.py 2>/dev/null | head -60; "
    "echo '---'; wc -l tests/test_syntax/extensions/test_meta.py tests/test_meta.py 2>/dev/null; "
    "echo '---'; sed -n '1,140p' tests/test_syntax/extensions/test_meta.py"
)
RECEIVED_2 = (
    'Search all tests for meta extension usage</parameter>\n'
    '<｜DSML｜ parameter name="command" string="true">'
    'grep -rn "extensions=\\[\'meta\'\\|extensions=\\[\\"meta\\"\\|extensions=\\[\'meta\'\\|'
    "'meta'\\]\\|MetaPreprocessor\\|MetaExtension\\|md.Meta\\|\\.Meta\" tests 2>/dev/null | head -80"
)
DESC_2 = "Search all tests for meta extension usage"
CLEAN_1 = "Search meta tests for dash keys and three-dot end delimiter"


def _clear(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_"):
            monkeypatch.delenv(key, raising=False)


def _args(calls):
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "bash"
    return json.loads(calls[0]["function"]["arguments"])


def _case1():
    return (
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">{RECEIVED_1}</{DSML} parameter>'
        f'<{DSML} parameter name="command" string="true">{CMD_1}</{DSML} parameter>'
        f"</{DSML} invoke>"
    )


def _case2():
    return (
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">{RECEIVED_2}</{DSML} parameter>'
        f"</{DSML} invoke>"
    )


def _spans(block):
    found = []
    start = 0
    while True:
        index = block.find(DSML, start)
        if index < 0:
            return found
        found.append((index, index + len(DSML)))
        start = index + len(DSML)


def _well_formed():
    return (
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">hello</{DSML} parameter>\n'
        f'<{DSML} parameter name="command" string="true">grep</{DSML} parameter>\n'
        f"</{DSML} invoke>"
    )


def test_malformed_argument_lengths():
    assert DSML == "\uff5cDSML\uff5c"
    assert len(RECEIVED_1) == 77 and RECEIVED_1.endswith("</" + DSML + " parameter")
    assert len(CMD_1) == 312
    assert len(RECEIVED_2) == 264
    assert RECEIVED_2.startswith(DESC_2 + "</parameter>\n<" + DSML + ' parameter name="command" string="true">')
    assert CLEAN_1 + "</" + DSML + " parameter" == RECEIVED_1


def test_switch_off_is_inert(monkeypatch):
    _clear(monkeypatch)
    assert dsml_repair_enabled() is False
    assert stats_enabled() is False
    broken = _case2()
    assert repair_dsml_block(broken)[0] is broken
    assert repair_dsml_block(broken, _spans(broken))[1] is not None
    same, spans, count = repair_dsml_block(broken, _spans(broken))
    assert same is broken and count == 0
    before = COUNTERS.dsml_repairs
    assert _args(parse_dsml_calls(broken)) == {"description": RECEIVED_2}
    assert _args(parse_dsml_calls(_case1())) == {"description": RECEIVED_1, "command": CMD_1}
    assert COUNTERS.dsml_repairs == before
    monkeypatch.setenv(STATS, "1")
    assert "dsml_repairs" not in COUNTERS.as_dict()
    assert SWITCH not in active_flags()


def test_malformed_arguments_repair_to_two_parameters(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    before = COUNTERS.as_dict()
    assert "dsml_repairs" in before
    assert _args(parse_dsml_calls(_case1())) == {"description": CLEAN_1, "command": CMD_1}
    command = RECEIVED_2.split('string="true">', 1)[1]
    assert _args(parse_dsml_calls(_case2())) == {"description": DESC_2, "command": command}
    change = delta(before, COUNTERS.as_dict())
    assert change["dsml_repairs"] == 2
    assert type(change["dsml_repairs"]) is int
    assert active_flags()[SWITCH] == "1"


def test_repair_does_not_count_when_stats_are_off(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    assert stats_enabled() is False
    before = COUNTERS.dsml_repairs
    assert _args(parse_dsml_calls(_case2()))["command"].startswith("grep -rn ")
    assert COUNTERS.dsml_repairs == before


def test_well_formed_block_is_the_same_object(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    block = _well_formed()
    spans = _spans(block)
    again, out_spans, count = repair_dsml_block(block, spans)
    assert again is block and out_spans is spans and count == 0
    monkeypatch.delenv(SWITCH)
    off = parse_dsml_calls(block)
    marked_off = parse_marked_calls(block, _spans(block))
    monkeypatch.setenv(SWITCH, "1")
    assert parse_dsml_calls(block) == off
    assert parse_marked_calls(block, _spans(block)) == marked_off
    assert json.loads(off[0]["function"]["arguments"]) == {"description": "hello", "command": "grep"}


def test_close_variants_before_the_next_parameter_or_invoke_end(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    closes = (
        "</parameter>",
        "</parameter",
        "</ parameter>",
        "</ parameter",
        f"</{DSML} parameter",
    )
    for close in closes:
        for follower in (
            f'\n<{DSML} parameter name="command" string="true">grep</{DSML} parameter>',
            "",
        ):
            if follower == "" and close == f"</{DSML} parameter":
                # That shape before the invoke end is still a missing ">".
                pass
            block = (
                f'<{DSML} invoke name="bash">'
                f'<{DSML} parameter name="description" string="true">hello{close}'
                f"{follower}"
                f"</{DSML} invoke>"
            )
            got = _args(parse_dsml_calls(block))
            assert got["description"] == "hello", close
            if follower:
                assert got["command"] == "grep"
            else:
                assert "command" not in got


def test_dangling_fragment_with_whitespace_is_stripped(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    block = (
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">'
        f"hello</{DSML} parameter \n</{DSML} parameter>"
        f'<{DSML} parameter name="command" string="true">grep</{DSML} parameter>'
        f"</{DSML} invoke>"
    )
    assert _args(parse_dsml_calls(block)) == {"description": "hello", "command": "grep"}


def test_a_fragment_inside_a_value_stays(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    value = f"keep </parameter> please and </{DSML} parameter more"
    block = (
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">{value}</{DSML} parameter>'
        f'<{DSML} parameter name="command" string="true">grep</{DSML} parameter>'
        f"</{DSML} invoke>"
    )
    again, spans, count = repair_dsml_block(block, _spans(block))
    assert again is block and count == 0
    assert _args(parse_dsml_calls(block)) == {"description": value, "command": "grep"}


def test_text_outside_an_invoke_is_not_rewritten(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    noise = f'see </parameter>\n<{DSML} parameter name="command" string="true">grep'
    assert repair_dsml_block(noise)[0] is noise
    body = noise
    raw_block = body
    assert repair_dsml_block(raw_block)[0] is raw_block


def test_two_repairs_in_one_call_count_once(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    block = (
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">hello</parameter>\n'
        f'<{DSML} parameter name="command" string="true">grep</parameter'
        f"</{DSML} invoke>"
        f'<{DSML} invoke name="bash">'
        f'<{DSML} parameter name="description" string="true">other</{DSML} parameter>'
        f"</{DSML} invoke>"
    )
    before = COUNTERS.dsml_repairs
    calls = parse_dsml_calls(block)
    assert COUNTERS.dsml_repairs == before + 1
    assert json.loads(calls[0]["function"]["arguments"]) == {"description": "hello", "command": "grep"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"description": "other"}


def test_two_invokes_repair_as_two_calls(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    one = _case2().replace('name="bash"', 'name="one"', 1)
    two = _case1().replace('name="bash"', 'name="two"', 1)
    before = COUNTERS.dsml_repairs
    calls = parse_dsml_calls(one + two)
    assert COUNTERS.dsml_repairs == before + 2
    assert [call["function"]["name"] for call in calls] == ["one", "two"]
    assert "command" in json.loads(calls[0]["function"]["arguments"])
    assert json.loads(calls[1]["function"]["arguments"])["description"] == CLEAN_1


def test_failed_json_does_not_count_and_markup_parse_is_the_only_view(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    block = (
        f'<{DSML} invoke name="f">'
        f'<{DSML} parameter name="a" string="false">nope</parameter>'
        f"</{DSML} invoke>"
    )
    before = COUNTERS.dsml_repairs
    with pytest.raises(ValueError):
        parse_dsml_calls(block)
    assert COUNTERS.dsml_repairs == before


def test_marked_parse_repairs_control_tokens_and_spelled_fragments(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    for builder, expect in (
        (_case1, {"description": CLEAN_1, "command": CMD_1}),
        (
            _case2,
            {
                "description": DESC_2,
                "command": RECEIVED_2.split('string="true">', 1)[1],
            },
        ),
    ):
        block = builder()
        assert _args(parse_marked_calls(block, _spans(block))) == expect
    # The dangling fragment is ordinary spelling; only the real close is a control token.
    block = _case1()
    fragment = "</" + DSML + " parameter"
    frag_at = block.find(fragment)
    assert frag_at >= 0
    spans = [span for span in _spans(block) if not (frag_at <= span[0] < frag_at + len(fragment))]
    assert _args(parse_marked_calls(block, spans))["description"] == CLEAN_1


def test_reply_outside_the_calls_block_is_unchanged(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    from models.demos.blackhole.deepseek_v41.server import test_protocol as suite

    prefix = f'see </parameter>\n<{DSML} parameter name="command" string="true">grep'
    raw = prefix + CALLS_START + _well_formed() + CALLS_END
    assembler, deltas = suite.assemble(raw)
    assert assembler.message()["content"] == prefix
    assert json.loads(assembler.calls[0]["function"]["arguments"]) == {"description": "hello", "command": "grep"}
    assert prefix in "".join(delta.get("content", "") for delta in deltas)
    noise = prefix
    untouched, _ = suite.assemble(CALLS_START + noise + CALLS_END)
    assert untouched.message()["content"] == CALLS_START + noise + CALLS_END
    assert not untouched.calls


def test_sample_blocks_from_the_protocol_suite_are_unchanged(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    from models.demos.blackhole.deepseek_v41.server import test_protocol as suite

    blocks = [
        suite.SAMPLE,
        suite.INVOKE,
        CALLS_START + suite.INVOKE + suite.INVOKE + CALLS_END,
        (
            CALLS_START
            + f'<{DSML} invoke name="f"><{DSML} parameter name="a" string="true">'
            + "note "
            + CALLS_START
            + f" inside</{DSML} parameter></{DSML} invoke>"
            + CALLS_END
        ),
        (
            f'<{DSML} invoke name="f"><{DSML} parameter name="a" string="true">'
            f"see </{DSML} parameter>still</{DSML} parameter></{DSML} invoke>"
        ),
    ]
    for block in blocks:
        spans = _spans(block)
        again, out_spans, count = repair_dsml_block(block, spans)
        assert again is block and out_spans is spans and count == 0, block
