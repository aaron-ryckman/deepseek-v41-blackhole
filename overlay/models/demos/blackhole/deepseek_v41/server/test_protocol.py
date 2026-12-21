# SPDX-License-Identifier: Apache-2.0
"""CPU regression samples from the checkpoint encoding README and tests."""

import json

import pytest

from models.demos.blackhole.deepseek_v41.server.protocol import (
    CALLS_END,
    CALLS_START,
    DS41ReplyAssembler,
    DSML,
    EOS,
    bind_reply_assembler,
    marker_ids_enabled,
    resolve_marker_ids,
)

SAMPLE = (
    "  reason  </think>summary\n\n"
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls><｜end▁of▁sentence｜>"
)


def assemble(text, *, thinking=False, chunks=1, stops=()):
    pieces = [text[index : index + chunks] for index in range(0, len(text), chunks)]
    assembler = DS41ReplyAssembler(
        lambda ids: "".join(pieces[index] for index in ids), thinking_open=thinking, stop_strings=stops
    )
    deltas = []
    for index in range(len(pieces)):
        deltas.extend(assembler.push(index))
    deltas.extend(assembler.finish())
    return assembler, deltas


@pytest.mark.parametrize("chunks", [1, 2, 7, 19, 1000])
def test_checkpoint_sample(chunks):
    assembler, deltas = assemble(SAMPLE, thinking=True, chunks=chunks)
    message = assembler.message()
    assert message["reasoning_content"] == "reason"
    assert message["content"] == "summary"
    assert message["tool_calls"][0]["function"]["name"] == "lookup"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"query": "value", "limit": 2}
    assert "".join(delta.get("content", "") for delta in deltas) == "summary"
    assert not assembler.parse_errors


@pytest.mark.parametrize("value", ["[]", "true", "null", '{"nested": [1, 2]}'])
def test_json_parameters(value):
    text = f'{CALLS_START}<｜DSML｜ invoke name="f"><｜DSML｜ parameter name="a" string="false">{value}</｜DSML｜ parameter></｜DSML｜ invoke>{CALLS_END}'
    assembler, _ = assemble(text)
    assert json.loads(assembler.message()["tool_calls"][0]["function"]["arguments"]) == {"a": json.loads(value)}


@pytest.mark.parametrize(
    "body",
    [
        '<｜DSML｜ invoke name="f"><｜DSML｜ parameter name="a" string="false">oops</｜DSML｜ parameter></｜DSML｜ invoke>',
        '<｜DSML｜ invoke name="f">unexpected</｜DSML｜ invoke>',
        "",
        '<｜DSML｜ invoke name="f"><｜DSML｜ parameter name="a" string="true">1</｜DSML｜ parameter><｜DSML｜ parameter name="a" string="true">2</｜DSML｜ parameter></｜DSML｜ invoke>',
    ],
)
def test_malformed_preserved(body):
    raw = CALLS_START + body + CALLS_END
    assembler, _ = assemble(raw)
    assert assembler.message()["content"] == raw
    assert assembler.parse_errors
    assert not assembler.calls


def test_truncated_preserved():
    raw = CALLS_START + '<｜DSML｜ invoke name="f">'
    assembler, _ = assemble(raw)
    assert assembler.message()["content"] == raw
    assert assembler.truncated_tool_call


def test_reasoning_markup_is_literal():
    assembler, _ = assemble(CALLS_START + "draft" + "</think>answer", thinking=True)
    assert assembler.message()["reasoning_content"] == CALLS_START + "draft"
    assert assembler.message()["content"] == "answer"


def test_stop_string_split():
    assembler, _ = assemble("answer STOP hidden", stops=("STOP",))
    assert assembler.message()["content"] == "answer"
    assert assembler.stop_hit


def test_multiple_calls_namespaces_and_raw_strings():
    invocation = '<｜DSML｜ invoke name="search::lookup"><｜DSML｜ parameter name="q" string="true">a &amp; b</｜DSML｜ parameter></｜DSML｜ invoke>'
    assembler, _ = assemble(CALLS_START + invocation + invocation + CALLS_END)
    assert [call["index"] for call in assembler.calls] == [0, 1]
    assert assembler.calls[0]["function"]["name"] == "search::lookup"
    assert json.loads(assembler.calls[0]["function"]["arguments"]) == {"q": "a &amp; b"}


def test_stop_before_tool_in_same_token():
    assembler, _ = assemble("answer STOP" + SAMPLE.split("</think>")[1], chunks=10000, stops=("STOP",))
    assert assembler.message()["content"] == "answer"
    assert not assembler.calls


def test_deeply_nested_malformed_json_is_visible_not_stream_failure():
    nested = "[" * 2000 + "0" + "]" * 2000
    raw = (
        CALLS_START + '<｜DSML｜ invoke name="f">'
        '<｜DSML｜ parameter name="a" string="false">' + nested + "</｜DSML｜ parameter></｜DSML｜ invoke>" + CALLS_END
    )
    assembler, _ = assemble(raw, chunks=10000)
    assert assembler.parse_errors
    assert assembler.message()["content"] == raw


def test_special_closing_marker_is_not_counted_as_reasoning_token():
    pieces = {1: "Reason", 2: "</think>", 3: "Answer"}
    assembler = DS41ReplyAssembler(lambda ids: "".join(pieces[token] for token in ids), thinking_open=True)
    for token in (1, 2, 3):
        assembler.push(token)
    assembler.finish()
    assert assembler.reasoning_tokens == 1


INVOKE = (
    '<｜DSML｜ invoke name="lookup">'
    '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>'
    "</｜DSML｜ invoke>"
)


def test_mentioned_opener_then_a_valid_call_is_recovered():
    prose = "The opener is `" + CALLS_START + "` then prose."
    raw = prose + CALLS_START + INVOKE + CALLS_END
    messages = []
    for chunks in (1, 1000):
        assembler, deltas = assemble(raw, chunks=chunks)
        assert assembler.message()["content"] == prose
        assert len(assembler.calls) == 1
        assert assembler.calls[0]["function"]["name"] == "lookup"
        assert json.loads(assembler.calls[0]["function"]["arguments"]) == {"query": "value"}
        assert not assembler.parse_errors
        assert not assembler.truncated_tool_call
        tool_at = next(i for i, delta in enumerate(deltas) if "tool_calls" in delta)
        assert any(CALLS_START in delta.get("content", "") for delta in deltas[:tool_at])
        assert deltas[tool_at]["tool_calls"][0]["function"]["name"] == "lookup"
        assert not any("tool_calls" in delta for delta in deltas[:tool_at])
        messages.append(assembler.message()["content"])
        messages.append(assembler.calls[0]["function"])
    assert messages[0] == messages[2]
    assert messages[1] == messages[3]


def test_mentioned_opener_without_a_call_stays_content():
    raw = "See" + CALLS_START + " and then prose."
    whole, _ = assemble(raw, chunks=1000)
    streamed, _ = assemble(raw, chunks=1)
    assert whole.message()["content"] == raw
    assert streamed.message()["content"] == raw
    assert not whole.calls and not streamed.calls
    assert whole.truncated_tool_call and streamed.truncated_tool_call
    assert not whole.parse_errors and not streamed.parse_errors


def test_opener_inside_a_valid_parameter_stays_one_call():
    value = "note " + CALLS_START + " inside"
    raw = (
        CALLS_START + '<｜DSML｜ invoke name="f">'
        '<｜DSML｜ parameter name="a" string="true">' + value + "</｜DSML｜ parameter></｜DSML｜ invoke>" + CALLS_END
    )
    assembler, deltas = assemble(raw, chunks=1)
    assert assembler.message()["content"] is None
    assert len(assembler.calls) == 1
    assert json.loads(assembler.calls[0]["function"]["arguments"]) == {"a": value}
    assert not assembler.parse_errors
    assert [delta for delta in deltas if "tool_calls" in delta]


def test_failed_block_then_a_separate_call_still_parses():
    failed = CALLS_START + "nope" + CALLS_END
    assembler, deltas = assemble(failed + CALLS_START + INVOKE + CALLS_END, chunks=1)
    streamed, _ = assemble(failed + CALLS_START + INVOKE + CALLS_END, chunks=1000)
    assert assembler.message()["content"] == failed
    assert streamed.message()["content"] == failed
    assert len(assembler.calls) == len(streamed.calls) == 1
    assert assembler.parse_errors and streamed.parse_errors
    assert sum("tool_calls" in delta for delta in deltas) == 1


# Control ids below are the checkpoint's added tokens. A fake decode uses the same numbers so a
# phase change is an id, and the tokenizer test checks the real vocabulary against them.
THINK = 128822
EOS_ID = 1
DSML_ID = 128825


def _decode(table):
    def decode(ids):
        return "".join(table[token] for token in ids)

    return decode


def _run(ids, table, *, thinking=False, stops=(), marker_ids=False, think_end_id=THINK, eos_id=EOS_ID, dsml_id=DSML_ID):
    kwargs = {}
    if marker_ids:
        kwargs = {"marker_ids": True, "think_end_id": think_end_id, "eos_id": eos_id, "dsml_id": dsml_id}
    assembler = DS41ReplyAssembler(_decode(table), thinking_open=thinking, stop_strings=stops, **kwargs)
    deltas = []
    for token in ids:
        deltas.extend(assembler.push(token))
    deltas.extend(assembler.finish())
    return assembler, deltas


def _blank_call(call):
    return {**call, "id": ""}


def _blank_deltas(deltas):
    blanked = []
    for delta in deltas:
        if "tool_calls" not in delta:
            blanked.append(delta)
            continue
        blanked.append({**delta, "tool_calls": [_blank_call(call) for call in delta["tool_calls"]]})
    return blanked


def _blank_message(message):
    if "tool_calls" not in message:
        return message
    return {**message, "tool_calls": [_blank_call(call) for call in message["tool_calls"]]}


def _same(ids, table, **kwargs):
    on, on_deltas = _run(ids, table, marker_ids=True, **kwargs)
    off, off_deltas = _run(ids, table, marker_ids=False, **kwargs)
    assert _blank_deltas(on_deltas) == _blank_deltas(off_deltas)
    assert _blank_message(on.message()) == _blank_message(off.message())
    assert on.parse_errors == off.parse_errors
    assert on.truncated_tool_call == off.truncated_tool_call
    assert on.stop_hit == off.stop_hit
    assert on.reasoning_tokens == off.reasoning_tokens
    assert "".join(on.reasoning) == "".join(delta.get("reasoning_content", "") for delta in on_deltas)
    assert "".join(on.content) == "".join(delta.get("content", "") for delta in on_deltas)
    return on, off


def _lookup():
    return [
        30, DSML_ID, 40,
        30, DSML_ID, 41,
        30, DSML_ID, 42, 43, 60, DSML_ID, 61,
        60, DSML_ID, 62,
        60, DSML_ID, 40,
    ]


BASE = {
    THINK: "</think>",
    EOS_ID: EOS,
    DSML_ID: DSML,
    30: "<",
    60: "</",
    40: " calls>",
    41: ' invoke name="lookup">',
    42: ' parameter name="query" string="true">',
    43: "value",
    61: " parameter>",
    62: " invoke>",
    100: "reason",
    101: "summary",
    102: "Hello",
    103: " hidden",
}


def test_marker_ids_flag_and_parser(monkeypatch):
    from .main import parser

    class Tokenizer:
        eos_token_id = EOS_ID

        def convert_tokens_to_ids(self, token):
            return {"</think>": THINK, "<think>": 128821, DSML: DSML_ID, EOS: EOS_ID}[token]

        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            return "".join({THINK: "</think>", 128821: "<think>", DSML_ID: DSML, EOS_ID: EOS}[token] for token in ids)

    class Mismatch(Tokenizer):
        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            return "nope"

    monkeypatch.delenv("QWEN38_DS41_MARKER_IDS", raising=False)
    assert marker_ids_enabled(None) is True
    assert marker_ids_enabled("") is True
    assert marker_ids_enabled("on") is True
    assert marker_ids_enabled("off") is False
    assert marker_ids_enabled(True) is True
    assert marker_ids_enabled(False) is False
    with pytest.raises(ValueError):
        marker_ids_enabled("maybe")
    with pytest.raises(ValueError):
        marker_ids_enabled(1)
    monkeypatch.setenv("QWEN38_DS41_MARKER_IDS", "off")
    assert marker_ids_enabled(None) is False
    assert marker_ids_enabled("on") is True
    monkeypatch.setenv("QWEN38_DS41_MARKER_IDS", "on")
    assert marker_ids_enabled("off") is False
    monkeypatch.setenv("QWEN38_DS41_MARKER_IDS", "maybe")
    with pytest.raises(ValueError):
        marker_ids_enabled(None)

    base = ["--checkpoint", "checkpoint", "--cache-root", "cache"]
    assert parser().parse_args(base).marker_ids is None
    assert parser().parse_args(base + ["--marker-ids", "off"]).marker_ids == "off"
    assert parser().parse_args(base + ["--marker-ids", "on"]).marker_ids == "on"
    with pytest.raises(SystemExit):
        parser().parse_args(base + ["--marker-ids", "maybe"])

    assert resolve_marker_ids(Tokenizer()) == (THINK, EOS_ID, DSML_ID)
    with pytest.raises(ValueError):
        resolve_marker_ids(Mismatch())
    assert bind_reply_assembler(Tokenizer(), False) is DS41ReplyAssembler
    bound = bind_reply_assembler(Tokenizer(), True)
    assembler = bound(lambda ids: "", thinking_open=False)
    assert assembler.marker_ids is True
    assert (assembler.think_end_id, assembler.eos_id, assembler.dsml_id) == (THINK, EOS_ID, DSML_ID)


def test_quoted_think_stays_reasoning_until_the_control_id():
    table = {
        **BASE,
        10: "Consider",
        11: ".</",
        12: "think",
        13: ">",
        14: "Answer",
        15: ".",
        16: " Done.",
    }
    quoted = [10, 11, 12, 13, 14, 15]
    assert THINK not in quoted
    on = DS41ReplyAssembler(
        _decode(table), thinking_open=True, marker_ids=True, think_end_id=THINK, eos_id=EOS_ID, dsml_id=DSML_ID
    )
    for token in quoted:
        on.push(token)
    assert on.phase == "reasoning"
    on.push(THINK)
    assert on.phase == "content"
    on.push(16)
    on.finish()
    assert "".join(on.reasoning) == "Consider.</think>Answer."
    assert "".join(on.content) == "Done."

    off, _ = _run(quoted + [THINK, 16], table, thinking=True)
    assert "".join(off.reasoning) == "Consider."
    assert "".join(off.content) == "Answer.</think> Done."


def test_quoted_dsml_stays_text_and_a_real_call_parses():
    table = {**BASE, 70: "<", 71: "｜", 72: "DS", 73: "ML", 74: "｜", 75: " calls>", 76: " note."}
    quoted = [70, 71, 72, 73, 74, 75, 76]
    assert DSML_ID not in quoted
    on = DS41ReplyAssembler(
        _decode(table), thinking_open=False, marker_ids=True, think_end_id=THINK, eos_id=EOS_ID, dsml_id=DSML_ID
    )
    for token in quoted:
        on.push(token)
    assert on.phase == "content"
    assert not on.calls
    for token in _lookup():
        on.push(token)
    on.finish()
    assert "".join(on.content) == "<｜DSML｜ calls> note."
    assert len(on.calls) == 1
    assert on.calls[0]["function"]["name"] == "lookup"
    assert json.loads(on.calls[0]["function"]["arguments"]) == {"query": "value"}
    assert not on.parse_errors
    assert not on.truncated_tool_call


def test_quoted_dsml_without_a_call_is_ordinary_text():
    table = {**BASE, 70: "<", 71: "｜", 72: "DS", 73: "ML", 74: "｜", 75: " calls>", 77: " and then prose."}
    ids = [70, 71, 72, 73, 74, 75, 77]
    text = "<｜DSML｜ calls> and then prose."
    on, on_deltas = _run(ids, table, marker_ids=True)
    off, _ = _run(ids, table, marker_ids=False)
    assert "".join(on.content) == text
    assert "".join(off.content) == text
    assert not on.truncated_tool_call
    assert off.truncated_tool_call
    assert not on.calls and not off.calls
    assert "".join(delta.get("content", "") for delta in on_deltas) == text


def test_ordinary_end_of_sentence_spelling_does_not_close():
    table = {**BASE, 80: "<｜end▁of▁sentence", 81: "｜>"}
    assert table[80] + table[81] == EOS
    spelled = [102, 80, 81, 103]
    on, _ = _run(spelled, table, marker_ids=True)
    off, _ = _run(spelled, table, marker_ids=False)
    # finish() closes either assembler. The spelling stays text, so the token after it is still content.
    assert "".join(on.content) == "Hello" + EOS + " hidden"
    assert "".join(off.content) == "Hello"

    real = [102, EOS_ID, 103]
    on_real, on_deltas = _run(real, table, marker_ids=True)
    off_real, off_deltas = _run(real, table, marker_ids=False)
    assert "".join(on_real.content) == "".join(off_real.content) == "Hello"
    assert on_real._closed and off_real._closed
    assert "hidden" not in "".join(delta.get("content", "") for delta in on_deltas)
    assert _blank_deltas(on_deltas) == _blank_deltas(off_deltas)


def test_utf8_group_spelling_a_marker_is_not_a_control_token():
    def decode(ids):
        if ids == [7]:
            return "\ufffd"
        if ids == [7, 8]:
            return "</think>"
        if ids == [9]:
            return "Answer"
        raise AssertionError(ids)

    def feed(marker_ids):
        kwargs = {"marker_ids": True, "think_end_id": THINK, "eos_id": EOS_ID, "dsml_id": DSML_ID} if marker_ids else {}
        assembler = DS41ReplyAssembler(decode, thinking_open=True, **kwargs)
        deltas = []
        for token in (7, 8, 9):
            deltas.extend(assembler.push(token))
        deltas.extend(assembler.finish())
        return assembler, deltas

    on, _ = feed(True)
    off, _ = feed(False)
    assert on.phase == "reasoning"
    assert "".join(on.reasoning) == "</think>Answer"
    assert not on.content
    assert off.phase == "content"
    assert "".join(off.reasoning) == ""
    assert "".join(off.content) == "Answer"


def test_ordinary_closer_inside_a_parameter_stays_in_the_argument():
    value = "see </｜DSML｜ parameter>still"
    table = {
        **BASE,
        44: value,
        45: ' invoke name="f">',
        46: ' parameter name="a" string="true">',
    }
    ids = [
        30, DSML_ID, 40,
        30, DSML_ID, 45,
        30, DSML_ID, 46, 44, 60, DSML_ID, 61,
        60, DSML_ID, 62,
        60, DSML_ID, 40,
    ]
    on, _ = _run(ids, table, marker_ids=True)
    off, _ = _run(ids, table, marker_ids=False)
    assert len(on.calls) == 1
    assert json.loads(on.calls[0]["function"]["arguments"]) == {"a": value}
    assert not on.parse_errors
    assert not off.calls
    assert off.parse_errors
    assert value in "".join(off.content)


def test_real_opener_recovers_a_later_call():
    table = {**BASE, 90: "nope"}
    ids = [30, DSML_ID, 40, 90] + _lookup()
    on, off = _same(ids, table)
    assert "".join(on.content) == "<｜DSML｜ calls>nope"
    assert len(on.calls) == 1
    assert on.calls[0]["function"]["name"] == "lookup"
    assert not on.parse_errors
    assert not on.truncated_tool_call
    assert len(off.calls) == 1


def test_control_token_replies_match_with_the_switch_off():
    table = {
        **BASE,
        47: "note ｜DSML｜ inside",
        10699: " calls",
        5451: "><",
        32: ">",
        110: "answer STOP hidden",
        128821: "<think>",
    }
    merged = [
        30, DSML_ID, 10699, 5451, DSML_ID, 41,
        30, DSML_ID, 42, 43, 60, DSML_ID, 61,
        60, DSML_ID, 62,
        60, DSML_ID, 10699, 32,
    ]
    quoted_inside = [
        30, DSML_ID, 40,
        30, DSML_ID, 41,
        30, DSML_ID, 42, 47, 60, DSML_ID, 61,
        60, DSML_ID, 62,
        60, DSML_ID, 40,
    ]
    table = {**table, 90: "nope"}
    failed_then_call = [30, DSML_ID, 40, 90, 60, DSML_ID, 40] + _lookup()
    replies = [
        ([100, THINK, 101] + _lookup() + [EOS_ID], {"thinking": True}),
        ([128821, 100, THINK, 101], {"thinking": True}),
        (_lookup(), {}),
        (merged, {}),
        (quoted_inside, {}),
        (failed_then_call, {}),
        ([30, DSML_ID, 40, 90] + _lookup(), {}),
        ([110], {"stops": ("STOP",)}),
        ([102, EOS_ID, 103], {}),
    ]
    for ids, kwargs in replies:
        on, _ = _same(ids, table, **kwargs)
        if kwargs.get("thinking"):
            assert "".join(on.reasoning)
            assert "".join(on.content) == "summary"
    merged_on, _ = _same(merged, table)
    assert merged_on.calls[0]["function"]["name"] == "lookup"
    assert json.loads(merged_on.calls[0]["function"]["arguments"]) == {"query": "value"}
    kept, _ = _same(quoted_inside, table)
    assert json.loads(kept.calls[0]["function"]["arguments"]) == {"query": "note ｜DSML｜ inside"}
