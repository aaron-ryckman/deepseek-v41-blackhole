# SPDX-License-Identifier: Apache-2.0
"""Incremental DeepSeek V4.1 reply decoding for the shared chat HTTP layer."""

import json
import os
import re
import secrets
from typing import Any

from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_protocol import Qwen38ReplyAssembler

from ..tt.fidelity import dsml_repair_enabled, note_dsml_repairs

CALLS_START = "<｜DSML｜ calls>"
CALLS_END = "</｜DSML｜ calls>"
EOS = "<｜end▁of▁sentence｜>"
DSML = "｜DSML｜"
THINK_END = "</think>"
THINK_START = "<think>"
_MARKER_ENV = "QWEN38_DS41_MARKER_IDS"
_INVOKE = re.compile(r'<｜DSML｜ invoke name="([^"]+)">([\s\S]*?)</｜DSML｜ invoke>')
_PARAMETER = re.compile(r'<｜DSML｜ parameter name="([^"]+)" string="(true|false)">([\s\S]*?)</｜DSML｜ parameter>')

# The calls grammar wraps the control token: "<" + ｜DSML｜ + " calls>", and the closer adds "/".
if CALLS_START[1 : 1 + len(DSML)] != DSML or CALLS_END[2 : 2 + len(DSML)] != DSML:
    raise RuntimeError("DSML control token is not where the calls grammar says")

# A proper parameter close. The marker sits at index 2, after "</".
_PROPER_CLOSE = f"</{DSML} parameter>"
if _PROPER_CLOSE[2 : 2 + len(DSML)] != DSML:
    raise RuntimeError("repaired parameter close does not hold the DSML marker")
_INVOKE_REGION = re.compile(
    rf'<{re.escape(DSML)} invoke name="[^"]+">[\s\S]*?</{re.escape(DSML)} invoke>'
)
# A broken close counts only when the next structural tag shows it was meant to
# end the parameter. A well-formed "</｜DSML｜ parameter>" does not match: it has
# the marker and the ">".
_BROKEN_CLOSE = re.compile(
    rf"(?P<close>"
    rf"</parameter>"
    rf"|</parameter(?!>)"
    rf"|</ parameter>"
    rf"|</ parameter(?!>)"
    rf"|</{re.escape(DSML)} parameter(?!>)"
    rf")"
    rf"(?:\s*)"
    rf"(?=<{re.escape(DSML)} parameter |</{re.escape(DSML)} invoke>)"
)
# The value ate a marker fragment that is missing its ">", and the real close
# follows. The fragment (and whitespace that is only the gap) is removed.
_DANGLING_CLOSE = re.compile(
    rf"</{re.escape(DSML)} parameter(?!>)"
    rf"\s*"
    rf"(?=</{re.escape(DSML)} parameter>)"
)


def repair_dsml_block(block, spans=()):
    """Rewrite mis-closed parameter tags inside invoke markup.

    Returns ``(block, spans, repaired_calls)``. The switch defaults off, and
    then this is the identity: the same block, the same spans, and a zero
    count. A well-formed block is also the identity. Edits stay inside an
    invoke, so prose in the calls block is left alone. ``spans`` are the
    control-token offsets ``parse_marked_calls`` uses; a rewritten close that
    adds the marker gets a span so that parse treats it as the control token.
    This does not modify the reply buffer. The caller parses the returned text.
    """
    if not dsml_repair_enabled() or not block:
        return block, spans, 0
    regions = list(_INVOKE_REGION.finditer(block))
    edits = []
    for match in _DANGLING_CLOSE.finditer(block):
        edits.append((match.start(), match.end(), "", False))
    for match in _BROKEN_CLOSE.finditer(block):
        edits.append((match.start("close"), match.end("close"), _PROPER_CLOSE, True))
    edits.sort()
    kept = []
    covered = -1
    for start, end, replacement, synthetic in edits:
        if start < covered or end > len(block) or start < 0:
            continue
        if not any(region.start() <= start and end <= region.end() for region in regions):
            continue
        kept.append((start, end, replacement, synthetic))
        covered = end
    if not kept:
        return block, spans, 0
    new_block, new_spans = _apply_dsml_edits(block, spans, kept)
    return new_block, new_spans, _count_repaired_calls(block, kept)


def _count_repaired_calls(block, edits):
    count = 0
    for region in _INVOKE_REGION.finditer(block):
        if any(region.start() <= start and end <= region.end() for start, end, _replacement, _synthetic in edits):
            count += 1
    return count


def _apply_dsml_edits(block, spans, edits):
    """Apply non-overlapping edits and shift control-token spans to match.

    A span that sat inside a deleted fragment is dropped. A rewritten close
    records a span over the marker it inserted, at index 2 of the proper close.
    """
    spans = sorted(spans)
    parts = []
    new_spans = []
    cursor = 0
    out_len = 0
    span_i = 0
    for start, end, replacement, synthetic in edits:
        while span_i < len(spans) and spans[span_i][1] <= start:
            left, right = spans[span_i]
            if left >= cursor:
                new_spans.append((out_len + (left - cursor), out_len + (right - cursor)))
            span_i += 1
        parts.append(block[cursor:start])
        out_len += start - cursor
        while span_i < len(spans) and spans[span_i][0] < end:
            span_i += 1
        parts.append(replacement)
        if synthetic:
            new_spans.append((out_len + 2, out_len + 2 + len(DSML)))
        out_len += len(replacement)
        cursor = end
    while span_i < len(spans):
        left, right = spans[span_i]
        if left >= cursor:
            new_spans.append((out_len + (left - cursor), out_len + (right - cursor)))
        span_i += 1
    parts.append(block[cursor:])
    new_spans.sort()
    return "".join(parts), new_spans


def later_valid_calls(body: str, rest: str) -> tuple[str, list[dict[str, Any]], str] | None:
    """A later calls block inside a span that failed to parse, if one validates.

    ``body`` is the text between the opener that failed and the first closer.
    That closer may belong to the later block, so the search keeps it and
    ``rest`` in the tail. The text before the later opener does not include
    the failed opener. Nothing is returned unless the later block validates,
    so a span with no recoverable call stays on the caller's failure path.
    """
    start = 0
    while True:
        later = body.find(CALLS_START, start)
        if later < 0:
            return None
        tail = body[later + len(CALLS_START) :] + CALLS_END + rest
        end = tail.find(CALLS_END)
        try:
            calls = parse_dsml_calls(tail[:end])
        except (ValueError, TypeError, RecursionError):
            start = later + len(CALLS_START)
            continue
        return body[:later], calls, tail[end + len(CALLS_END) :]


def marker_ids_enabled(value=None):
    """Explicit on/off, else QWEN38_DS41_MARKER_IDS, else on.

    An explicit value wins over the environment. The card container forwards
    QWEN38_ variables only, so there is no DS41_ alias.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        value = os.environ.get(_MARKER_ENV)
    if value is None:
        return True
    if not isinstance(value, str):
        raise ValueError("marker ids must be on or off")
    value = value.strip().lower()
    if value == "":
        return True
    if value in ("on", "off"):
        return value == "on"
    raise ValueError("marker ids must be on or off")


def resolve_marker_ids(tokenizer):
    """Control-token ids from the tokenizer, each checked against its own text.

    ``<think>`` is a control token and is not a phase marker. A real one and a
    quoted one both stay text with string matching.
    """

    def exact(token):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if type(token_id) is not int:
            raise ValueError(f"missing control token {token!r}")
        text = tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if text != token:
            raise ValueError(f"control token {token!r} decodes as {text!r}")
        return token_id

    think_end = exact(THINK_END)
    exact(THINK_START)
    dsml = exact(DSML)
    eos = exact(EOS)
    if eos != getattr(tokenizer, "eos_token_id", eos):
        raise ValueError("end-of-sentence id disagrees with eos_token_id")
    return think_end, eos, dsml


def _patterns(dsml):
    invoke = re.compile(rf'<{re.escape(dsml)} invoke name="([^"]+)">([\s\S]*?)</{re.escape(dsml)} invoke>')
    parameter = re.compile(
        rf'<{re.escape(dsml)} parameter name="([^"]+)" string="(true|false)">([\s\S]*?)</{re.escape(dsml)} parameter>'
    )
    return invoke, parameter


def _stand_in(text):
    """A same-length stand-in for the DSML control token, absent from ``text``."""
    for point in range(0xE000, 0xF8FE):
        sentinel = chr(point) + "DSML" + chr(point + 1)
        if sentinel not in text:
            return sentinel
    raise ValueError("no stand-in left for a DSML control tag")


def _rewrite(text, spans, sentinel):
    parts = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        parts.append(sentinel)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def parse_marked_calls(block, spans):
    """Parse ``block``, treating only ``spans`` as the DSML control token.

    Each span is one decoded control token. The stand-in is the same length, so
    a match offset is an offset into ``block`` and argument text is read from
    there. Ordinary spellings of the tag stay argument text.
    """
    repaired = 0
    if dsml_repair_enabled():
        block, spans, repaired = repair_dsml_block(block, spans)
    sentinel = _stand_in(block)
    rewritten = _rewrite(block, spans, sentinel)
    invoke, parameter_re = _patterns(sentinel)
    calls = []
    cursor = 0
    for match in invoke.finditer(rewritten):
        if rewritten[cursor : match.start()].strip():
            raise ValueError("Invalid DSML invoke markup")
        arguments = {}
        body = rewritten[match.start(2) : match.end(2)]
        origin = match.start(2)
        end = 0
        for parameter in parameter_re.finditer(body):
            if body[end : parameter.start()].strip() or parameter[1] in arguments:
                raise ValueError("Invalid or duplicate DSML parameter")
            value = block[origin + parameter.start(3) : origin + parameter.end(3)]
            arguments[parameter[1]] = value if parameter[2] == "true" else json.loads(value)
            end = parameter.end()
        if body[end:].strip():
            raise ValueError("Invalid DSML parameter markup")
        calls.append(
            {"type": "function", "function": {"name": match[1], "arguments": json.dumps(arguments, ensure_ascii=False)}}
        )
        cursor = match.end()
    if rewritten[cursor:].strip() or not calls:
        raise ValueError("Invalid or empty DSML calls block")
    if repaired:
        note_dsml_repairs(repaired)
    return calls


def parse_dsml_calls(block: str) -> list[dict[str, Any]]:
    """Parse the checkpoint's spaced DSML tags without XML entity conversion.

    Strings are literal; other parameter values are JSON. Reject unconsumed
    markup and duplicate arguments rather than silently manufacturing a call.
    """
    repaired = 0
    if dsml_repair_enabled():
        block, _spans, repaired = repair_dsml_block(block)
    calls = []
    cursor = 0
    for match in _INVOKE.finditer(block):
        if block[cursor : match.start()].strip():
            raise ValueError("Invalid DSML invoke markup")
        arguments = {}
        body = match[2]
        end = 0
        for parameter in _PARAMETER.finditer(body):
            if body[end : parameter.start()].strip() or parameter[1] in arguments:
                raise ValueError("Invalid or duplicate DSML parameter")
            arguments[parameter[1]] = parameter[3] if parameter[2] == "true" else json.loads(parameter[3])
            end = parameter.end()
        if body[end:].strip():
            raise ValueError("Invalid DSML parameter markup")
        calls.append(
            {"type": "function", "function": {"name": match[1], "arguments": json.dumps(arguments, ensure_ascii=False)}}
        )
        cursor = match.end()
    if block[cursor:].strip() or not calls:
        raise ValueError("Invalid or empty DSML calls block")
    if repaired:
        note_dsml_repairs(repaired)
    return calls


class DS41ReplyAssembler(Qwen38ReplyAssembler):
    """Qwen reply interface with textual, token-boundary-independent DSML tags.

    A complete calls block is validated before emitting its OpenAI delta. This
    preserves malformed/truncated output as ordinary content without emitting
    irreversible partial function calls. An opener whose block does not parse
    is content, and a later block in that span that does validate is the tool
    call. Normal text streams immediately except for a suffix that might begin
    a delimiter; a block that might still validate is held until its closer.

    With marker ids, a phase change is the control token that produces the
    marker: reasoning ends on the ``</think>`` id, a calls block opens only
    when the calls grammar's ``｜DSML｜`` is the control token, and the reply
    closes on the end-of-sentence id. Ordinary-token spellings of those strings
    stay text. The decoded text is unchanged; the ids ride along with it.
    """

    def __init__(
        self, decode, *, thinking_open, stop_strings=(), tools=(), marker_ids=False, think_end_id=None, eos_id=None, dsml_id=None
    ):
        super().__init__(decode, thinking_open=thinking_open, stop_strings=stop_strings, tools=tools)
        self._buffer = ""
        self._closed = False
        # Direct construction defaults to matching strings. The server passes
        # the resolved switch and the tokenizer's IDs.
        if marker_ids is not True and marker_ids is not False:
            raise ValueError("marker ids must be on or off")
        self.marker_ids = marker_ids
        self._segments = []
        self._segment_chars = 0
        if marker_ids:
            if type(think_end_id) is not int or type(eos_id) is not int or type(dsml_id) is not int:
                raise ValueError("marker ids need the control token ids")
            self.think_end_id = think_end_id
            self.eos_id = eos_id
            self.dsml_id = dsml_id

    def _accept_calls(self, calls: list[dict[str, Any]]) -> dict[str, Any]:
        """One tool-call delta for a block that has already validated."""
        for call in calls:
            call.update(index=len(self.calls), id=f"call_{secrets.token_hex(6)}")
            self.calls.append(call)
        return {"tool_calls": calls}

    def _append(self, text, ids):
        if not text:
            return
        self._buffer += text
        if not self.marker_ids:
            return
        token = ids[0] if len(ids) == 1 else tuple(ids)
        self._segments.append((token, text))
        self._segment_chars += len(text)
        self._synced()

    def _drop(self, count):
        if count < 0 or count > len(self._buffer):
            raise RuntimeError("reply buffer drop is out of range")
        if count == 0:
            return
        self._buffer = self._buffer[count:]
        if not self.marker_ids:
            return
        while count and self._segments:
            token, text = self._segments[0]
            if len(text) <= count:
                count -= len(text)
                self._segment_chars -= len(text)
                del self._segments[0]
            else:
                # A cut through a token is no longer that control token.
                self._segment_chars -= count
                self._segments[0] = (None, text[count:])
                count = 0
        if count:
            raise RuntimeError("reply marker segments fell behind the buffer")
        self._synced()

    def _keep_tail(self, tail):
        drop = len(self._buffer) - len(tail)
        if self._buffer[drop:] != tail:
            raise RuntimeError("reply tail is not a suffix")
        self._drop(drop)

    def _synced(self):
        if self._segment_chars != len(self._buffer):
            raise RuntimeError("reply marker segments do not match the buffer")

    def _is_control(self, start, length, token_id):
        pos = 0
        for token, text in self._segments:
            end = pos + len(text)
            if start < end:
                return token == token_id and pos == start and len(text) == length
            pos = end
        return False

    def _marker_ok(self, index, marker):
        if marker == THINK_END:
            return self._is_control(index, len(marker), self.think_end_id)
        if marker == EOS:
            return self._is_control(index, len(marker), self.eos_id)
        if marker == CALLS_START:
            return self._is_control(index + 1, len(DSML), self.dsml_id)
        if marker == CALLS_END:
            return self._is_control(index + 2, len(DSML), self.dsml_id)
        return False

    def _find_marker(self, marker, start=0):
        if not self.marker_ids:
            return self._buffer.find(marker, start)
        while True:
            index = self._buffer.find(marker, start)
            if index < 0:
                return -1
            if self._marker_ok(index, marker):
                return index
            start = index + 1

    def _control_spans(self, start, end):
        pos = 0
        found = []
        for token, text in self._segments:
            seg_end = pos + len(text)
            if pos >= end:
                break
            if token == self.dsml_id and text == DSML and pos >= start and seg_end <= end:
                found.append((pos, seg_end))
            pos = seg_end
        return found

    def _parse_range(self, start, end):
        block = self._buffer[start:end]
        spans = [(left - start, right - start) for left, right in self._control_spans(start, end)]
        return parse_marked_calls(block, spans)

    def _recover(self, closer_at):
        """A later real calls block in a span whose first real opener did not parse.

        The closer at ``closer_at`` may belong to that later block, as in
        ``later_valid_calls``. An opener counts only when its DSML is the
        control token.
        """
        body = self._buffer[:closer_at]
        start = 0
        while True:
            later = body.find(CALLS_START, start)
            if later < 0:
                return None
            if not self._marker_ok(later, CALLS_START):
                start = later + 1
                continue
            origin = later + len(CALLS_START)
            tail = self._buffer[origin:]
            end = -1
            scan = 0
            while True:
                found = tail.find(CALLS_END, scan)
                if found < 0:
                    break
                if self._marker_ok(origin + found, CALLS_END):
                    end = found
                    break
                scan = found + 1
            if end < 0:
                start = later + len(CALLS_START)
                continue
            try:
                calls = self._parse_range(origin, origin + end)
            except (ValueError, TypeError, RecursionError):
                start = later + len(CALLS_START)
                continue
            return body[:later], calls, tail[end + len(CALLS_END) :]

    def push(self, token_id: int) -> list[dict[str, Any]]:
        if self.stop_hit or self._closed:
            return []
        self.tokens += 1
        self.pending_ids.append(token_id)
        text = self.decode(self.pending_ids)
        if self.phase == "reasoning" and text not in (THINK_END, EOS):
            self.reasoning_tokens += 1
        if text.endswith("�"):
            return []
        ids = self.pending_ids
        self.pending_ids = []
        self._append(text, ids)
        return self._drain()

    def _drain(self, final=False):
        deltas = []
        while self._buffer:
            if self.phase == "tool":
                end = self._find_marker(CALLS_END)
                if end < 0:
                    if final:
                        self.truncated_tool_call = True
                        self.phase = "content"
                        deltas += self._text(CALLS_START + self._buffer)
                        self._drop(len(self._buffer))
                    break
                body, rest = self._buffer[:end], self._buffer[end + len(CALLS_END) :]
                try:
                    calls = self._parse_range(0, end) if self.marker_ids else parse_dsml_calls(body)
                except (ValueError, TypeError, RecursionError) as error:
                    recovered = self._recover(end) if self.marker_ids else later_valid_calls(body, rest)
                    if recovered is None:
                        self.phase = "content"
                        self._keep_tail(rest)
                        self.parse_errors.append(str(error))
                        deltas += self._text(CALLS_START + body + CALLS_END)
                    else:
                        prefix, calls, after = recovered
                        self.phase = "content"
                        deltas += self._text(CALLS_START + prefix)
                        if not self.stop_hit:
                            deltas += self._flush()
                        if self.stop_hit:
                            self._drop(len(self._buffer))
                        else:
                            self._keep_tail(after)
                            deltas.append(self._accept_calls(calls))
                else:
                    self.phase = "content"
                    self._keep_tail(rest)
                    deltas.append(self._accept_calls(calls))
                continue
            markers = [EOS, THINK_END] if self.phase == "reasoning" else [EOS, CALLS_START]
            hits = [(self._find_marker(marker), marker) for marker in markers]
            hits = [(index, marker) for index, marker in hits if index >= 0]
            if hits:
                index, marker = min(hits)
                deltas += self._text(self._buffer[:index])
                if self.stop_hit:
                    self._drop(len(self._buffer))
                    break
                self._drop(index + len(marker))
                if marker == EOS:
                    deltas += self._flush()
                    self._drop(len(self._buffer))
                    self._closed = True
                    break
                deltas += self._enter("content" if marker == THINK_END else "tool")
                continue
            hold = 0
            if not final:
                for marker in markers:
                    for length in range(1, min(len(marker), len(self._buffer) + 1)):
                        if self._buffer.endswith(marker[:length]):
                            hold = max(hold, length)
            cut = len(self._buffer) - hold
            deltas += self._text(self._buffer[:cut])
            self._drop(cut)
            break
        return deltas

    def finish(self):
        if self.stop_hit:
            return []
        if self.pending_ids:
            self._append(self.decode(self.pending_ids), self.pending_ids)
            self.pending_ids = []
        deltas = self._drain(final=True) + self._flush()
        self._closed = True
        return deltas


def bind_reply_assembler(tokenizer, enabled):
    """The reply class, or a constructor bound to this tokenizer's control ids."""
    if not enabled:
        return DS41ReplyAssembler
    think_end, eos, dsml = resolve_marker_ids(tokenizer)

    def assembler(decode, *, thinking_open, stop_strings=(), tools=()):
        return DS41ReplyAssembler(
            decode,
            thinking_open=thinking_open,
            stop_strings=stop_strings,
            tools=tools,
            marker_ids=True,
            think_end_id=think_end,
            eos_id=eos,
            dsml_id=dsml,
        )

    return assembler
