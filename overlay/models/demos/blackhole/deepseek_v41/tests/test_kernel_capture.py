"""The capture log records the kernel path independently of request counters."""

import json


def _events(text):
    found = []
    for line in text.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            body = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(body, dict) and body.get("event") == "kernel_capture":
            found.append(body)
    return found


def test_notes_outside_a_capture_print_nothing(capsys):
    from models.demos.blackhole.deepseek_v41.tt import kernel_capture

    kernel_capture.note_engram(1, "fused")
    kernel_capture.record_topk(2, True)
    kernel_capture.bind_layer(3)
    kernel_capture.note_post("pages")
    assert kernel_capture.finish() is None
    assert _events(capsys.readouterr().out) == []


def test_one_capture_is_one_line_and_the_next_does_not_keep_it(monkeypatch, capsys):
    from models.demos.blackhole.deepseek_v41.tt import kernel_capture

    monkeypatch.setenv("QWEN38_DS41_TOPK_ROW_STRIPES", "1")
    kernel_capture.begin(rows=5, prefill=False, dense=False, kind="full", index=1)
    kernel_capture.note_engram(1, "fused")
    kernel_capture.note_engram(14, "chain")
    kernel_capture.record_topk(2, True)
    kernel_capture.bind_layer(2)
    kernel_capture.note_post("pages")
    kernel_capture.note_post("pages")
    kernel_capture.bind_layer(4)
    kernel_capture.note_post("pages")
    kernel_capture.note_post("rows")
    first = kernel_capture.finish()
    assert first["event"] == "kernel_capture"
    assert first["rows"] == 5
    assert first["prefill"] is False
    assert first["dense"] is False
    assert first["kind"] == "full"
    assert first["index"] == 1
    assert first["engram"] == {"1": "fused", "14": "chain"}
    assert first["topk"] == {"2": "stripes"}
    assert first["post"] == {"2": ["pages"], "4": ["pages", "rows"]}
    assert kernel_capture.finish() is None
    kernel_capture.begin(rows=9, prefill=True, dense=True, kind="encoder", index=None)
    second = kernel_capture.finish()
    assert second["engram"] == {}
    assert second["index"] is None
    assert second["prefill"] is True
    lines = _events(capsys.readouterr().out)
    assert lines == [first, second]


def test_record_topk_names_off_fallback_and_stripes(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import kernel_capture

    monkeypatch.delenv("QWEN38_DS41_TOPK_ROW_STRIPES", raising=False)
    kernel_capture.begin(rows=5, prefill=False, dense=False, kind="full", index=0)
    kernel_capture.record_topk(2, False)
    monkeypatch.setenv("QWEN38_DS41_TOPK_ROW_STRIPES", "1")
    kernel_capture.record_topk(8, False)
    kernel_capture.record_topk(14, True)
    body = kernel_capture.finish()
    assert body["topk"] == {"2": "off", "8": "today", "14": "stripes"}
