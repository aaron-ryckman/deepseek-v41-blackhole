"""Weights and the stats flag do not change what end_token_rows queues or heats."""

import os

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import make

_TIMING = {"boundary_ms", "reservation_wait_ms", "publication_total_ms"}
_ROW_TRUE = [32, 33, 128, 224, 320, 321]
_ROW_DUP = [32, 32, 128, 224, 320, 321]
_ROW_SELECTED = [1, 2, 3, 4, 5, 6]


def _clear_fid(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_") or key == "QWEN38_DS41_QKPV_NATIVE_N4":
            monkeypatch.delenv(key, raising=False)


def _rows():
    return [[_ROW_TRUE, _ROW_DUP]], [[_ROW_SELECTED, _ROW_SELECTED]]


def _weights():
    # Heavier on a later pick of the same owner. The default queue keeps the first miss.
    first = [0.01, 0.90, 0.30, 0.15, 0.10, 0.04]
    second = [0.04, 0.10, 0.15, 0.30, 0.90, 0.01]
    assert sum(first) == pytest.approx(1.5)
    assert sum(second) == pytest.approx(1.5)
    return [[first, second]]


def _snapshot(pager):
    with pager._condition:
        stats = pager.stats()
        return {
            "queue": [(layer, list(rows)) for layer, rows in pager._queue],
            "heats": [dict(layer) for layer in pager._heats],
            "ages": [dict(layer) for layer in pager._ages],
            "outstanding": set(pager._outstanding),
            "stats": stats,
        }


def _stable(result):
    return {key: value for key, value in result.items() if key not in _TIMING}


def _drive(prompt, weights):
    backend, pager = make()
    pager._writes_held = True
    backend.allow_write.clear()
    try:
        true_rows, selected_rows = _rows()
        pager.begin_token()
        result = pager.end_token_rows(true_rows, selected_rows, prompt=prompt, weights=weights)
        held = _snapshot(pager)
        held["result"] = _stable(result)
        pager._writes_held = False
        with pager._condition:
            pager._condition.notify_all()
        assert backend.write_started.wait(2), "paged writes never started"
        backend.allow_write.set()
        pager.quiesce()
        return held, _snapshot(pager)
    finally:
        backend.allow_write.set()
        pager._writes_held = False
        with pager._condition:
            pager._condition.notify_all()
        if pager._running:
            pager.abort_token(RuntimeError("test cleanup"))
        try:
            pager.close()
        except Exception:
            pager._worker.join(2)


class _UnreadWeights:
    def __bool__(self):
        return True

    def __getitem__(self, key):
        raise AssertionError("weights were read: %r" % (key,))


def test_decode_rows_match_with_and_without_weights(monkeypatch):
    _clear_fid(monkeypatch)
    plain = _drive(prompt=False, weights=None)
    weighted = _drive(prompt=False, weights=_weights())
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    scored = _drive(prompt=False, weights=None)
    assert plain == weighted == scored
    held, drained = plain
    # First miss of each owner, in row and rank order. The heavier duplicate stays out.
    assert held["queue"] == [(0, [(0, 32), (1, 128), (2, 224), (3, 320)])]
    assert held["outstanding"] == {0}
    assert held["heats"][0][32][0] == 3.0  # first row, then twice on the duplicate row
    assert held["heats"][0][33][0] == 1.0  # first row only
    assert held["result"]["background_enqueued"] == 4
    assert drained["queue"] == []
    assert drained["outstanding"] == {0}
    assert drained["stats"]["background_enqueued_total"] == 4
    assert drained["stats"]["loads_completed"] == 4
    assert drained["heats"] == held["heats"]
    assert drained["ages"] == held["ages"]


def test_prompt_rows_ignore_weights(monkeypatch):
    _clear_fid(monkeypatch)
    plain = _drive(prompt=True, weights=None)
    weighted = _drive(prompt=True, weights=_weights())
    unread = _drive(prompt=True, weights=_UnreadWeights())
    assert plain == weighted == unread
    assert plain[0]["queue"], "prompt pass queued nothing to compare"
    assert plain[0]["result"]["background_enqueued"] > 0
