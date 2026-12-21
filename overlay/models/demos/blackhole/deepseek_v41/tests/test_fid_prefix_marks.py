"""Sparse long-range prefix marks. The stride is off unless a test sets it."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.device_engine import DeviceEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags
from models.demos.blackhole.deepseek_v41.tt.session_lcp import (
    PrefixMarks,
    choose_resume,
    mark_budget_bytes,
    note_stride,
    publish_stride_gauges,
    rollback as rollback_kv,
    stride_due,
    stride_tokens,
)
from models.demos.blackhole.deepseek_v41.tt.session_park import (
    _install_marks,
    _snapshot_marks,
    ring_snapshot_bytes,
)

_STRIDE = "QWEN38_DS41_PREFIX_MARK_STRIDE"
_BUDGET = "QWEN38_DS41_PREFIX_MARK_GB"
_LCP = "QWEN38_DS41_SESSION_LCP"
_SLOTS = "QWEN38_DS41_SESSION_SLOTS"
_STATS = "QWEN38_DS41_FID_STATS"
_FIELDS = (
    "prefix_marks_stride_kept",
    "prefix_marks_bytes",
    "session_lcp_stride_resumes",
    "session_lcp_stride_tokens",
    "session_lcp_rollbacks",
    "session_lcp_tokens_kept",
    "session_full_resets",
)


def _zero():
    for name in _FIELDS:
        setattr(COUNTERS, name, 0)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for name in (_STRIDE, _BUDGET, _LCP, _SLOTS, _STATS):
        monkeypatch.delenv(name, raising=False)
    _zero()
    yield
    _zero()


class _Ring:
    """Stand-in for one captured ring. 64 bf16 elements, 128 bytes."""

    def numel(self):
        return 64

    def element_size(self):
        return 2


class _Attention:
    def __init__(self):
        self.config = SimpleNamespace(window_size=128, ring_size=160)
        self.cache = None
        self.copied = None

    def copy_host(self, ring, cache):
        self.copied = ring


class _Drive:
    def __init__(self):
        self.model = SimpleNamespace(blocks=[SimpleNamespace(attention=_Attention())])
        self.next_position = 0
        self.compressed_state = None


class _Phase:
    def __init__(self, keep=0):
        self.prefill_rows = 32
        self.prefill_keep = keep
        self.prefill_retries = False
        self.prefill_read_ahead = False
        self.poisoned = False
        self.last_stats = {}
        self.began = None
        self.ended = False

    def begin_row_prefill(self, position, ring_floor=0):
        self.began = (position, ring_floor)

    def end_row_prefill(self):
        self.ended = True

    def prefill_pass(self, padded, take, position, read=False, ahead=None, encoder=False):
        return 3


def _device(keep=0):
    engine = DeviceEngine.__new__(DeviceEngine)
    engine.vocab_size = 256
    engine.capacity = 262144
    engine.position = 0
    engine.pending = None
    engine.prediction = None
    engine.poisoned = False
    engine.closed = False
    engine._prefix_marks = PrefixMarks()
    engine._stride_resumes = 0
    engine.prefill_log = None
    engine.captures = []
    engine.drive = _Drive()
    engine._prefill_phase = _Phase(keep)

    def capture():
        ring = _Ring()
        engine.captures.append(engine.position)
        return [ring]

    engine.capture_prefix_rings = capture
    return engine


class _Kv:
    """Session engine whose prefill lands in 32-token steps and uses real rollback."""

    def __init__(self):
        self.capacity = 262144
        self.position = 0
        self.pending = None
        self.prediction = None
        self.poisoned = False
        self._prefix_marks = PrefixMarks()
        self._stride_resumes = 0
        self.drive = _Drive()
        self.captures = []

    def _usable(self):
        if self.poisoned:
            raise RuntimeError("poisoned")

    def capture_prefix_rings(self):
        self.captures.append(self.position)
        return [_Ring()]

    def reset(self):
        self.position = 0
        self.pending = None
        self.prediction = None
        self._prefix_marks = PrefixMarks()
        self._stride_resumes = 0
        publish_stride_gauges(self._prefix_marks)

    def prefill(self, token_ids, on_event=None):
        ids = list(token_ids)
        start = 0
        while start < len(ids):
            self.position += len(ids[start : start + 32])
            self.pending = None
            note_stride(self)
            start += 32
        self.prediction = 11

    def decode_next(self):
        # Decode does not take a stride mark. Host compressed rows stop at the prompt.
        self.position += 1
        self.pending = None
        self.prediction = 11
        return 11

    def rollback(self, keep):
        return rollback_kv(self, keep)

    def note_prefix(self, position):
        from models.demos.blackhole.deepseek_v41.tt.session_lcp import note_prefix

        note_prefix(self, position)

    def fidelity_snapshot(self):
        return COUNTERS.as_dict()


class _Spec:
    """The served wrapper. Rollback lands on the base, so the flag does too."""

    def __init__(self, base):
        self.base = base
        self.capacity = base.capacity

    @property
    def poisoned(self):
        return self.base.poisoned

    @poisoned.setter
    def poisoned(self, value):
        self.base.poisoned = value

    @property
    def position(self):
        return self.base.position

    def reset(self):
        self.base.reset()

    def prefill(self, token_ids, on_event=None):
        self.base.prefill(token_ids, on_event=on_event)

    def decode_next(self):
        return self.base.decode_next()

    def rollback(self, keep):
        return self.base.rollback(keep)

    def note_prefix(self, position):
        self.base.note_prefix(position)

    def fidelity_snapshot(self):
        return COUNTERS.as_dict()


def _session(engine):
    return DS41Session(SimpleNamespace(think_end_id=99), engine)


def test_stride_off_hides_the_counters_and_does_not_capture(monkeypatch):
    monkeypatch.setenv(_STATS, "1")
    monkeypatch.setenv(_LCP, "1")
    COUNTERS.prefix_marks_stride_kept = 5
    assert "prefix_marks_stride_kept" not in COUNTERS.as_dict()
    assert "QWEN38_DS41_PREFIX_MARK_STRIDE" not in active_flags()
    engine = _Kv()
    engine.position = 4096
    note_stride(engine)
    assert engine.captures == []
    assert engine._prefix_marks.stride == []
    session = _session(engine)
    session.complete([1] * 400, 1)
    changed = [1] * 400
    changed[10] = 2
    result = session.complete(changed, 1)
    assert result.reset and result.prefix_reused == 0
    assert engine.captures == [400, 400]
    assert engine._prefix_marks.stride == []
    assert "session_lcp_stride_resumes" not in COUNTERS.as_dict()
    assert "prefix_marks_bytes" not in result.fidelity


def test_budget_evicts_the_oldest_stride_mark_and_refuses_one_that_cannot_fit():
    marks = PrefixMarks()
    assert marks.add_stride(4096, rings=[1], nbytes=100, budget=250)
    assert marks.add_stride(8192, rings=[2], nbytes=100, budget=250)
    assert marks.add_stride(12288, rings=[3], nbytes=100, budget=250)
    assert [mark["position"] for mark in marks.stride] == [8192, 12288]
    assert marks.stride_bytes() == 200
    assert marks.add_stride(16384, rings=[9], nbytes=1000, budget=250) is False
    assert [mark["position"] for mark in marks.stride] == [8192, 12288]
    # Prompt-end copies stay on their own list and are not charged.
    for position in range(2, 22, 2):
        marks.add(position, rings=[position])
    assert [mark["position"] for mark in marks.marks] == list(range(6, 22, 2))
    assert marks.stride_bytes() == 200


def test_a_jumped_chunk_stores_the_landing_and_an_odd_position_does_not(monkeypatch):
    monkeypatch.setenv(_STRIDE, "4096")
    monkeypatch.setenv(_LCP, "1")
    engine = _Kv()
    engine.position = 4112
    note_stride(engine)
    assert [mark["position"] for mark in engine._prefix_marks.stride] == [4112]
    engine.position = 4113
    note_stride(engine)
    assert [mark["position"] for mark in engine._prefix_marks.stride] == [4112]
    engine.position = 8000
    note_stride(engine)
    assert [mark["position"] for mark in engine._prefix_marks.stride] == [4112]
    engine.position = 8208
    note_stride(engine)
    assert [mark["position"] for mark in engine._prefix_marks.stride] == [4112, 8208]
    assert stride_due(4112, 4096, 0) == 4112
    assert stride_due(4097, 4096, 0) == 0


def test_stride_spacing_budget_and_mark_cost(monkeypatch):
    assert stride_tokens() == 0
    assert mark_budget_bytes() == 1 << 30
    monkeypatch.setenv(_STRIDE, "4097")
    assert stride_tokens() == 4096
    monkeypatch.setenv(_STRIDE, "nope")
    assert stride_tokens() == 0
    monkeypatch.setenv(_STRIDE, "4096")
    monkeypatch.setenv(_BUDGET, "2")
    assert stride_tokens() == 4096
    assert mark_budget_bytes() == 2 << 30
    flags = active_flags()
    assert flags["QWEN38_DS41_PREFIX_MARK_STRIDE"] == "4096"
    assert flags["QWEN38_DS41_PREFIX_MARK_GB"] == "2"
    monkeypatch.delenv(_BUDGET)
    assert "QWEN38_DS41_PREFIX_MARK_GB" not in active_flags()
    mark = ring_snapshot_bytes(40, 160, 512)
    assert mark == 6_553_600
    assert (1 << 30) // mark == 163
    assert 64 * mark < (1 << 30)
    monkeypatch.setenv(_BUDGET, "0")
    assert mark_budget_bytes() == 1 << 30


def test_early_rewrite_positions_without_a_stride_mark_reset():
    stride = list(range(4096, 200000, 4096))
    assert choose_resume(200001, 6654, 128, 160, stride + [200000]) == (4096, "mark")
    assert choose_resume(200000, 163842, 128, 160, stride) == (163840, "mark")
    assert choose_resume(200000, 187281, 128, 160, stride) == (184320, "mark")
    # The prompt-end copy alone is past the cut, requiring a reset.
    assert choose_resume(200001, 6654, 128, 160, [200000]) == (0, "reset")


def test_rewrite_at_6654_in_a_200k_session_resumes_at_the_stride_below_it(monkeypatch):
    monkeypatch.setenv(_STRIDE, "4096")
    monkeypatch.setenv(_LCP, "1")
    monkeypatch.setenv(_STATS, "1")
    base = _Kv()
    session = _session(_Spec(base))
    prompt = [1] * 200000
    first = session.complete(prompt, 1)
    # A cold session resets and does not count as a full reset.
    assert first.reset and first.prefix_reused == 0
    assert first.fidelity["session_full_resets"] == 0
    assert first.fidelity["prefix_marks_stride_kept"] == 48
    assert first.fidelity["prefix_marks_bytes"] == 48 * 128
    assert first.fidelity["session_lcp_stride_resumes"] == 0
    assert [mark["position"] for mark in base._prefix_marks.stride] == list(range(4096, 200000, 4096))
    assert [mark["position"] for mark in base._prefix_marks.marks] == [200000]
    # 49 captures: 48 stride landings plus the prompt-end copy, which is not charged.
    assert len(base.captures) == 49
    rewritten = list(prompt)
    rewritten[6654] = 2
    second = session.complete(rewritten, 1)
    assert not second.reset
    assert second.prefix_reused == 4096
    assert second.prefill_tokens == 195904
    assert second.fidelity["session_lcp_stride_resumes"] == 1
    assert second.fidelity["session_lcp_stride_tokens"] == 4096
    assert base._stride_resumes == 0


def test_row_prefill_and_wide_prefill_mark_the_landed_position(monkeypatch):
    monkeypatch.setenv(_STRIDE, "32")
    monkeypatch.setenv(_LCP, "1")
    engine = _device()
    engine.prefill([1] * 96)
    assert [mark["position"] for mark in engine._prefix_marks.stride] == [32, 64, 96]
    monkeypatch.setenv(_STRIDE, "64")
    monkeypatch.setenv("QWEN38_DS41_PROMPT_TRACE_ROWS", "64")
    wide = _device(keep=128)
    wide.prefill([1] * 1152)
    # Wide chunks land on 64. The 32-row tail lands 32 past a mark, then 64.
    assert [mark["position"] for mark in wide._prefix_marks.stride] == list(range(64, 1025, 64)) + [1088, 1152]


def test_a_parked_session_keeps_stride_marks_without_applying_the_budget_again(monkeypatch):
    monkeypatch.setenv(_STRIDE, "4096")
    marks = PrefixMarks()
    marks.add(200000, rings=[7])
    live = [1]
    marks.stride = [
        {"position": 4096, "rings": live, "nbytes": 100},
        {"position": 8192, "rings": [2], "nbytes": 100},
    ]
    saved = _snapshot_marks(marks)
    live.append(9)
    assert saved["stride"][0]["rings"] == [1]
    assert [mark["position"] for mark in saved["stride"]] == [4096, 8192]
    monkeypatch.setattr(
        "models.demos.blackhole.deepseek_v41.tt.session_lcp.mark_budget_bytes",
        lambda: 50,
    )
    engine = SimpleNamespace()
    _install_marks(engine, saved)
    assert [mark["position"] for mark in engine._prefix_marks.stride] == [4096, 8192]
    assert engine._prefix_marks.stride_bytes() == 200
    assert engine._prefix_marks.rings_for(200000) == [7]
    assert COUNTERS.prefix_marks_stride_kept == 2
    assert COUNTERS.prefix_marks_bytes == 200
    plain = SimpleNamespace()
    _install_marks(plain, {"limit": 8, "marks": [{"position": 4, "rings": [1]}]})
    assert plain._prefix_marks.positions() == [4]
    assert plain._prefix_marks.stride == []
