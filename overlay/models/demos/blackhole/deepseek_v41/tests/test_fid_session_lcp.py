"""Longest-common-prefix session resume. The switch is off unless a test sets it."""

import os
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS
from models.demos.blackhole.deepseek_v41.tt.session_lcp import (
    PrefixMarks,
    align_keep,
    choose_resume,
    common_prefix_len,
    ring_drop_limit,
    trim_host_compressed,
)

_SWITCH = "QWEN38_DS41_SESSION_LCP"


def _zero_lcp():
    for name in ("session_lcp_rollbacks", "session_lcp_tokens_kept", "session_full_resets"):
        setattr(COUNTERS, name, 0)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.delenv(_SWITCH, raising=False)
    monkeypatch.delenv("QWEN38_DS41_FID_STATS", raising=False)
    _zero_lcp()
    yield
    _zero_lcp()


def _session(engine):
    return DS41Session(SimpleNamespace(think_end_id=99), engine)


def test_ring_drop_limit_follows_the_slot_walk():
    # A ring the size of the window can drop the token it is about to overwrite.
    assert ring_drop_limit(4, 4) == 1
    assert ring_drop_limit(128, 128) == 1
    # Served MTP ring: 160 rows, 128-token window.
    assert ring_drop_limit(128, 160) == 33
    assert ring_drop_limit(128, 0) == 0


def test_choose_resume_uses_the_ring_then_a_mark_then_reset():
    # A ring the size of the window can drop one token. Two is a reset
    # unless a prompt mark covers the even position under the cut.
    assert choose_resume(200, 199, 128, 128, ()) == (0, "reset")
    assert choose_resume(200, 199, 128, 128, (198,)) == (198, "mark")
    assert choose_resume(200, 200, 128, 128, ()) == (200, "ring")
    assert choose_resume(201, 200, 128, 128, ()) == (200, "ring")
    # Served MTP ring (160) covers the even step down from 199.
    assert choose_resume(200, 199, 128, 160, ()) == (198, "ring")
    assert choose_resume(200, 50, 128, 128, (10, 40, 80)) == (40, "mark")
    assert choose_resume(200, 50, 128, 128, ()) == (0, "reset")
    assert choose_resume(10, 10, 128, 160, ()) == (10, "ring")
    assert align_keep(7) == 6
    assert common_prefix_len([1, 2, 3], [1, 2, 9]) == 2


def test_prefix_marks_keep_the_newest_eight_and_replace_a_position():
    marks = PrefixMarks(limit=8)
    for position in range(2, 22, 2):
        marks.add(position, rings=[position])
    assert marks.positions() == list(range(6, 22, 2))
    marks.add(10, rings=["new"])
    assert marks.rings_for(10) == ["new"]
    assert marks.positions().count(10) == 1


def test_trim_host_compressed_hides_rows_at_an_even_cut_and_leaves_a_short_host():
    cache = SimpleNamespace(length=10, view=lambda: "rows")
    owner = SimpleNamespace(key_store=cache, keys="old")
    state = SimpleNamespace(
        args=SimpleNamespace(compress_ratios=(2,)),
        next_positions={0: 20},
        kv={0: cache},
        indexers={0: owner},
        compressors={0: SimpleNamespace(next_position=20)},
        source_positions={0: 19},
        index_positions={0: 19},
        candidate_position=19,
    )
    # The owner and the kv row share one cache object, as a real layer's store does.
    state.indexers[0].key_store = state.kv[0]
    assert trim_host_compressed(state, 8)
    assert state.kv[0].length == 4
    assert state.next_positions[0] == 8
    assert state.compressors[0].next_position == 8
    assert state.source_positions[0] == 7
    assert state.index_positions[0] == 7
    assert state.candidate_position == 7
    behind = SimpleNamespace(args=SimpleNamespace(compress_ratios=(2,)), next_positions={0: 4})
    assert trim_host_compressed(behind, 8) is False
    assert behind.next_positions[0] == 4


def test_switch_off_is_a_full_reset_and_does_not_roll_back():
    engine = StubEngine((11, 12), capacity=32)
    calls = []
    engine.rollback = lambda keep: calls.append(keep)
    session = _session(engine)
    session.complete([1], 1)
    result = session.complete([2], 1)
    assert result.reset and result.prefix_reused == 0
    assert result.token_ids == [11]
    assert calls == []
    assert "session_lcp_rollbacks" not in COUNTERS.as_dict()
    assert COUNTERS.session_lcp_rollbacks == 0


def test_extension_does_not_roll_back(monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")
    engine = StubEngine((11, 12, 13), capacity=32)
    calls = []
    real = engine.rollback

    def spy(keep):
        calls.append(keep)
        return real(keep)

    engine.rollback = spy
    session = _session(engine)
    assert session.complete([1, 2], 2).token_ids == [11, 12]
    result = session.complete([1, 2, 11, 12, 3], 1)
    assert result.prefix_reused == 4 and not result.reset
    assert result.token_ids == [13]
    assert engine.prefill_calls == [[1, 2], [3]]
    assert calls == []
    assert COUNTERS.session_lcp_rollbacks == 0


def test_mid_divergence_keeps_the_prefix_and_prefills_the_tail(monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")
    session = _session(StubEngine((11, 12, 13), capacity=32))
    session.complete([1, 2, 3, 4], 1)
    result = session.complete([1, 2, 9], 1)
    assert not result.reset
    assert result.prefix_reused == 2
    assert result.prefill_tokens == 1
    assert session.engine.prefill_calls[-1] == [9]
    assert session.committed[:2] == [1, 2]
    assert COUNTERS.session_lcp_rollbacks == 1
    assert COUNTERS.session_lcp_tokens_kept == 2
    assert COUNTERS.session_full_resets == 0


def test_tail_matches_a_fresh_prefill_of_the_same_tokens(monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")

    class Causal:
        def __init__(self):
            self.tokens = []
            self.capacity = 64
            self.poisoned = False

        def reset(self):
            self.tokens = []

        def prefill(self, token_ids, on_event=None):
            self.tokens.extend(int(token) for token in token_ids)

        def decode_next(self):
            token = (sum(self.tokens) + 7) % 97 + 1
            self.tokens.append(token)
            return token

        def rollback(self, keep):
            keep = int(keep)
            if keep < 0 or keep > len(self.tokens):
                return 0
            self.tokens = self.tokens[:keep]
            return keep

    resumed = _session(Causal())
    resumed.complete([1, 2, 3, 4], 2)
    diverged = resumed.complete([1, 2, 3, 8], 2)
    fresh = _session(Causal())
    direct = fresh.complete([1, 2, 3, 8], 2)
    assert diverged.token_ids == direct.token_ids
    assert diverged.prefix_reused == 3
    assert diverged.prefill_tokens == 1
    assert not diverged.reset


class _Even(StubEngine):
    """A fake that can only resume on an even token, like the ratio-2 compressor."""

    def rollback(self, keep):
        return super().rollback(int(keep) - (int(keep) % 2))


def test_even_boundary_prefills_the_common_token_below_the_cut(monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")
    session = _session(_Even((11, 12), capacity=32))
    session.complete([1, 2, 3, 4], 1)
    result = session.complete([1, 2, 3, 9], 1)
    assert result.prefix_reused == 2
    assert result.prefill_tokens == 2
    assert session.engine.prefill_calls[-1] == [3, 9]
    assert not result.reset


def test_rollback_zero_counts_a_full_reset_and_a_cold_start_does_not(monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    engine = StubEngine((11, 12), capacity=32)
    engine.rollback = lambda keep: 0
    engine.fidelity_snapshot = COUNTERS.as_dict
    session = _session(engine)
    first = session.complete([1, 2], 1)
    assert first.reset
    assert first.fidelity["session_full_resets"] == 0
    second = session.complete([9], 1)
    assert second.reset and second.prefix_reused == 0
    assert second.prefill_tokens == 1
    assert second.fidelity["session_lcp_rollbacks"] == 0
    assert second.fidelity["session_full_resets"] == 1
    assert second.fidelity["flags"][_SWITCH] == "1"


def test_empty_suffix_reprefill_matches_a_fresh_prefix(monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")

    class Causal:
        def __init__(self):
            self.tokens = []
            self.capacity = 64
            self.poisoned = False

        def reset(self):
            self.tokens = []

        def prefill(self, token_ids, on_event=None):
            self.tokens.extend(int(token) for token in token_ids)

        def decode_next(self):
            token = (sum(self.tokens) + 3) % 50 + 1
            self.tokens.append(token)
            return token

        def rollback(self, keep):
            keep = int(keep)
            if keep < 0 or keep > len(self.tokens):
                return 0
            self.tokens = self.tokens[:keep]
            return keep

    resumed = _session(Causal())
    resumed.complete([4, 5, 6, 7], 2)
    # The client dropped the generated tail. The cut token is prefilled again.
    shortened = resumed.complete([4, 5, 6, 7], 1)
    fresh = _session(Causal())
    direct = fresh.complete([4, 5, 6, 7], 1)
    assert shortened.token_ids == direct.token_ids
    assert shortened.prefill_tokens == 1
    assert not shortened.reset
