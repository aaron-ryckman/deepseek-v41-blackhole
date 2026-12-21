"""Parked sessions. The switch is off unless a test sets QWEN38_DS41_SESSION_SLOTS."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tt import session_park
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags
from models.demos.blackhole.deepseek_v41.tt.session_park import (
    SessionPark,
    _prepare_pull_holders,
    capture_device,
    enabled,
    install_compressed,
    park_cap_bytes,
    park_min,
    refresh_compressed_host,
    restore_device,
    slots,
    snapshot_compressed,
)

_SLOTS = "QWEN38_DS41_SESSION_SLOTS"
_MIN = "QWEN38_DS41_SESSION_PARK_MIN"
_CAP = "QWEN38_DS41_SESSION_PARK_GB"
_LCP = "QWEN38_DS41_SESSION_LCP"
_STATS = "QWEN38_DS41_FID_STATS"
_PARK_NAMES = ("session_parks", "session_restores", "session_restore_tokens", "session_park_bytes")
_LCP_NAMES = ("session_lcp_rollbacks", "session_lcp_tokens_kept", "session_full_resets")


def _zero():
    for name in _PARK_NAMES + _LCP_NAMES:
        setattr(COUNTERS, name, 0)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for name in (_SLOTS, _MIN, _CAP, _LCP, _STATS):
        monkeypatch.delenv(name, raising=False)
    _zero()
    yield
    _zero()


def _session(engine):
    return DS41Session(SimpleNamespace(think_end_id=99), engine)


class Talk:
    """Token list and a parallel KV list. Capture copies both; restore puts them back."""

    def __init__(self, script):
        self.script = list(script)
        self.capacity = 256
        self.poisoned = False
        self.tokens = []
        self.kv = []
        self.order = []
        self.trace = self
        self.nbytes = 40
        self.restored = None
        self.notes = []

    def drain_inflight(self):
        self.order.append("drain")

    def reset(self):
        self.order.append("reset")
        self.tokens = []
        self.kv = []

    def capture_session(self):
        self.order.append("capture")
        return {"tokens": list(self.tokens), "kv": list(self.kv), "nbytes": self.nbytes}

    def restore_session(self, saved):
        self.order.append("restore")
        self.restored = {"tokens": list(saved["tokens"]), "kv": list(saved["kv"])}
        self.tokens = list(saved["tokens"])
        self.kv = list(saved["kv"])

    def rollback(self, keep):
        keep = int(keep)
        if keep <= 0 or keep > len(self.tokens):
            return 0
        self.tokens = self.tokens[:keep]
        self.kv = self.kv[:keep]
        return keep

    def prefill(self, token_ids, on_event=None):
        for token in token_ids:
            self.tokens.append(int(token))
            self.kv.append(("kv", int(token)))

    def decode_next(self):
        token = int(self.script.pop(0))
        self.tokens.append(token)
        self.kv.append(("kv", token))
        return token

    def note_prefix(self, position):
        self.notes.append(int(position))


def _arm(monkeypatch, count="3"):
    monkeypatch.setenv(_SLOTS, count)
    monkeypatch.setenv(_MIN, "4")
    monkeypatch.setenv(_STATS, "1")


def _events(engine):
    return [item for item in engine.order if item in ("drain", "capture", "restore", "reset")]


def test_defaults_are_off_and_the_cap_is_64_gib(monkeypatch):
    assert enabled() is False
    assert slots() == 0
    assert park_min() == 8192
    assert park_cap_bytes() == 64 << 30
    monkeypatch.setenv(_STATS, "1")
    assert "session_parks" not in COUNTERS.as_dict()
    monkeypatch.setenv(_MIN, "0")
    monkeypatch.setenv(_CAP, "-3")
    assert park_min() == 8192
    assert park_cap_bytes() == 64 << 30
    monkeypatch.setenv(_SLOTS, "3")
    assert enabled() is True
    assert slots() == 3
    assert "session_parks" in COUNTERS.as_dict()
    assert active_flags()[_SLOTS] == "3"
    assert _LCP not in active_flags()


def test_switch_off_is_a_full_reset_and_hides_the_counters(monkeypatch):
    monkeypatch.setenv(_STATS, "1")
    engine = StubEngine((11, 12), capacity=32)
    engine.capture_session = lambda: (_ for _ in ()).throw(AssertionError("parked while off"))
    engine.note_prefix = lambda position: (_ for _ in ()).throw(AssertionError("marked while off"))
    session = _session(engine)
    session.complete([1, 2, 3, 4], 1)
    result = session.complete([9, 9, 9, 9], 1)
    assert result.reset and result.prefix_reused == 0
    assert "session_parks" not in COUNTERS.as_dict()
    assert "session_lcp_rollbacks" not in COUNTERS.as_dict()
    assert not hasattr(session, "_session_park")


def test_exact_extension_does_not_park(monkeypatch):
    _arm(monkeypatch)
    engine = Talk([11, 12])
    session = _session(engine)
    first = session.complete([1, 2, 3, 4], 1)
    assert first.reset and COUNTERS.session_parks == 0
    engine.order.clear()
    result = session.complete([1, 2, 3, 4, 11, 8], 1)
    assert result.prefix_reused == 5 and not result.reset
    assert "capture" not in engine.order
    assert "drain" not in engine.order
    assert COUNTERS.session_parks == 0


def test_park_and_restore_round_trip_matches_the_committed_state(monkeypatch):
    _arm(monkeypatch)
    engine = Talk([11, 22, 33])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    saved_tokens = list(engine.tokens)
    saved_kv = list(engine.kv)
    engine.order.clear()
    other = session.complete([8, 8, 8, 8, 8, 8], 1)
    assert other.reset and other.prefix_reused == 0
    assert _events(engine)[:3] == ["drain", "capture", "reset"]
    assert COUNTERS.session_parks == 1
    engine.order.clear()
    result = session.complete(saved_tokens, 1)
    assert _events(engine)[:4] == ["drain", "capture", "drain", "restore"]
    assert engine.restored["tokens"] == saved_tokens
    assert engine.restored["kv"] == saved_kv
    assert session.committed[: len(saved_tokens)] == saved_tokens
    assert result.prefix_reused == len(saved_tokens) and not result.reset
    assert result.prefill_tokens == 0
    assert COUNTERS.session_restores == 1
    assert COUNTERS.session_restore_tokens == len(saved_tokens)
    assert COUNTERS.session_parks == 2


def test_restore_then_prefix_resume_counts_tokens_before_the_trim(monkeypatch):
    _arm(monkeypatch)
    monkeypatch.setenv(_LCP, "1")
    engine = Talk([11, 22, 33])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    session.complete([8, 8, 8, 8, 8, 8], 1)
    result = session.complete([1, 2, 3, 4, 9], 1)
    assert not result.reset
    assert result.prefix_reused == 4
    assert result.prefill_tokens == 1
    assert engine.tokens[:5] == [1, 2, 3, 4, 9]
    assert session.committed[:4] == [1, 2, 3, 4]
    assert COUNTERS.session_restore_tokens == 7
    assert COUNTERS.session_restores == 1
    assert COUNTERS.session_lcp_rollbacks == 1
    assert COUNTERS.session_lcp_tokens_kept == 4


def test_restored_empty_tail_steps_back_one_and_keeps_the_installed_count(monkeypatch):
    _arm(monkeypatch)
    engine = Talk([11, 22, 33])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    saved = list(engine.tokens)
    session.complete([8, 8, 8, 8, 8, 8], 1)
    result = session.complete(saved[:-1], 1)
    assert result.prefix_reused == len(saved) - 2
    assert result.prefill_tokens == 1
    assert not result.reset
    assert COUNTERS.session_restore_tokens == len(saved)
    assert COUNTERS.session_lcp_rollbacks == 0


def test_one_slot_restores_the_match_instead_of_evicting_it(monkeypatch):
    _arm(monkeypatch, "1")
    engine = Talk([11, 22, 33])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    saved = list(engine.tokens)
    session.complete([8, 8, 8, 8, 8, 8], 1)
    assert [entry.tokens for entry in session._session_park.entries] == [tuple(saved)]
    result = session.complete(saved, 1)
    assert not result.reset and result.prefix_reused == len(saved)
    assert session._session_park.entries == []
    assert COUNTERS.session_parks == 1
    assert COUNTERS.session_restores == 1


def test_lru_evicts_the_oldest_and_a_later_one_still_restores(monkeypatch):
    _arm(monkeypatch, "2")
    prompts = [[10] * 6, [20] * 6, [30] * 6, [40] * 6]
    engine = Talk([101, 102, 103, 104, 105, 106])
    session = _session(engine)
    committed = []
    for prompt in prompts:
        session.complete(prompt, 1)
        committed.append(list(session.committed))
    kept = [entry.tokens[0] for entry in session._session_park.entries]
    assert 10 not in kept
    assert kept == [20, 30]
    missed = session.complete(committed[0], 1)
    assert missed.reset and missed.prefix_reused == 0
    engine = Talk([101, 102, 103, 104, 105])
    session = _session(engine)
    committed = []
    for prompt in prompts:
        session.complete(prompt, 1)
        committed.append(list(session.committed))
    restored = session.complete(committed[1], 1)
    assert not restored.reset
    assert restored.prefix_reused == len(committed[1])
    assert engine.restored["tokens"] == committed[1]
    assert engine.tokens[: len(committed[1])] == committed[1]


def test_byte_cap_keeps_one_snapshot_and_an_oversize_one_is_not_stored(monkeypatch):
    _arm(monkeypatch, "3")
    monkeypatch.setattr(session_park, "park_cap_bytes", lambda: 150)
    engine = Talk([11, 22, 33, 44])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    session.complete([2, 2, 2, 2, 2, 2], 1)
    session.complete([3, 3, 3, 3, 3, 3], 1)
    assert len(session._session_park.entries) == 1
    assert session._session_park.nbytes == 40 + 8 * 7
    assert session._session_park.entries[0].tokens[0] == 2
    parked = COUNTERS.session_parks
    kept = list(session._session_park.entries)
    engine.nbytes = 1000
    session.complete([4, 4, 4, 4, 4, 4], 1)
    assert COUNTERS.session_parks == parked
    assert session._session_park.entries == kept
    assert COUNTERS.session_park_bytes == kept[0].nbytes


def test_park_bytes_is_the_retained_total(monkeypatch):
    _arm(monkeypatch, "1")
    engine = Talk([11, 22, 33])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    session.complete([2, 2, 2, 2, 2, 2], 1)
    first = 40 + 8 * 7
    assert COUNTERS.session_park_bytes == first
    session.complete([3, 3, 3, 3, 3, 3], 1)
    assert COUNTERS.session_parks == 2
    assert COUNTERS.session_park_bytes == first
    assert session._session_park.nbytes == first


def test_store_respects_lru_cap_protect_and_the_newer_tie(monkeypatch):
    del monkeypatch
    store = SessionPark()
    assert store.park((1, 1, 1, 9), "a", 10, limit=2, cap=100)
    assert store.park((2, 2, 2, 9), "b", 10, limit=2, cap=100)
    assert store.park((3, 3, 3, 9), "c", 10, limit=2, cap=100)
    assert [entry.state for entry in store.entries] == ["b", "c"]
    assert store.best((1, 1, 1, 1), 3) is None
    assert store.best((2, 2, 2, 1), 3).state == "b"
    huge = SessionPark()
    assert huge.park((1, 2, 3, 4), "keep", 10, limit=2, cap=100)
    kept = list(huge.entries)
    assert huge.park((9, 9, 9, 9), "nope", 101, protect=kept[0], limit=2, cap=100) is False
    assert huge.entries == kept
    match = kept[0]
    assert huge.park((8, 8, 8, 8), "room", 10, protect=match, limit=1, cap=100) is False
    assert huge.entries == [match]
    same = SessionPark()
    assert same.park((1, 2, 3, 4), {"v": 1}, 10, limit=3, cap=1000)
    assert same.park((1, 2, 3, 4), {"v": 2}, 10, limit=3, cap=1000)
    assert len(same.entries) == 1 and same.entries[0].state["v"] == 2
    entry = same.entries[0]
    assert same.park(entry.tokens, {"v": 3}, 10, protect=entry, limit=3, cap=1000) is False
    assert same.entries == [entry]
    tie = SessionPark()
    assert tie.park((1, 2, 3, 9), "old", 10, limit=3, cap=1000)
    assert tie.park((1, 2, 3, 8), "new", 10, limit=3, cap=1000)
    assert tie.best((1, 2, 3, 4), 3).state == "new"


def test_a_long_live_prefix_rolls_back_and_does_not_capture(monkeypatch):
    _arm(monkeypatch)
    monkeypatch.setenv(_LCP, "1")
    engine = Talk([11, 22])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    engine.order.clear()
    result = session.complete([1, 2, 3, 4, 9], 1)
    assert "capture" not in engine.order and "drain" not in engine.order
    assert result.prefix_reused == 4 and result.prefill_tokens == 1 and not result.reset
    assert COUNTERS.session_parks == 0
    assert COUNTERS.session_lcp_rollbacks == 1
    assert COUNTERS.session_lcp_tokens_kept == 4


def test_a_long_live_prefix_without_lcp_still_rolls_back(monkeypatch):
    _arm(monkeypatch)
    engine = Talk([11, 22])
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    engine.order.clear()
    result = session.complete([1, 2, 3, 4, 9], 1)
    assert "capture" not in engine.order
    assert result.prefix_reused == 4 and not result.reset
    assert COUNTERS.session_lcp_rollbacks == 0
    assert "session_lcp_rollbacks" not in COUNTERS.as_dict()


def test_slots_records_a_prompt_mark_when_prefix_resume_is_off(monkeypatch):
    _arm(monkeypatch)
    engine = Talk([11])
    session = _session(engine)
    session.complete([1, 2, 3, 4], 1)
    # The mark is the prompt, taken before the generated token is appended.
    assert engine.notes == [4]


def test_a_failed_restore_poisons_the_session(monkeypatch):
    _arm(monkeypatch)
    engine = Talk([11, 22, 33])

    def fail(saved):
        del saved
        raise RuntimeError("restore failed")

    engine.restore_session = fail
    session = _session(engine)
    session.complete([1, 2, 3, 4, 5, 6], 1)
    saved = list(engine.tokens)
    session.complete([8, 8, 8, 8, 8, 8], 1)
    with pytest.raises(RuntimeError, match="restore failed"):
        session.complete(saved, 1)
    assert session.poisoned and engine.poisoned


def test_compressed_snapshot_is_independent_of_later_appends():
    import torch

    from models.demos.blackhole.deepseek_v41.tt.compressed_cache import AppendCache

    kv = AppendCache(4)
    keys = AppendCache(2)
    kv.append(torch.tensor([[[1.0, 2, 3, 4], [5, 6, 7, 8]]]))
    keys.append(torch.tensor([[[9.0, 8], [7, 6]]]))
    compressor = SimpleNamespace(
        kv_state=torch.tensor([[[1.0, 0, 0, 0]]]),
        score_state=torch.tensor([[[-3.0, 0, 0, 0]]]),
        next_position=2,
    )
    indexer = SimpleNamespace(key_store=keys, keys=keys.view())
    state = SimpleNamespace(
        kv={2: kv},
        indexers={2: indexer},
        compressors={2: compressor},
        next_positions={2: 2},
        source_positions={2: 1},
        index_positions={2: 1},
        selections={2: torch.tensor([4])},
        candidates=None,
        candidate_position=None,
        last_ids={2: torch.tensor([5])},
    )
    saved = snapshot_compressed(state)
    kv.append(torch.tensor([[[9.0, 9, 9, 9]]]))
    keys.append(torch.tensor([[[1.0, 1]]]))
    compressor.kv_state = torch.zeros(1, 1, 4)

    def reset():
        kv.reset()
        keys.reset()
        indexer.keys = None
        compressor.kv_state = None
        compressor.score_state = None
        compressor.next_position = 0
        state.next_positions = {}
        state.source_positions = {}
        state.index_positions = {}
        state.selections = {}
        state.candidates = "mutated"
        state.candidate_position = 9
        state.last_ids = {}

    state.reset = reset
    state._indexer = lambda layer: indexer
    state._ensure_frequencies = lambda n: None
    install_compressed(state, saved)
    assert state.kv[2].length == 2
    assert torch.equal(state.kv[2].view(), saved["kv"][2])
    assert torch.equal(state.indexers[2].keys, saved["indexers"][2])
    assert torch.equal(state.compressors[2].kv_state, saved["compressors"][2]["kv_state"])
    assert state.compressors[2].next_position == 2
    assert state.next_positions[2] == 2
    assert int(state.selections[2]) == 4
    saved["kv"][2][0, 0, 0] = 123
    assert float(state.kv[2].view()[0, 0, 0]) == 1.0


def test_prepare_pull_holders_allocates_a_ratio_two_partial():
    import torch

    compressor = SimpleNamespace(ratio=2, kv_state=None, score_state=None, next_position=0)
    state = SimpleNamespace(
        args=SimpleNamespace(compress_ratios={0: 2}, head_dim=4, norm_eps=1e-6),
        kv={0: object()},
        compressors={0: compressor},
        weights=None,
    )
    state._indexer = lambda layer: None
    _prepare_pull_holders(state)
    assert tuple(compressor.kv_state.shape) == (1, 2, 4)
    assert tuple(compressor.score_state.shape) == (1, 2, 4)
    assert bool(torch.isinf(compressor.score_state).all())


def test_refresh_syncs_then_pulls_only_while_device_state_is_live():
    order = []

    class Cards:
        def __init__(self, name):
            self.name = name

        def sync(self):
            order.append(self.name)

    class Device:
        def pull(self, state, position):
            del state
            order.append(("pull", position))

    engine = SimpleNamespace(
        drive=SimpleNamespace(
            device_compressed_live=False,
            device_compressed=Device(),
            compressed_state=SimpleNamespace(),
            next_position=10,
        ),
        trace=None,
    )
    refresh_compressed_host(engine)
    assert order == []
    engine.drive.device_compressed_live = True
    engine.drive.compressed_state = SimpleNamespace(
        kv={},
        compressors={},
        args=SimpleNamespace(),
        _indexer=lambda layer: None,
    )
    engine.trace = SimpleNamespace(
        prefill_engine=SimpleNamespace(plan=SimpleNamespace(cards=Cards("prefill"))),
        row_engines={"4": SimpleNamespace(plan=SimpleNamespace(cards=Cards("decode")))},
        engine=None,
    )
    refresh_compressed_host(engine)
    assert order == ["prefill", "decode", ("pull", 10)]
    engine.drive.device_compressed = SimpleNamespace()
    with pytest.raises(RuntimeError, match="cannot be pulled"):
        refresh_compressed_host(engine)


def test_restore_device_resets_then_pushes_and_seeds():
    order = []
    state = SimpleNamespace(
        reset=lambda: order.append("state-reset"),
        kv={},
        indexers={},
        compressors={},
        _ensure_frequencies=lambda n: order.append(("freq", n)),
    )

    class Device:
        def push(self, host, position):
            del host
            order.append(("push", engine.position, engine.pending, engine.drive.next_position, position))

    class Cards:
        def seed(self, host, position):
            del host
            order.append(("seed", position))

    engine = SimpleNamespace(
        position=1,
        pending=2,
        prediction=3,
        _prefix_marks=None,
        trace=SimpleNamespace(
            prefill_engine=None,
            row_engines={"4": SimpleNamespace(plan=SimpleNamespace(cards=Cards()))},
            engine=None,
        ),
        drive=SimpleNamespace(
            next_position=1,
            compressed_state=state,
            device_compressed_live=True,
            device_compressed=Device(),
            hash_state=None,
            model=SimpleNamespace(blocks=[]),
        ),
    )

    def reset():
        order.append("reset")
        engine.position = 0
        engine.pending = None
        engine.prediction = None

    engine.reset = reset
    saved = {
        "position": 4,
        "pending": 9,
        "prediction": 8,
        "compressed": {
            "kv": {},
            "indexers": {},
            "compressors": {},
            "next_positions": {},
            "source_positions": {},
            "index_positions": {},
            "selections": {},
            "candidates": None,
            "candidate_position": None,
            "last_ids": {},
        },
        "rings": None,
        "marks": None,
        "hash_prefix": None,
    }
    restore_device(engine, saved)
    push = ("push", 4, 9, 4, 4)
    assert order[0] == "reset"
    assert order.index("reset") < order.index(push) < order.index(("seed", 4))
    assert engine.position == 4 and engine.pending == 9 and engine.prediction == 8


def test_restore_device_without_live_cards_sets_position_after_reset():
    order = []
    engine = SimpleNamespace(
        position=1,
        pending=2,
        prediction=3,
        _prefix_marks=None,
        trace=None,
        drive=SimpleNamespace(
            next_position=0,
            compressed_state=None,
            device_compressed_live=False,
            hash_state=None,
            model=SimpleNamespace(blocks=[]),
        ),
    )
    engine.reset = lambda: order.append("reset")
    restore_device(
        engine,
        {
            "position": 4,
            "pending": 9,
            "prediction": 8,
            "compressed": None,
            "rings": None,
            "marks": None,
            "hash_prefix": None,
        },
    )
    assert order == ["reset"]
    assert engine.position == 4
    assert engine.pending == 9
    assert engine.drive.next_position == 4


def test_capture_refuses_a_torn_sequence():
    engine = SimpleNamespace(
        position=3,
        pending=None,
        prediction=None,
        _prefix_marks=None,
        trace=None,
        drive=SimpleNamespace(
            next_position=4,
            compressed_state=None,
            device_compressed_live=False,
            hash_state=None,
            model=SimpleNamespace(blocks=[]),
        ),
    )
    with pytest.raises(RuntimeError, match="torn"):
        capture_device(engine)


def test_draft_capture_omits_draft_rings_and_restore_resets_the_drafter():
    from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine

    engine = DSparkDeviceEngine.__new__(DSparkDeviceEngine)
    calls = []
    engine.base = SimpleNamespace(
        capture_session=lambda: {"nbytes": 12, "position": 3},
        restore_session=lambda saved: calls.append(("base", saved)),
        poisoned=False,
    )
    engine.tokens = [1, 2, 3]
    engine._seeded = True
    engine._latest_taps = "taps"
    engine._prefill_taps = [1]
    engine._rings_sent = True
    engine._recent = [1]
    engine._pass_lengths = [1]
    engine._last_exact = 1
    engine._jump_seen = True
    engine.last_suffix = 2
    engine.last_redraft = 1
    engine.drafter = SimpleNamespace(reset=lambda: calls.append("reset"), device=SimpleNamespace(queued=[7]))
    snap = engine.capture_session()
    assert snap["tokens"] == [1, 2, 3]
    assert snap["nbytes"] == 12
    assert "rings" not in snap
    engine.tokens = [9]
    engine.restore_session(snap)
    assert calls[0] == ("base", {"nbytes": 12, "position": 3})
    assert "reset" in calls
    assert engine.tokens == [1, 2, 3]
    assert engine._seeded is False
    assert engine._rings_sent is False
    assert engine.drafter.device.queued == []
    assert engine.last_suffix == 0 and engine.last_redraft == 0
    engine.base.capture_session = lambda: None
    assert engine.capture_session() is None
