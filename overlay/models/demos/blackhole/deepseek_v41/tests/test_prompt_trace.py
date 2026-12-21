# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for wider traced encoder passes. The switch is off unless a test sets it."""

import pytest

from models.demos.blackhole.deepseek_v41.server.device_engine import DeviceEngine, skipped_rows
from models.demos.blackhole.deepseek_v41.server.speculative_engine import NOISE_TOKEN
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags, visible_fields
from models.demos.blackhole.deepseek_v41.tt.prompt_trace import (
    FINISH_MS,
    PREPARE_MS,
    SWITCH,
    admitted_rows,
    concat_route_halves,
    group_steps,
    groups_for,
    local_commit_row,
    log_admission,
    note_prompt_trace,
    pass_spans,
    removed_ms,
    run_group_steps,
    staging_fits,
)
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan, _PromptSlot
from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan

STATS = "QWEN38_DS41_FID_STATS"
NAMES = ("wide_prompt_passes", "wide_prompt_rows")


@pytest.fixture(autouse=True)
def _switch_off(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(STATS, raising=False)
    import models.demos.blackhole.deepseek_v41.tt.prompt_trace as prompt_trace

    prompt_trace._logged = False
    yield
    prompt_trace._logged = False


def test_admission_stays_at_32_unless_the_width_fits(monkeypatch):
    assert admitted_rows() == 32 and groups_for() == 1
    for raw in ("", "0", "32", "96", "256", "nope", "-1"):
        monkeypatch.setenv(SWITCH, raw)
        assert admitted_rows() == 32, raw
        assert groups_for() == 1
    monkeypatch.setenv(SWITCH, "64")
    assert admitted_rows() == 64 and groups_for() == 2
    monkeypatch.setenv(SWITCH, "128")
    assert admitted_rows() == 128 and groups_for() == 4
    assert staging_fits(4)
    assert not staging_fits(DRAM_GROUPS_THAT_OVERFLOW())


def DRAM_GROUPS_THAT_OVERFLOW():
    from models.demos.blackhole.deepseek_v41.tt.prompt_trace import DRAM_FREE_PER_BANK, PREFILL_TRACE_DELTA

    return DRAM_FREE_PER_BANK // PREFILL_TRACE_DELTA + 2


def test_fields_stay_hidden_until_the_width_is_admitted(monkeypatch):
    assert set(NAMES).isdisjoint(visible_fields())
    assert SWITCH not in active_flags()
    monkeypatch.setenv(STATS, "1")
    before = (COUNTERS.wide_prompt_passes, COUNTERS.wide_prompt_rows)
    note_prompt_trace(64)
    assert (COUNTERS.wide_prompt_passes, COUNTERS.wide_prompt_rows) == before
    monkeypatch.setenv(SWITCH, "256")
    assert set(NAMES).isdisjoint(visible_fields())
    assert SWITCH not in active_flags()
    note_prompt_trace(64)
    assert (COUNTERS.wide_prompt_passes, COUNTERS.wide_prompt_rows) == before
    monkeypatch.setenv(SWITCH, "64")
    assert set(NAMES) <= set(visible_fields())
    assert active_flags()[SWITCH] == "64"
    note_prompt_trace(64)
    assert COUNTERS.wide_prompt_passes == before[0] + 1
    assert COUNTERS.wide_prompt_rows == before[1] + 64
    monkeypatch.delenv(STATS)
    passed, rows = COUNTERS.wide_prompt_passes, COUNTERS.wide_prompt_rows
    note_prompt_trace(64)
    assert (COUNTERS.wide_prompt_passes, COUNTERS.wide_prompt_rows) == (passed, rows)


def test_spans_match_default_when_the_width_is_the_micro():
    cases = (
        (10, 0, 4, 0, False, 1024),
        (8, 0, 4, 0, False, 1024),
        (1300, 200, 4, 3, True, 1024),
        (4000, 2668, 32, 0, False, 1024),
    )
    for n, keep, rows, position, retries, minimum in cases:
        skipped, spans = pass_spans(n, keep, rows, rows, position=position, retries=retries, minimum=minimum)
        assert skipped == skipped_rows(n, keep, rows, minimum=minimum)
        assert [(span.take, span.pad, span.encoder) for span in spans] == _legacy(
            n, keep, rows, position, retries, minimum
        )


def _legacy(n, keep, rows, position, retries, minimum):
    skipped = skipped_rows(n, keep, rows, minimum=minimum)
    out = []
    start = 0
    pos = position
    while start < n:
        take = 1 if pos % 2 and retries else min(rows, n - start)
        end = start + take
        out.append((take, rows, end <= skipped))
        start = end
        pos += take
    return out


def test_four_k_prompt_folds_the_same_encoder_prefix_into_21_passes():
    skipped, spans = pass_spans(4031, 2668, 32, 64)
    encoder = [span for span in spans if span.encoder]
    assert skipped == 1344
    assert len(encoder) == 21
    assert all(span.take == 64 and span.pad == 64 for span in encoder)
    assert sum(span.take for span in encoder) == 1344
    assert spans[21].encoder is False and spans[21].take == 32 and spans[21].pad == 32
    assert sum(span.take for span in spans) == 4031
    # 128 still fits L1 because the kernel stays 32 rows. The wide floor drops 64 tokens
    # onto the full trace: 1363 is not a multiple of 128.
    skipped128, spans128 = pass_spans(4031, 2668, 32, 128)
    wide = [span for span in spans128 if span.encoder]
    assert skipped128 == 1280 and len(wide) == 10 and all(span.take == 128 for span in wide)


def test_replay_copies_then_runs_then_stashes_each_group():
    assert group_steps(1) == ("segment",)
    order = []
    done = run_group_steps(2, lambda g: order.append(("copy", g)), lambda: order.append("segment"), lambda g: order.append(("stash", g)))
    assert done == group_steps(2)
    assert order == [("copy", 0), "segment", ("stash", 0), ("copy", 1), "segment", ("stash", 1)]


def test_native_replay_ignores_groups_until_the_pass_arms_them():
    inner = type("Row", (), {"_prompt_groups_armed": True, "prompt_trace_groups": 2})()
    armed = NativeZeroPlan._armed_prompt_row(type("Run", (), {"plan": type("Enc", (), {"plan": inner})()})())
    assert armed is inner
    inner._prompt_groups_armed = False
    assert NativeZeroPlan._armed_prompt_row(type("Run", (), {"plan": type("Enc", (), {"plan": inner})()})()) is None
    bare = type("Row", (), {"_prompt_groups_armed": True, "prompt_trace_groups": 2})()
    assert NativeZeroPlan._armed_prompt_row(type("Run", (), {"plan": bare})()) is bare


def test_commit_row_is_the_last_micro_for_a_wide_pass():
    assert local_commit_row(16, 32) == 16
    assert local_commit_row(32, 32) == 32
    assert local_commit_row(64, 32) == 32
    assert local_commit_row(128, 32) == 32
    cards = type("Cards", (), {})()
    cards.committed = None

    def commit(consumed):
        cards.consumed = consumed
        cards.carry_row = consumed - 1

    cards.commit = commit
    cards.carry_row = 3
    plan = RowPlan.__new__(RowPlan)
    plan.rows = 32
    plan.prompt_trace_groups = 2
    plan.cards = cards
    plan.prefill = True
    plan.feed_picks = True
    plan.position = 10
    plan.selected_picks = [[[i] for i in range(64)]]
    plan.true = [[[i] for i in range(64)]]
    plan.drive = type("Drive", (), {"next_position": 0})()
    seen = {}

    def end_token_rows(true, selected, prompt=False, weights=None):
        seen["rows"] = len(true[0])
        seen["prompt"] = prompt
        return {"substitutions": 0}

    plan.pager = type("Pager", (), {"end_token_rows": staticmethod(end_token_rows)})()
    RowPlan.commit(plan, 64)
    assert cards.consumed == 32 and cards.carry_row == 31
    assert plan.drive.next_position == 74
    assert seen == {"rows": 64, "prompt": True}
    plan.prompt_trace_groups = 1
    with pytest.raises(ValueError, match="one to R"):
        RowPlan.commit(plan, 64)


def test_prepare_stages_each_group_and_restores_the_pass_start():
    plan = RowPlan.__new__(RowPlan)
    plan.rows = 32
    plan.prompt_trace_groups = 2
    plan.position = 5
    plan.budget = {}
    plan._prompt_groups_armed = False
    plan._prompt_finish_groups = 0
    plan._prompt_valid_lengths = None
    plan._prompt_live = None
    plan._lookup_job = None
    plan._layer_lookup = None
    plan._engram_ready = None
    plan._engram_pending = None
    plan.embedded = "live"
    plan._prompt_slots = [_PromptSlot(plan, "embedded")]
    plan._prompt_staging = [["g0"], ["g1"]]
    compressed = type("Compressed", (), {"valid_lengths": {"r": 3}, "position": 1})()
    cards = type("Cards", (), {"carry_row": 4, "cards": compressed})()
    plan.cards = cards
    calls = []

    def prepare_host(tokens, position, encoder=False):
        compressed.valid_lengths = {"r": position}
        calls.append((list(tokens), position, plan.embedded, cards.carry_row, encoder))

    plan.prepare_host = prepare_host
    plan._seed_prompt_group = lambda group: calls.append(("seed", group, plan.embedded))
    RowPlan.prepare_prompt_groups(plan, list(range(64)), 10)
    assert calls == [
        ("seed", 0, "live"),
        (list(range(32)), 10, "g0", 4, True),
        ("seed", 1, "live"),
        (list(range(32, 64)), 42, "g1", 31, True),
    ]
    assert plan.embedded == "live"
    assert plan.position == 10
    assert cards.carry_row == 4
    assert compressed.valid_lengths == {"r": 3} and compressed.position == 1
    assert plan._prompt_valid_lengths == {"r": 42}
    assert plan._prompt_groups_armed and plan._prompt_finish_groups == 2
    assert plan.budget["wide_groups"] == 2


def test_route_halves_stack_on_the_row_axis():
    group = [
        [[["a0"], ["a1"]], [["b0"], ["b1"]]],
        [[["c0"], ["c1"]], [["d0"], ["d1"]]],
    ]
    other = [
        [[["a2"]], [["b2"]]],
        [[["c2"]], [["d2"]]],
    ]
    merged = concat_route_halves([group, other])
    assert merged[0][0] == [["a0"], ["a1"], ["a2"]]
    assert merged[1][1] == [["d0"], ["d1"], ["d2"]]


def test_removed_cost_is_the_extra_finish_and_at_most_the_extra_prepare():
    assert removed_ms(1) == (0.0, 0.0)
    low, high = removed_ms(2)
    assert low == pytest.approx(FINISH_MS / 2)
    assert high == pytest.approx((FINISH_MS + PREPARE_MS) / 2)
    assert 4 <= low <= 20 and 4 <= high <= 20 or high <= 20
    # The backlog band is 5-20 ms per 32 rows. Width 64 lands inside it on the high side.
    assert 3.9 < low < 5
    assert 18 < high < 19


def test_admission_logs_once(capsys):
    log_admission(64, 2)
    log_admission(64, 2)
    log_admission(32, 1)
    assert capsys.readouterr().out.count('"event": "prompt_trace_rows"') == 1


def test_engine_keeps_32_row_passes_when_the_keep_window_is_off(monkeypatch):
    monkeypatch.setenv(SWITCH, "64")
    owner, phase = _engine(rows=32)
    owner.prefill(list(range(40)))
    assert [len(tokens) for tokens, consumed, _pos, _read in phase.passes] == [32, 32]
    assert [consumed for _tokens, consumed, _pos, _read in phase.passes] == [32, 8]
    assert phase.encoder == [False, False]


def test_engine_uses_64_row_encoder_passes_and_a_32_row_tail(monkeypatch):
    monkeypatch.setenv(SWITCH, "64")
    owner, phase = _engine(rows=32)
    phase.prefill_keep = 2668
    phase.prefill_read_ahead = True
    count = 2668 + 1024
    owner.prefill(list(range(count)))
    encoder = [entry for entry, flag in zip(phase.passes, phase.encoder) if flag]
    tail = [entry for entry, flag in zip(phase.passes, phase.encoder) if not flag]
    assert len(encoder) == 16
    assert all(len(tokens) == 64 and consumed == 64 for tokens, consumed, _pos, _read in encoder)
    assert sum(consumed for _t, consumed, _p, _r in encoder) == 1024
    assert all(len(tokens) == 32 for tokens, _c, _p, _r in tail)
    assert sum(consumed for _t, consumed, _p, _r in tail) == 2668
    assert phase.floors == [1024]
    assert len(phase.ahead[0][0]) == 64
    assert len(phase.ahead[15][0]) == 32
    assert phase.ahead[-1] is None
    assert owner.prediction == 7


def test_an_odd_position_stays_on_the_one_row_chunk(monkeypatch):
    monkeypatch.setenv(SWITCH, "64")
    owner, phase = _engine(rows=32)
    phase.prefill_keep = 2668
    phase.prefill_retries = 1
    owner.position = owner.drive.next_position = 1
    owner.prefill(list(range(2668 + 1024)))
    assert phase.passes[0][1] == 1
    assert all(len(tokens) == 32 for tokens, _c, _p, _r in phase.passes)
    assert NOISE_TOKEN in phase.passes[0][0]


def _engine(rows):
    from types import SimpleNamespace

    class Phase:
        prefill_rows = rows
        prefill_retries = 0
        prefill_read_ahead = False
        prefill_keep = 0
        poisoned = False
        last_stats = {}

        def __init__(self, drive):
            self.drive = drive
            self.passes, self.begun, self.ended, self.ahead, self.encoder, self.floors = [], [], 0, [], [], []

        def reset_sequence(self):
            self.drive.next_position = 0

        def begin_row_prefill(self, position, *, ring_floor=0):
            self.begun.append(position)
            self.floors.append(ring_floor)

        def prefill_pass(self, tokens, consumed, position, *, read=False, ahead=None, encoder=False):
            self.passes.append((list(tokens), consumed, position, read))
            self.ahead.append(ahead)
            self.encoder.append(encoder)
            self.drive.next_position = position + consumed
            return 7 if read else None

        def end_row_prefill(self):
            self.ended += 1

        def step(self, token, position):
            raise AssertionError("row prefill leaves one-row replay alone")

    drive = SimpleNamespace(live_generation_ready=True, next_position=0, context_capacity=20000)
    phase = Phase(drive)
    owner = DeviceEngine(drive, capacity=20000, vocab_size=128900, synchronize=lambda: None, trace=phase)
    return owner, phase
