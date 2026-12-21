"""CPU contracts for prefill in passes: positions, padding, the pending token, reset."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.server.device_engine import DeviceEngine, attention_ring, skipped_rows
from models.demos.blackhole.deepseek_v41.server.speculative_engine import NOISE_TOKEN
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan, ring_visibility
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager
from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import resident_stand_ins, route_faults


class Phase:
    prefill_rows = 4
    prefill_retries = 0
    prefill_read_ahead = False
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


def engine():
    drive = SimpleNamespace(live_generation_ready=True, next_position=0, context_capacity=64)
    phase = Phase(drive)
    return DeviceEngine(drive, capacity=64, vocab_size=128900, synchronize=lambda: None, trace=phase), phase


def test_passes_commit_every_prompt_token_in_order_and_pad_the_last():
    owner, phase = engine()
    owner.prefill(list(range(10, 20)))
    assert phase.passes == [
        ([10, 11, 12, 13], 4, 0, False),
        ([14, 15, 16, 17], 4, 4, False),
        ([18, 19, NOISE_TOKEN, NOISE_TOKEN], 2, 8, True),
    ]
    assert owner.position == 10 and owner.prediction == 7 and phase.ended == 1


def test_each_pass_reads_ahead_the_next_pass_with_its_padding():
    owner, phase = engine()
    phase.prefill_read_ahead = True
    owner.prefill(list(range(10, 20)))
    assert phase.ahead == [
        ([14, 15, 16, 17], 4),
        ([18, 19, NOISE_TOKEN, NOISE_TOKEN], 8),
        None,
    ]


def test_defaults_read_nothing_ahead_skip_nothing_and_leave_the_ring_open():
    owner, phase = engine()
    owner.prefill(list(range(10, 20)))
    assert phase.ahead == [None, None, None]
    assert phase.encoder == [False, False, False]
    assert phase.floors == [0]


def test_a_pass_across_the_skip_floor_runs_every_layer_after_an_odd_start():
    owner, phase = engine()
    phase.prefill_retries = 1
    phase.prefill_keep = 200
    owner.capacity = owner.drive.context_capacity = 4096
    owner.prefill([1, 2, 3])
    owner.decode_next()
    phase.passes.clear(), phase.encoder.clear(), phase.floors.clear()
    tokens = 1 + 1299
    owner.prefill(list(range(1299)))
    floor = phase.floors[0]
    assert floor == 3 + skipped_rows(tokens, 200, 4)
    assert phase.passes[0][1] == 1 and phase.passes[1][2] == 4
    last = max(index for index, encoder in enumerate(phase.encoder) if encoder)
    assert phase.passes[last][2] + phase.passes[last][1] <= floor
    assert phase.passes[last + 1][2] + phase.passes[last + 1][1] > floor


def test_a_pass_run_again_keeps_the_next_pass_lookup_and_tokens_must_match():
    def plan(ahead):
        looked = []
        lookup = lambda ids: looked.append(ids) or "looked up"
        ids = lambda tokens, position: (tuple(tokens), position)
        return SimpleNamespace(ahead=ahead, _engram_lookup=lookup, _engram_ids=ids), looked

    job = Future()
    job.set_result("ahead")
    here, looked = plan(((8, (1, 2)), job))
    assert RowPlan._engram_rows(here, [3, 4], 4) == "looked up" and here.ahead == ((8, (1, 2)), job)
    assert RowPlan._engram_rows(here, [1, 2], 8) == "ahead" and here.ahead is None
    here, looked = plan(((8, (1, 2)), job))
    assert RowPlan._engram_rows(here, [5, 6], 8) == "looked up" and looked == [((5, 6), 8)]


def test_whole_passes_read_only_the_last_token():
    owner, phase = engine()
    owner.prefill(list(range(8)))
    assert [entry[3] for entry in phase.passes] == [False, True]


def test_pending_token_runs_first_in_the_delta_passes():
    owner, phase = engine()
    owner.prefill([1, 2, 3, 4])
    assert owner.decode_next() == 7
    phase.passes.clear()
    owner.prefill([5, 6])
    assert phase.passes == [([7, 5, 6, NOISE_TOKEN], 3, 4, True)]
    assert owner.pending is None and owner.position == 7 and phase.begun == [0, 4]


def test_cancel_between_passes_keeps_a_consistent_prefix():
    owner, phase = engine()

    def stop(event):
        if event["position"] == 4:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        owner.prefill(list(range(10, 20)), on_event=stop)
    assert owner.position == 4 and not owner.poisoned and phase.ended == 0


def test_trace_poison_reaches_the_engine():
    owner, phase = engine()

    def fail(*args, **kwargs):
        phase.poisoned = True
        raise RuntimeError("segment failed")

    phase.prefill_pass = fail
    with pytest.raises(RuntimeError):
        owner.prefill([1])
    assert owner.poisoned


def test_ring_holds_window_plus_the_widest_pass():
    assert attention_ring(SimpleNamespace()) == 0
    assert attention_ring(SimpleNamespace(mtp=True)) == 160
    assert attention_ring(SimpleNamespace(mtp=True, prefill_rows=16)) == 160
    assert attention_ring(SimpleNamespace(mtp=True, prefill_rows=64)) == 192


def pager_with(active, ages):
    pager = ZeroStallPager.__new__(ZeroStallPager)
    pager._wanted, pager._ages, pager._heats, pager._clock = [set()], [dict(ages)], [{}], 100
    pager._heat_plain = pager._heat_cache = pager._fid_adaptive = False
    pager._decay = pager._fast_heats = None
    pager._maps = [[list(active)]]
    return pager


def test_prompt_picks_age_in_pick_order_and_substitutions_get_no_age():
    pager = pager_with({1, 2, 3}, {1: 5, 2: 5, 3: 5})
    pager._note_prompt_rows(0, [[1, 2, 7, 8, 9, 10]], {1, 2, 3})
    ages = pager._ages[0]
    assert ages[1] > ages[2] > ages[7] > ages[3] == 5
    assert pager._wanted[0] == {7, 8, 9, 10}
    assert pager._heat(0, 7) == 1.0 and pager._heat(0, 3) == 0.0


def test_requests_take_the_hottest_page_per_owner_once_it_passes_the_coldest():
    pager = pager_with({1, 2, 97}, {})
    pager._maps = [[[1, 2], [97]]]
    for expert, heat in ((1, 1.0), (2, 2.0), (97, 3.0), (5, 0.9), (6, 2.0), (98, 4.0)):
        pager._heats[0][expert] = (heat, 100)
    pager._wanted[0] = {5, 6, 98, 1}
    assert pager._wanted_requests(0, {1, 2, 97}) == {0: 6, 1: 98}
    assert pager._wanted[0] == {5, 6, 98}


def test_full_trace_starts_from_the_segment_layer_the_encoder_trace_persists_past():
    """The encoder trace returns early and carries the next segment. The full trace must not."""
    seen = []

    class Plan:
        carried = SimpleNamespace(layer=14)
        traces = []
        segment_traces = []
        segment_layers = [[14]]

        def _log_capture(self, index, kind):
            seen.append((kind, self.carried.layer))

        def capture(self, function):
            function()
            self.traces.append(len(self.traces))
            return self.traces[-1]

        def segment(self, index, *, encoder=False):
            seen.append(("run", encoder, self.carried.layer))
            if encoder:
                self.carried = SimpleNamespace(layer=20)

    RowPlan._capture_segment(Plan(), 3, encoder=True)
    assert seen == [("encoder", 14), ("run", True, 14), ("full", 14), ("run", False, 14)]


def test_skip_takes_whole_passes_and_only_on_long_prompts():
    assert skipped_rows(4000, 2668, 32) == 1312
    assert skipped_rows(3000, 2668, 32) == 0
    assert skipped_rows(26884, 2668, 32) == 24192
    assert skipped_rows(26884, 0, 32) == 0


def test_skipped_passes_stop_early_and_the_floor_is_the_first_full_row():
    owner, phase = engine()
    owner.capacity = 64
    phase.prefill_keep = 4
    from models.demos.blackhole.deepseek_v41.server import device_engine

    original = device_engine.skipped_rows
    device_engine.skipped_rows = lambda tokens, keep, rows: original(tokens, keep, rows, minimum=4)
    try:
        owner.prefill(list(range(14)))
    finally:
        device_engine.skipped_rows = original
    assert phase.encoder == [True, True, False, False]
    assert phase.floors == [8]


def test_late_ring_mask_hides_rows_before_the_floor():
    mask = ring_visibility(100, 2, 128, 160, floor=95)
    visible = [(row, slot) for row, slot in (mask == 0).nonzero().tolist()]
    assert sorted(slot for row, slot in visible if row == 0) == list(range(95, 101))
    assert sorted(slot for row, slot in visible if row == 1) == list(range(95, 102))
    assert (ring_visibility(100, 2, 128, 160) == ring_visibility(100, 2, 128, 160, floor=0)).all()


def test_route_faults_name_the_layer_row_and_expert_a_map_does_not_hold():
    maps = [[[1, 2, None], [97, None, None]], [[3, 4, 5], [98, 99, 100]]]
    assert route_faults([[[1, 2, 97]], [[3, 4, 98]]], maps) == []
    assert route_faults([[[1, 2, 97]], [[3, 1, 98], [3, 4, 5]]], maps) == [(1, 0, 1)]


def slice_plan(check=True):
    plan = RowPlan.__new__(RowPlan)
    plan.card_slices = plan.route_check = check
    plan.route_totals = dict(passes=0, faults=0)
    plan.position, plan.prefill = 64, True
    mapping = [list(range(8)), [None] * 8, [None] * 8, [None] * 8]
    plan.views = [SimpleNamespace(residency=mapping) for _ in range(3)]
    plan.pager = SimpleNamespace(token_residency=lambda layers: (mapping,) * layers, _token_versions=[5, 6, None])
    return plan


def test_an_encoder_pass_on_slices_books_only_its_layers_and_counts_a_wrong_layer(capsys):
    plan = slice_plan()
    true = [[[0, 1, 2, 3, 4, 200]], [[0, 1, 2, 3, 4, 5]]]
    shadow = [[[0, 1, 2, 3, 4, 5]], [[0, 1, 2, 3, 4, 300]]]
    assert plan.book_routes([true, shadow], 2, True) == 1
    assert plan.true == true
    assert plan.selected_picks == [[resident_stand_ins(row, plan.views[0].residency) for row in layer] for layer in true]
    assert plan.route_totals == dict(passes=1, faults=1)
    line = capsys.readouterr().out
    assert line.startswith("ROUTE_FAULT") and '"layer": 1' in line and '"expert": 300' in line and '"version": 6' in line


def test_the_route_check_is_off_unless_asked():
    plan = slice_plan(check=False)
    plan.card_slices = True
    assert plan.book_routes([[[[0, 1, 2, 3, 4, 200]]], [[[300] * 6]]], 1, True) == 0
    assert plan.route_totals == dict(passes=0, faults=0)


def test_an_encoder_pass_leaves_the_late_mask_alone():
    plan = RowPlan.__new__(RowPlan)
    plan.config = SimpleNamespace(ring_size=160, head_dim=8, window_size=128, local_heads=2)
    plan.rows, plan.drive, plan.cards, plan.skip, plan.ring_floor = 4, None, None, True, 0
    plan.prefill, plan.frozen = True, False
    plan._geometry_ready, plan._cq1_armed = None, False
    plan.lookup_pipe = plan.engram_early = plan.engram_push = False
    plan.budget = {}
    plan.select, plan.keep_mask, plan.valid, plan.valid_late, plan.embedded = "select", "keep", "valid", "late", "embedded"
    plan.phases = {False: "phase", True: "phase"}
    plan.model = SimpleNamespace(engrams={}, embedding=SimpleNamespace(table=torch.zeros(8, 8)))
    plan._frequencies = lambda compressed: torch.zeros(64, 32, dtype=torch.complex64)
    plan._engram_rows = lambda tokens, position: {}
    plan.index = SimpleNamespace(begin=lambda position: None)
    written = []
    def write(value, destination, cq_id=None):
        assert cq_id is None
        written.append(destination)

    plan.write = write
    plan.prepare_host([0, 1, 2, 3], 8, encoder=True)
    assert "late" not in written and "valid" in written
    written.clear()
    plan.prepare_host([0, 1, 2, 3], 8)
    assert "late" in written


def test_an_encoder_plan_shares_the_prefill_plans_pass_budget():
    from models.demos.blackhole.deepseek_v41.tt.row_plan import EncoderPlan

    prefill = SimpleNamespace(
        pager=object(),
        drive=object(),
        encoder_segment=0,
        encoder_trace="encoder",
        budget={},
        mesh="mesh",
        native_segment_specs=lambda: [{"trace": "full"}],
    )
    encoder = EncoderPlan(prefill)
    # The native runner notes the pager gap on whatever plan it replays.
    encoder.budget["pager_gap"] = 1
    assert prefill.budget == {"pager_gap": 1}
    prefill.budget = {}
    assert encoder.budget == {}
    encoder.budget = {"a": 1}
    assert prefill.budget == {"a": 1}
    assert encoder.mesh == "mesh"
