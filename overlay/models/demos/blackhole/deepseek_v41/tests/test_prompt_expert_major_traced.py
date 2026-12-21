# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the expert-major traced prompt pass. The switch is off unless a test sets it."""

import inspect

import pytest

from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags, visible_fields
from models.demos.blackhole.deepseek_v41.tt.prompt_expert_major_traced import (
    SWITCH,
    count_experts,
    layer_steps,
    note_expert_major,
    pass_steps,
    snapshot_tensors,
    traced_bounds,
    armed,
)
from models.demos.blackhole.deepseek_v41.tt.prompt_trace import REPLAY_DEVICE_MS, removed_ms
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

WIDTH = "QWEN38_DS41_PROMPT_TRACE_ROWS"
STATS = "QWEN38_DS41_FID_STATS"
NAMES = ("expert_major_em_traced_passes", "expert_major_em_experts")


@pytest.fixture(autouse=True)
def _switch_off(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(WIDTH, raising=False)
    monkeypatch.delenv(STATS, raising=False)


def test_width_32_and_switch_off_are_not_armed(monkeypatch):
    assert armed() is False
    assert "attend_to_ffn" not in inspect.getsource(RowPlan.body)
    assert "finish_ffn" not in inspect.getsource(RowPlan.body)
    monkeypatch.setenv(SWITCH, "1")
    assert armed() is False
    assert armed(32) is False
    assert armed(256) is False
    monkeypatch.setenv(WIDTH, "64")
    assert armed() is True
    assert armed(128) is True
    monkeypatch.setenv(WIDTH, "32")
    assert armed() is False


def test_fields_stay_hidden_until_the_wide_pass_is_armed(monkeypatch):
    assert set(NAMES).isdisjoint(visible_fields())
    assert SWITCH not in active_flags()
    monkeypatch.setenv(STATS, "1")
    before = (COUNTERS.expert_major_em_traced_passes, COUNTERS.expert_major_em_experts)
    note_expert_major(1, 4)
    assert (COUNTERS.expert_major_em_traced_passes, COUNTERS.expert_major_em_experts) == before
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(WIDTH, "32")
    assert set(NAMES).isdisjoint(visible_fields())
    note_expert_major(1, 4)
    assert (COUNTERS.expert_major_em_traced_passes, COUNTERS.expert_major_em_experts) == before
    monkeypatch.setenv(WIDTH, "128")
    assert set(NAMES) <= set(visible_fields())
    assert active_flags()[SWITCH] == "1"
    note_expert_major(1, 4)
    assert COUNTERS.expert_major_em_traced_passes == before[0] + 1
    assert COUNTERS.expert_major_em_experts == before[1] + 4
    monkeypatch.delenv(STATS)
    passed, experts = COUNTERS.expert_major_em_traced_passes, COUNTERS.expert_major_em_experts
    note_expert_major(1, 9)
    assert (COUNTERS.expert_major_em_traced_passes, COUNTERS.expert_major_em_experts) == (passed, experts)


def test_pass_order_is_pre_then_one_moe_then_post_per_layer():
    assert layer_steps(2) == (("pre", 0), ("pre", 1), ("moe", None), ("post", 0), ("post", 1))
    steps = pass_steps(2, 2)
    assert steps[:5] == tuple((kind, 0, group) for kind, group in layer_steps(2))
    assert steps[5:10] == tuple((kind, 1, group) for kind, group in layer_steps(2))
    assert steps[10:] == (("boundary", 2, 0), ("boundary", 2, 1))


def test_count_experts_uses_the_true_half_once_per_layer():
    rows = [
        [
            [[1, 1, 2, 2, 3, 3], [1, 4, 4, 4, 4, 4]],
            [[5, 5, 5, 5, 5, 5]],
        ],
        [
            [[9, 9, 9, 9, 9, 9], [9, 9, 9, 9, 9, 9]],
            [[8, 8, 8, 8, 8, 8]],
        ],
    ]
    assert count_experts(rows) == 5
    assert count_experts([]) == 0


def test_snapshot_keeps_slots_and_slabs_and_skips_last():
    class Tensor:
        def __init__(self, name):
            self.name = name
            self.shape = (1,)

    slab = Tensor("slab")
    slot = Tensor("slot")
    picked = Tensor("picked")
    last = Tensor("last")
    plan = type("Plan", (), {})()
    plan._prompt_slots = [type("Slot", (), {"get": lambda self, slot=slot: slot})()]
    plan.slabs = {0: slab, 4: slab}
    plan.selected = {}
    plan.masks = {0: slab}
    plan.slab_segments = {}
    plan.narrow_masks = {}
    plan.cards = type("Cards", (), {})()
    plan.cards.picked = {4: [picked]}
    plan.cards.last = {4: [last]}
    found = snapshot_tensors(plan)
    assert slab in found and slot in found and picked in found
    assert last not in found
    assert found.count(slab) == 1


def test_bounds_quote_the_traced_32_row_pass():
    bounds = traced_bounds(4)
    low, high = removed_ms(4)
    assert bounds["micro_device_ms"] == REPLAY_DEVICE_MS == 53.0
    assert bounds["wide_device_ms"] == 212.0
    assert bounds["wide_low_ms_per_32"] == low == pytest.approx(5.925)
    assert bounds["wide_high_ms_per_32"] == high == pytest.approx(27.825)
