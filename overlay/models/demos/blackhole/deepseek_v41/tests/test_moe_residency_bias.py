# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import (
    ResidencyBias,
    biased_routes,
    physical_mask,
    selection_bias,
)


def test_zero_epsilon_is_bitwise_default_and_weights_unbiased():
    torch.manual_seed(7)
    scores = torch.rand(384) + 0.1
    base = torch.randn(384) * 0.01
    mask = torch.arange(384) % 2 == 0
    effective, mean = selection_bias(base, None, None)
    assert torch.equal(effective.view(torch.int32), base.view(torch.int32)) and mean is None
    weights, picks, _ = biased_routes(scores, base, mask)
    expected = torch.argsort(scores + base, descending=True, stable=True)[:6]
    assert torch.equal(picks, expected)
    total = torch.zeros((), dtype=torch.float32)
    for value in scores[expected]:
        total += value
    assert torch.equal(weights, scores[expected] / total * 1.5)


def test_bonus_uses_current_baseline_top6_and_preserves_unbiased_weights():
    scores = torch.ones(384)
    scores[:6] = 1.001
    base = torch.zeros(384)
    mask = torch.zeros(384, dtype=torch.bool)
    mask[96:102] = True
    weights, picks, mean = biased_routes(scores, base, mask, epsilon=0.005)
    assert picks.tolist() == list(range(96, 102))
    assert mean == pytest.approx(1.001)
    assert torch.equal(weights, torch.full((6,), 0.25))


def test_base_never_accumulates_and_rows_are_explicit():
    controller = ResidencyBias(torch.zeros(384), epsilon=0.01)
    residency = [[0], [96], [192], [288]]
    with pytest.raises(RuntimeError, match="missing or stale"):
        controller.host_bias(residency, row_id=0)
    controller.stage_row(0, torch.ones(384))
    first, _ = controller.host_bias(residency, row_id=0)
    second, _ = controller.host_bias(residency, row_id=0)
    assert torch.equal(first, second) and first[0] == 0.01 and controller.base_bias.sum() == 0
    controller.stage_row(1, torch.full((384,), 2.0))
    current, _ = controller.host_bias(residency, row_id=1)
    assert current[0] == 0.02
    with pytest.raises(RuntimeError, match="missing or stale"):
        controller.host_bias(residency, row_id=0)
    controller.invalidate_row()
    with pytest.raises(RuntimeError, match="missing or stale"):
        controller.host_bias(residency, row_id=1)


@pytest.mark.parametrize("epsilon", [-0.1, float("nan"), float("inf")])
def test_invalid_epsilon(epsilon):
    with pytest.raises(ValueError):
        ResidencyBias(torch.zeros(384), epsilon=epsilon)


def test_physical_mask_owner_and_uniqueness():
    assert physical_mask([[0], [96], [192], [288]]).sum() == 4
    with pytest.raises(ValueError):
        physical_mask([[0, 0], [], [], []])
    with pytest.raises(ValueError):
        physical_mask([[96], [], [], []])
    with pytest.raises(ValueError, match="rows=1"):
        ResidencyBias(torch.zeros(384), rows=2)


def test_pager_publication_hook_is_after_landed_mapping_and_before_future():
    from models.demos.blackhole.deepseek_v41.tt.moe_background_pager import BackgroundPager
    from models.demos.blackhole.deepseek_v41.tests.test_moe_background_pager import Backend

    backend = Backend()
    calls = []

    def hook(physical, *, cq_id):
        assert cq_id == 1 and 2 in physical.residency[0]
        calls.append(2)

    with BackgroundPager({0: backend}, lambda l, e: {"x": b"pages"}, publication_hooks={0: hook}) as pager:
        pager.request(0, 2, demand=True).result(timeout=2)
        assert calls == [2]


def test_reference_matches_existing_bias_operand_fp32_association():
    scores = torch.full((384,), 0.5)
    base = torch.zeros(384)
    scores[0], base[0] = 1e8, -1e8
    resident = torch.zeros(384, dtype=torch.bool)
    resident[0] = True
    effective, mean = selection_bias(base, scores, resident, epsilon=2)
    _, picks, _ = biased_routes(scores, base, resident, epsilon=2)
    assert mean == 0.5 and picks.tolist() == list(range(1, 7))
    assert (scores + effective)[0] == 0
    assert ((scores + base) + resident.float())[0] == 1


def test_base_bias_cannot_accumulate_through_public_snapshot():
    controller = ResidencyBias(torch.zeros(384), epsilon=0.1)
    snapshot = controller.base_bias
    snapshot.add_(10)
    assert controller.base_bias.sum() == 0


def test_calibrated_scale_needs_no_serving_row_and_never_updates_from_scores():
    controller = ResidencyBias(
        torch.zeros(384), epsilon=0.01, calibrated_top6_mean=2.0, scale_provenance="separate calibration dataset"
    )
    residency = [[0], [96], [192], [288]]
    initial, mean = controller.host_bias(residency)
    assert mean == 2.0 and initial[0] == 0.02
    controller.stage_row("ignored-in-calibrated-mode", torch.full((384,), 99.0))
    after, _ = controller.host_bias(residency)
    assert torch.equal(initial, after)
    controller.invalidate_row()
    assert torch.equal(initial, controller.host_bias(residency)[0])
