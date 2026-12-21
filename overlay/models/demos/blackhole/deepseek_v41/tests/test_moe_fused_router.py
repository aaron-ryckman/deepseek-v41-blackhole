# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the FP32 router tail."""

import torch


def test_tail_selection_bias_does_not_change_weights():
    from models.demos.blackhole.deepseek_v41.tt.moe_router import router_tail_reference

    logits = torch.zeros(2, 384)
    bias = torch.arange(384).float()
    weights, picks = router_tail_reference(logits, bias)
    assert picks.tolist() == [[383, 382, 381, 380, 379, 378]] * 2
    torch.testing.assert_close(weights, torch.full((2, 6), 0.25))


def test_tail_ties_choose_lower_expert_id():
    from models.demos.blackhole.deepseek_v41.tt.moe_router import router_tail_reference

    weights, picks = router_tail_reference(torch.zeros(32, 384), torch.zeros(384))
    assert picks.tolist() == [list(range(6))] * 32
    assert torch.isfinite(weights).all()


def test_tail_matches_composed_math_for_untied_scores():
    from models.demos.blackhole.deepseek_v41.tt.moe_router import router_tail_reference

    gen = torch.Generator().manual_seed(41)
    logits = torch.randn(32, 384, generator=gen) * 8
    bias = torch.randn(384, generator=gen)
    scores = torch.nn.functional.softplus(logits).sqrt()
    expected_picks = torch.topk(scores + bias, 6, sorted=True).indices
    selected = scores.gather(-1, expected_picks)
    expected_weights = selected / selected.sum(-1, keepdim=True) * 1.5
    weights, picks = router_tail_reference(logits, bias)
    torch.testing.assert_close(picks, expected_picks)
    torch.testing.assert_close(weights, expected_weights)
