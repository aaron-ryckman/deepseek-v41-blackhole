# SPDX-License-Identifier: Apache-2.0
"""Requesting extra candidate ranks must keep the six active picks and weights unchanged."""

import torch

from models.demos.blackhole.deepseek_v41.tt.moe_router import _predictor_top_k, router_tail_reference


def test_topk_preserves_original_six_and_weights():
    generator = torch.Generator().manual_seed(41)
    logits = torch.randn(32, 512, generator=generator)
    bias = torch.randn(512, generator=generator)
    original_w, original_i = router_tail_reference(logits, bias)
    for count in (6, 12, 16):
        weights, ids = router_tail_reference(logits, bias, top_k=count)
        assert torch.equal(weights, original_w)
        assert torch.equal(ids[:, :6], original_i)
    _, ids = router_tail_reference(torch.zeros(1, 512), torch.zeros(512), top_k=12)
    assert ids.tolist() == [list(range(12))]
    assert _predictor_top_k(False, 12) == 6
    assert _predictor_top_k(True, 12) == 12
