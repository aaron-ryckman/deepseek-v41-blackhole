# SPDX-License-Identifier: Apache-2.0
"""Validate routing and FP4 fallback on small synthetic host inputs."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def moe(monkeypatch):
    # Import the real routing code without initializing the accelerator library.
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    path = Path(__file__).resolve().parents[1] / "tt/moe.py"
    spec = importlib.util.spec_from_file_location("host_moe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unequal_owner_slots_keep_global_ids_and_empty_sentinels(moe):
    assert moe.DS41MoE._slot_ids([[51, 95], [], [226], [359]]) == ((51, -1, 226, 359), (95, -1, -1, -1))
    assert torch.tensor([359], dtype=torch.float32).item() == 359


def test_eager_missing_route_raises_before_expert_work(moe):
    class Router:
        def forward(self, x, trace_safe=True):
            return None

        def route_readback(self):
            return torch.tensor([[359]])

    model = moe.DS41MoE.__new__(moe.DS41MoE)
    model.router = Router()
    model.residency = ((), (), (), ())
    model._local_partial = lambda x: pytest.fail("missing route reached expert computation")
    with pytest.raises(RuntimeError, match="oracle residency miss"):
        model.forward(None, trace_safe=False)


def test_oracle_residency_miss_raises(moe):
    with pytest.raises(RuntimeError, match="oracle residency miss"):
        moe.DS41MoE.assert_resident_picks(torch.tensor([[51, 55, 95, 98, 150, 226]]), [[51, 55, 95], [98, 150], [], []])


def test_fp4_decode_fallback_without_native_helper(moe, monkeypatch):
    from models.demos.blackhole.deepseek_v41.reference import fast_kernels
    from models.demos.blackhole.deepseek_v41.reference.loader import dequantize_weight

    monkeypatch.setattr(fast_kernels, "_native_decoder", lambda: None)
    packed = torch.arange(64, dtype=torch.int8).reshape(2, 32)
    scale = torch.ones(2, 2).to(torch.float8_e8m0fnu)
    expected = dequantize_weight(packed, scale)
    for weight in (packed, packed.view(torch.uint8), packed.view(torch.float4_e2m1fn_x2)):
        actual, backend = moe._decode_routed_weight(weight, scale)
        assert backend == "torch"
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unbiased_normalization(moe):
    weight = torch.zeros(384, 5120)
    bias = torch.arange(384).float()
    weights, picks = moe.DS41Router.golden(torch.zeros(2, 5120), weight, bias)
    assert picks.tolist() == [[383, 382, 381, 380, 379, 378]] * 2
    torch.testing.assert_close(weights, torch.full((2, 6), 0.25))
