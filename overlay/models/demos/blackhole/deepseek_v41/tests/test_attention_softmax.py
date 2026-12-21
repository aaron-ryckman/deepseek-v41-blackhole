"""Compare the attention dispatch paths with host arithmetic at the device boundaries."""

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def attention_host(monkeypatch):
    import torch
    from models.demos.blackhole.deepseek_v41.tt import row_plan

    monkeypatch.setenv("DS41_SOFTMAX_NOMAX", "")
    monkeypatch.setenv("QWEN38_DS41_SOFTMAX_NOMAX", "")
    monkeypatch.setattr(row_plan, "attention_grid", lambda: {})
    arithmetic = SimpleNamespace(
        bfloat16=torch.bfloat16, float32=torch.float32,
        max=torch.amax, sum=torch.sum, maximum=torch.maximum, subtract=torch.subtract,
        exp=torch.exp, add=torch.add, typecast=lambda x, dtype: x.to(dtype),
        matmul=lambda a, b, **kw: torch.matmul(a.float(), b.float()),
        divide=lambda a, b, **kw: a / b,
    )
    monkeypatch.setitem(sys.modules, "ttnn", arithmetic)
    calls = []

    def island(scores, sink, *, split=None):
        calls.append(split)
        maximum = torch.maximum(scores.amax(-1, keepdim=True), sink)
        exp = torch.exp(scores - maximum)
        denominator = exp.sum(-1, keepdim=True) + torch.exp(sink - maximum)
        parts = (exp,) if split is None else (exp[..., :split], exp[..., split:])
        return parts, denominator

    module = SimpleNamespace(attention_softmax=island, softmax_fits=lambda scores, sink: True)
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41.tt.fused.attention_softmax", module)
    return row_plan, module, calls


@pytest.mark.parametrize("rows", [1, 5, 9, 32])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("own", [False, True])
def test_attention_dispatch_preserves_sink_masks_and_post_numerator_divide(
    attention_host, monkeypatch, rows, bf16, own
):
    import torch

    row_plan, module, calls = attention_host
    generator = torch.Generator().manual_seed(7)
    scores = torch.randn((1, rows, 2, 64), generator=generator)
    scores[:, 0, 0, :] = -torch.inf  # Only the sink is visible: output must be zero.
    scores[..., 32:48] = -torch.inf  # Closed slab ids must never acquire a value contribution.
    sink = torch.tensor([[[[3.0], [-2.0]]]])
    ring = torch.randn((1, 1, 32, 8), generator=generator)
    slab = torch.randn((1, rows, 32, 8), generator=generator)
    combined = torch.cat((ring.expand(1, rows, 32, 8), slab), dim=-2)
    base = SimpleNamespace(
        activation_quantization=False,
        sink=sink,
        probability_bf16=bf16,
        config=SimpleNamespace(ring_size=32),
        kernel=None,
    )
    attention = row_plan.RowAttention(base, rows)
    attend = lambda: attention.attend_own(scores, ring, slab) if own else attention.attend(scores, combined)
    monkeypatch.setenv("QWEN38_DS41_SOFTMAX_FUSE", "0")
    expected = attend()
    assert not calls
    monkeypatch.setenv("QWEN38_DS41_SOFTMAX_FUSE", "1")
    actual = attend()
    assert calls == [32 if own else None]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.count_nonzero(actual[:, 0, 0]) == 0
    # A geometry guard must route to the original composed arithmetic, even when enabled.
    calls.clear()
    monkeypatch.setattr(module, "softmax_fits", lambda scores, sink: False)
    torch.testing.assert_close(attend(), expected, rtol=0, atol=0)
    assert not calls


@pytest.mark.parametrize("own", [False, True])
def test_existing_no_max_mode_bypasses_the_island(attention_host, monkeypatch, own):
    import torch

    row_plan, module, calls = attention_host
    monkeypatch.setenv("QWEN38_DS41_SOFTMAX_NOMAX", "separate")
    base = SimpleNamespace(
        activation_quantization=False,
        sink=torch.zeros(1, 1, 2, 1),
        probability_bf16=False,
        config=SimpleNamespace(ring_size=32),
        kernel=None,
    )
    attention = row_plan.RowAttention(base, 1)
    scores = torch.ones(1, 1, 2, 64)
    values = torch.ones(1, 1, 64, 8)
    attend = lambda: (
        attention.attend_own(scores, values[..., :32, :], values[..., 32:, :])
        if own
        else attention.attend(scores, values)
    )
    monkeypatch.setenv("QWEN38_DS41_SOFTMAX_FUSE", "0")
    expected = attend()
    monkeypatch.setenv("QWEN38_DS41_SOFTMAX_FUSE", "1")
    torch.testing.assert_close(attend(), expected, rtol=0, atol=0)
    assert not calls
