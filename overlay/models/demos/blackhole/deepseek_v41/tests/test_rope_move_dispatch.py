"""Check host dispatch with arithmetic doubles that never run the JIT kernel."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def host(monkeypatch):
    import torch
    from models.demos.blackhole.deepseek_v41.tt import row_plan

    monkeypatch.delenv("QWEN38_DS41_ATTN_RMS_OFFSET", raising=False)

    monkeypatch.delenv("DS41_SOFTMAX_NOMAX", raising=False)
    monkeypatch.delenv("QWEN38_DS41_SOFTMAX_NOMAX", raising=False)
    monkeypatch.setattr(row_plan, "row_heads_enabled", lambda: True)
    calls, rotations, casts = [], [], []

    def rotate(value, phases, *, inverse=False, target=False):
        rotations.append((inverse, target))
        rows = phases.shape[2]
        cos, sin = phases[0, 0, :, :32], phases[0, 0, :, 32:]
        if inverse:
            sin = -sin
        if value.shape[1] == rows:
            cos, sin = cos[None, :, None], sin[None, :, None]
        else:
            cos, sin = cos[None, None], sin[None, None]
        pairs = value.float()[..., -64:].reshape(*value.shape[:-1], 32, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        tail = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
        return torch.cat((value[..., :-64], tail.to(torch.bfloat16)), -1)

    def split(value, groups):
        rows, heads, dim = value.shape[1:]
        wide = value.reshape(1, 1, rows, heads * dim)
        return list(wide.chunk(groups, -1))

    fused = "models.demos.blackhole.deepseek_v41.tt.fused"
    row_heads = SimpleNamespace(
        rows_to_heads=lambda value, heads, dim: value.reshape(1, value.shape[2], heads, dim),
        heads_to_groups=split,
    )
    monkeypatch.setitem(sys.modules, fused + ".rope_rows", SimpleNamespace(rope_rows=rotate))
    monkeypatch.setitem(sys.modules, fused + ".row_heads", row_heads)

    def cast(value, dtype):
        casts.append(value)
        return value.to(torch.bfloat16)

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(bfloat16=torch.bfloat16, typecast=cast))

    # The normalizer imports TTNN at module scope. Restore its original binding after each test.
    name = row_plan.__package__ + ".attention_norm_inputs"
    spec = importlib.util.spec_from_file_location(name, Path(row_plan.__file__).with_name("attention_norm_inputs.py"))
    normalizer = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, normalizer)
    spec.loader.exec_module(normalizer)

    def forward(value, phases, heads, dim):
        calls.append(("forward", value, phases, heads, dim))
        return rotate(value.reshape(1, value.shape[2], heads, dim), phases)

    def inverse(value, phases, groups):
        calls.append(("inverse", value, phases, groups))
        return split(rotate(value, phases, inverse=True), groups)

    module = SimpleNamespace(
        fits=lambda *args, **kwargs: True, rope_rows_to_heads=forward, rope_heads_to_groups=inverse
    )
    monkeypatch.setitem(sys.modules, fused + ".rope_move", module)
    return row_plan, module, calls, rotations, casts


def setup_attention(row_plan, rows, groups, *, target_rope=False):
    import torch

    generator = torch.Generator().manual_seed(12)
    heads, dim = 4, 96
    wide = torch.randn(1, 1, rows, heads * dim, generator=generator).to(torch.bfloat16)
    kv = torch.randn(1, 1, rows, dim, generator=generator).to(torch.bfloat16)
    phases = torch.randn(1, 1, rows, 64, generator=generator)
    config = SimpleNamespace(local_heads=heads, head_dim=dim, local_groups=groups, n_heads=heads, o_groups=groups)
    base = SimpleNamespace(
        activation_quantization=False,
        config=config,
        _qa_kv=lambda x: (x, kv),
        _norm=lambda value, weight: value,
        _linear=lambda *args, **kw: wide,
        qnorm=None,
        kvnorm=None,
        wqb=None,
        wqb_program=None,
    )
    return row_plan.RowAttention(base, rows, target_rope=target_rope), wide, phases


@pytest.mark.parametrize("rows", [5, 9, 32])
@pytest.mark.parametrize("groups", [1, 2])
def test_both_rope_move_pairs_preserve_layout_phase_and_cast_boundaries(host, monkeypatch, rows, groups):
    import torch

    row_plan, module, calls, rotations, casts = host
    attention, wide, phases = setup_attention(row_plan, rows, groups)
    monkeypatch.setenv("QWEN38_DS41_ROPE_MOVE_FUSE", "0")
    _, expected_q, _ = attention.project(wide, phases)
    attended = expected_q.float()
    expected_groups = attention.unrotate(attended, phases)
    assert not calls
    casts.clear()
    monkeypatch.setenv("QWEN38_DS41_ROPE_MOVE_FUSE", "1")
    _, actual_q, _ = attention.project(wide, phases)
    actual_groups = attention.unrotate(attended, phases)
    assert [call[0] for call in calls] == ["forward", "inverse"]
    assert calls[0][1] is wide and calls[0][2] is phases
    assert calls[1][2] is phases and calls[1][3] == groups
    assert len(casts) == 1 and casts[0] is attended
    torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=0)
    assert len(actual_groups) == groups
    for actual, expected in zip(actual_groups, expected_groups):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The new guard must leave the original paired operations available.
    calls.clear()
    module.fits = lambda *args, **kwargs: False
    _, fallback_q, _ = attention.project(wide, phases)
    fallback_groups = attention.unrotate(attended, phases)
    assert not calls
    torch.testing.assert_close(fallback_q, expected_q, rtol=0, atol=0)
    for actual, expected in zip(fallback_groups, expected_groups):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("value", [None, "0", "true", "2"])
def test_rope_move_requires_exact_one(host, monkeypatch, value):
    row_plan, module, calls, rotations, casts = host
    if value is None:
        monkeypatch.delenv("QWEN38_DS41_ROPE_MOVE_FUSE", raising=False)
    else:
        monkeypatch.setenv("QWEN38_DS41_ROPE_MOVE_FUSE", value)
    attention, wide, phases = setup_attention(row_plan, 5, 2)
    _, query, _ = attention.project(wide, phases)
    attention.unrotate(query.float(), phases)
    assert not calls


def test_single_row_retains_original_pair(host, monkeypatch):
    row_plan, module, calls, rotations, casts = host
    monkeypatch.setenv("QWEN38_DS41_ROPE_MOVE_FUSE", "1")
    attention, wide, phases = setup_attention(row_plan, 1, 2)
    _, query, _ = attention.project(wide, phases)
    attention.unrotate(query.float(), phases)
    assert not calls


@pytest.mark.parametrize("rows", [5, 9])
@pytest.mark.parametrize("target_rope", [False, True])
def test_target_rotation_context_follows_attention_owner(host, monkeypatch, rows, target_rope):
    row_plan, module, calls, rotations, casts = host
    monkeypatch.setenv("QWEN38_DS41_ROPE_MOVE_FUSE", "0")
    monkeypatch.setenv("QWEN38_ROPE_STACK2", "1")
    attention, wide, phases = setup_attention(row_plan, rows, 2, target_rope=target_rope)
    _, query, _ = attention.project(wide, phases)
    attention.unrotate(query.float(), phases)
    assert rotations == [(False, target_rope), (False, target_rope), (True, target_rope)]
