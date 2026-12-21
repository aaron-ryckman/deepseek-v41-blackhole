"""Small independent scalar oracles for the CPU shim."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


def f32(x):
    return torch.tensor(x, dtype=torch.float32).item()


def fp4_scalar(x):
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    code = min(range(8), key=lambda i: (abs(abs(x) - levels[i]), i % 2))
    return code | (8 if math.copysign(1.0, x) < 0 else 0)


@pytest.mark.parametrize("rounded", [False, True])
def test_act_quant(rounded):
    torch.manual_seed(3)
    x = torch.randn(2, 256).bfloat16()
    x[0, :128] = 0
    q, s = kernel.act_quant(x, scale_fmt="ue8m0" if rounded else None)
    expected = torch.empty_like(x, dtype=torch.float32)
    for row in range(2):
        for block in range(2):
            vals = x[row, block * 128 : (block + 1) * 128].tolist()
            scale = f32(f32(max(max(abs(v) for v in vals), 1e-4)) * f32(1 / 448))
            if rounded:
                scale = 2.0 ** math.ceil(math.log2(scale))
            assert s[row, block].item() == scale
            for j, value in enumerate(vals):
                expected[row, block * 128 + j] = (
                    torch.tensor(max(-448.0, min(448.0, f32(value / scale)))).to(torch.float8_e4m3fn).float()
                )
    assert torch.equal(q.float(), expected)
    restored = x.clone()
    assert kernel.act_quant(restored, scale_fmt="ue8m0" if rounded else None, inplace=True) is restored
    assert torch.equal(restored, (expected.reshape(2, 2, 128) * s.unsqueeze(-1)).reshape(x.shape).bfloat16())


@pytest.mark.parametrize("dtype", [torch.float8_e8m0fnu, torch.float8_e4m3fn])
def test_fp4_quant(dtype):
    torch.manual_seed(9)
    x = torch.randn(2, 64).bfloat16()
    x[0, :32] = 0
    q, scales = kernel.fp4_act_quant(x, scale_dtype=dtype)
    expected = torch.empty(2, 32, dtype=torch.uint8)
    for row in range(2):
        for block in range(2):
            vals = x[row, block * 32 : (block + 1) * 32].tolist()
            maximum = max(abs(v) for v in vals)
            if dtype == torch.float8_e4m3fn:
                scale = torch.tensor(f32(max(maximum, 6 * 2.0**-9) / 6)).to(dtype).float().item()
            else:
                scale = 2.0 ** math.ceil(math.log2(f32(max(maximum, 6 * 2.0**-126) * f32(1 / 6))))
            assert scales[row, block].float().item() == scale
            codes = [fp4_scalar(max(-6.0, min(6.0, f32(v / scale)))) for v in vals]
            for j in range(16):
                expected[row, block * 16 + j] = codes[2 * j] | codes[2 * j + 1] << 4
    assert torch.equal(q.view(torch.uint8), expected)
    y = x.clone()
    kernel.fp4_act_quant(y, inplace=True, scale_dtype=dtype)
    assert torch.equal(
        y, (kernel._fp4_decode(q).reshape(2, 2, 32) * scales.float().unsqueeze(-1)).reshape(x.shape).bfloat16()
    )


@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.parametrize("block", [32, 128])
def test_gemm(fp4, block):
    torch.manual_seed(2)
    a = torch.randint(-4, 5, (2, 256)).float().to(torch.float8_e4m3fn)
    sa = torch.rand(2, 256 // block)
    if fp4:
        codes = torch.randint(0, 256, (3, 128), dtype=torch.uint8)
        b = codes.view(torch.float4_e2m1fn_x2)
        sb = torch.rand(3, 8)
        actual = kernel.fp4_gemm(a, sa, b, sb, act_block_size=block)
    else:
        b = torch.randint(-4, 5, (3, 256)).float().to(torch.float8_e4m3fn)
        sb = torch.rand(1, 256 // block)
        actual = kernel.fp8_gemm(a, sa, b, sb, block_size=block)
    expected = torch.zeros(2, 3)
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    stride = 32 if fp4 else block
    for i in range(2):
        for j in range(3):
            acc = 0.0
            for start in range(0, 256, stride):
                part = 0.0
                for k in range(start, start + stride):
                    if fp4:
                        code = (int(codes[j, k // 2]) >> (4 * (k % 2))) & 15
                        w = levels[code & 7] * (-1 if code & 8 else 1)
                    else:
                        w = b[j, k].float().item()
                    part = f32(part + f32(a[i, k].float().item() * w))
                sw = sb[j, start // 32] if fp4 else sb[j // block, start // block]
                acc = f32(acc + f32(f32(part * sa[i, start // block].item()) * sw.item()))
            expected[i, j] = acc
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("iterations", [1, 3, 20])
def test_sinkhorn(iterations):
    torch.manual_seed(4)
    mixes = torch.randn(1, 2, 24)
    scale, base = torch.randn(3), torch.randn(24)
    pre, post, actual = kernel.hc_split_sinkhorn(mixes, scale, base, sinkhorn_iters=iterations)
    for token in range(2):
        values = mixes[0, token].tolist()
        for j in range(4):
            assert pre[0, token, j].item() == pytest.approx(
                1 / (1 + math.exp(-f32(f32(values[j] * scale[0].item()) + base[j].item()))) + 1e-6, abs=2e-7
            )
            assert post[0, token, j].item() == pytest.approx(
                2 / (1 + math.exp(-f32(f32(values[j + 4] * scale[1].item()) + base[j + 4].item()))), abs=2e-7
            )
        c = [
            [f32(f32(values[8 + i * 4 + j] * scale[2].item()) + base[8 + i * 4 + j].item()) for j in range(4)]
            for i in range(4)
        ]
        for i in range(4):
            row = [math.exp(v - max(c[i])) for v in c[i]]
            c[i] = [v / sum(row) + 1e-6 for v in row]
        for it in range(iterations):
            if it:
                c = [[v / (sum(row) + 1e-6) for v in row] for row in c]
            cols = [sum(c[i][j] for i in range(4)) + 1e-6 for j in range(4)]
            c = [[c[i][j] / cols[j] for j in range(4)] for i in range(4)]
        torch.testing.assert_close(actual[0, token], torch.tensor(c), rtol=2e-6, atol=2e-7)


def test_sparse_attention():
    torch.manual_seed(8)
    q = torch.randn(1, 2, 2, 8).bfloat16()
    kv = torch.randn(1, 80, 8).bfloat16()
    ids = torch.randint(0, 80, (1, 2, 70), dtype=torch.int32)
    ids[0, 0, ::3] = -1
    ids[0, 1] = -1
    sink = torch.tensor([0.3, -0.7])
    actual = kernel.sparse_attn(q, kv, sink, ids, 0.4)
    expected = torch.zeros_like(q)
    for pos in range(2):
        for head in range(2):
            maximum, total, out = -1e30, 0.0, [0.0] * 8
            for start in range(0, 70, 64):
                indices = ids[0, pos, start : start + 64].tolist()
                scores = [
                    (
                        f32(sum(q[0, pos, head, k].float().item() * kv[0, j, k].float().item() for k in range(8)) * 0.4)
                        if j != -1
                        else -math.inf
                    )
                    for j in indices
                ]
                updated = max(maximum, max(scores))
                correction = math.exp(maximum - updated)
                probabilities = [math.exp(v - updated) for v in scores]
                total = total * correction + sum(probabilities)
                for k in range(8):
                    out[k] = out[k] * correction + sum(
                        torch.tensor(p).bfloat16().float().item() * kv[0, j, k].float().item()
                        for p, j in zip(probabilities, indices)
                        if j != -1
                    )
                maximum = updated
            denom = total + math.exp(float(sink[head]) - maximum) if maximum > -1e29 else math.inf
            expected[0, pos, head] = torch.tensor([v / denom for v in out]).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fp4_gemm_bfloat16_default():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        x = torch.ones(1, 32)
        a, sa = kernel.act_quant(x, block_size=32)
        b, sb = kernel.fp4_act_quant(x)
        result = kernel.fp4_gemm(a, sa, b, sb, act_block_size=32)
        assert result.dtype == torch.bfloat16
        assert result.item() == 32.0
    finally:
        torch.set_default_dtype(previous)
