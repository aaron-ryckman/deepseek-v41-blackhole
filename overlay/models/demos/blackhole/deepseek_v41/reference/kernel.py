"""CPU implementations of the inference kernels.

Block sizes, rounding points, and the online attention recurrence follow the
upstream implementation. CPU GEMM reductions and transcendental functions can
round differently from accelerator instructions; cross-device bit identity is
not promised.
"""

import torch


def _pow2_scale(x):
    # Match fast_log2_ceil's IEEE exponent/mantissa construction, including
    # subnormals; quantizers clamp their inputs to the normal range first.
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((exponent + 127) << 23).view(torch.float32)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    assert x.shape[-1] % block_size == 0
    z = x.float().reshape(*x.shape[:-1], -1, block_size)
    maximum = z.abs().amax(-1).clamp_min(1e-4)
    s = maximum * (1.0 / 448.0)
    if scale_fmt is not None:
        s = _pow2_scale(s)
    q = (z / s.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s.unsqueeze(-1)).reshape(x.shape).to(x.dtype))
        return x
    return q.reshape(x.shape), s.to(scale_dtype)


def _fp4_decode(packed):
    raw = packed.view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), -1).reshape(*raw.shape[:-1], -1).long()
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=raw.device, dtype=torch.float32)
    return levels[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)


def _fp4_codes(x):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32)
    dist = (x.abs().unsqueeze(-1) - levels).abs()
    best = dist.argmin(-1)
    # Round ties to the code with even least-significant significand bit.
    other = (best + 1).clamp_max(7)
    tied = dist.gather(-1, other.unsqueeze(-1)).squeeze(-1) == dist.gather(-1, best.unsqueeze(-1)).squeeze(-1)
    best = torch.where(tied & ((best & 1) != 0), other, best)
    return (best | (torch.signbit(x).long() << 3)).to(torch.uint8)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    assert x.shape[-1] % block_size == 0
    z = x.float().reshape(*x.shape[:-1], -1, block_size)
    maximum = z.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        s = (maximum.clamp_min(6 * 2.0**-9) / 6).to(scale_dtype).float()
    else:
        s = _pow2_scale(maximum.clamp_min(6 * 2.0**-126) * (1.0 / 6))
    codes = _fp4_codes((z / s.unsqueeze(-1)).clamp(-6, 6)).reshape(x.shape)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous().view(torch.float4_e2m1fn_x2)
    if inplace:
        x.copy_((_fp4_decode(packed).reshape(z.shape) * s.unsqueeze(-1)).reshape(x.shape).to(x.dtype))
        return x
    return packed, s.to(scale_dtype)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    assert block_size in (32, 128)
    k, n = a.shape[-1], b.shape[0]
    assert k % block_size == 0
    assert a.is_contiguous() and b.is_contiguous() and a_s.is_contiguous() and b_s.is_contiguous()
    aa = a.reshape(-1, k)
    assert a_s.numel() == aa.shape[0] * (k // block_size)
    assert b_s.shape == ((n + block_size - 1) // block_size, k // block_size)
    scales = a_s.float().reshape(aa.shape[0], -1)
    out = torch.zeros(aa.shape[0], n, dtype=torch.float32)
    rows = torch.arange(n) // block_size
    for j, start in enumerate(range(0, k, block_size)):
        part = aa[:, start : start + block_size].float() @ b[:, start : start + block_size].float().T
        out += (part * scales[:, j : j + 1]) * b_s.float()[rows, j].unsqueeze(0)
    return out.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    assert act_block_size in (32, 128)
    k, n = a.shape[-1], b.shape[0]
    assert k % act_block_size == 0
    assert a.is_contiguous() and b.is_contiguous() and a_s.is_contiguous() and b_s.is_contiguous()
    aa = a.reshape(-1, k)
    assert a_s.numel() == aa.shape[0] * (k // act_block_size)
    assert b_s.shape == (n, k // 32)
    scales = a_s.float().reshape(aa.shape[0], -1)
    out = torch.zeros(aa.shape[0], n, dtype=torch.float32)
    for j, start in enumerate(range(0, k, 32)):
        weight = _fp4_decode(b[:, start // 2 : (start + 32) // 2].contiguous())
        part = aa[:, start : start + 32].float() @ weight.T
        out += (part * scales[:, j // (act_block_size // 32) : j // (act_block_size // 32) + 1]) * b_s[
            :, j
        ].float().unsqueeze(0)
    return out.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    h = hc_mult
    pre = torch.sigmoid(mixes[..., :h].float() * hc_scale[0] + hc_base[:h]) + eps
    post = 2 * torch.sigmoid(mixes[..., h : 2 * h].float() * hc_scale[1] + hc_base[h : 2 * h])
    comb = (mixes[..., 2 * h :].float() * hc_scale[2] + hc_base[2 * h :]).reshape(*mixes.shape[:-1], h, h)
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    b, s, h, d = q.shape
    result = torch.empty_like(q)
    # Bound temporary memory by query, as upstream does.
    for batch in range(b):
        for pos in range(s):
            maximum = torch.full((h,), -1e30, dtype=torch.float32)
            total = torch.zeros(h, dtype=torch.float32)
            out = torch.zeros(h, d, dtype=torch.float32)
            for start in range(0, topk_idxs.shape[-1], 64):
                indices = topk_idxs[batch, pos, start : start + 64].long()
                valid = indices != -1
                gathered = kv[batch, indices.clamp_min(0)].clone()
                gathered[~valid] = 0
                score = q[batch, pos].float() @ gathered.float().T
                score[:, ~valid] = -torch.inf
                score *= softmax_scale
                updated = torch.maximum(maximum, score.amax(-1))
                correction = torch.exp(maximum - updated)
                prob = torch.exp(score - updated.unsqueeze(-1))
                total = total * correction + prob.sum(-1)
                out = out * correction.unsqueeze(-1) + prob.to(torch.bfloat16).float() @ gathered.float()
                maximum = updated
            total += torch.exp(attn_sink.float() - maximum)
            result[batch, pos] = (out / total.unsqueeze(-1)).to(q.dtype)
    return result


_STRICT = {name: globals()[name] for name in ("fp4_gemm", "fp8_gemm", "sparse_attn")}
_MODE = "strict"


def set_mode(mode="fast", weight_transform="exact", cache_bytes=60_000_000_000):
    """Select strict block accumulation or fast dequantized float32 GEMM."""
    global _MODE
    if mode not in ("strict", "fast"):
        raise ValueError("Kernel mode must be strict or fast")
    if mode == "strict" and weight_transform not in ("exact", "none"):
        raise ValueError("Weight transforms require fast kernels")
    import fast_kernels

    fast_kernels.configure(weight_transform=weight_transform, cache_bytes=cache_bytes)
    _MODE = mode
    for name in _STRICT:
        globals()[name] = _STRICT[name] if mode == "strict" else getattr(fast_kernels, name)
    # Imports in the upstream module bind function objects, so refresh those too.
    import sys

    upstream = sys.modules.get("model")
    if upstream is not None:
        for name in _STRICT:
            setattr(upstream, name, globals()[name])
        if mode == "fast":
            fast_kernels.install(upstream)
        else:
            fast_kernels.uninstall(upstream)
