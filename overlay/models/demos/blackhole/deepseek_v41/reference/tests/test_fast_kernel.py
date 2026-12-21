import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel
import fast_kernels


def test_fast_quantized_gemm_and_cache():
    torch.manual_seed(91)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        fast_kernels.configure(cache_bytes=1024**2)
        x = torch.randn(3, 128)
        a, sa = kernel.act_quant(x)
        fp4, s4 = kernel.fp4_act_quant(torch.randn(32, 128))
        actual = fast_kernels.fp4_gemm(a, sa, fp4, s4)
        expected = torch.nn.functional.linear(
            a.float() * sa.float().repeat_interleave(128, -1),
            kernel._fp4_decode(fp4) * s4.float().repeat_interleave(32, -1),
        ).bfloat16()
        assert torch.equal(actual, expected)
        assert torch.equal(actual, fast_kernels.fp4_gemm(a, sa, fp4, s4))
        assert fast_kernels.stats()["operations"]["cache_hits"]["calls"] == 1
        fp8 = torch.randn(32, 128).to(torch.float8_e4m3fn)
        s8 = torch.rand(1, 1, dtype=torch.float32)
        actual = fast_kernels.fp8_gemm(a, sa, fp8, s8)
        expected = torch.nn.functional.linear(
            a.float() * sa.float().repeat_interleave(128, -1), fp8.float() * s8
        ).bfloat16()
        assert torch.equal(actual, expected)
    finally:
        torch.set_default_dtype(previous)
        fast_kernels.configure()


def test_fast_attention_matches_strict_small():
    torch.manual_seed(74)
    q = torch.randn(1, 3, 2, 8).bfloat16()
    kv = torch.randn(1, 80, 8).bfloat16()
    ids = torch.randint(0, 80, (1, 3, 70), dtype=torch.int32)
    ids[:, 1, :] = -1
    sink = torch.randn(2)
    actual = fast_kernels.sparse_attn(q, kv, sink, ids, 0.4)
    expected = kernel._STRICT["sparse_attn"](q, kv, sink, ids, 0.4)
    assert torch.equal(actual, expected)


def test_wrapper_float32_dense_and_einsum():
    fast_kernels.configure(cache_bytes=1024**2)
    module = SimpleNamespace(linear=lambda x, w, b=None: torch.nn.functional.linear(x, w, b), torch=torch)
    fast_kernels.install(module)
    try:
        x = torch.randn(2, 8).bfloat16()
        w = torch.randn(4, 8).bfloat16()
        assert torch.equal(module.linear(x, w), torch.nn.functional.linear(x.float(), w.float()).bfloat16())
        q = torch.randn(1, 2, 2, 8).bfloat16()
        w = torch.randn(2, 4, 8).bfloat16()
        assert torch.equal(
            module.torch.einsum("bsgd,grd->bsgr", q, w), torch.einsum("bsgd,grd->bsgr", q.float(), w.float()).bfloat16()
        )
    finally:
        fast_kernels.uninstall(module)
        fast_kernels.configure()


def test_cache_bounded_and_mode_selection():
    fast_kernels.configure(cache_bytes=32)
    first = torch.ones(2, 4, dtype=torch.bfloat16)
    second = torch.zeros(2, 4, dtype=torch.bfloat16)
    fast_kernels.register_model(
        SimpleNamespace(
            named_parameters=lambda: [
                ("layers.0.ffn.experts.0.w1.weight", first),
                ("layers.0.ffn.experts.1.w1.weight", second),
            ]
        )
    )
    fast_kernels._cached(first)
    fast_kernels._cached(second)
    assert fast_kernels.stats()["cache_bytes"] <= 32
    assert fast_kernels.stats()["operations"]["cache_evictions"]["calls"] == 1
    kernel.set_mode("fast")
    assert kernel.fp4_gemm is fast_kernels.fp4_gemm
    kernel.set_mode("strict")
    assert kernel.fp4_gemm is kernel._STRICT["fp4_gemm"]


def test_transform_scopes_shared_fp8_and_preserves_other_weights():
    from bfp4 import roundtrip

    torch.manual_seed(44)
    weight = torch.randn(32, 32).to(torch.float8_e4m3fn)
    other = weight.clone()
    scale = torch.ones(1, 1, dtype=torch.float32)
    model = SimpleNamespace(named_parameters=lambda: [("layers.0.ffn.shared_experts.w1.weight", weight)])
    fast_kernels.register_model(model)
    try:
        fast_kernels.configure(weight_transform="bf4")
        transformed = fast_kernels._cached(weight, scale, "fp8", 32)
        assert torch.equal(transformed, roundtrip(weight.float(), variant="bf4"))
        assert torch.equal(fast_kernels._cached(other, scale, "fp8", 32), other.float())
        fast_kernels.configure(weight_transform="exact")
        assert torch.equal(fast_kernels._cached(weight, scale, "fp8", 32), weight.float())
    finally:
        fast_kernels.register_model(SimpleNamespace(named_parameters=lambda: []))
        fast_kernels.configure()


def test_byte_lookup_dequantization_exact():
    torch.manual_seed(61)
    packed = torch.randint(0, 256, (64, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = (2.0 ** torch.randint(-20, 20, (64, 8)).float()).to(torch.float8_e8m0fnu)
    expected = kernel._fp4_decode(packed) * scale.float().repeat_interleave(32, -1)
    assert torch.equal(fast_kernels._dequantize_fp4(packed, scale), expected)
    import pytest

    with pytest.raises(ValueError, match="require fast"):
        kernel.set_mode("strict", weight_transform="bf4")
