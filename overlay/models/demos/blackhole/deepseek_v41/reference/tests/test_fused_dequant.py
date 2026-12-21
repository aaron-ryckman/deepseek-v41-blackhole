"""Bitwise checks for optional fused FP4 decoding and ideal BFP4 rounding."""

import ctypes
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bfp4
import kernel


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def fused():
    path = Path(
        os.environ.get("QWEN38_REFERENCE_DEQUANT_FUSION_HELPER", os.environ.get("QWEN38_REFERENCE_DEQUANT_HELPER", ""))
    )
    if not path.is_file():
        pytest.skip("Optional fused helper has not been explicitly compiled")
    library = ctypes.CDLL(str(path))
    function = library.reference_dequant_fp4_e8m0_bfp4
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2 + [ctypes.c_int] * 2
    function.restype = ctypes.c_int

    def call(packed, scale, variant):
        output = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.float32)
        status = function(
            packed.data_ptr(), scale.data_ptr(), output.data_ptr(), *output.shape, int(variant == "bf4-dither"), 1
        )
        if status == 2:
            raise ValueError("BFP4 weights must be finite")
        if status:
            raise RuntimeError(f"Fused helper status {status}")
        return output

    return call


def exact_decode(packed, scale):
    return kernel._fp4_decode(packed) * scale.float().repeat_interleave(32, -1)


def assert_bits(actual, expected):
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither"])
def test_all_packed_codes_and_all_finite_scale_exponents(fused, variant):
    # Every finite E8M0 exponent and every finite E2M1 code. Only combinations
    # whose exact FP32 decode overflows are removed; those are checked below.
    scale_codes = torch.arange(255, dtype=torch.int64).repeat_interleave(16)
    n = scale_codes.numel()
    raw = (torch.arange(n)[:, None] % 16 + torch.arange(16)[None, :] * 16).to(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), -1).flatten(-2).long()
    binary_exponents = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])[codes & 7] + scale_codes[:, None] - 128
    codes = torch.where(((codes & 7) != 0) & (binary_exponents > 127), 0, codes)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = scale_codes.to(torch.uint8)[:, None].view(torch.float8_e8m0fnu)
    expected = bfp4._roundtrip_torch(exact_decode(packed, scale), variant)
    assert_bits(fused(packed, scale, variant), expected)


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither"])
@pytest.mark.parametrize("rows,columns", [(1, 32), (15, 64), (17, 96), (31, 32), (33, 64)])
def test_partial_faces_and_mixed_exponents(fused, variant, rows, columns):
    torch.manual_seed(rows + columns)
    packed = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = torch.randint(0, 253, (rows, columns // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    expected = bfp4._roundtrip_torch(exact_decode(packed, scale), variant)
    assert_bits(fused(packed, scale, variant), expected)


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither"])
def test_tie_order_sign_and_zero(fused, variant):
    codes = torch.tensor([6, 1, 9, 3, 11, 0, 8, 1, 9, 3, 11, 6, 1, 9, 3, 11], dtype=torch.uint8)
    packed = (codes[:, None].expand(16, 16) * 17).contiguous().view(torch.float4_e2m1fn_x2)
    scale = torch.full((16, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    expected = bfp4._roundtrip_torch(exact_decode(packed, scale), variant)
    assert_bits(fused(packed, scale, variant), expected)


@pytest.mark.parametrize("scale_code,packed_code", [(255, 0), (254, 0x44), (253, 0x77)])
def test_nonfinite_decode_rejected(fused, scale_code, packed_code):
    packed = torch.full((16, 16), packed_code, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = torch.full((16, 1), scale_code, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="finite"):
        bfp4.roundtrip(exact_decode(packed, scale))
    with pytest.raises(ValueError, match="finite"):
        fused(packed, scale, "bf4")


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither"])
def test_all_relative_exponents_against_fixed_face_maximum(fused, variant):
    groups = 255 * 16
    codes = torch.zeros(groups, 16, 32, dtype=torch.int64)
    scales = torch.full((groups, 16, 1), 127, dtype=torch.uint8)
    codes[:, 0, :] = 6
    variable_codes = torch.arange(groups) % 16
    variable_scales = torch.arange(groups) // 16
    units_log = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])[variable_codes & 7]
    variable_codes = torch.where(
        ((variable_codes & 7) != 0) & (variable_scales - 128 + units_log > 127), 0, variable_codes
    )
    codes[:, 1, :] = variable_codes[:, None]
    scales[:, 1, 0] = variable_scales.to(torch.uint8)
    flat = codes.reshape(groups * 16, 32)
    packed = (flat[:, 0::2] | (flat[:, 1::2] << 4)).to(torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = scales.reshape(groups * 16, 1).view(torch.float8_e8m0fnu)
    assert_bits(fused(packed, scale, variant), bfp4._roundtrip_torch(exact_decode(packed, scale), variant))


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither"])
def test_fused_cache_transform_and_recycling_preserve_aliases(fused, variant, monkeypatch):
    from types import SimpleNamespace

    import fast_kernels

    path = os.environ.get(
        "QWEN38_REFERENCE_DEQUANT_FUSION_HELPER", os.environ.get("QWEN38_REFERENCE_DEQUANT_HELPER", "")
    )
    monkeypatch.setenv("QWEN38_REFERENCE_DEQUANT_HELPER", path)
    monkeypatch.delenv("QWEN38_REFERENCE_EXPERT_CACHE_BYTES", raising=False)
    first = (
        torch.tensor([0x77, 0x11, 0x11], dtype=torch.uint8)[:, None]
        .expand(3, 16)
        .contiguous()
        .view(torch.float4_e2m1fn_x2)
    )
    second = torch.full((1, 48), 0x53, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    first_scale = torch.full((3, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    second_scale = torch.full((1, 3), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    sources = first.view(torch.uint8).clone(), second.view(torch.uint8).clone()
    expected_first = bfp4._roundtrip_torch(exact_decode(first, first_scale), variant)
    expected_second = bfp4._roundtrip_torch(exact_decode(second, second_scale), variant)
    model = SimpleNamespace(
        named_parameters=lambda: [
            ("layers.0.ffn.experts.0.w1.weight", first),
            ("layers.0.ffn.experts.1.w1.weight", second),
        ]
    )
    fast_kernels.register_model(model)
    try:
        fast_kernels.configure(weight_transform=variant, cache_bytes=384)
        pointer = fast_kernels._cached(first, first_scale, "fp4", 32).data_ptr()
        result = fast_kernels._cached(second, second_scale, "fp4", 32)
        assert result.data_ptr() == pointer
        assert_bits(result, expected_second)
        assert fast_kernels.stats()["native_fused_bfp4"]
        assert fast_kernels.stats()["expert_cache_bytes"] == 384
        assert fast_kernels.stats()["operations"]["fp4_recycled_allocations"]["calls"] == 1
        assert fast_kernels.stats()["operations"]["expert_weight_transform"]["calls"] == 2
        assert torch.equal(first.view(torch.uint8), sources[0])
        assert torch.equal(second.view(torch.uint8), sources[1])
        for detach in [False, True]:
            fast_kernels.configure(weight_transform=variant, cache_bytes=384)
            held = fast_kernels._cached(first, first_scale, "fp4", 32)
            if detach:
                held = held.detach()
            fast_kernels._cached(second, second_scale, "fp4", 32)
            assert_bits(held, expected_first)
            assert "fp4_recycled_allocations" not in fast_kernels.stats()["operations"]
    finally:
        fast_kernels.configure()
        fast_kernels.register_model(SimpleNamespace(named_parameters=lambda: []))


def test_fused_cabi_guards_before_pointer_access(monkeypatch):
    import fast_kernels

    def forbidden(*args):
        raise AssertionError("Invalid input must not enter C ABI")

    monkeypatch.setattr(fast_kernels, "_native_decoder", lambda: None)
    monkeypatch.setattr(fast_kernels, "_NATIVE_FUSED_BFP4", forbidden)
    packed = torch.zeros(2, 16, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = torch.ones(2, 1).to(torch.float8_e8m0fnu)
    for output in [
        torch.empty(2, 31),
        torch.empty(2, 32, dtype=torch.bfloat16),
        torch.empty(32, 2).T,
        torch.empty(2, 32, device="meta"),
    ]:
        with pytest.raises(ValueError):
            fast_kernels._fused_fp4_bfp4(packed, scale, "bf4", out=output)
    with pytest.raises(ValueError):
        fast_kernels._fused_fp4_bfp4(packed, scale, "exact")
    with pytest.raises(ValueError):
        fast_kernels._fused_fp4_bfp4(packed, scale.to(torch.float32), "bf4")


@pytest.mark.parametrize("variant", ["bf4-dither", "bf4-diffuse"])
def test_generic_fp4_transform_fallback_when_optional_helper_absent(monkeypatch, variant):
    from types import SimpleNamespace

    import fast_kernels

    monkeypatch.setenv("QWEN38_REFERENCE_DEQUANT_HELPER", "")
    packed = (
        torch.tensor([0x77, 0x11, 0x11], dtype=torch.uint8)[:, None]
        .expand(3, 16)
        .contiguous()
        .view(torch.float4_e2m1fn_x2)
    )
    scale = torch.ones(3, 1).to(torch.float8_e8m0fnu)
    fast_kernels.register_model(
        SimpleNamespace(named_parameters=lambda: [("layers.0.ffn.experts.0.w1.weight", packed)])
    )
    try:
        fast_kernels.configure(weight_transform=variant)
        actual = fast_kernels._cached(packed, scale, "fp4", 32)
        assert_bits(actual, bfp4._roundtrip_torch(exact_decode(packed, scale), variant))
        assert not fast_kernels.stats()["native_fused_bfp4"]
        assert "fp4_fused_bfp4" not in fast_kernels.stats()["operations"]
        assert fast_kernels.stats()["operations"]["expert_weight_transform"]["calls"] == 1
    finally:
        fast_kernels.configure()
        fast_kernels.register_model(SimpleNamespace(named_parameters=lambda: []))


def test_fusion_applies_only_to_registered_expert_weights(fused, monkeypatch):
    from types import SimpleNamespace

    import fast_kernels

    monkeypatch.setenv(
        "QWEN38_REFERENCE_DEQUANT_HELPER",
        os.environ.get("QWEN38_REFERENCE_DEQUANT_FUSION_HELPER", os.environ.get("QWEN38_REFERENCE_DEQUANT_HELPER", "")),
    )
    expert = (
        torch.tensor([0x77, 0x11, 0x11], dtype=torch.uint8)[:, None]
        .expand(3, 16)
        .contiguous()
        .view(torch.float4_e2m1fn_x2)
    )
    other = expert.clone()
    scale = torch.ones(3, 1).to(torch.float8_e8m0fnu)
    fast_kernels.register_model(
        SimpleNamespace(named_parameters=lambda: [("layers.0.ffn.experts.0.w1.weight", expert)])
    )
    try:
        fast_kernels.configure(weight_transform="bf4-dither")
        transformed = fast_kernels._cached(expert, scale, "fp4", 32)
        untransformed = fast_kernels._cached(other, scale, "fp4", 32)
        assert_bits(transformed, bfp4._roundtrip_torch(exact_decode(expert, scale), "bf4-dither"))
        assert_bits(untransformed, exact_decode(other, scale))
        assert fast_kernels.stats()["operations"]["fp4_fused_bfp4"]["calls"] == 1
    finally:
        fast_kernels.configure()
        fast_kernels.register_model(SimpleNamespace(named_parameters=lambda: []))
