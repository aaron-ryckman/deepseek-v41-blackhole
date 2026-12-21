"""Raw-bit qualification of the optional CPU helper against the Torch path."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bfp4 import _native_function, _roundtrip_torch, roundtrip


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither", "bf4-diffuse"])
@pytest.mark.parametrize("shape", [(19, 35), (64, 96), (0, 32), (32, 0)])
def test_native_matches_torch_bits(variant, shape):
    if _native_function() is None:
        pytest.skip("optional native helper unavailable")
    torch.manual_seed(187)
    weight = torch.randn(shape, dtype=torch.float32)
    if weight.numel():
        specials = torch.tensor(
            [
                0.0,
                -0.0,
                2.0**-149,
                -(2.0**-149),
                2.0**-126,
                torch.finfo(torch.float32).max,
                -torch.finfo(torch.float32).max,
                0.125,
                0.375,
                0.625,
                0.875,
                1.875,
                torch.nextafter(torch.tensor(0.125), torch.tensor(1.0)),
            ]
        )
        weight.flatten()[: min(weight.numel(), len(specials))] = specials[: weight.numel()]
    actual = roundtrip(weight, variant)
    expected = _roundtrip_torch(weight, variant)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither", "bf4-diffuse"])
def test_native_tie_order_and_subnormal_blocks(variant):
    if _native_function() is None:
        pytest.skip("optional native helper unavailable")
    values = torch.tensor([1.0, 0.125, -0.125, 0.375, -0.375, 1.875, 0.625, -0.625, 0.0, -0.0])
    matrix = values[:, None].expand(-1, 13).clone()
    subnormal = matrix * 2.0**-146
    for weight in (matrix.T.contiguous().T, subnormal):
        assert torch.equal(
            roundtrip(weight, variant).view(torch.int32), _roundtrip_torch(weight, variant).view(torch.int32)
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_native_rejects_nonfinite(value):
    if _native_function() is None:
        pytest.skip("optional native helper unavailable")
    with pytest.raises(ValueError, match="finite"):
        roundtrip(torch.tensor([[value]]))


def test_explicit_disable_uses_fallback(monkeypatch):
    monkeypatch.setenv("QWEN38_REFERENCE_BFP4_HELPER", "off")
    assert _native_function() is None
    weight = torch.tensor([[1.0], [0.125]])
    assert torch.equal(roundtrip(weight).view(torch.int32), _roundtrip_torch(weight, "bf4").view(torch.int32))


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither", "bf4-diffuse"])
def test_native_arbitrary_finite_f32_bits(variant):
    if _native_function() is None:
        pytest.skip("optional native helper unavailable")
    torch.manual_seed(817)
    bits = torch.randint(-(2**31), 2**31 - 1, (65, 129), dtype=torch.int32)
    weight = bits.view(torch.float32)
    weight = torch.where(torch.isfinite(weight), weight, 0.0)
    actual = roundtrip(weight, variant)
    expected = _roundtrip_torch(weight, variant)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("variant", ["bf4", "bf4-dither", "bf4-diffuse"])
def test_native_all_exponent_halfway_neighbors(variant):
    if _native_function() is None:
        pytest.skip("optional native helper unavailable")
    columns = []
    for exponent in range(-149, 128):
        anchor = torch.tensor(2.0**exponent, dtype=torch.float32)
        for q in range(8):
            halfway = torch.tensor((q + 0.5) * 2.0 ** (exponent - 2), dtype=torch.float32)
            previous = torch.nextafter(halfway, torch.tensor(0.0))
            following = torch.nextafter(halfway, torch.tensor(float("inf")))
            if not torch.isfinite(following):
                continue
            columns.append(
                torch.stack(
                    [
                        anchor,
                        halfway,
                        previous,
                        following,
                        -halfway,
                        -previous,
                        -following,
                        halfway,
                        halfway,
                        previous,
                        following,
                        anchor,
                        torch.tensor(0.0),
                        torch.tensor(-0.0),
                        halfway,
                        -halfway,
                    ]
                )
            )
    weight = torch.stack(columns, 1)
    actual = roundtrip(weight, variant)
    expected = _roundtrip_torch(weight, variant)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_diffuse_uses_signed_error_across_k_chunks(monkeypatch):
    # Anchor each face's exponent at zero. Row zero's first non-tie error
    # must influence its later ties, including beyond a 32-column boundary.
    weight = torch.ones(16, 65)
    weight[0] = 0.125
    weight[0, 0] = 0.1
    expected = _roundtrip_torch(weight, "bf4-diffuse")
    assert expected[0, 1].item() == 0.25
    assert expected[0, 32].item() == 0.0
    assert abs((expected[0] - weight[0]).double().sum().item()) < 0.125
    negative = _roundtrip_torch(-weight, "bf4-diffuse")
    assert torch.equal(negative, -expected)
    if _native_function() is not None:
        assert torch.equal(roundtrip(weight, "bf4-diffuse"), expected)
