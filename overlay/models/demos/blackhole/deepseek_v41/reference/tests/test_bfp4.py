"""Independent scalar checks of the expert-weight BFP4 round trip."""

import math
from pathlib import Path
import struct
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bfp4 import roundtrip


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def scalar_roundtrip(weight, variant):
    n, k = weight.shape
    expected = torch.zeros_like(weight)
    for row in range(k):
        for start in range(0, n, 16):
            values = [float(weight[col, row]) for col in range(start, min(start + 16, n))]
            maximum = max(abs(value) for value in values)
            if not maximum:
                continue
            exponent = math.frexp(maximum)[1] - 1
            step = 2.0 ** (exponent - 2)
            tie_index = 0
            for offset, value in enumerate(values):
                scaled = abs(value) / step
                lower = math.floor(scaled)
                if variant == "bf4-dither" and scaled - lower == 0.5 and lower < 7:
                    q = lower + tie_index % 2
                    tie_index += 1
                else:
                    q = round(scaled)
                q = min(q, 7)
                expected[start + offset, row] = math.copysign(q * step, value) if q else 0.0
    return expected


@pytest.mark.parametrize("shape", [(32, 32), (64, 96), (19, 35), (1, 3), (0, 32)])
@pytest.mark.parametrize("variant", ["bf4", "bf4-dither"])
def test_independent_scalar(shape, variant):
    torch.manual_seed(419)
    weight = torch.randn(shape, dtype=torch.float32)
    actual = roundtrip(weight, variant)
    torch.testing.assert_close(actual, scalar_roundtrip(weight, variant), rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert actual.shape == weight.shape


def test_face_row_orientation_and_exponent_boundaries():
    weight = torch.zeros(64, 32)
    weight[:, 0] = 0.1875
    weight[0, 0], weight[16, 0], weight[32, 0], weight[48, 0] = 1.0, 2.0, 4.0, 8.0
    result = roundtrip(weight)
    assert result[1, 0] == 0.25
    assert result[17, 0] == 0
    assert result[33, 0] == 0
    assert result[49, 0] == 0
    # The K-neighbor is a different face row, with its own exponent.
    weight[1, 1] = 0.1875
    assert roundtrip(weight)[1, 1] == 0.1875
    for exponent in (-120, -16, 0, 16, 120):
        values = torch.tensor([1.0, 1.125, 1.375, 1.625, 1.875, -1.125, -1.375]) * 2.0**exponent
        matrix = values[:, None].expand(-1, 3).contiguous()
        torch.testing.assert_close(roundtrip(matrix), scalar_roundtrip(matrix, "bf4"), rtol=0, atol=0)


def test_ties_even_clamp_sign_zero_and_dither_order():
    # E=0, step=.25; half ties start down and alternate only at genuine ties.
    weight = torch.tensor([1.0, 0.125, 0.125, 0.375, -0.375, 0.625, -0.625, 1.875, 0.875, -0.875, -0.0])[:, None]
    assert roundtrip(weight)[:, 0].tolist() == [1.0, 0.0, 0.0, 0.5, -0.5, 0.5, -0.5, 1.75, 1.0, -1.0, 0.0]
    assert roundtrip(weight, "bf4-dither")[:, 0].tolist() == [
        1.0,
        0.0,
        0.25,
        0.25,
        -0.5,
        0.5,
        -0.75,
        1.75,
        0.75,
        -1.0,
        0.0,
    ]
    assert not torch.signbit(roundtrip(weight)[1:3]).any()
    assert not torch.signbit(roundtrip(weight)[-1]).any()
    repeated = torch.cat([weight, torch.zeros(5, 1), weight], dim=0)
    assert torch.equal(roundtrip(repeated, "bf4-dither")[:11], roundtrip(repeated, "bf4-dither")[16:])


def test_zero_blocks_and_subnormal_explicit_contract():
    assert not torch.signbit(roundtrip(torch.full((32, 32), -0.0))).any()
    subnormal = torch.tensor([[2.0**-149], [2.0**-148]], dtype=torch.float32)
    torch.testing.assert_close(roundtrip(subnormal), subnormal, rtol=0, atol=0)


def test_ideal_f32_above_tie_differs_from_metal_alignment_truncation():
    value = torch.nextafter(torch.tensor(0.125), torch.tensor(1.0))
    weight = torch.tensor([[1.0], [value]])
    assert roundtrip(weight)[1, 0] == 0.25
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    aligned = ((1 << 23) | (bits & 0x7FFFFF)) >> (127 - ((bits >> 23) & 255))
    lower, fraction = aligned >> 21, aligned & ((1 << 21) - 1)
    metal_q = lower + int(fraction > 1 << 20 or (fraction == 1 << 20 and lower & 1))
    assert metal_q == 0


@pytest.mark.parametrize("variant", ["bad", None])
def test_invalid_variant(variant):
    with pytest.raises(ValueError):
        roundtrip(torch.zeros(32, 32), variant)


def test_reject_nonfinite_and_wrong_shape():
    with pytest.raises(ValueError):
        roundtrip(torch.tensor([[float("nan")]]))
    with pytest.raises(ValueError):
        roundtrip(torch.zeros(32))
