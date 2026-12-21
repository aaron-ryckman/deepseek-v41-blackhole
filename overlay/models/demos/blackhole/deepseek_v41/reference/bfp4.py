"""BFP4_b expert-weight round trips in the controller's ideal float32 domain.

The input is an N-by-K linear weight. Card tiles have K rows and N columns,
with four 16-by-16 faces per 32-by-32 tile. Each face row shares an exponent
across 16 consecutive N values. The returned tensor retains the N-by-K shape.

This implements mathematical nearest rounding, rather than Metal's preliminary
integer mantissa alignment truncation. The latter can turn a float32 value just
above a half tie into an exact tie; Metal also flushes input subnormals. Neither
behavior is part of this round trip's explicit ideal-float32 contract. BF16
normal inputs agree with the host packer's rounding.
"""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F


@lru_cache(maxsize=4)
def _load_native(path):
    library = ctypes.CDLL(path)
    function = library.bfp4_roundtrip
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int]
    function.restype = ctypes.c_int
    return library, function


def _native_function():
    configured = os.environ.get("QWEN38_REFERENCE_BFP4_HELPER")
    if configured in ("0", "off", "none"):
        return None
    root = Path(os.environ.get("CACHE_ROOT") or Path.home() / ".cache" / "ds41")
    path = configured or str(root / "reference" / "libbfp4_cpu.so")
    if not Path(path).is_file():
        if configured:
            raise RuntimeError(f"configured BFP4 helper does not exist: {path}")
        return None
    try:
        return _load_native(path)[1]
    except OSError:
        if configured:
            raise
        return None


@torch.no_grad()
def roundtrip(weight: torch.Tensor, variant: str = "bf4") -> torch.Tensor:
    """Round an N-by-K weight to BFP4_b values, returning CPU float32.

    ``bf4`` uses nearest ties to even. ``bf4-dither`` scans each 16-N block
    in ascending N order and alternates genuine halfway ties down/up in
    magnitude, starting down. Saturated ties have no alternative upper value
    and do not consume the alternation. The counter resets in every block.
    ``bf4-diffuse`` chooses genuine ties to minimize signed cumulative error
    along K for each N, including error from non-ties and saturation. Equal
    choices use ties-to-even; the error starts at zero once per full row.
    Partial tiles are zero padded, without changing the returned shape. Zero
    mantissas always return positive zero. Nonfinite inputs are rejected.

    An explicitly built CPU helper is selected by QWEN38_REFERENCE_BFP4_HELPER
    or its standard cache location, with the same numerical contract. Set the
    variable to "off" to force the pure Torch implementation. No build occurs
    during import or inference. Native OpenMP uses torch.get_num_threads().
    """
    if variant not in ("bf4", "bf4-dither", "bf4-diffuse"):
        raise ValueError(f"unsupported BFP4 variant: {variant!r}")
    if weight.ndim != 2:
        raise ValueError("weight must be an N-by-K matrix")
    if weight.device.type != "cpu":
        raise ValueError("BFP4 reference accepts CPU tensors only")
    weight = weight.float()
    function = _native_function()
    if function is not None:
        weight = weight.contiguous()
        output = torch.empty_like(weight)
        status = function(
            weight.data_ptr(),
            output.data_ptr(),
            *weight.shape,
            {"bf4": 0, "bf4-dither": 1, "bf4-diffuse": 2}[variant],
            torch.get_num_threads(),
        )
        if status == 2:
            raise ValueError("BFP4 weights must be finite")
        if status:
            raise RuntimeError(f"BFP4 helper failed with status {status}")
        return output
    return _roundtrip_torch(weight, variant)


def _roundtrip_torch(weight, variant):
    """Unaccelerated numerical reference, also used for native bitwise checks."""
    if not torch.isfinite(weight).all():
        raise ValueError("BFP4 weights must be finite")
    n, k = weight.shape
    if not n or not k:
        return weight.clone()
    # Sixteen divides the card tile width, so grouping every K row this way is
    # exactly the four-face layout without materializing tile permutations.
    groups = F.pad(weight.T, (0, (-n) % 16)).reshape(k, -1, 16)
    magnitude = groups.abs().double()
    maximum = magnitude.amax(-1, keepdim=True)
    _, exponent = torch.frexp(maximum)
    exponent = exponent - 1
    exponent = torch.where(maximum == 0, 0, exponent)
    step = torch.ldexp(torch.ones_like(maximum), exponent - 2)
    scaled = magnitude / step
    quantized = scaled.round()
    if variant == "bf4-dither":
        lower = scaled.floor()
        ties = ((scaled - lower) == 0.5) & (lower < 7)
        ordinal = ties.to(torch.int32).cumsum(-1) - 1
        alternate = lower + (ordinal % 2)
        quantized = torch.where(ties, alternate, quantized)
    if variant == "bf4-diffuse":
        # Signed error is accumulated along K independently for each output N.
        error = torch.zeros_like(magnitude[0])
        lower = scaled.floor()
        ties = ((scaled - lower) == 0.5) & (lower < 7)
        signs = torch.where(groups < 0, -1.0, 1.0).double()
        for column in range(k):
            upper = (error * signs[column] < 0).to(lower.dtype)
            # Equal absolute errors use the original ties-to-even choice.
            choice = torch.where(error == 0, quantized[column], lower[column] + upper)
            quantized[column] = torch.where(ties[column], choice, quantized[column]).clamp_max(7)
            error += signs[column] * (quantized[column] * step[column] - magnitude[column])
    quantized = quantized.clamp_max_(7)
    values = torch.copysign(quantized * step, groups.double())
    values = torch.where(quantized == 0, 0.0, values)
    return values.reshape(k, -1)[:, :n].T.contiguous().float()
