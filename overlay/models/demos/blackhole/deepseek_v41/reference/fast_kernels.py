"""Float32 CPU execution with bounded, lazy dequantized weight caching.

Activation quantization and output casts are retained. Weight scales are applied
before GEMM rather than to separate block partial sums. This mode therefore needs
logit-level equivalence validation against strict execution.
"""

import ctypes
import os
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

_CACHE = OrderedDict()
_BYTES = 0
_LIMIT = 60_000_000_000
_DENSE_CACHE = OrderedDict()
_DENSE_BYTES = 0
_DENSE_LIMIT = 32 * 1024**3
_TRANSFORM = "exact"
_COUNTERS = {}
_ORIGINALS = {}
_EXPERT_WEIGHTS = set()
_FP4_LUT = None
_NATIVE_LIBRARY = None
_NATIVE_DECODER = None
_NATIVE_MATMUL = None
_NATIVE_FUSED_BFP4 = None
_NATIVE_CHECKED = False
_NATIVE_PATH = None


@contextmanager
def _timed(name):
    start = time.perf_counter()
    try:
        yield
    finally:
        counter = _COUNTERS.setdefault(name, {"calls": 0, "seconds": 0.0})
        counter["calls"] += 1
        counter["seconds"] += time.perf_counter() - start


def configure(weight_transform="exact", cache_bytes=60_000_000_000):
    global _LIMIT, _TRANSFORM, _BYTES, _DENSE_BYTES, _DENSE_LIMIT
    global _NATIVE_LIBRARY, _NATIVE_DECODER, _NATIVE_MATMUL, _NATIVE_FUSED_BFP4, _NATIVE_CHECKED, _NATIVE_PATH
    if weight_transform == "none":
        weight_transform = "exact"
    if weight_transform not in ("exact", "bf4", "bf4-dither", "bf4-diffuse"):
        raise ValueError("Unknown expert weight transform")
    if cache_bytes < 0:
        raise ValueError("cache_bytes must be nonnegative")
    _LIMIT = int(os.environ.get("QWEN38_REFERENCE_EXPERT_CACHE_BYTES", cache_bytes))
    _DENSE_LIMIT = int(os.environ.get("QWEN38_REFERENCE_DENSE_CACHE_BYTES", 32 * 1024**3))
    _TRANSFORM = weight_transform
    _CACHE.clear()
    _DENSE_CACHE.clear()
    _BYTES = _DENSE_BYTES = 0
    _COUNTERS.clear()
    _NATIVE_LIBRARY = _NATIVE_DECODER = _NATIVE_MATMUL = _NATIVE_FUSED_BFP4 = _NATIVE_PATH = None
    _NATIVE_CHECKED = False


def register_model(model):
    """Identify all routed and shared Expert weights for optional round trips."""
    _EXPERT_WEIGHTS.clear()
    for name, parameter in model.named_parameters():
        if (".experts." in name or ".shared_experts." in name) and name.endswith(".weight"):
            _EXPERT_WEIGHTS.add(parameter.data_ptr())


def stats():
    return {
        "cache_bytes": _BYTES + _DENSE_BYTES,
        "cache_limit_bytes": _LIMIT + _DENSE_LIMIT,
        "expert_cache_bytes": _BYTES,
        "expert_cache_limit_bytes": _LIMIT,
        "dense_cache_bytes": _DENSE_BYTES,
        "dense_cache_limit_bytes": _DENSE_LIMIT,
        "cache_entries": len(_CACHE) + len(_DENSE_CACHE),
        "registered_expert_weights": len(_EXPERT_WEIGHTS),
        "weight_transform": _TRANSFORM,
        "fp4_dequant_backend": "native" if _NATIVE_DECODER is not None else "torch",
        "fp4_dequant_helper": _NATIVE_PATH,
        "native_smallm_matmul": _NATIVE_MATMUL is not None,
        "native_fused_bfp4": _NATIVE_FUSED_BFP4 is not None,
        "operations": {key: dict(value) for key, value in _COUNTERS.items()},
    }


def _key(weight, scale, kind, block):
    return (
        weight.data_ptr(),
        tuple(weight.shape),
        tuple(weight.stride()),
        weight.dtype,
        scale.data_ptr() if scale is not None else None,
        kind,
        block,
        _TRANSFORM if weight.data_ptr() in _EXPERT_WEIGHTS else "exact",
    )


def _native_decoder():
    global _NATIVE_LIBRARY, _NATIVE_DECODER, _NATIVE_MATMUL, _NATIVE_FUSED_BFP4, _NATIVE_CHECKED, _NATIVE_PATH
    if not _NATIVE_CHECKED:
        _NATIVE_CHECKED = True
        root = Path(os.environ.get("CACHE_ROOT") or Path.home() / ".cache" / "ds41")
        selected = os.environ.get("QWEN38_REFERENCE_DEQUANT_HELPER", str(root / "reference" / "libdequant_cpu.so"))
        if selected and Path(selected).is_file():
            _NATIVE_LIBRARY = ctypes.CDLL(selected)
            _NATIVE_DECODER = _NATIVE_LIBRARY.reference_dequant_fp4_e8m0
            _NATIVE_DECODER.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2 + [ctypes.c_int]
            _NATIVE_DECODER.restype = ctypes.c_int
            _NATIVE_PATH = selected
            _NATIVE_MATMUL = getattr(_NATIVE_LIBRARY, "reference_smallm_f32", None)
            if _NATIVE_MATMUL is not None:
                _NATIVE_MATMUL.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int]
                _NATIVE_MATMUL.restype = ctypes.c_int
            _NATIVE_FUSED_BFP4 = getattr(_NATIVE_LIBRARY, "reference_dequant_fp4_e8m0_bfp4", None)
            if _NATIVE_FUSED_BFP4 is not None:
                _NATIVE_FUSED_BFP4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2 + [ctypes.c_int] * 2
                _NATIVE_FUSED_BFP4.restype = ctypes.c_int
    return _NATIVE_DECODER


def _validate_fp4(weight, scale, out=None):
    if weight.dtype not in (torch.uint8, torch.int8, torch.float4_e2m1fn_x2):
        raise ValueError("FP4 reference decoding requires packed byte storage")
    if weight.device.type != "cpu" or scale.device.type != "cpu":
        raise ValueError("FP4 reference decoding requires CPU tensors")
    if weight.ndim != 2 or weight.shape[1] % 16 or scale.shape != (weight.shape[0], weight.shape[1] // 16):
        raise ValueError("Invalid FP4 weight or per-32 scale shape")
    if out is not None and (
        out.device.type != "cpu"
        or out.dtype != torch.float32
        or not out.is_contiguous()
        or out.shape != (weight.shape[0], weight.shape[1] * 2)
    ):
        raise ValueError("FP4 decoder output must be contiguous CPU float32 with the exact decoded shape")


def _dequantize_fp4(weight, scale, out=None):
    _validate_fp4(weight, scale, out)
    decoder = _native_decoder()
    if decoder is not None and scale.dtype == torch.float8_e8m0fnu and weight.is_contiguous() and scale.is_contiguous():
        rows, packed_columns = weight.shape
        if out is None:
            with _timed("fp4_allocation"):
                result = torch.empty(rows, packed_columns * 2, dtype=torch.float32)
        else:
            result = out
        with _timed("fp4_native_decode"):
            status = decoder(
                weight.data_ptr(),
                scale.data_ptr(),
                result.data_ptr(),
                rows,
                packed_columns * 2,
                torch.get_num_threads(),
            )
        if status:
            raise RuntimeError(f"Native FP4 decoder rejected input: status {status}")
        return result
    return _dequantize_fp4_torch(weight, scale)


def _fused_fp4_bfp4(weight, scale, variant, out=None):
    _validate_fp4(weight, scale, out)
    if variant not in ("bf4", "bf4-dither"):
        raise ValueError("Fused BFP4 decoding requires bf4 or bf4-dither")
    if scale.dtype != torch.float8_e8m0fnu or not weight.is_contiguous() or not scale.is_contiguous():
        raise ValueError("Fused BFP4 decoding requires contiguous FP4/E8M0 storage")
    _native_decoder()
    if _NATIVE_FUSED_BFP4 is None:
        raise RuntimeError("Fused BFP4 helper is unavailable")
    if out is None:
        with _timed("fp4_allocation"):
            out = torch.empty(weight.shape[0], weight.shape[1] * 2, dtype=torch.float32)
    if out.untyped_storage().data_ptr() in (weight.untyped_storage().data_ptr(), scale.untyped_storage().data_ptr()):
        raise ValueError("Fused BFP4 output must not alias input storage")
    with _timed("fp4_fused_bfp4"):
        status = _NATIVE_FUSED_BFP4(
            weight.data_ptr(),
            scale.data_ptr(),
            out.data_ptr(),
            *out.shape,
            int(variant == "bf4-dither"),
            torch.get_num_threads(),
        )
    if status == 2:
        raise ValueError("BFP4 weights must be finite")
    if status:
        raise RuntimeError(f"Fused BFP4 helper failed with status {status}")
    return out


def _dequantize_fp4_torch(weight, scale):
    global _FP4_LUT
    if _FP4_LUT is None:
        from kernel import _fp4_decode

        _FP4_LUT = _fp4_decode(torch.arange(256, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)).reshape(256, 2)
    n, packed_k = weight.shape
    k = packed_k * 2
    rows = max(1, 32_000_000 // k)

    def decode(start, stop):
        values = _FP4_LUT[weight[start:stop].view(torch.uint8).long()].flatten(-2)
        return (values.reshape(stop - start, k // 32, 32) * scale[start:stop].float().unsqueeze(-1)).reshape(
            stop - start, k
        )

    if n <= rows:
        return decode(0, n)
    result = torch.empty(n, k, dtype=torch.float32)
    for start in range(0, n, rows):
        result[start : start + rows] = decode(start, min(start + rows, n))
    return result


def _evict(cache, used, size, limit, prefix, reusable_shape=None, reuse_transformed=False):
    recycled = None
    with _timed(prefix + "cache_eviction"):
        while cache and used + size > limit:
            old_key, (old, source, old_scale) = cache.popitem(last=False)
            used -= old.numel() * old.element_size()
            _COUNTERS.setdefault(prefix + "cache_evictions", {"calls": 0, "seconds": 0.0})["calls"] += 1
            _COUNTERS.setdefault("cache_evictions", {"calls": 0, "seconds": 0.0})["calls"] += 1
            # A caller retaining a cache view prevents recycling. Source storage is
            # never overwritten. Transformed buffers qualify only for direct fused output.
            if (
                recycled is None
                and reusable_shape is not None
                and old_key[5] == "fp4"
                and (old_key[-1] == "exact" or reuse_transformed)
                and old.numel() == reusable_shape[0] * reusable_shape[1]
                and old.dtype == torch.float32
                and old.is_contiguous()
                and old.data_ptr() != source.data_ptr()
                and sys.getrefcount(old) == 2
                and old._base is None
                and getattr(torch._C, "_storage_Use_Count", lambda _: 3)(old.untyped_storage()._cdata) == 2
            ):
                recycled = old.resize_(*reusable_shape)
    return used, recycled


def _cached(weight, scale=None, kind="dense", block=128):
    global _BYTES, _DENSE_BYTES
    expert = weight.data_ptr() in _EXPERT_WEIGHTS or kind == "fp4"
    cache = _CACHE if expert else _DENSE_CACHE
    limit = _LIMIT if expert else _DENSE_LIMIT
    used = _BYTES if expert else _DENSE_BYTES
    prefix = "expert_" if expert else "dense_"
    key = _key(weight, scale, kind, block)
    if key in cache:
        cache.move_to_end(key)
        _COUNTERS.setdefault(prefix + "cache_hits", {"calls": 0, "seconds": 0.0})["calls"] += 1
        _COUNTERS.setdefault("cache_hits", {"calls": 0, "seconds": 0.0})["calls"] += 1
        return cache[key][0]
    _COUNTERS.setdefault(prefix + "cache_misses", {"calls": 0, "seconds": 0.0})["calls"] += 1
    recycled = None
    transform_needed = _TRANSFORM != "exact" and weight.data_ptr() in _EXPERT_WEIGHTS
    native_fp4 = (
        kind == "fp4"
        and scale.dtype == torch.float8_e8m0fnu
        and weight.is_contiguous()
        and scale.is_contiguous()
        and _native_decoder() is not None
    )
    fused = _TRANSFORM != "bf4-diffuse" and bool(native_fp4 and transform_needed and _NATIVE_FUSED_BFP4 is not None)
    if expert and native_fp4 and (_TRANSFORM == "exact" or fused):
        shape = (weight.shape[0], weight.shape[1] * 2)
        size = shape[0] * shape[1] * 4
        if size <= limit:
            used, recycled = _evict(cache, used, size, limit, prefix, shape, reuse_transformed=fused)
            _BYTES = used
            if recycled is not None:
                _COUNTERS.setdefault("fp4_recycled_allocations", {"calls": 0, "seconds": 0.0})["calls"] += 1
    with _timed("dequantize_" + kind):
        if fused:
            with _timed("expert_weight_transform"):
                result = _fused_fp4_bfp4(weight, scale, _TRANSFORM, out=recycled)
        elif kind == "dense":
            result = weight.float()
        elif kind == "fp8":
            result = torch.empty(weight.shape, dtype=torch.float32)
            sf = scale.float()
            for start in range(0, weight.shape[0], 256):
                stop = min(start + 256, weight.shape[0])
                rows = torch.arange(start, stop) // block
                result[start:stop] = (
                    weight[start:stop].float() * sf[rows].repeat_interleave(block, -1)[..., : weight.shape[1]]
                )
        else:
            result = _dequantize_fp4(weight, scale, out=recycled)
        if transform_needed and not fused:
            from bfp4 import roundtrip

            with _timed("expert_weight_transform"):
                result = roundtrip(result, variant=_TRANSFORM)
    size = result.numel() * result.element_size()
    if size <= limit:
        used, _ = _evict(cache, used, size, limit, prefix)
        # Keep source storage alive so allocator pointer reuse cannot alias cache keys.
        cache[key] = (result, weight, scale)
        used += size
        if expert:
            _BYTES = used
        else:
            _DENSE_BYTES = used
    return result


def _activation(a, scale, block):
    k = a.shape[-1]
    return (
        a.float().reshape(*a.shape[:-1], k // block, block) * scale.float().reshape(*a.shape[:-1], k // block, 1)
    ).reshape(a.shape)


def _float32_matmul(activation, weight):
    if activation.device.type != "cpu" or weight.device.type != "cpu":
        raise ValueError("Float32 reference matrix multiplication requires CPU tensors")
    if activation.ndim < 1 or weight.ndim != 2 or activation.shape[-1] != weight.shape[1] or activation.shape[-1] == 0:
        raise ValueError("Invalid activation or linear weight shape")
    _native_decoder()
    k = activation.shape[-1]
    m = activation.numel() // k
    if (
        _NATIVE_MATMUL is not None
        and 1 <= m <= 8
        and activation.is_contiguous()
        and weight.is_contiguous()
        and activation.dtype == weight.dtype == torch.float32
    ):
        with _timed("native_smallm_matmul"):
            output = torch.empty(*activation.shape[:-1], weight.shape[0], dtype=torch.float32)
            status = _NATIVE_MATMUL(
                activation.data_ptr(),
                weight.data_ptr(),
                output.data_ptr(),
                m,
                weight.shape[0],
                k,
                torch.get_num_threads(),
            )
            if status:
                raise RuntimeError(f"Native float32 matrix multiplication rejected input: status {status}")
            return output
    with _timed("torch_float32_matmul"):
        return F.linear(activation, weight)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    with _timed("fp4_gemm"):
        weight = _cached(b, b_s, "fp4", 32)
        with _timed("fp4_activation_dequantize"):
            activation = _activation(a, a_s, act_block_size)
        with _timed("fp4_float32_matmul"):
            result = _float32_matmul(activation, weight)
        return result.to(torch.get_default_dtype())


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    with _timed("fp8_gemm"):
        weight = _cached(b, b_s, "fp8", block_size)
        with _timed("fp8_activation_dequantize"):
            activation = _activation(a, a_s, block_size)
        with _timed("fp8_float32_matmul"):
            result = _float32_matmul(activation, weight)
        return result.to(torch.get_default_dtype())


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    with _timed("sparse_attn"):
        b, s, h, d = q.shape
        result = torch.empty_like(q)
        for start in range(0, s, 16):
            stop = min(s, start + 16)
            maximum = torch.full((b, stop - start, h), -1e30, dtype=torch.float32)
            total = torch.zeros_like(maximum)
            output = torch.zeros(b, stop - start, h, d, dtype=torch.float32)
            query = q[:, start:stop].float()
            for column in range(0, topk_idxs.shape[-1], 64):
                ids = topk_idxs[:, start:stop, column : column + 64].long()
                valid = ids != -1
                values = kv[torch.arange(b)[:, None, None], ids.clamp_min(0)].float()
                values.masked_fill_(~valid.unsqueeze(-1), 0)
                score = torch.matmul(query, values.transpose(-1, -2)) * softmax_scale
                score.masked_fill_(~valid.unsqueeze(-2), -torch.inf)
                updated = torch.maximum(maximum, score.amax(-1))
                correction = torch.exp(maximum - updated)
                prob = torch.exp(score - updated.unsqueeze(-1))
                total = total * correction + prob.sum(-1)
                output = output * correction.unsqueeze(-1) + torch.matmul(prob.bfloat16().float(), values)
                maximum = updated
            total += torch.exp(attn_sink.float() - maximum)
            result[:, start:stop] = (output / total.unsqueeze(-1)).to(q.dtype)
        return result


def install(model_module):
    """Patch wrapper dispatch only; upstream source files remain unchanged."""
    if id(model_module) in _ORIGINALS:
        return
    original_linear = model_module.linear
    original_torch = model_module.torch
    original_einsum = original_torch.einsum
    _ORIGINALS[id(model_module)] = (model_module, original_linear, original_torch)

    def linear(x, weight, bias=None):
        if weight.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
            return original_linear(x, weight, bias)
        with _timed("dense_linear"):
            converted = (
                _cached(weight) if weight.dtype != torch.float32 or weight.data_ptr() in _EXPERT_WEIGHTS else weight
            )
            return F.linear(x.float(), converted, None if bias is None else bias.float()).to(x.dtype)

    class TorchProxy:
        def __getattr__(self, name):
            return getattr(original_torch, name)

        def einsum(self, equation, *operands):
            with _timed("einsum"):
                values = [
                    (
                        _cached(value)
                        if equation == "bsgd,grd->bsgr" and i == 1 and value.dtype != torch.float32
                        else value.float()
                    )
                    for i, value in enumerate(operands)
                ]
                return original_einsum(equation, *values).to(operands[0].dtype)

    model_module.linear = linear
    model_module.torch = TorchProxy()


def uninstall(model_module):
    entry = _ORIGINALS.pop(id(model_module), None)
    if entry is not None:
        _, model_module.linear, model_module.torch = entry
