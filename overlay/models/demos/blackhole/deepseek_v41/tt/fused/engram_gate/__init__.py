# SPDX-License-Identifier: Apache-2.0
"""Fused Engram gate for a non-dense row group. Off unless QWEN38_DS41_ENGRAM_DEVICE_GATE=1.

The matmul that builds key and value stays as it is. This program replaces the norm, the dot,
the sign-sqrt, the sigmoid and the residual add. Dense layouts and rows above 32 stay on the default chain.
"""

import math
import os
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ...fidelity import note_kernel_gate_apply, note_kernel_gate_fallback

SWITCH = "QWEN38_DS41_ENGRAM_DEVICE_GATE"
ROOT = Path(__file__).resolve().parent / "kernels"
PAGE = 2048
COPIES = 4
FLOOR = 1e-6


def _bf16_tile(tensor, shape):
    return tuple(tensor.shape) == tuple(shape) and tensor.dtype == ttnn.bfloat16 and tensor.layout == ttnn.TILE_LAYOUT


def _finite_eps(eps):
    try:
        value = float(eps)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0.0


def _sigmoid(value):
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _scale(sumsq_h, sumsq_k, dot, eps, dim):
    """One copy's gate, matching the default mean / rsqrt / sign-sqrt / sigmoid chain."""
    inv = float(dim) ** -0.5
    rstd = math.sqrt(1.0 / (sumsq_h / dim + eps)) * math.sqrt(1.0 / (sumsq_k / dim + eps))
    reduced = dot * rstd * inv
    used = math.sqrt(max(abs(reduced), FLOOR))
    signed = used if reduced >= 0.0 else -used
    return _sigmoid(signed)


def gate_reference(streams, key, value, gate, eps):
    """The default Engram gate in fp32, before the bf16 cast.

    ``streams`` and ``key`` are ``[rows][4][dim]``. ``value`` is ``[rows][dim]``. ``gate`` is ``[4][dim]``.
    The sum walks the width from the left, one element at a time.
    """
    dim = len(streams[0][0])
    out = []
    for stream_row, key_row, value_row in zip(streams, key, value):
        scales = []
        for copy in range(COPIES):
            sumsq_h = sumsq_k = dot = 0.0
            for col in range(dim):
                h = float(stream_row[copy][col])
                k = float(key_row[copy][col])
                g = float(gate[copy][col])
                sumsq_h += h * h
                sumsq_k += k * k
                dot += h * g * k
            scales.append(_scale(sumsq_h, sumsq_k, dot, eps, dim))
        out.append(
            [
                [stream_row[copy][col] + scales[copy] * float(value_row[col]) for col in range(dim)]
                for copy in range(COPIES)
            ]
        )
    return out


def gate_reference_tiled(streams, key, value, gate, eps):
    """The same sums, one 32-wide tile at a time. The addition order matches ``gate_reference``."""
    dim = len(streams[0][0])
    if dim % 32:
        raise ValueError(f"tiled gate reference needs a whole number of tiles, got {dim}")
    out = []
    for stream_row, key_row, value_row in zip(streams, key, value):
        sumsq_h = [0.0] * COPIES
        sumsq_k = [0.0] * COPIES
        dot = [0.0] * COPIES
        for start in range(0, dim, 32):
            for col in range(start, start + 32):
                for copy in range(COPIES):
                    h = float(stream_row[copy][col])
                    k = float(key_row[copy][col])
                    g = float(gate[copy][col])
                    sumsq_h[copy] += h * h
                    sumsq_k[copy] += k * k
                    dot[copy] += h * g * k
        scales = [_scale(sumsq_h[copy], sumsq_k[copy], dot[copy], eps, dim) for copy in range(COPIES)]
        out.append(
            [
                [stream_row[copy][col] + scales[copy] * float(value_row[col]) for col in range(dim)]
                for copy in range(COPIES)
            ]
        )
    return out


def gate_fits(streams, key, value, gate, eps, dim):
    shape = tuple(streams.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[2] != COPIES:
        return False
    rows, width = int(shape[1]), int(shape[-1])
    if not 1 <= rows <= 32 or width < 32 or width % 32 or int(dim) != width or not _finite_eps(eps):
        return False
    if not _bf16_tile(streams, (1, rows, COPIES, width)):
        return False
    if not _bf16_tile(key, (1, rows, COPIES, width)):
        return False
    if not _bf16_tile(value, (1, rows, 1, width)):
        return False
    if not _bf16_tile(gate, (1, 1, COPIES, width)):
        return False
    device = streams.device()
    return key.device() is device and value.device() is device and gate.device() is device


def engram_gate(streams, key, value, gate, *, eps, dim):
    """The fused BF16 streams, or None when the switch is off or this shape stays on the default chain."""
    if os.environ.get(SWITCH) != "1":
        return None
    if not gate_fits(streams, key, value, gate, eps, dim):
        note_kernel_gate_fallback()
        return None
    rows, width = int(streams.shape[1]), int(streams.shape[-1])
    mesh = streams.device()
    grid = mesh.compute_with_storage_grid_size()
    if rows > grid.x * grid.y:
        note_kernel_gate_fallback()
        return None
    work = fp.split_work(rows, mesh)
    base, extra = divmod(rows, len(work))
    tiles = width // 32
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    inv_sqrt_bits = struct.unpack("<I", struct.pack("<f", float(dim) ** -0.5))[0]
    floor_bits = struct.unpack("<I", struct.pack("<f", FLOOR))[0]
    named = [
        ("tiles", tiles),
        ("grid_y", grid.y),
        ("base", base),
        ("extra", extra),
        ("eps", eps_bits),
        ("inv_sqrt", inv_sqrt_bits),
        ("floor", floor_bits),
    ]
    cores = fp.core_rectangle(work, mesh)
    output = fp.allocate((1, rows, COPIES, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    reads = (streams, key, value, gate)
    kernel = fp.reader_kernel(
        str(ROOT / "gate.cpp"),
        cores,
        [argument for tensor in (*reads, output) for argument in fp.accessor_args(tensor)],
        [],
        named=named,
    )
    kernel.common_runtime_args = [int(tensor.buffer_address()) for tensor in (*reads, output)]
    fp.run_program(
        [*reads, output],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 1, cores)]),
        meta=fp.program_meta(
            "ds41_engram_device_gate",
            "gate",
            rows,
            reads=reads,
            writes=(output,),
            cores=len(work),
            outputs=((output, None),),
        ),
    )
    note_kernel_gate_apply()
    return output
