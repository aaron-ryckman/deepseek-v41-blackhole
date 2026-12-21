# SPDX-License-Identifier: Apache-2.0
"""Ratio-two row pooling, preserving the four selector FPU products."""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def compressor_pool_supported(kv, gate, last_kv, last_gate, carry, shift):
    """Conservative first slice: one row tile, served width, distinct DRAM buffers."""
    tensors = (kv, gate, last_kv, last_gate, carry, shift)
    try:
        shape = tuple(kv.shape)
        if len(shape) != 4 or shape[:2] != (1, 1) or not 1 <= shape[2] <= 32 or shape[3] != 512:
            return False
        rows = shape[2]
        for value in tensors:
            if value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT:
                return False
            if value.memory_config() != ttnn.DRAM_MEMORY_CONFIG or value.device() != kv.device():
                return False
        if any(tuple(value.shape) != shape or tuple(value.padded_shape) != (1, 1, 32, 512) for value in tensors[:4]):
            return False
        if any(
            tuple(value.shape) != (1, 1, rows, rows) or tuple(value.padded_shape) != (1, 1, 32, 32)
            for value in tensors[4:]
        ):
            return False
        return len({value.buffer_address() for value in tensors}) == len(tensors)
    except (AttributeError, TypeError, RuntimeError):
        return False


def compressor_pool(kv, gate, last_kv, last_gate, carry, shift):
    """Return pooled FP32 rows and update every row of both saved-state tensors."""
    if not compressor_pool_supported(kv, gate, last_kv, last_gate, carry, shift):
        raise ValueError("compressor pooling requires distinct FP32 DRAM row tiles at width 512")
    rows, mesh = kv.shape[2], kv.device()
    work = fp.split_work(16, mesh)
    cores = fp.core_rectangle(work, mesh)
    output = fp.allocate(tuple(kv.shape), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    # 0..5 use normal FPU unpack. 6..9 are full FP32 direct-to-DEST
    # copies/intermediates. Compute alone pops inputs; writer alone pops 10..12.
    pages = [(cb, 4 if cb == 8 else 2 if cb == 9 else 1) for cb in range(13)]
    cbs = [fp.cb_descriptor(cb, ttnn.float32, 4096, count, cores) for cb, count in pages]
    inputs = (kv, gate, last_kv, last_gate, carry, shift)
    named = [("rows", rows)]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [arg for value in inputs for arg in fp.accessor_args(value)],
        [(w.core, [*[value.buffer_address() for value in inputs], w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fp32_dest=True,
        approx=False,
        fidelity=ttnn.MathFidelity.HiFi4,
        unpack_to_dest_fp32=(6, 7, 8, 9),
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        [arg for value in (output, last_kv, last_gate) for arg in fp.accessor_args(value)],
        [
            (w.core, [output.buffer_address(), last_kv.buffer_address(), last_gate.buffer_address(), w.start, w.count])
            for w in work
        ],
        named=named,
    )
    fp.run_program(
        [*inputs, output],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_compressor_pool",
            "pair_rows",
            rows,
            reads=inputs,
            writes=(output, last_kv, last_gate),
            # Each core reads both selector tiles once.
            dram_bytes=2 * (len(work) - 1) * 4096,
            cores=len(work),
            outputs=((output, kv),),
        ),
    )
    return output
