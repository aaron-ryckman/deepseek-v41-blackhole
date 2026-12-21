# SPDX-License-Identifier: Apache-2.0
"""One program for slice, rotate the last 64 columns, concat on a single tile row."""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
TILE_BYTES = 2048


def rope_tail(x, rotation):
    """x [1,1,rows<=32,W] BF16 TILE, rotation [1,1,64,64] BF16 TILE. Returns a new tensor of x's shape."""
    shape = tuple(x.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or not 1 <= shape[2] <= 32 or shape[3] % 32 or shape[3] < 64:
        raise ValueError("RoPE tail needs one tile row of tile-aligned width")
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError("RoPE tail input must be BF16 TILE")
    if tuple(rotation.shape)[-2:] != (64, 64) or rotation.dtype != ttnn.bfloat16:
        raise ValueError("RoPE tail needs a 64x64 BF16 rotation")
    mesh = x.device()
    out = fp.allocate(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(1, mesh, cores=1)
    cores = fp.core_rectangle(work, mesh)
    width = shape[3] // 32
    named = dict(width=width)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, 2, cores),
        fp.cb_descriptor(1, ttnn.bfloat16, TILE_BYTES, 4, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, TILE_BYTES, 1, cores),
        fp.cb_descriptor(16, ttnn.bfloat16, TILE_BYTES, 2, cores),
    ]
    core = work[0].core
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "reader.cpp"),
        cores,
        [*fp.accessor_args(x), *fp.accessor_args(rotation)],
        [(core, [x.buffer_address(), rotation.buffer_address()])],
        named=named,
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "writer.cpp"),
        cores,
        [*fp.accessor_args(x), *fp.accessor_args(out)],
        [(core, [x.buffer_address(), out.buffer_address()])],
        named=named,
    )
    compute = fp.compute_kernel(str(KERNEL_DIR / "compute.cpp"), cores, [], fp32_dest=True, approx=False)
    fp.run_program(
        [x, rotation, out],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_rope_tail", "one_core", shape[2], reads=(x, rotation), writes=(out,), cores=1, outputs=((out, x),)
        ),
    )
    return out
