# SPDX-License-Identifier: Apache-2.0
"""Read packed FP32 shared gate/up halves into the native activation pipeline."""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def shared_packed_supported(both):
    """One interleaved L1 FP32 row tile, with whole gate and up tiles."""
    shape = tuple(both.shape)
    padded = tuple(both.padded_shape)
    return (
        len(shape) == 4
        and shape[:2] == (1, 1)
        and 1 <= shape[-2] <= 32
        and shape[-1] > 0
        and shape[-1] % 64 == 0
        and padded == (1, 1, 32, shape[-1])
        and both.dtype == ttnn.float32
        and both.layout == ttnn.TILE_LAYOUT
        and both.memory_config() == ttnn.L1_MEMORY_CONFIG
    )


def shared_packed(both):
    """BF16 SiLU(min(gate,10))*clamp(up,-10,10), without materializing slices.

    Native binary SFPU compute retains each activation chain's FP32 pack/reload
    before multiplication, then explicit FP32-to-BF16 RNE and the BF16 pack.
    Numerical equivalence still
    requires device validation; the host descriptor does not prove bit equality.
    """
    if not shared_packed_supported(both):
        raise ValueError("packed shared activation requires interleaved L1 FP32 whole half tiles and 1..32 rows")
    rows, width = both.shape[-2], both.shape[-1]
    mesh = both.device()
    half_tiles = width // 64
    work = fp.split_work(half_tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    out = fp.allocate((1, 1, rows, width // 2), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    # Native CB indices: raw gate/up 0/1, output 2, activated FP32 gate/up 3/4.
    cbs = [
        fp.cb_descriptor(i, ttnn.bfloat16 if i == 2 else ttnn.float32, 2048 if i == 2 else 4096, 1, cores)
        for i in range(5)
    ]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        fp.accessor_args(both),
        [(w.core, [both.buffer_address(), w.start, w.count]) for w in work],
        named=[("half_tiles", half_tiles)],
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [1],
        [(w.core, [w.count]) for w in work],
        fp32_dest=True,
        unpack_to_dest_fp32=(0, 1, 3, 4),
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
    )
    fp.run_program(
        [both, out],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_shared_packed",
            "fp32_native_sfpu",
            rows,
            reads=(both,),
            writes=(out,),
            cores=len(work),
            outputs=((out, both),),
        ),
    )
    return out
