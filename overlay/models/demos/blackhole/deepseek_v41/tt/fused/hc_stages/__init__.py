# SPDX-License-Identifier: Apache-2.0
"""One-program HC pre/post on a replicated BF16 decode stream."""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def hc_pre(stream, pre):
    return _run(stream, pre)


def hc_post(x, residual, post, comb, *, x_row=0):
    """``x`` may hold several rows; ``x_row`` names the one this residual pairs with."""
    return _run(residual, post, comb, x, x_row)


def _run(stream, coeff, comb=None, x=None, x_row=0):
    post = x is not None
    if (
        len(stream.shape) != 4
        or tuple(stream.shape)[:3] != (1, 1, 4)
        or stream.shape[-1] % 32
        or stream.dtype != ttnn.bfloat16
        or stream.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError("HC stream requires BF16 TILE [1,1,4,D], with D a multiple of 32")
    if tuple(coeff.shape) != (1, 1, 1, 4) or coeff.dtype != ttnn.float32 or coeff.layout != ttnn.TILE_LAYOUT:
        raise ValueError("HC pre/post requires FP32 TILE [1,1,1,4]")
    if post and (
        tuple(comb.shape) != (1, 1, 4, 4)
        or comb.dtype != ttnn.float32
        or comb.layout != ttnn.TILE_LAYOUT
        or tuple(x.shape)[:2] != (1, 1)
        or x.shape[-1] != stream.shape[-1]
        or not 0 <= x_row < x.shape[-2]
        or x.dtype != ttnn.bfloat16
        or x.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError("HC post requires FP32 TILE comb [1,1,4,4] and BF16 TILE x [1,1,rows,D]")
    mesh = stream.device()
    out = fp.allocate(
        (1, 1, 4 if post else 1, stream.shape[-1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    work = fp.split_work(stream.shape[-1] // 32, mesh)
    cores = fp.core_rectangle(work, mesh)
    names = [("post", int(post))]
    # The stage page holds the stream, x, and two coefficient tiles.
    cbs = [
        fp.cb_descriptor(i, ttnn.bfloat16 if i == 3 else ttnn.float32, size, 1, cores)
        for i, size in ((0, 12288), (1, 4096), (2, 4096), (3, 2048))
    ]
    comb = coeff if comb is None else comb
    x = stream if x is None else x
    reader = fp.reader_kernel(
        f"{ROOT}/reader.cpp",
        cores,
        [*fp.accessor_args(stream), *fp.accessor_args(coeff), *fp.accessor_args(comb), *fp.accessor_args(x)],
        [
            (
                w.core,
                [
                    stream.buffer_address(),
                    coeff.buffer_address(),
                    comb.buffer_address(),
                    x.buffer_address(),
                    w.start,
                    w.count,
                    x_row,
                ],
            )
            for w in work
        ],
        named=names,
    )
    writer = fp.writer_kernel(
        f"{ROOT}/writer.cpp",
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=names,
    )
    compute = fp.compute_kernel(
        f"{ROOT}/compute.cpp",
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=names,
        fp32_dest=True,
        unpack_to_dest_fp32=(1,),
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    fp.run_program(
        [stream, coeff, comb, x, out],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "hc_post" if post else "hc_pre",
            "hidden_tiles",
            1,
            reads=(stream, coeff, comb, x) if post else (stream, coeff),
            writes=(out,),
            flops=stream.shape[-1] * (36 if post else 8),
            cores=len(work),
            outputs=((out, None),),
        ),
    )
    return out
