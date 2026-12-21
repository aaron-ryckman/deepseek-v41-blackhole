# SPDX-License-Identifier: Apache-2.0
"""HC pre and post over R rows in one program.

Same arithmetic as ``hc_stages``, whose compute kernel this reuses. All rows live
in one [1,R,4,D] stream tensor, so row j's hidden tile t is page j*D/32 + t. Each
hidden tile takes R pages through compute. A work buffer of R pages keeps each
row's coefficients in its own page, so only stream values are rewritten per tile.
"""

import math
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
COMPUTE = str(ROOT.parent.parent / "hc_stages/kernels/compute.cpp")
_NOC = {}


def hc_project_rows(streams, fn, *, norm_eps=1e-20):
    """One projection for BF16 streams [1,R,4,D]. Returns FP32 TILE [1,1,R,32], with 24 live columns."""
    rows = _check_stream(streams)
    if tuple(fn.shape)[-2:] != (20480, 24) or math.prod(tuple(fn.shape)[:-2]) != 1:
        raise ValueError("HC projection requires transposed [20480,24] weights")
    mesh = streams.device()
    if id(mesh) not in _NOC:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused.gr_read import noc_map

        _NOC[id(mesh)] = noc_map(mesh)
    work = fp.split_work(32, mesh, cores=32)
    cores = fp.core_rectangle(work, mesh)
    master = _NOC[id(mesh)][(work[0].core.x, work[0].core.y)]
    out = fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    pages = ((0, 4096, 20), (1, 4096, 20), (2, 4096, 20), (4, 4096, 1), (6, 4096, 1), (7, 4096, 1), (8, 4096, rows))
    pages = (*pages, (9, 4096, 1), (10, 128, 1), (11, 4096, 1))
    cbs = [fp.cb_descriptor(i, ttnn.float32, size, n, cores) for i, size, n in pages]
    named = [("rows", rows)]
    reader = fp.reader_kernel(
        str(ROOT / "project_reader.cpp"),
        cores,
        [*fp.accessor_args(streams), *fp.accessor_args(fn)],
        [(w.core, [fn.buffer_address(), i, streams.buffer_address()]) for i, w in enumerate(work)],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "project_compute.cpp"),
        cores,
        [],
        runtime_args=[(w.core, [i]) for i, w in enumerate(work)],
        named=named,
        fp32_dest=True,
        approx=False,
        unpack_to_dest_fp32=(0, 1, 2, 8),
    )
    eps_bits = struct.unpack("I", struct.pack("f", norm_eps))[0]
    writer = fp.writer_kernel(
        str(ROOT / "project_writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), i, *master, eps_bits]) for i, w in enumerate(work)],
        named=named,
    )
    fp.run_program(
        [streams, fn, out],
        fp.program_descriptor([reader, compute, writer], cbs=cbs, semaphores=[fp.semaphore_descriptor(0, cores)]),
        meta=fp.program_meta(
            "ds41_hc_project_rows", "split_k_32", rows, reads=(streams, fn), writes=(out,), cores=32, outputs=((out, None),)
        ),
    )
    return out


def hc_mixes_rows(streams, hc):
    """Joint FP32 pre, post and comb [1,1,R,32], one Sinkhorn program for all rows."""
    from ..hc_sinkhorn import hc_split_sinkhorn

    mixes = hc_project_rows(streams, hc.fn, norm_eps=hc.config.norm_eps)
    return hc_split_sinkhorn(mixes, hc.fused_scale, hc.fused_base)


def _check_stream(stream):
    shape = tuple(stream.shape)
    if (
        len(shape) != 4
        or shape[0] != 1
        or shape[2] != 4
        or shape[-1] % 32
        or stream.dtype != ttnn.bfloat16
        or stream.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError("HC rows require BF16 TILE streams [1,R,4,D]")
    return shape[1]


def _compute(cores, work, rows, post):
    return fp.compute_kernel(
        COMPUTE,
        cores,
        [],
        [(w.core, [w.count * rows]) for w in work],
        named=[("post", int(post))],
        fp32_dest=True,
        unpack_to_dest_fp32=(1,),
        fidelity=ttnn.MathFidelity.HiFi4,
    )


def hc_pre_rows(streams, previous):
    """Collapse streams [1,R,4,D] into one BF16 [1,1,R,D]; ``previous`` is joint FP32 [1,1,R,32]."""
    rows, width = _check_stream(streams), streams.shape[-1]
    mesh = streams.device()
    out = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    work = fp.split_work(width // 32, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, ttnn.float32, 2048 + rows * 64, 1, cores),
        fp.cb_descriptor(1, ttnn.float32, 4096, rows, cores),
        fp.cb_descriptor(2, ttnn.float32, 4096, 1, cores),
        fp.cb_descriptor(3, ttnn.bfloat16, 2048, 1, cores),
    ]
    named = [("rows", rows), ("width", width // 32)]
    reader = fp.reader_kernel(
        str(ROOT / "pre_reader.cpp"),
        cores,
        [*fp.accessor_args(streams), *fp.accessor_args(previous)],
        [(w.core, [w.start, w.count, previous.buffer_address(), streams.buffer_address()]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "pre_writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    fp.run_program(
        [streams, previous, out],
        fp.program_descriptor([reader, writer, _compute(cores, work, rows, False)], cbs=cbs),
        meta=fp.program_meta(
            "hc_pre_rows", "hidden_tiles", rows, reads=(streams,), writes=(out,), cores=len(work), outputs=((out, None),)
        ),
    )
    return out


def hc_post_rows(x, residuals, post, comb):
    """Expand joint [1,1,R,D] into streams [1,R,4,D]; post and comb are joint FP32 [1,1,R,32]."""
    rows, width = _check_stream(residuals), residuals.shape[-1]
    if tuple(x.shape) != (1, 1, rows, width) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError("HC post rows requires BF16 TILE [1,1,R,D]")
    mesh = x.device()
    output = fp.allocate((1, rows, 4, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    work = fp.split_work(width // 32, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, ttnn.float32, 4096 + rows * 128, 1, cores),
        fp.cb_descriptor(1, ttnn.float32, 4096, rows, cores),
        fp.cb_descriptor(2, ttnn.float32, 4096, 1, cores),
        fp.cb_descriptor(3, ttnn.bfloat16, 2048, 1, cores),
    ]
    named = [("rows", rows), ("width", width // 32)]
    addresses = [t.buffer_address() for t in (x, post, comb, residuals)]
    reader = fp.reader_kernel(
        str(ROOT / "post_reader.cpp"),
        cores,
        [
            *fp.accessor_args(x),
            *fp.accessor_args(residuals),
            *fp.accessor_args(post),
            *fp.accessor_args(comb),
        ],
        [(w.core, [w.start, w.count, *addresses]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "post_writer.cpp"),
        cores,
        fp.accessor_args(output),
        [(w.core, [w.start, w.count, output.buffer_address()]) for w in work],
        named=named,
    )
    fp.run_program(
        [x, residuals, post, comb, output],
        fp.program_descriptor([reader, writer, _compute(cores, work, rows, True)], cbs=cbs),
        meta=fp.program_meta(
            "hc_post_rows",
            "hidden_tiles",
            rows,
            reads=(x, residuals),
            writes=(output,),
            cores=len(work),
            outputs=((output, None),),
        ),
    )
    return output
