# SPDX-License-Identifier: Apache-2.0
"""Single-program FP32 HC projection with split-K RMS normalization."""

import math
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
_NOC = {}


def hc_project_prepare(mesh):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.gr_read import noc_map

    _NOC[id(mesh)] = noc_map(mesh)


def hc_project(stream, fn, *, norm_eps=1e-20):
    """Project one BF16 stream row using the existing transposed FP32 weights."""
    if tuple(stream.shape) != (1, 1, 4, 5120) or stream.dtype != ttnn.bfloat16 or stream.layout != ttnn.TILE_LAYOUT:
        raise ValueError("HC projection requires BF16 TILE [1,1,4,5120]")
    if tuple(fn.shape)[-2:] != (20480, 24) or math.prod(tuple(fn.shape)[:-2]) != 1:
        raise ValueError("HC projection requires transposed [20480,24] weights")
    if fn.dtype != ttnn.float32 or fn.layout != ttnn.TILE_LAYOUT:
        raise ValueError("HC projection weights must be FP32 TILE")
    if any(t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in (stream, fn)):
        raise ValueError("HC projection requires interleaved DRAM inputs")
    if not math.isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("HC normalization epsilon must be finite and positive")
    mesh = stream.device()
    if id(mesh) not in _NOC:
        raise RuntimeError("call hc_project_prepare before capturing HC projection")
    work = fp.split_work(32, mesh, cores=32)
    cores = fp.core_rectangle(work, mesh)
    master = _NOC[id(mesh)][(work[0].core.x, work[0].core.y)]
    out = fp.allocate((1, 1, 1, 24), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    # Input and product blocks, one reduction output, scaler, reader
    # scratch, and a common-address cross-core mailbox. Column 24 carries RMS.
    # The master folds the 32 TILE rows in FP32 into CB 9 before normalization.
    pages = ((0, 20), (1, 20), (2, 20), (4, 1), (6, 1), (7, 1), (8, 2), (9, 1))
    cbs = [fp.cb_descriptor(i, ttnn.float32, 4096, n, cores) for i, n in pages]
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "reader.cpp"),
        cores,
        [*fp.accessor_args(stream), *fp.accessor_args(fn)],
        [(w.core, [stream.buffer_address(), fn.buffer_address(), i]) for i, w in enumerate(work)],
    )
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "compute.cpp"),
        cores,
        [],
        runtime_args=[(w.core, [i]) for i, w in enumerate(work)],
        fp32_dest=True,
        approx=False,
        unpack_to_dest_fp32=(0, 1, 2, 8),
    )
    eps_bits = struct.unpack("I", struct.pack("f", norm_eps))[0]
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), i, *master, eps_bits]) for i, w in enumerate(work)],
    )
    fp.run_program(
        [stream, fn, out],
        fp.program_descriptor([reader, compute, writer], cbs=cbs, semaphores=[fp.semaphore_descriptor(0, cores)]),
        meta=fp.program_meta(
            "ds41_hc_project",
            "split_k_32_sfpu_final",
            1,
            reads=(stream, fn),
            writes=(out,),
            cores=32,
            outputs=((out, None),),
        ),
    )
    return out
