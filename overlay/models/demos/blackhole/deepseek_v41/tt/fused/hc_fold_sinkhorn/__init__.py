# SPDX-License-Identifier: Apache-2.0
"""Opt-in dense HC fold, normalization and Sinkhorn in one generic-op.

The split-K projection and its FP32 partial tensor are unchanged. Each band has
one fold lane; its compute thread sums lanes in their original order, its writer
normalizes through the original five Newton steps, then the same compute thread
runs the existing 20-iteration Sinkhorn kernel. The intermediate FP32 pack and
normalized FP32 store remain; only the external mixes write/read is removed.

Default affine stays on the data core. BAND_FAST_SINKHORN keeps the SFPU affine
for 1..32 rows, including its fused multiply-add rounding. Padding is zeroed.
This path requires separate numerical and device replay checks.
"""

import os
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
FP32_BYTES = 4096
LANES = 32


def fold_sinkhorn(partial, scale, base, *, rows, size, norm_eps):
    """Fold FP32 partials [1,32,R,32] into pre, post, comb [1,1,R,32]."""
    bands = (rows + 31) // 32
    if rows < 1 or size < 1 or tuple(partial.shape) != (1, LANES, rows, 32):
        raise ValueError("HC fold Sinkhorn requires positive rows/size and [1,32,R,32] partials")
    mesh = partial.device()
    outs = tuple(
        fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG) for _ in range(3)
    )
    work = fp.split_work(bands, mesh, cores=bands)
    cores = fp.core_rectangle(work, mesh)
    fast_affine = os.environ.get("QWEN38_DS41_HC_BAND_FAST_SINKHORN", "0") == "1" and rows <= 32
    named = [("bands", bands), ("lanes", LANES), ("rows", rows), ("cb_work", 2), ("cb_out", 3)]
    defines = [("HC_SINKHORN_AFFINE", "1")] if fast_affine else []
    cbs = [fp.cb_descriptor(i, ttnn.float32, FP32_BYTES, 1, cores) for i in (0, 1, 2, 3, 5)]
    cbs.append(fp.cb_descriptor(4, ttnn.float32, 256, 1, cores))
    inputs = (partial, scale, base)
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [arg for tensor in inputs for arg in fp.accessor_args(tensor)],
        [(w.core, [*[t.buffer_address() for t in inputs], w.start]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [],
        [(w.core, [1]) for w in work],
        named=named,
        defines=defines,
        fp32_dest=True,
        unpack_to_dest_fp32=(0, 2),
    )
    bits = [struct.unpack("I", struct.pack("f", value))[0] for value in (1.0 / size, norm_eps)]
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        [arg for tensor in outs for arg in fp.accessor_args(tensor)],
        [(w.core, [*[t.buffer_address() for t in outs], w.start, *bits]) for w in work],
        named=named,
        defines=defines,
    )
    fp.run_program(
        [*inputs, *outs],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_hc_fold_sinkhorn",
            "bands_fast_affine" if fast_affine else "bands",
            rows,
            reads=inputs,
            writes=outs,
            cores=len(work),
            outputs=tuple((t, None) for t in outs),
        ),
    )
    return outs
