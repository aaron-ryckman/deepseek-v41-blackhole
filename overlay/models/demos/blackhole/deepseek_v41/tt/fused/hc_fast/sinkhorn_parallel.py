# SPDX-License-Identifier: Apache-2.0
"""Split only Sinkhorn page movement over rows; retain the original FP32 compute."""
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
FP32_TILE = 4096


def row_owners(rows):
    """Return the original token row assigned to each independent worker."""
    if rows not in (5, 9, 32):
        raise ValueError("Parallel Sinkhorn requires served decode or prompt rows")
    return tuple(range(rows))


def run(mixes, scale, base, *, pad=False):
    """Each worker transposes and emits one row in its original SFPU lane."""
    rows = int(mixes.shape[-2])
    owners = row_owners(rows)
    if pad:
        raise ValueError("Parallel Sinkhorn requires the unpadded coefficient contract")
    mesh = mixes.device()
    outs = [fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh) for _ in range(3)]
    work = fp.split_work(rows, mesh, cores=rows)
    cores = fp.core_rectangle(work, mesh)
    named = [("rows", rows), ("cb_work", 1), ("cb_out", 2), ("pad", 0)]
    cbs = [fp.cb_descriptor(i, ttnn.float32, FP32_TILE, 1, cores) for i in (0, 1, 2)]
    cbs.append(fp.cb_descriptor(4, ttnn.float32, 256, 1, cores))
    inputs = (mixes, scale, base)
    kernel_stem = "sinkhorn_prompt_rows" if rows == 32 else "sinkhorn_rows"
    reader = fp.reader_kernel(
        str(ROOT / (kernel_stem + "_reader.cpp")), cores,
        [argument for tensor in inputs for argument in fp.accessor_args(tensor)],
        [(worker.core, [*[t.buffer_address() for t in inputs], row]) for worker, row in zip(work, owners)],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / (kernel_stem + "_writer.cpp")), cores,
        [argument for tensor in outs for argument in fp.accessor_args(tensor)],
        [(worker.core, [*[t.buffer_address() for t in outs], row]) for worker, row in zip(work, owners)],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT.parent.parent / "hc_sinkhorn/kernels/compute.cpp"), cores, [],
        [(worker.core, [1]) for worker in work],
        defines=[("HC_SINKHORN_AFFINE", "1")], named=named,
        fp32_dest=True, unpack_to_dest_fp32=(1,),
    )
    fp.run_program(
        [*inputs, *outs], fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta("hc_sinkhorn_fast", "row_parallel", rows,
            reads=inputs, writes=outs, cores=rows, outputs=tuple((t, None) for t in outs)),
    )
    return tuple(outs)
