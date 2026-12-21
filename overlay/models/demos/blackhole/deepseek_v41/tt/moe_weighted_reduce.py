# SPDX-License-Identifier: Apache-2.0
"""Opt-in six-plane weighted sum, one generic program per device.

Unowned planes must already be zero filled by moe_compute. Accumulation uses
FP32 DEST with one BF16 pack; the composed BF16 multiply/sum rounds differently.
"""

from pathlib import Path


def validate_geometry(planes, weights):
    if len(planes) != 3 or planes[0] != 6 or planes[2] != 5120 or not 1 <= planes[1] <= 32:
        raise ValueError("planes must be [6, rows (1..32), 5120]")
    rows = planes[1]
    if tuple(weights) != (rows, 1, 1, 6):
        raise ValueError("weights must be [rows,1,1,6]")
    return rows


def weighted_reduce(planes, weights, *, cols=2):
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    rows = validate_geometry(tuple(planes.shape), tuple(weights.shape))
    for tensor in (planes, weights):
        if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("weighted reduce inputs must be ROW_MAJOR BF16")
        if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError("weighted reduce inputs must be interleaved DRAM")
    if planes.device() != weights.device():
        raise ValueError("weighted reduce inputs must share a device")
    if cols not in (1, 2, 4, 5, 8, 10):
        raise ValueError("unsupported column group size")
    mesh = planes.device()
    out = fp.allocate((1, 1, rows, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(160 // cols, mesh)
    cores = fp.core_rectangle(work, mesh)
    plan = [
        ("cb_rm", 0, cols * 6),
        ("cb_tiled", 1, cols * 6),
        ("cb_scores", 2, 12),
        ("cb_route", 4, 1),
        ("cb_out", 16, 2 * cols),
    ]
    named = [(n, i) for n, i, _ in plan] + [
        ("cols", cols),
        ("top_k", 6),
        ("groups", 160 // cols),
        ("hidden_tiles", 160),
    ]
    cbs = [fp.cb_descriptor(i, ttnn.bfloat16, 2048, p, cores) for _, i, p in plan]
    kernels = Path("models/demos/blackhole/deepseek_v41/tt/fused/weighted_reduce/kernels")
    reader = fp.reader_kernel(
        str(kernels / "reader.cpp"),
        cores,
        [*fp.accessor_args(planes), *fp.accessor_args(weights)],
        [(w.core, [planes.buffer_address(), weights.buffer_address(), w.start, w.count, rows]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(kernels / "writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(kernels / "compute.cpp"),
        cores,
        [],
        [(w.core, [w.start, w.count]) for w in work],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
    )
    fp.run_program([planes, weights, out], fp.program_descriptor([reader, writer, compute], cbs=cbs))
    return out
