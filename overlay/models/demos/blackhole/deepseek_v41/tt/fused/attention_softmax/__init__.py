# SPDX-License-Identifier: Apache-2.0
"""Stable attention softmax island, with FP32 statistics and an independent sink.

Inputs are already scaled and masked; this deliberately leaves score rounding and
per-row ring/slab visibility to the existing producer. Outputs are unnormalized
FP32 exponents (optionally split into ring/slab) and an FP32 denominator. The sink
contributes to the maximum and denominator only. Numerator matmuls, the optional
BF16 exponent conversion, and final divide remain at their existing boundaries.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ..kernel_variants import kernel_variants_enabled

ROOT = Path(__file__).resolve().parent / "kernels"
PAGE = 4096
MAX_COLUMNS = 1024  # Two full-width FP32 CBs plus three statistic tiles fit well below L1 capacity.


def softmax_fits(scores, sink):
    shape, sink_shape = tuple(scores.shape), tuple(sink.shape)
    if len(shape) != 4 or shape[0] != 1 or not 1 <= shape[1] <= 32 or not 1 <= shape[2] <= 128:
        return False
    if not 32 <= shape[3] <= MAX_COLUMNS or shape[3] % 32 or sink_shape != (1, 1, shape[2], 1):
        return False
    for tensor in (scores, sink):
        if tensor.dtype != ttnn.float32 or tensor.layout != ttnn.TILE_LAYOUT or tensor.is_sharded():
            return False
        padded = tuple(tensor.padded_shape)
        if padded[-2:] != ((shape[2] + 31) // 32 * 32, (tensor.shape[-1] + 31) // 32 * 32):
            return False
    return True


def attention_softmax(scores, sink, *, split=None):
    """Return ``(exponent_parts, denominator)``; ``split`` is a tile-aligned ring width.

    Scores and sink must come from the same mesh and head distribution (as in
    RowAttention); local-memory interleaving is checked here.

    One work unit owns one query and one 32-head tile. It folds width tiles in
    FP32, then uses the existing SFPU row reduction. No TF32/FPU statistics or
    BF16 statistic buffers are used. The writer splits probabilities without a
    concat or slice program, preserving separate ring and slab value operands.
    """
    if not softmax_fits(scores, sink):
        raise ValueError("Attention softmax requires interleaved FP32 TILE [1,R,H,S], R<=32, H<=128, S<=1024")
    rows, heads, columns = tuple(scores.shape)[1:]
    if split is not None and (split <= 0 or split >= columns or split % 32):
        raise ValueError("Attention softmax split must be an interior tile boundary")
    # Experimental JIT-only path. The original descriptor is untouched unless opted in.
    import os

    shard_flag = os.environ.get("QWEN38_ATTN_SOFTMAX_WIDTH_SHARDS") if kernel_variants_enabled() else None
    if shard_flag in ("2", "4", "8"):
        from .width_sharded import width_sharded_softmax

        result = width_sharded_softmax(
            scores,
            sink,
            split=split,
            shards=int(shard_flag),
            duplicate_max=os.environ.get("QWEN38_ATTN_SOFTMAX_DUPLICATE_MAX") == "1",
        )
        if result is not None:
            return result

    widths = (columns,) if split is None else (split, columns - split)
    mesh = scores.device()
    parts = tuple(fp.allocate((1, rows, heads, w), ttnn.float32, ttnn.TILE_LAYOUT, mesh) for w in widths)
    denominator = fp.allocate((1, rows, heads, 1), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    head_tiles, width_tiles = (heads + 31) // 32, columns // 32
    work = fp.split_work(rows * head_tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = dict(
        width_tiles=width_tiles, head_tiles=head_tiles, first_tiles=widths[0] // 32, split=int(split is not None)
    )
    cbs = [
        fp.cb_descriptor(index, ttnn.float32, PAGE, pages, cores)
        for index, pages in ((0, width_tiles), (1, 1), (2, 1), (3, width_tiles), (5, 1))
    ]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [*fp.accessor_args(scores), *fp.accessor_args(sink)],
        [(w.core, [w.start, w.count, scores.buffer_address(), sink.buffer_address()]) for w in work],
        named=named,
    )
    # Always supply two accessors/addresses. In the unsplit case the second is unused.
    second = parts[-1]
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        [*fp.accessor_args(parts[0]), *fp.accessor_args(second), *fp.accessor_args(denominator)],
        [
            (
                w.core,
                [w.start, w.count, parts[0].buffer_address(), second.buffer_address(), denominator.buffer_address()],
            )
            for w in work
        ],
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
        unpack_to_dest_fp32=(0, 1, 2, 3),
    )
    fp.run_program(
        [scores, sink, *parts, denominator],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_attention_softmax",
            "ring_slab" if split is not None else "contiguous",
            rows,
            reads=(scores,),
            partial=((sink, rows * head_tiles * PAGE),),
            writes=(*parts, denominator),
            cores=len(work),
            outputs=tuple((t, scores) for t in (*parts, denominator)),
        ),
    )
    return parts, denominator
