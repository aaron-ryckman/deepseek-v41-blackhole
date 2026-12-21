# SPDX-License-Identifier: Apache-2.0
"""Raw score scaling, stable softmax, separate PV products and divide in one program.

Each work unit owns one query/head tile and one output-channel tile. Width
statistics are intentionally repeated across output tiles to expose parallelism
without inter-core synchronization. Only the final FP32 result leaves the island.
"""

import math
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
PAGE = 4096
MAX_COLUMNS = 1024


def island_fits(raw_parts, mask, sink, values, *, scale, probability_bf16):
    """Guard the first slice: interleaved TILE, H<=32, R<=32, S<=1024, D<=512.

    Values have independent shared/row-dependent batches. Mesh/head placement
    must match the caller's raw score matmuls, as in the existing softmax helper.
    """
    if not isinstance(raw_parts, tuple) or not isinstance(values, tuple) or len(raw_parts) not in (1, 2):
        return False
    if len(raw_parts) != len(values) or not isinstance(probability_bf16, bool):
        return False
    if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
        return False
    shape = tuple(raw_parts[0].shape)
    if len(shape) != 4 or shape[0] != 1 or not 1 <= shape[1] <= 32 or not 1 <= shape[2] <= 32:
        return False
    rows, heads = shape[1:3]
    widths = tuple(tuple(t.shape)[-1] for t in raw_parts)
    if any(width < 32 or width % 32 for width in widths) or sum(widths) > MAX_COLUMNS:
        return False
    if any(tuple(t.shape) != (1, rows, heads, width) for t, width in zip(raw_parts, widths)):
        return False
    if tuple(mask.shape) != (1, rows, heads, sum(widths)) or tuple(sink.shape) != (1, 1, heads, 1):
        return False
    dim = tuple(values[0].shape)[-1]
    if dim < 32 or dim > 512 or dim % 32:
        return False
    for value, width in zip(values, widths):
        if tuple(value.shape) not in ((1, 1, width, dim), (1, rows, width, dim)):
            return False
    tensors = (*raw_parts, mask, sink, *values)
    dtypes = (*([ttnn.float32] * len(raw_parts)), mask.dtype, ttnn.float32, *([ttnn.bfloat16] * len(values)))
    if mask.dtype not in (ttnn.bfloat16, ttnn.float32):
        return False
    for tensor, dtype in zip(tensors, dtypes):
        if tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT or tensor.is_sharded():
            return False
        if tuple(tensor.padded_shape) != (
            *tensor.shape[:2],
            (tensor.shape[-2] + 31) // 32 * 32,
            (tensor.shape[-1] + 31) // 32 * 32,
        ):
            return False
    return True


def attention_island(raw_parts, mask, sink, values, *, scale, probability_bf16):
    """Return FP32 ``[1,R,H,D]`` without score/value concatenation or DRAM intermediates.

    FP32 denominator precedes optional SFPU nearest-even BF16 typecast. Ring and
    slab products accumulate independently into FP32 DEST and are packed before
    their FP32 sum and final divide. Tile accumulation order can differ from the
    native matmul's block reduction; device tolerance validation is required.
    """
    if not island_fits(raw_parts, mask, sink, values, scale=scale, probability_bf16=probability_bf16):
        raise ValueError("Attention island requires aligned interleaved raw FP32 scores, mask, sink and BF16 values")
    rows, heads = tuple(raw_parts[0].shape)[1:3]
    widths = tuple(t.shape[-1] // 32 for t in raw_parts)
    width, dim_tiles = sum(widths), values[0].shape[-1] // 32
    mesh = raw_parts[0].device()
    output = fp.allocate((1, rows, heads, dim_tiles * 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    units = rows * dim_tiles
    work = fp.split_work(units, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = dict(
        width_tiles=width,
        first_tiles=widths[0],
        split=int(len(widths) == 2),
        dim_tiles=dim_tiles,
        head_tiles=1,
        first_value_rows=values[0].shape[1],
        second_value_rows=values[-1].shape[1],
        probability_bf16=int(probability_bf16),
        mask_page=fp.TILE_BYTES[mask.dtype],
        scale_bits=struct.unpack("<I", struct.pack("<f", float(scale)))[0],
    )
    # 0 raw / 6 mask stream one tile; 4 scaled and 3 exp stay resident for
    # reductions; 7 is the ordinary-unpack numerator operand; 8 streams values.
    cbs = [
        fp.cb_descriptor(index, ttnn.float32, PAGE, pages, cores)
        for index, pages in ((0, 1), (1, 1), (2, 1), (3, width), (4, width), (5, 1), (9, 1), (10, 1), (16, 1))
    ]
    cbs += [
        fp.cb_descriptor(6, mask.dtype, fp.TILE_BYTES[mask.dtype], 1, cores),
        fp.cb_descriptor(8, ttnn.bfloat16, 2048, 2, cores),
    ]
    probability_dtype = ttnn.bfloat16 if probability_bf16 else ttnn.float32
    cbs.append(fp.cb_descriptor(7, probability_dtype, fp.TILE_BYTES[probability_dtype], width, cores))
    reader_tensors = (raw_parts[0], raw_parts[-1], mask, sink, values[0], values[-1])
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [arg for tensor in reader_tensors for arg in fp.accessor_args(tensor)],
        [(w.core, [w.start, w.count, *(t.buffer_address() for t in reader_tensors)]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        fp.accessor_args(output),
        [(w.core, [w.start, w.count, output.buffer_address()]) for w in work],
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
        unpack_to_dest_fp32=(0, 1, 2, 3, 4, 5, 9, 10) + ((6,) if mask.dtype == ttnn.float32 else ()),
    )
    # Each output tile rereads all score/mask tiles. A value tile is read once
    # per query, including when that value batch is shared across queries.
    partial = [
        *((tensor, rows * dim_tiles * tiles * PAGE) for tensor, tiles in zip(raw_parts, widths)),
        (mask, units * width * fp.TILE_BYTES[mask.dtype]),
        (sink, units * PAGE),
        *((tensor, rows * tiles * dim_tiles * 2048) for tensor, tiles in zip(values, widths)),
    ]
    fp.run_program(
        [*raw_parts, mask, sink, *values, output],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_attention_island",
            "ring_slab" if len(widths) == 2 else "contiguous",
            rows,
            partial=partial,
            writes=(output,),
            cores=len(work),
            outputs=((output, raw_parts[0]),),
        ),
    )
    return output
