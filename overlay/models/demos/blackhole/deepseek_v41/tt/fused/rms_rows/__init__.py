# SPDX-License-Identifier: Apache-2.0
"""Native interleaved RMSNorm arithmetic with an optional tile-column view.

The compute source is the SDK's layernorm.cpp, including its FP32 statistic
packs, reduction, rsqrt and gamma boundary. No approximation of that arithmetic
is supplied here. Bitwise identity requires verification on device.
"""

import math
from pathlib import Path
import struct

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def _dimensions(source, weight, width, column_offset, source_width):
    shape = tuple(source.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or not 1 <= shape[-2] <= 32:
        raise ValueError("RMS rows requires [1,1,R,W], 1<=R<=32")
    actual_width = int(shape[-1])
    if source_width is not None and source_width != actual_width:
        raise ValueError("source_width must match the source tensor")
    width = actual_width - column_offset if width is None else width
    if (not isinstance(width, int) or not isinstance(column_offset, int) or width <= 0
            or width % 128 or column_offset < 0 or column_offset % 32
            or actual_width % 32 or column_offset + width > actual_width):
        raise ValueError("RMS width must be a positive multiple of 128 inside a tile-aligned source view")
    if tuple(weight.shape) != (1, 1, 1, width):
        raise ValueError("RMS weight must be BF16 TILE [1,1,1,width]")
    for tensor in (source, weight):
        if (tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT or tensor.is_sharded()
                or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG or not tensor.is_allocated()):
            raise ValueError("RMS inputs must be allocated interleaved DRAM BF16 TILE tensors")
        expected = (*tuple(tensor.shape)[:-2], 32, int(tensor.shape[-1]))
        if tuple(tensor.padded_shape) != expected:
            raise ValueError("RMS inputs require standard 32-row tile padding")
    if source.device() != weight.device():
        raise ValueError("RMS inputs must share a mesh")
    return int(shape[-2]), width


def rms_rows(source, weight, *, epsilon, width=None, column_offset=0, source_width=None, row_groups=1):
    """Return BF16 [1,1,R,width] using native HiFi4/FP32-dest RMSNorm.

    ``column_offset`` and ``width`` select whole source tile columns without a
    slice program. ``row_groups`` is experimental: each core repeats the native
    full-tile compute and writes disjoint rows. Native math is already vectorized
    across rows, so replicas do not imply a speedup. One core is the default.
    The last group also writes padding, making every output byte single-owned.
    """
    rows, width = _dimensions(source, weight, width, column_offset, source_width)
    if not isinstance(row_groups, int) or not 1 <= row_groups <= rows:
        raise ValueError("row_groups must be between one and the valid row count")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    mesh = source.device()
    output = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(row_groups, mesh)
    cores = fp.core_rectangle(work, mesh)
    tiles = width // 32
    # Identical non-large native RMS buffers, numbered in factory declaration order.
    formats = ((0, ttnn.bfloat16, tiles), (1, ttnn.bfloat16, 8),
               (2, ttnn.bfloat16, 2), (3, ttnn.bfloat16, 2),
               (4, ttnn.float32, 2), (5, ttnn.float32, tiles),
               (6, ttnn.float32, 8), (7, ttnn.float32, 8), (8, ttnn.bfloat16, tiles))
    cbs = [fp.cb_descriptor(i, dtype, fp.TILE_BYTES[dtype], pages, cores) for i, dtype, pages in formats]
    named = dict(W=width, Wt=tiles, block_size=4, column_tile=column_offset // 32)
    eps_bits = struct.unpack("<I", struct.pack("<f", epsilon))[0]
    reader = fp.reader_kernel(str(ROOT / "reader.cpp"), cores,
        [*fp.accessor_args(source), *fp.accessor_args(weight)],
        [(w.core, [source.buffer_address(), weight.buffer_address(), eps_bits]) for w in work], named=named)
    writer = fp.writer_kernel(str(ROOT / "writer.cpp"), cores, fp.accessor_args(output),
        [(w.core, [output.buffer_address(), w.start * rows // row_groups,
                   32 if w.start + 1 == row_groups else (w.start + 1) * rows // row_groups]) for w in work],
        named=named)
    compute = fp.compute_kernel(str(ROOT / "compute.cpp"), cores, [],
        [(w.core, [1]) for w in work], defines=(("RMSNORM", "1"), ("FUSE_GAMMA", "1")),
        named=named, fp32_dest=True, approx=False, dst_full_sync=False, fidelity=ttnn.MathFidelity.HiFi4)
    fp.run_program([source, weight, output], fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta("ds41_rms_rows", "offset" if column_offset else "contiguous", rows,
            reads=(source, weight), writes=(output,), cores=len(work), outputs=((output, source),)))
    return output
