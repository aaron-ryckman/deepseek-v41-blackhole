# SPDX-License-Identifier: Apache-2.0
"""RoPE in one program, in place on the last two tiles of each band.

One-row decode needs slice, matmul and concat per rotation, and rows add layout
round trips. This multiplies the 32 complex pairs of the rotary tail directly:
each pair's phase comes from a host-written row of 32 cosines then 32 sines.
A batched tensor [1,B,H,D] takes row b of ``phases`` for every lane of band b.
A row tensor [1,1,R,D] takes row r for lane r.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from ..kernel_variants import kernel_variants_enabled

ROOT = Path(__file__).resolve().parent / "kernels"
PAIRS = 32


def rope_rows(value, phases, *, inverse=False, shared=False, target=False):
    """``shared`` rotates every lane by phase row 0, for one query's index heads."""
    shape = tuple(value.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[-1] % 32 or shape[-1] < 64:
        raise ValueError("RoPE rows require [1,B,H,D] with a tile-aligned D")
    if value.dtype != ttnn.bfloat16 or value.layout != ttnn.TILE_LAYOUT:
        raise ValueError("RoPE rows require BF16 TILE")
    if value.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        raise ValueError("RoPE rows require interleaved DRAM")
    bands, height = shape[1], shape[2]
    if not 1 <= height <= 32:
        raise ValueError("RoPE rows require one tile row per band")
    batched = bands > 1
    count = tuple(phases.shape)[2] if shared else (bands if batched else height)
    phase_shape = tuple(phases.shape)
    if phase_shape != (1, 1, count, 2 * PAIRS) or phases.dtype != ttnn.float32:
        raise ValueError("RoPE phases require FP32 [1,1,rows,64]")
    if phases.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("RoPE phases require ROW_MAJOR")
    import os

    # Draft attention can have the same five rows as the verifier. Its callers
    # leave target false, so the stack switch preserves their existing program.
    target_shape = (bands > 1 and (height, shape[-1]) in ((16, 512), (32, 128))) or (
        bands == 1 and shape[-1] in (128, 512)
    )
    coalesced_rows = target and not shared and count in (5, 9) and target_shape and os.environ.get("QWEN38_ROPE_STACK2") == "1"
    stripe_flag = "4" if coalesced_rows else os.environ.get("QWEN38_ROPE_ROW_STRIPES")
    if kernel_variants_enabled() and stripe_flag in ("2", "4", "8"):
        from .striped import striped_rope

        result = striped_rope(
            value,
            phases,
            inverse=inverse,
            shared=shared,
            requested=int(stripe_flag),
            coalesced=coalesced_rows or os.environ.get("QWEN38_ROPE_COALESCE_IO") == "1",
        )
        if result is not None:
            return result

    tiles = 2 * bands
    work = fp.split_work(tiles, value.device(), cores=tiles)
    cores = fp.core_rectangle(work, value.device())
    named = [
        ("batched", int(batched)),
        ("shared", int(shared)),
        ("rows", count),
        ("height", height),
        ("inverse", int(inverse)),
        ("tiles_wide", shape[-1] // 32),
    ]
    cbs = [
        fp.cb_descriptor(0, ttnn.float32, 4096, 2, cores),
        fp.cb_descriptor(1, ttnn.float32, 4096, 1, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, 2048, 1, cores),
        fp.cb_descriptor(3, ttnn.float32, count * 256, 1, cores),
        fp.cb_descriptor(4, ttnn.bfloat16, 2048, 1, cores),
    ]
    arguments = [value.buffer_address(), phases.buffer_address()]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [*fp.accessor_args(value), *fp.accessor_args(phases)],
        [(w.core, [*arguments, w.start, w.count]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        fp.accessor_args(value),
        [(w.core, [value.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(0,),
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    fp.run_program(
        [phases, value],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta("ds41_rope_rows", "pairs", count, reads=(phases,), writes=(value,), cores=len(work)),
    )
    return value
