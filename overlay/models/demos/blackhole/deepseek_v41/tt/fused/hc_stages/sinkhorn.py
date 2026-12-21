# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Sinkhorn with direct decode coefficient tiles, without layout conversion.

The existing numerically verified reader/compute consume the 24 live projection
columns. Only the writer changes: pre/post use logical [1,1,1,4], and the comb
features are stored as four standard tile rows with logical [1,1,4,4].
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

NAME = "hc_sinkhorn_direct"
KERNEL_DIR = Path("models/demos/blackhole/deepseek_v41/tt/fused/hc_stages/kernels")
TILE_FP32 = fp.TILE_BYTES[ttnn.float32]
CB_MIXES, CB_WORK, CB_OUT, CB_WRITE = 0, 1, 2, 3
CBS = (
    ("cb_mixes", CB_MIXES, ttnn.float32, TILE_FP32, 1),
    ("cb_work", CB_WORK, ttnn.float32, TILE_FP32, 1),
    ("cb_out", CB_OUT, ttnn.float32, TILE_FP32, 1),
    ("cb_write", CB_WRITE, ttnn.float32, TILE_FP32, 1),
)


def _kernel(file: str) -> str:
    relative = str(KERNEL_DIR / file)
    if not (fp.REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {fp.REPO_ROOT}")
    return str(fp.REPO_ROOT / relative)


KERNELS = {
    "reader": str(Path(__file__).resolve().parent.parent / "hc_sinkhorn/kernels/reader.cpp"),
    "compute": str(Path(__file__).resolve().parent.parent / "hc_sinkhorn/kernels/compute.cpp"),
    "writer": _kernel("sinkhorn_writer.cpp"),
}


def _padded(tensor) -> tuple[int, ...]:
    return tuple(int(v) for v in getattr(tensor, "padded_shape", tensor.shape))


def hc_split_sinkhorn(mixes, scale, base, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """FP32 TILE [1,1,1,24 or32] to public pre/post/comb coefficient shapes."""

    shape = tuple(int(v) for v in mixes.shape)
    if (
        len(shape) != 4
        or shape[0] != 1
        or shape[1] != 1
        or shape[3] not in (24, fp.TILE)
        or shape[2] != 1
        or mixes.dtype != ttnn.float32
        or mixes.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"hc_sinkhorn mixes must be TILE fp32 [1, 1, 1, 24 or 32], got {list(shape)} {mixes.dtype}")
    rows = shape[2]
    n_tiles = _padded(mixes)[-2] // fp.TILE
    if n_tiles < 1:
        raise ValueError(f"hc_sinkhorn mixes padded rows {_padded(mixes)[-2]} is not a whole tile")
    mesh = mixes.device()
    pre = fp.allocate((1, 1, 1, 4), ttnn.float32, ttnn.TILE_LAYOUT, mesh, memory_config)
    post = fp.allocate((1, 1, 1, 4), ttnn.float32, ttnn.TILE_LAYOUT, mesh, memory_config)
    comb = fp.allocate((1, 1, 4, 4), ttnn.float32, ttnn.TILE_LAYOUT, mesh, memory_config)
    fp.run_program(
        [mixes, scale, base, pre, post, comb],
        _program(mixes, scale, base, pre, post, comb, rows=rows, n_tiles=n_tiles),
        meta=_meta(mixes, scale, base, pre, post, comb, rows=rows, n_tiles=n_tiles),
    )
    return pre, post, comb


def _program(mixes, scale, base, pre, post, comb, *, rows: int, n_tiles: int):
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    named = [(name, index) for name, index, _dtype, _bytes, _pages in CBS]
    cbs = [fp.cb_descriptor(index, dtype, page_bytes, pages, cores) for _n, index, dtype, page_bytes, pages in CBS]
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        [*fp.accessor_args(mixes), *fp.accessor_args(scale), *fp.accessor_args(base)],
        [(core, [mixes.buffer_address(), scale.buffer_address(), base.buffer_address(), 0, n_tiles, rows])],
        named=named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        cores,
        [*fp.accessor_args(pre), *fp.accessor_args(post), *fp.accessor_args(comb)],
        [(core, [pre.buffer_address(), post.buffer_address(), comb.buffer_address(), 0, n_tiles, rows])],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        cores,
        [],
        [(core, [n_tiles])],
        defines=[("HC_SINKHORN_REV", "13")],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=(CB_WORK,),
    )
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def _meta(mixes, scale, base, pre, post, comb, *, rows: int, n_tiles: int):
    # Affine 24 mul+add per live row on the reader; per row the SFPU issues 8 sigmoids,
    # 16 accurate exps (4x4 softmax), and 20 * (4 row-recip + 4 col-recip) Newton-Raphson
    # pairs plus the matching mul/add.  Order-of-magnitude only, for the census.
    flops = rows * (48 + 8 + 16 + 20 * 8 * 3)
    return fp.program_meta(
        NAME,
        "one_core",
        rows,
        reads=(mixes, scale, base),
        writes=(pre, post, comb),
        flops=flops,
        cores=1,
        outputs=((pre, None), (post, None), (comb, None)),
    )
