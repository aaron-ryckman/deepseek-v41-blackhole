# SPDX-License-Identifier: Apache-2.0
"""HC post with one output page per work unit. Off unless QWEN38_DS41_TOPK_ROW_STRIPES=1.

The page set is every (row, hidden tile). Each unit runs the fast post kernel's post_row on that page.
Columns do not mix, so the result matches post of the whole row. Rows above 32 stay on the default path:
that path's x page is the hidden tile, which only holds one row tile.
"""

import os

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ...fidelity import note_kernel_post_apply, note_kernel_post_fallback

SWITCH = "QWEN38_DS41_TOPK_ROW_STRIPES"
PAGE = 2048
FP32_TILE = 4096


def page_units(rows, tiles):
    """(row, tile) in unit order. Unit ``row * tiles + tile`` is also the stream page id."""
    return [(unit // tiles, unit % tiles) for unit in range(rows * tiles)]


def tile_major_pages(rows, tiles):
    """The default fast post walks every row of a hidden tile, then the next tile."""
    return [(row, tile) for tile in range(tiles) for row in range(rows)]


def core_spans(units, cores):
    """``(first, count)`` for each core. Same BASE/EXTRA formula as the page kernels."""
    base, extra = divmod(int(units), int(cores))
    spans = []
    for core in range(int(cores)):
        count = base + (1 if core < extra else 0)
        first = core * base + (core if core < extra else extra)
        spans.append((first, count))
    return spans


def _bf16_tile(tensor, shape):
    import ttnn

    return (
        tuple(tensor.shape) == shape
        and tensor.dtype == ttnn.bfloat16
        and tensor.layout == ttnn.TILE_LAYOUT
    )


def _fp32_tile(tensor, shape):
    import ttnn

    return tuple(tensor.shape) == shape and tensor.dtype == ttnn.float32 and tensor.layout == ttnn.TILE_LAYOUT


def page_fits(x, residuals, post, comb):
    shape = tuple(residuals.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[2] != 4:
        return False
    rows, width = shape[1], shape[-1]
    if not 1 <= rows <= 32 or width % 32:
        return False
    if not _bf16_tile(residuals, (1, rows, 4, width)) or not _bf16_tile(x, (1, 1, rows, width)):
        return False
    if not _fp32_tile(post, (1, 1, rows, 32)) or not _fp32_tile(comb, (1, 1, rows, 32)):
        return False
    device = residuals.device()
    return x.device() is device and post.device() is device and comb.device() is device


def launch(x, residuals, post, comb):
    """The post output, or None when this shape stays on the default hc_post_rows."""
    if os.environ.get(SWITCH) != "1":
        return None
    if not page_fits(x, residuals, post, comb):
        note_kernel_post_fallback()
        return None
    import ttnn
    from pathlib import Path

    from .. import hc_fast

    root = Path(__file__).resolve().parent / "kernels"
    rows, width = int(residuals.shape[1]), int(residuals.shape[-1])
    tiles = width // 32
    units = rows * tiles
    mesh = x.device()
    work = fp.split_work(units, mesh)
    if not work:
        note_kernel_post_fallback()
        return None
    base, extra = divmod(units, len(work))
    grid_y = mesh.compute_with_storage_grid_size().y
    # Addresses are common runtime args. Per-core args would spend the saving this split is for.
    named = [
        ("rows", rows),
        ("width", tiles),
        ("post", 1),
        ("pad", int(hc_fast.PAD)),
        ("rta", 0),
        ("delay", hc_fast.DELAY_US * 1350),
        ("rne", int(hc_fast.RNE)),
        ("grid_y", grid_y),
        ("base", base),
        ("extra", extra),
    ]
    cores = fp.core_rectangle(work, mesh)
    output = fp.allocate((1, rows, 4, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    reads = (residuals, post, comb, x)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 2, cores),
        fp.cb_descriptor(1, ttnn.float32, FP32_TILE * 2, 1, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, PAGE, 2, cores),
        fp.cb_descriptor(3, ttnn.bfloat16, PAGE, 2, cores),
    ]
    reader = fp.reader_kernel(
        str(root / "reader.cpp"),
        cores,
        [argument for tensor in reads for argument in fp.accessor_args(tensor)],
        [],
        named=named,
    )
    writer = fp.writer_kernel(str(root / "writer.cpp"), cores, fp.accessor_args(output), [], named=named)
    compute = fp.compute_kernel(str(root / "compute.cpp"), cores, [], [], named=named, fp32_dest=True)
    reader.common_runtime_args = [int(tensor.buffer_address()) for tensor in reads]
    writer.common_runtime_args = [int(output.buffer_address())]
    fp.run_program(
        [*reads, output],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_hc_post_pages",
            "pages",
            rows,
            reads=reads,
            writes=(output,),
            cores=len(work),
            outputs=((output, None),),
        ),
    )
    note_kernel_post_apply()
    return output
