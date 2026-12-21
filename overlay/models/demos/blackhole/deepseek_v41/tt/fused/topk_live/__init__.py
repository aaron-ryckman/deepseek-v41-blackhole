# SPDX-License-Identifier: Apache-2.0
"""topk_large_indices with the search length read on the card.

The stock op searches the whole row every replay, on one core. Here
the reader reads the live length from a word in DRAM, so a captured trace searches only the chunks a sequence has
(rows past it hold -inf already, as the fused index score writes them). The compute kernel is the stock one with its
chunk count taken from the reader by mailbox; the writer is the stock writer. K = 512, one row of the slab, classic
body. ``row`` picks that page. Shared select leaves it at 0, which is the only page of a one-row tensor.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
STOCK = "ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/kernels/writer.cpp"
K = 512


def topk_live(scores, length, k=K, *, row=0):
    shape = tuple(scores.shape)
    if k != K or len(shape) != 4 or shape[0] != 1 or shape[1] != 1 or shape[2] < 1 or shape[-1] % K:
        raise ValueError("topk_live takes BF16 row-major rows of whole 512-chunks and k = 512")
    if scores.dtype != ttnn.bfloat16 or scores.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("topk_live scores must be BF16 ROW_MAJOR")
    if row < 0 or row >= shape[2]:
        raise ValueError(f"topk_live row {row} is outside {shape[2]}")
    mesh = scores.device()
    width = shape[-1]
    indices = fp.allocate((1, 1, 1, k), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    tile_bytes, chunk_bytes = 2048, K * 2
    indices_format = ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.float32, page_size=K * 4)
    indices_format.face_geometry = ttnn.FaceGeometry(16, 2)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, tile_bytes, 2, cores),
        ttnn.CBDescriptor(total_size=2 * K * 4, core_ranges=cores, format_descriptors=[indices_format]),
        fp.cb_descriptor(3, ttnn.float32, 128, 1, cores),
    ]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [0, chunk_bytes, tile_bytes, 1, K, *fp.accessor_args(scores), *fp.accessor_args(length)],
        [(core, [scores.buffer_address(), row, 1, width // K, chunk_bytes, width * 2, length.buffer_address()])],
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [0, 1, K, 0],
        [(core, [1, width // K, K])],
        fp32_dest=True,
        dst_full_sync=True,
    )
    writer = fp.writer_kernel(STOCK, cores, [1, 2, k * 4, K // 16, k // 16, 64, *fp.accessor_args(indices)], [(core, [indices.buffer_address(), 0, 1])])
    fp.run_program(
        [scores, length, indices],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta("ds41_topk_live", "classic", 1, reads=(scores,), writes=(indices,), cores=1),
    )
    indices.update_tensor_topology(scores.tensor_topology())
    return indices


def topk_live_rows(scores, lengths, outputs, k=K):
    """Search every row in one launch. Core ``r`` reads page ``r`` up to ``lengths[r]`` and writes ``outputs[r]``.

    A prompt pass was one ``topk_live`` per row, and the search itself is the long part, so thirty-two
    of them add. The rows run together. Each row still stops at its own length: the reader on that
    core loads that row's length word, and the score page already holds -inf past the cut. The grid
    has a core per row; a core that took two rows would share one length word.
    """
    shape = tuple(scores.shape)
    rows = len(outputs)
    if (
        k != K
        or len(shape) != 4
        or shape[0] != 1
        or shape[1] != 1
        or shape[2] != rows
        or rows < 1
        or len(lengths) != rows
        or shape[-1] % K
    ):
        raise ValueError("topk_live_rows takes one BF16 page per row, one length word per row, and k = 512")
    if scores.dtype != ttnn.bfloat16 or scores.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("topk_live scores must be BF16 ROW_MAJOR")
    for output in outputs:
        if output.dtype != ttnn.uint32 or output.layout != ttnn.ROW_MAJOR_LAYOUT or tuple(output.shape) != (1, 1, 1, k):
            raise ValueError("topk_live_rows writes uint32 row-major pages of k")
    mesh = scores.device()
    width = shape[-1]
    work = fp.split_work(rows, mesh)
    if any(item.count != 1 for item in work):
        raise ValueError(f"topk_live_rows needs one core per row, got {len(work)} cores for {rows} rows")
    cores = fp.core_rectangle(work, mesh)
    tile_bytes, chunk_bytes = 2048, K * 2
    indices_format = ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.float32, page_size=K * 4)
    indices_format.face_geometry = ttnn.FaceGeometry(16, 2)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, tile_bytes, 2, cores),
        ttnn.CBDescriptor(total_size=2 * K * 4, core_ranges=cores, format_descriptors=[indices_format]),
        fp.cb_descriptor(3, ttnn.float32, 128, 1, cores),
    ]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [0, chunk_bytes, tile_bytes, 1, K, *fp.accessor_args(scores), *fp.accessor_args(lengths[0])],
        [
            (
                item.core,
                [
                    scores.buffer_address(),
                    item.start,
                    1,
                    width // K,
                    chunk_bytes,
                    width * 2,
                    lengths[item.start].buffer_address(),
                ],
            )
            for item in work
        ],
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [0, 1, K, 0],
        [(item.core, [1, width // K, K]) for item in work],
        fp32_dest=True,
        dst_full_sync=True,
    )
    writer = fp.writer_kernel(
        STOCK,
        cores,
        [1, 2, k * 4, K // 16, k // 16, 64, *fp.accessor_args(outputs[0])],
        [(item.core, [outputs[item.start].buffer_address(), 0, 1]) for item in work],
    )
    fp.run_program(
        [scores, *lengths, *outputs],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_topk_live",
            "rows",
            rows,
            reads=(scores, *lengths),
            writes=tuple(outputs),
            cores=len(work),
        ),
    )
