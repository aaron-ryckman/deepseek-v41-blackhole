# SPDX-License-Identifier: Apache-2.0
"""Stripe one top-k row across workers, then merge. Off unless QWEN38_DS41_TOPK_ROW_STRIPES=1.

Each stripe searches a contiguous run of 512-wide chunks with the live top-k kernels. The merge keeps the
higher BF16 score and, on a tie, the lower absolute index. The host proof is that merge against one pass of
the same rule. It is not a claim about the stock SFPU's tie order. A shape that does not fit returns None
and the caller keeps the default top-k.
"""

import os
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ...fidelity import note_kernel_stripe_apply, note_kernel_stripe_fallback

SWITCH = "QWEN38_DS41_TOPK_ROW_STRIPES"
ROOT = Path(__file__).resolve().parent / "kernels"
LIVE = ROOT.parent.parent / "topk_live" / "kernels"
STOCK = "ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/kernels/writer.cpp"
K = 512
MAX_STRIPES = 4
INVALID = 0xFFFFFFFF


def chunk_ranges(chunks, stripes):
    """Contiguous chunk runs. The first remainder stripes take one extra chunk, as split_work does."""
    chunks, stripes = int(chunks), int(stripes)
    if stripes < 1 or chunks < stripes:
        return []
    base, extra = divmod(chunks, stripes)
    ranges, start = [], 0
    for stripe in range(stripes):
        count = base + (1 if stripe < extra else 0)
        ranges.append((start, start + count))
        start += count
    return ranges


def stripe_count(chunks, rows, grid_cores):
    """How many stripes fit one core per (row, stripe). Zero means keep the default top-k."""
    chunks, rows, grid_cores = int(chunks), int(rows), int(grid_cores)
    if chunks < 2 or rows < 1 or grid_cores < 2:
        return 0
    for stripes in range(min(chunks, MAX_STRIPES), 1, -1):
        if rows * stripes <= grid_cores:
            return stripes
    return 0


def _better(score, index, other_score, other_index):
    return score > other_score or (score == other_score and index < other_index)


def _insert(best_index, best_score, score, index, k):
    if score != score:
        return
    held = len(best_index)
    if held < k:
        slot = held
        best_index.append(INVALID)
        best_score.append(0.0)
        while slot > 0 and _better(score, index, best_score[slot - 1], best_index[slot - 1]):
            best_score[slot] = best_score[slot - 1]
            best_index[slot] = best_index[slot - 1]
            slot -= 1
        best_score[slot] = score
        best_index[slot] = index
        return
    if not _better(score, index, best_score[k - 1], best_index[k - 1]):
        return
    slot = k - 1
    while slot > 0 and _better(score, index, best_score[slot - 1], best_index[slot - 1]):
        best_score[slot] = best_score[slot - 1]
        best_index[slot] = best_index[slot - 1]
        slot -= 1
    best_score[slot] = score
    best_index[slot] = index


def select_topk(scores, k, length=None):
    """One pass of the merge rule. Past ``length`` is not a candidate. NaN is dropped. Pad with INVALID."""
    limit = len(scores) if length is None else min(int(length), len(scores))
    best_index, best_score = [], []
    for index in range(limit):
        _insert(best_index, best_score, float(scores[index]), index, k)
    while len(best_index) < k:
        best_index.append(INVALID)
    return best_index


def stripe_merge(scores, ranges, k, chunk, length=None):
    """Local top-k of each chunk run, then the same insert. Empty runs add nothing."""
    limit = len(scores) if length is None else min(int(length), len(scores))
    best_index, best_score = [], []
    for begin, end in ranges:
        start = int(begin) * int(chunk)
        stop = min(int(end) * int(chunk), limit)
        if start >= stop:
            continue
        for local in select_topk(scores[start:stop], k):
            if local == INVALID or local >= stop - start:
                continue
            index = local + start
            _insert(best_index, best_score, float(scores[index]), index, k)
    while len(best_index) < k:
        best_index.append(INVALID)
    return best_index


def _scores_fit(scores, lengths, outputs, k, rows, row0):
    shape = tuple(scores.shape)
    if (
        k != K
        or len(shape) != 4
        or shape[0] != 1
        or shape[1] != 1
        or rows < 1
        or row0 < 0
        or row0 + rows > shape[2]
        or shape[-1] % K
        or len(lengths) != rows
        or len(outputs) != rows
    ):
        return False
    if scores.dtype != ttnn.bfloat16 or scores.layout != ttnn.ROW_MAJOR_LAYOUT:
        return False
    for output in outputs:
        if output.dtype != ttnn.uint32 or output.layout != ttnn.ROW_MAJOR_LAYOUT or tuple(output.shape) != (1, 1, 1, k):
            return False
    return True


def _launch(scores, lengths, outputs, k, row0):
    rows = len(outputs)
    if not _scores_fit(scores, lengths, outputs, k, rows, row0):
        note_kernel_stripe_fallback()
        return False
    mesh = scores.device()
    grid = mesh.compute_with_storage_grid_size()
    width = int(scores.shape[-1])
    chunks = width // K
    stripes = stripe_count(chunks, rows, grid.x * grid.y)
    ranges = chunk_ranges(chunks, stripes)
    if stripes < 2 or len(ranges) != stripes:
        note_kernel_stripe_fallback()
        return False
    units = rows * stripes
    work = fp.split_work(units, mesh)
    if len(work) != units or any(item.count != 1 for item in work):
        note_kernel_stripe_fallback()
        return False
    merge_work = fp.split_work(rows, mesh)
    if len(merge_work) != rows or any(item.count != 1 for item in merge_work):
        note_kernel_stripe_fallback()
        return False

    local = fp.allocate((1, 1, units, K), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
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
        str(ROOT / "stripe_reader.cpp"),
        cores,
        [0, chunk_bytes, tile_bytes, 1, K, *fp.accessor_args(scores), *fp.accessor_args(lengths[0])],
        [
            (
                item.core,
                [
                    scores.buffer_address(),
                    row0 + item.start // stripes,
                    1,
                    chunks,
                    chunk_bytes,
                    width * 2,
                    lengths[item.start // stripes].buffer_address(),
                    ranges[item.start % stripes][0],
                    ranges[item.start % stripes][1],
                ],
            )
            for item in work
        ],
    )
    compute = fp.compute_kernel(
        str(LIVE / "compute.cpp"),
        cores,
        [0, 1, K, 0],
        [(item.core, [1]) for item in work],
        fp32_dest=True,
        dst_full_sync=True,
    )
    writer = fp.writer_kernel(
        STOCK,
        cores,
        [1, 2, k * 4, K // 16, k // 16, 64, *fp.accessor_args(local)],
        [(item.core, [local.buffer_address(), item.start, 1]) for item in work],
    )
    fp.run_program(
        [scores, *lengths, local],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_topk_stripes",
            "stripe",
            rows,
            reads=(scores, *lengths),
            writes=(local,),
            cores=len(work),
        ),
    )

    merge_cores = fp.core_rectangle(merge_work, mesh)
    merge_cbs = [
        fp.cb_descriptor(0, ttnn.uint32, K * 4, 1, merge_cores),
        fp.cb_descriptor(1, ttnn.uint32, 64, 1, merge_cores),
        fp.cb_descriptor(2, ttnn.uint32, K * 4, 1, merge_cores),
    ]
    merge = fp.reader_kernel(
        str(ROOT / "merge.cpp"),
        merge_cores,
        [*fp.accessor_args(scores), *fp.accessor_args(outputs[0]), *fp.accessor_args(local)],
        [
            (
                item.core,
                [
                    row0 + item.start,
                    width,
                    scores.buffer_address(),
                    outputs[item.start].buffer_address(),
                    local.buffer_address(),
                    *[
                        value
                        for stripe, (begin, _end) in enumerate(ranges)
                        for value in (item.start * stripes + stripe, begin)
                    ],
                ],
            )
            for item in merge_work
        ],
        named=[("k", K), ("stripes", stripes)],
    )
    fp.run_program(
        [scores, local, *outputs],
        fp.program_descriptor([merge], cbs=merge_cbs),
        meta=fp.program_meta(
            "ds41_topk_merge",
            "merge",
            rows,
            reads=(scores, local),
            writes=tuple(outputs),
            cores=len(merge_work),
        ),
    )
    ttnn.deallocate(local)
    note_kernel_stripe_apply()
    return True


def take_rows(scores, lengths, outputs, k=K):
    """Search every row. True when the stripe programs wrote ``outputs``. None keeps the default path."""
    if os.environ.get(SWITCH) != "1":
        return None
    if _launch(scores, lengths, outputs, k, 0):
        return True
    return None


def take_one(scores, length, k=K, *, row=0):
    """Search one page. The returned tensor is the default top-k output, or None to keep the default path."""
    if os.environ.get(SWITCH) != "1":
        return None
    shape = tuple(scores.shape)
    if len(shape) != 4 or row < 0 or row >= shape[2] or k != K or shape[-1] % K:
        note_kernel_stripe_fallback()
        return None
    mesh = scores.device()
    if stripe_count(shape[-1] // K, 1, mesh.compute_with_storage_grid_size().x * mesh.compute_with_storage_grid_size().y) < 2:
        note_kernel_stripe_fallback()
        return None
    out = fp.allocate((1, 1, 1, k), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    if not _launch(scores, [length], [out], k, row):
        ttnn.deallocate(out)
        return None
    if hasattr(out, "update_tensor_topology") and hasattr(scores, "tensor_topology"):
        out.update_tensor_topology(scores.tensor_topology())
    return out
