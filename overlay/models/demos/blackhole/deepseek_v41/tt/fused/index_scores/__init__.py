# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's index score over a layer's keys, in one program.

score[t] = sum_h relu(q[h] . keys[t]) * weights[h]. Heads sit in tile rows, so a band of 32 keys
costs one product per tile of a head block, where ``indexer_score_dsa`` gives every head its own
stack of 32 query rows. The length comes from a word read at run time, so one captured trace reads
and writes only the rows a sequence has. Compute still walks every band of the stores, on stale
inputs past the length, because its loop count is fixed when the program is built. The score row
is row-major BF16 for ``topk_large_indices``; the writer puts -inf past the length on every run.

``index_scores_rows`` scores several queries in that same program and writes one row each. The keys
are read once. Each row is cut at its own length word. ``index_scores`` is unchanged.
"""

import os
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ..kernel_variants import kernel_variants_enabled

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
TILE_BYTES = 2048


def index_scores(q, weights, keys, scores, length, *, cores=110, precise=False):
    """``q`` [1,B,H,D] tiled with one tile row a band, ``weights`` [1,1,1,W] row-vector tiles, one a
    tile row of ``q``. More than 32 heads take B bands, which is how ``rope_rows`` holds them.

    ``keys`` [1,1,T,D] tiled, ``scores`` BF16 row-major [1,1,1,T], ``length`` a word in an int32
    row-major tensor. Both of the last two are persistent: replays rewrite them in place.
    """
    for label, tensor in (("q", q), ("weights", weights), ("keys", keys)):
        if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"Index {label} must be BF16 TILE")
    if scores.dtype != ttnn.bfloat16 or scores.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("Index scores must be BF16 ROW_MAJOR")
    bundles, heads, dim = tuple(q.shape)[-3:]
    total, key_dim = tuple(keys.shape)[-2:]
    q_rows = bundles * ((heads + 31) // 32)
    if dim != key_dim or dim % 32 or total % 32 or tuple(scores.shape)[-1] != total:
        raise ValueError("Index query, keys and scores must agree and be tile aligned")
    if (tuple(weights.shape)[-1] + 31) // 32 != q_rows:
        raise ValueError("Index weights need one tile for each tile row of queries")
    mesh = q.device()
    bands = total // 32
    work = fp.split_work(bands, mesh, cores=min(cores, bands))
    grid = fp.core_rectangle(work, mesh)
    dim_tiles = dim // 32
    named = dict(cores=len(work), bands=bands, q_rows=q_rows, dim_tiles=dim_tiles)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, q_rows * dim_tiles, grid),
        fp.cb_descriptor(1, ttnn.bfloat16, TILE_BYTES, q_rows, grid),
        fp.cb_descriptor(2, ttnn.bfloat16, TILE_BYTES, 2 * dim_tiles, grid),
        fp.cb_descriptor(3, ttnn.bfloat16, TILE_BYTES, q_rows, grid),
        fp.cb_descriptor(4, ttnn.bfloat16, 320, 1, grid),
        fp.cb_descriptor(5, ttnn.bfloat16, 128, 1, grid),
        fp.cb_descriptor(16, ttnn.bfloat16, TILE_BYTES, 2, grid),
    ]
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "reader.cpp"),
        grid,
        [*fp.accessor_args(length), *fp.accessor_args(q), *fp.accessor_args(weights), *fp.accessor_args(keys)],
        [
            (
                w.core,
                [length.buffer_address(), q.buffer_address(), weights.buffer_address(), keys.buffer_address(), index],
            )
            for index, w in enumerate(work)
        ],
        named=named,
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "writer.cpp"),
        grid,
        [*fp.accessor_args(length), *fp.accessor_args(scores)],
        [(w.core, [length.buffer_address(), scores.buffer_address(), index]) for index, w in enumerate(work)],
        named=named,
    )
    # A core's bands are dealt round the grid, so any length spreads evenly.
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "compute.cpp"),
        grid,
        [],
        [(w.core, [(bands - index + len(work) - 1) // len(work)]) for index, w in enumerate(work)],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4 if precise else ttnn.MathFidelity.HiFi2,
        fp32_dest=precise,
    )
    fp.run_program(
        [length, q, weights, keys, scores],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_index_scores", "bands", bands, reads=(q, weights), writes=(scores,), cores=len(work), outputs=()
        ),
    )


def index_scores_rows(
    queries, weights, keys, scores, lengths, *, cores=110, precise=True, live_bands=None, compression_ratio=1
):
    """Score ``len(queries)`` rows in one program. ``queries[r]`` and ``weights[r]`` match what
    ``index_scores`` takes for one row. ``scores`` is BF16 row-major ``[1,1,R,T]``, one page a row.
    ``lengths[r]`` is that row's int32 length word. The writer puts -inf past each row's own length.
    With ``live_bands`` enabled, the reader sends compute a device-side live-band count;
    no query computes past the longest live row. Tail scores are still cleared on every replay.
    """
    # Off by default until the card checker and served ledger pass. Runtime length stays device-side.
    if live_bands is None:
        live_bands = os.environ.get("QWEN38_DS41_INDEX_LIVE_BANDS", "0") == "1"
    queries, weights, lengths = list(queries), list(weights), list(lengths)
    n = len(queries)
    if n < 1 or n > 32 or len(weights) != n or len(lengths) != n:
        raise ValueError("Index scores take 1 to 32 queries, with one weight tile-row and one length word each")
    for label, tensor in (("q", queries[0]), ("weights", weights[0]), ("keys", keys)):
        if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"Index {label} must be BF16 TILE")
    if scores.dtype != ttnn.bfloat16 or scores.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("Index scores must be BF16 ROW_MAJOR")
    bundles, heads, dim = tuple(queries[0].shape)[-3:]
    total, key_dim = tuple(keys.shape)[-2:]
    q_rows = bundles * ((heads + 31) // 32)
    if dim != key_dim or dim % 32 or total % 32 or tuple(scores.shape) != (1, 1, n, total):
        raise ValueError("Index queries, keys and the score slab must agree and be tile aligned")
    if (tuple(weights[0].shape)[-1] + 31) // 32 != q_rows:
        raise ValueError("Index weights need one tile for each tile row of queries")
    for query, weight, length in zip(queries, weights, lengths):
        if (
            tuple(query.shape) != tuple(queries[0].shape)
            or query.dtype != ttnn.bfloat16
            or query.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Index queries must share one BF16 TILE shape")
        if (
            tuple(weight.shape) != tuple(weights[0].shape)
            or weight.dtype != ttnn.bfloat16
            or weight.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Index weights must share one BF16 TILE shape")
        if int(length.shape[-1]) < 16:
            raise ValueError("Index length word must be at least 16 wide")
    mesh = queries[0].device()
    bands = total // 32
    if (
        kernel_variants_enabled()
        and os.environ.get("QWEN38_DS41_INDEX_SELECTOR", "0") == "1"
        and live_bands
        and precise
        and n in (5, 9)
        and compression_ratio in (1, 2)
        and cores == 110
        and tuple(queries[0].shape) == (1, 1, 32, 128)
        and tuple(weights[0].shape) == (1, 1, 1, 32)
        and total == 262144 // compression_ratio
    ):
        device_grid = mesh.compute_with_storage_grid_size()
        if (device_grid.x, device_grid.y) == (11, 10):
            from .selector import index_scores_rows_selected

            return index_scores_rows_selected(
                queries,
                weights,
                keys,
                scores,
                lengths,
                cores=cores,
                precise=precise,
                compression_ratio=compression_ratio,
            )
    work = fp.split_work(bands, mesh, cores=min(cores, bands))
    grid = fp.core_rectangle(work, mesh)
    dim_tiles = dim // 32
    named = dict(cores=len(work), bands=bands, q_rows=q_rows, dim_tiles=dim_tiles, n_queries=n)
    if live_bands:
        named["live_bands"] = 1
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, n * q_rows * dim_tiles, grid),
        fp.cb_descriptor(1, ttnn.bfloat16, TILE_BYTES, n * q_rows, grid),
        fp.cb_descriptor(2, ttnn.bfloat16, TILE_BYTES, 2 * dim_tiles, grid),
        fp.cb_descriptor(3, ttnn.bfloat16, TILE_BYTES, n * q_rows, grid),
        fp.cb_descriptor(4, ttnn.bfloat16, 320, 1, grid),
        fp.cb_descriptor(5, ttnn.bfloat16, 128, 1, grid),
        fp.cb_descriptor(16, ttnn.bfloat16, TILE_BYTES, 2, grid),
    ]
    if live_bands:
        cbs.append(fp.cb_descriptor(6, ttnn.uint32, 64, 1, grid))
    reader_ct = [
        *fp.accessor_args(lengths[0]),
        *fp.accessor_args(queries[0]),
        *fp.accessor_args(weights[0]),
        *fp.accessor_args(keys),
    ]
    writer_ct = [*fp.accessor_args(lengths[0]), *fp.accessor_args(scores)]

    def reader_args(index):
        args = [keys.buffer_address(), index]
        for query, weight, length in zip(queries, weights, lengths):
            args.extend((query.buffer_address(), weight.buffer_address(), length.buffer_address()))
        return args

    reader = fp.reader_kernel(
        str(KERNEL_DIR / ("reader_rows_live.cpp" if live_bands else "reader_rows.cpp")),
        grid,
        reader_ct,
        [(w.core, reader_args(index)) for index, w in enumerate(work)],
        named=named,
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / ("writer_rows_live.cpp" if live_bands else "writer_rows.cpp")),
        grid,
        writer_ct,
        [
            (w.core, [scores.buffer_address(), index, *[length.buffer_address() for length in lengths]])
            for index, w in enumerate(work)
        ],
        named=named,
    )
    batch4 = os.environ.get("QWEN38_DS41_INDEX_BATCH4", "0") == "1"
    if batch4:
        named["live_bands"] = int(bool(live_bands))
    compute = fp.compute_kernel(
        str(
            KERNEL_DIR
            / ("compute_rows_batch4.cpp" if batch4 else ("compute_rows_live.cpp" if live_bands else "compute_rows.cpp"))
        ),
        grid,
        [],
        [(w.core, [(bands - index + len(work) - 1) // len(work)]) for index, w in enumerate(work)],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4 if precise else ttnn.MathFidelity.HiFi2,
        fp32_dest=precise,
    )
    fp.run_program(
        [*queries, *weights, *lengths, keys, scores],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_index_scores_rows",
            "rows",
            n,
            reads=(keys, *queries, *weights),
            writes=(scores,),
            cores=len(work),
            outputs=(),
        ),
    )
