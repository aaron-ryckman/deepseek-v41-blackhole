# SPDX-License-Identifier: Apache-2.0
"""Choose independent or multicast key reads from device lengths on every replay."""

from pathlib import Path

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read, program as fp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
TILE_BYTES = 2048


def noc_rectangle(cores, noc):
    coords = {noc[core] for core in cores}
    xs, ys = sorted({c[0] for c in coords}), sorted({c[1] for c in coords})
    if (
        not coords
        or xs != list(range(xs[0], xs[-1] + 1))
        or ys != list(range(ys[0], ys[-1] + 1))
        or len(coords) != len(xs) * len(ys)
    ):
        raise ValueError("Index multicast workers must form one contiguous physical rectangle")
    return xs[0], ys[0], xs[-1], ys[-1]


def query_groups(rows, gx, gy, cores, noc, *, allowed=None):
    """Pack vertical strips first, then remaining factor rectangles, without crossing NoC holes."""
    if rows < 2 or cores < rows:
        raise ValueError("Index multicast needs at least two queries and one complete team")
    free = {(x, y) for x in range(gx) for y in range(gy)}
    if allowed is not None:
        free.intersection_update(allowed)
    shapes = [(1, rows)] + [(rows // height, height) for height in range(rows - 1, 0, -1) if rows % height == 0]
    groups = []
    while (len(groups) + 1) * rows <= cores:
        placed = None
        for width, height in shapes:
            for x in range(gx - width + 1):
                for y in range(gy - height + 1):
                    candidate = [(x + dx, y + dy) for dx in range(width) for dy in range(height)]
                    if not all(core in free for core in candidate):
                        continue
                    try:
                        noc_rectangle(candidate, noc)
                    except ValueError:
                        continue
                    placed = candidate
                    break
                if placed:
                    break
            if placed:
                break
        if placed is None:
            break
        groups.append(placed)
        free.difference_update(placed)
    if not groups:
        raise ValueError("No contiguous NoC query team fits the worker grid")
    return groups


# Key-row cutoffs lie inside the measured QGROUP/flush crossover brackets.
KEY_ROW_CUTOFFS = {(5, 1): 512, (5, 2): 2048, (9, 1): 4096, (9, 2): 2048}
INACTIVE_ROW = 0xFFFFFFFF


def index_scores_rows_selected(
    queries, weights, keys, scores, lengths, *, cores=110, precise=True, compression_ratio=1
):
    """Build one persistent program with independent and multicast worker ownership."""
    queries, weights, lengths = list(queries), list(weights), list(lengths)
    rows = len(queries)
    if (rows, compression_ratio) not in KEY_ROW_CUTOFFS or len(weights) != rows or len(lengths) != rows:
        raise ValueError("Index selection supports matching five/nine-row operands and compression ratios one/two")
    if not precise:
        raise ValueError("Index selection requires precise native math")
    mesh = queries[0].device()
    device_grid = mesh.compute_with_storage_grid_size()
    gx, gy = device_grid.x, device_grid.y
    workers = min(cores, gx * gy)
    if workers < rows:
        raise ValueError("Index selection requires at least one complete query team")
    work = fp.split_work(workers, mesh, cores=workers)
    grid = fp.core_rectangle(work, mesh)
    allowed = {(w.core.x, w.core.y) for w in work}
    noc = gr_read.noc_map(mesh)
    groups = query_groups(rows, gx, gy, workers, noc, allowed=allowed)
    bundles, heads, dim = tuple(queries[0].shape)[-3:]
    q_rows, dim_tiles = bundles * ((heads + 31) // 32), dim // 32
    total, bands = int(keys.shape[-2]), int(keys.shape[-2]) // 32
    qgroup_cores = min(workers // rows, bands)
    multicast_cores = len(groups)
    named = dict(
        cores=qgroup_cores,
        qgroup_cores=qgroup_cores,
        multicast_cores=multicast_cores,
        bands=bands,
        q_rows=q_rows,
        dim_tiles=dim_tiles,
        n_queries=1,
        total_queries=rows,
        live_bands=1,
        cutoff=KEY_ROW_CUTOFFS[rows, compression_ratio],
    )
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, q_rows * dim_tiles, grid),
        fp.cb_descriptor(1, ttnn.bfloat16, TILE_BYTES, q_rows, grid),
        fp.cb_descriptor(2, ttnn.bfloat16, TILE_BYTES, 2 * dim_tiles, grid),
        fp.cb_descriptor(3, ttnn.bfloat16, TILE_BYTES, q_rows, grid),
        fp.cb_descriptor(4, ttnn.bfloat16, 64 * (rows + 4), 1, grid),
        fp.cb_descriptor(5, ttnn.bfloat16, 64 * (rows + 1), 1, grid),
        fp.cb_descriptor(6, ttnn.uint32, 64, 1, grid),
        fp.cb_descriptor(16, ttnn.bfloat16, TILE_BYTES, 2, grid),
    ]
    multicast = {}
    for index, group in enumerate(groups):
        rectangle, sender = noc_rectangle(group, noc), noc[group[0]]
        for row, core in enumerate(group):
            multicast[core] = [index, row, *sender, *rectangle, int(row == 0)]
    operands = [
        value
        for row in range(rows)
        for value in (queries[row].buffer_address(), weights[row].buffer_address(), lengths[row].buffer_address())
    ]
    reader_runtime, writer_runtime, compute_runtime = [], [], []
    for index, worker in enumerate(work):
        qg_row = index // qgroup_cores
        qgroup = [index % qgroup_cores, qg_row if qg_row < rows else INACTIVE_ROW]
        mcast = multicast.get((worker.core.x, worker.core.y), [0, INACTIVE_ROW, 0, 0, 0, 0, 0, 0, 0])
        reader_runtime.append((worker.core, [keys.buffer_address(), *qgroup, *mcast, *operands]))
        writer_runtime.append(
            (
                worker.core,
                [scores.buffer_address(), *qgroup, *mcast[:2], *[length.buffer_address() for length in lengths]],
            )
        )
        compute_runtime.append((worker.core, [0]))
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "reader_rows_selector.cpp"),
        grid,
        [
            *fp.accessor_args(lengths[0]),
            *fp.accessor_args(queries[0]),
            *fp.accessor_args(weights[0]),
            *fp.accessor_args(keys),
        ],
        reader_runtime,
        named=named,
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "writer_rows_selector.cpp"),
        grid,
        [*fp.accessor_args(lengths[0]), *fp.accessor_args(scores)],
        writer_runtime,
        named=named,
    )
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "compute_rows_live.cpp"),
        grid,
        [],
        compute_runtime,
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
    )
    fp.run_program(
        [*queries, *weights, *lengths, keys, scores],
        fp.program_descriptor(
            [reader, writer, compute],
            cbs=cbs,
            semaphores=[fp.semaphore_descriptor(0, grid), fp.semaphore_descriptor(1, grid)],
        ),
        meta=fp.program_meta(
            "ds41_index_scores_rows",
            "selected_query_teams",
            rows,
            reads=(keys, *queries, *weights),
            writes=(scores,),
            cores=workers,
            outputs=(),
        ),
    )
