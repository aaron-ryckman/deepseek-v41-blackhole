# SPDX-License-Identifier: Apache-2.0
"""Width-parallel FP32 exponentiation with the original denominator fold order."""

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp, gr_read
from . import ROOT, PAGE


def width_sharded_softmax(scores, sink, *, split, shards=4, duplicate_max=False):
    rows, heads, columns = tuple(scores.shape)[1:]
    mesh = scores.device()
    head_tiles, width_tiles = (heads + 31) // 32, columns // 32
    # Width160 has only five tiles. Record the effective cap in the descriptor;
    # never schedule an empty shard. The proven WS4 path keeps its old guard.
    if shards == 8:
        shards = min(shards, width_tiles)
    if duplicate_max:
        from .duplicate import duplicate_max_softmax

        return duplicate_max_softmax(scores, sink, split=split, shards=shards)
    grid = mesh.compute_with_storage_grid_size()
    units = rows * head_tiles
    if width_tiles < shards or units * shards > grid.x * grid.y:
        return None
    widths = (columns,) if split is None else (split, columns - split)
    parts = tuple(fp.allocate((1, rows, heads, w), ttnn.float32, ttnn.TILE_LAYOUT, mesh) for w in widths)
    denominator = fp.allocate((1, rows, heads, 1), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(units * shards, mesh)
    cores = fp.core_rectangle(work, mesh)
    noc = gr_read.noc_map(mesh)
    named = dict(
        width_tiles=width_tiles,
        head_tiles=head_tiles,
        first_tiles=widths[0] // 32,
        split=int(split is not None),
        shards=shards,
    )
    chunk = (width_tiles + shards - 1) // shards
    # Identical allocations on every worker keep remote CB addresses symmetric.
    cbs = [
        fp.cb_descriptor(i, ttnn.float32, PAGE, n, cores)
        for i, n in (
            (0, chunk),
            (1, 1),
            (2, 1),
            (3, chunk),
            (4, 1),
            (5, 1),
            (6, shards),
            (7, 1),
            (8, width_tiles),
        )
    ]
    readers, writers, computes = [], [], []
    for index, w in enumerate(work):
        unit, shard = divmod(index, shards)
        start = shard * width_tiles // shards
        count = (shard + 1) * width_tiles // shards - start
        peers = [noc[(work[unit * shards + j].core.x, work[unit * shards + j].core.y)] for j in range(shards)]
        readers.append(
            (
                w.core,
                [
                    unit,
                    start,
                    count,
                    shard,
                    scores.buffer_address(),
                    sink.buffer_address(),
                ],
            )
        )
        writers.append(
            (
                w.core,
                [
                    unit,
                    start,
                    count,
                    shard,
                    parts[0].buffer_address(),
                    parts[-1].buffer_address(),
                    denominator.buffer_address(),
                    *[v for xy in peers for v in xy],
                ],
            )
        )
        computes.append((w.core, [count, shard]))
    reader = fp.reader_kernel(
        str(ROOT / "width_reader.cpp"),
        cores,
        [*fp.accessor_args(scores), *fp.accessor_args(sink)],
        readers,
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "width_writer.cpp"),
        cores,
        [
            *fp.accessor_args(parts[0]),
            *fp.accessor_args(parts[-1]),
            *fp.accessor_args(denominator),
        ],
        writers,
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "width_compute.cpp"),
        cores,
        [],
        computes,
        named=named,
        fp32_dest=True,
        approx=False,
        unpack_to_dest_fp32=tuple(range(9)),
    )
    fp.run_program(
        [scores, sink, *parts, denominator],
        fp.program_descriptor(
            [reader, writer, compute],
            cbs=cbs,
            semaphores=[fp.semaphore_descriptor(i, cores) for i in range(3)],
        ),
        meta=fp.program_meta(
            "ds41_attention_softmax",
            f"width_shards{shards}",
            rows,
            reads=(scores,),
            partial=((sink, units * PAGE),),
            writes=(*parts, denominator),
            cores=len(work),
            outputs=tuple((t, scores) for t in (*parts, denominator)),
        ),
    )
    return parts, denominator
