# SPDX-License-Identifier: Apache-2.0
"""Row-level programs for the compressed KV and index-key caches.

``append_rows`` writes one latent row and one key row at a slot read from a tensor,
so one captured trace serves every position. ``select_rows`` copies chosen rows from
the row-major KV cache into the tiled buffer attention reads, plus its row mask.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
TILE_BYTES = 2048


def _ready(tensor, label, dtype, layout):
    if tensor.dtype != dtype or tensor.layout != layout:
        raise ValueError(f"{label} has the wrong dtype or layout")


def append_rows(latent, key, kv_cache, key_cache, slot, *, slot_index):
    """Write row ``slot[slot_index]`` of both caches. A negative or out-of-range slot writes nothing."""
    width, key_width, capacity = tuple(latent.shape)[-1], tuple(key.shape)[-1], tuple(kv_cache.shape)[-2]
    _ready(latent, "latent", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(key, "key", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(kv_cache, "KV cache", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    _ready(key_cache, "key cache", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    if width % 32 or key_width % 32 or capacity != tuple(key_cache.shape)[-2] or capacity % 32:
        raise ValueError("Compressed caches require tile-aligned widths and one capacity")
    mesh = latent.device()
    work = fp.split_work(1, mesh, cores=1)
    cores = fp.core_rectangle(work, mesh)
    kv_tiles, key_tiles = width // 32, key_width // 32
    scratch = 64 + (kv_tiles + 3 * key_tiles) * TILE_BYTES + kv_tiles * 64
    named = dict(slot_index=slot_index, kv_tiles=kv_tiles, key_tiles=key_tiles, capacity=capacity)
    kernel = fp.reader_kernel(
        str(KERNEL_DIR / "append.cpp"),
        cores,
        [
            *fp.accessor_args(slot),
            *fp.accessor_args(latent),
            *fp.accessor_args(key),
            *fp.accessor_args(kv_cache),
            *fp.accessor_args(key_cache),
        ],
        [
            (
                work[0].core,
                [
                    slot.buffer_address(),
                    latent.buffer_address(),
                    key.buffer_address(),
                    kv_cache.buffer_address(),
                    key_cache.buffer_address(),
                ],
            )
        ],
        named=named,
    )
    fp.run_program(
        [slot, latent, key, kv_cache, key_cache],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.bfloat16, scratch, 1, cores)]),
        meta=fp.program_meta(
            "ds41_compressed_append", "one_core", 1, reads=(latent, key), writes=(key_cache,), cores=1, outputs=()
        ),
    )


def write_ring_row(row, ring, slot, *, slot_index):
    """Write row zero of ``row`` to row ``slot[slot_index]`` of a tiled ring in one program."""
    width = tuple(row.shape)[-1]
    _ready(row, "ring row", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(ring, "ring", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    if width % 32 or width != tuple(ring.shape)[-1]:
        raise ValueError("Ring row must match the ring's tile-aligned width")
    mesh = row.device()
    work = fp.split_work(1, mesh, cores=1)
    cores = fp.core_rectangle(work, mesh)
    tiles = width // 32
    kernel = fp.reader_kernel(
        str(KERNEL_DIR / "ring_write.cpp"),
        cores,
        [*fp.accessor_args(slot), *fp.accessor_args(row), *fp.accessor_args(ring)],
        [(work[0].core, [slot.buffer_address(), row.buffer_address(), ring.buffer_address()])],
        named=dict(slot_index=slot_index, tiles=tiles),
    )
    fp.run_program(
        [slot, row, ring],
        fp.program_descriptor(
            [kernel], cbs=[fp.cb_descriptor(0, ttnn.bfloat16, 64 + 2 * tiles * TILE_BYTES, 1, cores)]
        ),
        meta=fp.program_meta("ds41_ring_write", "one_core", 1, reads=(row,), writes=(ring,), cores=1),
    )


def append_row_band(latent, key, kv_cache, key_cache, slots, *, rows, slot_index):
    """``append_rows`` for R rows of joint tensors; row j's slot is word ``slot_index`` of page j."""
    width, key_width, capacity = tuple(latent.shape)[-1], tuple(key.shape)[-1], tuple(kv_cache.shape)[-2]
    _ready(latent, "latent", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(key, "key", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(kv_cache, "KV cache", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    _ready(key_cache, "key cache", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    mesh = latent.device()
    work = fp.split_work(1, mesh, cores=1)
    cores = fp.core_rectangle(work, mesh)
    kv_tiles, key_tiles = width // 32, key_width // 32
    scratch = 64 * rows + (kv_tiles + 2 * key_tiles) * TILE_BYTES + kv_tiles * 64
    named = dict(slot_index=slot_index, kv_tiles=kv_tiles, key_tiles=key_tiles, capacity=capacity, rows=rows)
    kernel = fp.reader_kernel(
        str(KERNEL_DIR / "append_band.cpp"),
        cores,
        [
            *fp.accessor_args(slots),
            *fp.accessor_args(latent),
            *fp.accessor_args(key),
            *fp.accessor_args(kv_cache),
            *fp.accessor_args(key_cache),
        ],
        [
            (
                work[0].core,
                [
                    slots.buffer_address(),
                    latent.buffer_address(),
                    key.buffer_address(),
                    kv_cache.buffer_address(),
                    key_cache.buffer_address(),
                ],
            )
        ],
        named=named,
    )
    fp.run_program(
        [slots, latent, key, kv_cache, key_cache],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.bfloat16, scratch, 1, cores)]),
        meta=fp.program_meta(
            "ds41_compressed_append_rows", "one_core", rows, reads=(latent, key), writes=(key_cache,), cores=1, outputs=()
        ),
    )


def select_rows(ids, kv_cache, rows, mask, *, cores=16):
    """Fill ``rows`` and ``mask`` from uint32 row-major ids; ids at or past capacity stay masked."""
    _ready(ids, "ids", ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    _ready(kv_cache, "KV cache", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    _ready(rows, "selected rows", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(mask, "selection mask", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    count, width, capacity = tuple(rows.shape)[-2], tuple(rows.shape)[-1], tuple(kv_cache.shape)[-2]
    if count % 32 or width % 32 or tuple(ids.shape)[-1] != count or tuple(mask.shape)[-1] != count:
        raise ValueError("Selection geometry must be tile aligned")
    mesh = rows.device()
    bands, cols = count // 32, width // 32
    work = fp.split_work(bands, mesh, cores=min(cores, bands))
    grid = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, cols, grid),
        fp.cb_descriptor(1, ttnn.bfloat16, TILE_BYTES, 1, grid),
        fp.cb_descriptor(2, ttnn.bfloat16, 2 * TILE_BYTES, 1, grid),
        fp.cb_descriptor(16, ttnn.bfloat16, TILE_BYTES, cols, grid),
    ]
    named = dict(capacity=capacity, cols=cols, bands=bands)
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "select_reader.cpp"),
        grid,
        [*fp.accessor_args(ids), *fp.accessor_args(kv_cache)],
        [(w.core, [ids.buffer_address(), kv_cache.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "select_compute.cpp"), grid, [], runtime_args=[(w.core, [w.count]) for w in work], named=named
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "select_writer.cpp"),
        grid,
        [*fp.accessor_args(ids), *fp.accessor_args(rows), *fp.accessor_args(mask)],
        [
            (
                w.core,
                [ids.buffer_address(), rows.buffer_address(), mask.buffer_address(), w.start, w.count, int(i == 0)],
            )
            for i, w in enumerate(work)
        ],
        named=named,
    )
    fp.run_program(
        [ids, kv_cache, rows, mask],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_compressed_select",
            "rows_tilize",
            1,
            reads=(ids,),
            writes=(rows, mask),
            cores=len(work),
            outputs=(),
        ),
    )


def select_row_slab(ids, kv_cache, slab, mask, *, cores=16):
    """Gather every verify row's ids into ``slab`` and write the block-diagonal mask.

    ``ids`` is one uint32 row-major page per verify row, the same page ``select_rows`` reads.
    ``slab`` stacks those rows on the height axis. ``mask`` is ``[1, R, heads, R*512]`` with the
    heads in one tile. Width tile ``b`` is open on verify row ``b / 16`` and closed on the others,
    so a row sees only its own picks. Ids at or past capacity stay closed on their own row too.
    """
    ids = list(ids)
    n = len(ids)
    if n < 1 or n > 32:
        raise ValueError("Row slab select takes 1 to 32 id pages")
    _ready(ids[0], "ids", ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    _ready(kv_cache, "KV cache", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    _ready(slab, "selected rows", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _ready(mask, "selection mask", ttnn.bfloat16, ttnn.TILE_LAYOUT)
    segment = tuple(ids[0].shape)[-1]
    height, width, capacity = tuple(slab.shape)[-2], tuple(slab.shape)[-1], tuple(kv_cache.shape)[-2]
    heads = tuple(mask.shape)[-2]
    if (
        segment != 512
        or width % 32
        or height != n * segment
        or tuple(mask.shape)[1] != n
        or tuple(mask.shape)[-1] != height
        or heads > 32
    ):
        raise ValueError("Row slab selection geometry must be one 512-wide segment a row, heads in one tile")
    for page in ids:
        if page.dtype != ttnn.uint32 or page.layout != ttnn.ROW_MAJOR_LAYOUT or tuple(page.shape)[-1] != segment:
            raise ValueError("Row slab ids must be one uint32 page each")
    mesh = slab.device()
    segment_bands = segment // 32
    bands, cols = n * segment_bands, width // 32
    head_tiles = (heads + 31) // 32
    width_tiles = height // 32
    work = fp.split_work(bands, mesh, cores=min(cores, bands))
    grid = fp.core_rectangle(work, mesh)
    addresses = [page.buffer_address() for page in ids]
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, cols, grid),
        fp.cb_descriptor(1, ttnn.bfloat16, TILE_BYTES, 1, grid),
        fp.cb_descriptor(2, ttnn.bfloat16, 3 * TILE_BYTES, 1, grid),
        fp.cb_descriptor(16, ttnn.bfloat16, TILE_BYTES, cols, grid),
    ]
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "select_slab_reader.cpp"),
        grid,
        [*fp.accessor_args(ids[0]), *fp.accessor_args(kv_cache)],
        [(w.core, [kv_cache.buffer_address(), w.start, w.count, *addresses]) for w in work],
        named=dict(capacity=capacity, cols=cols, segment_bands=segment_bands),
    )
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "select_compute.cpp"),
        grid,
        [],
        runtime_args=[(w.core, [w.count]) for w in work],
        named=dict(cols=cols),
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "select_slab_writer.cpp"),
        grid,
        [*fp.accessor_args(ids[0]), *fp.accessor_args(slab), *fp.accessor_args(mask)],
        [(w.core, [slab.buffer_address(), mask.buffer_address(), w.start, w.count, *addresses]) for w in work],
        named=dict(
            capacity=capacity,
            cols=cols,
            segment_bands=segment_bands,
            row_count=n,
            head_tiles=head_tiles,
            width_tiles=width_tiles,
        ),
    )
    fp.run_program(
        [*ids, kv_cache, slab, mask],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_compressed_select_slab",
            "rows_tilize",
            n,
            reads=tuple(ids),
            writes=(slab, mask),
            cores=len(work),
            outputs=(),
        ),
    )
