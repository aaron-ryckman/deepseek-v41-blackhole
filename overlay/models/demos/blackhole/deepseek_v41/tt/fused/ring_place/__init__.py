# SPDX-License-Identifier: Apache-2.0
"""The attention ring write in one program, in place.

The row path places new KV rows with ``matmul(select, kv)``, ``cache * keep``, an add and a copy back: four programs
over the whole ring. Here each core owns one cache tile, finds its band's selected slots in ``select`` and copies
those rows from ``kv``. With ``keep`` zero exactly on the selected slots, as every caller builds it, the values are the
same: a selected slot gets its kv row, every other slot keeps its value.
"""

import os
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
PAGE = 2048


def ring_place_enabled():
    return (os.environ.get("DS41_RING_PLACE") or os.environ.get("QWEN38_DS41_RING_PLACE", "")) == "1"


def ring_place_fits(cache, kv, select):
    """True when the one-program write covers these tensors; callers fall back to the four-op form otherwise."""
    tensors = (cache, kv, select)
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT for t in tensors):
        return False
    if any(t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in tensors):
        return False
    c, k, s = (tuple(t.shape) for t in tensors)
    if len(c) != 4 or c[:2] != (1, 1) or k[:2] != (1, 1) or s[:2] != (1, 1):
        return False
    ring, width, rows = c[2], c[3], k[2]
    return ring % 32 == 0 and width % 32 == 0 and k[3] == width and 1 <= rows <= 32 and s == (1, 1, ring, rows)


def ring_place(cache, kv, select):
    """``cache`` [1,1,ring,D] gets row r of ``kv`` [1,1,R,D] at the slot where ``select`` [1,1,ring,R] is nonzero."""
    if not ring_place_fits(cache, kv, select):
        raise ValueError("ring place needs BF16 TILE DRAM cache [1,1,ring,D], kv [1,1,R<=32,D], select [1,1,ring,R]")
    mesh = cache.device()
    ring, width = tuple(cache.shape)[2:]
    rows = tuple(kv.shape)[2]
    units = (ring // 32) * (width // 32)
    grid = mesh.compute_with_storage_grid_size()
    work = fp.split_work(units, mesh, cores=min(units, grid.x * grid.y))
    cores = fp.core_rectangle(work, mesh)
    base, extra = divmod(units, len(work))
    named = [("rows", rows), ("wide", width // 32), ("grid_y", grid.y), ("base", base), ("extra", extra)]
    kernel = fp.reader_kernel(
        str(ROOT / "place.cpp"),
        cores,
        [*fp.accessor_args(cache), *fp.accessor_args(kv), *fp.accessor_args(select)],
        [],
        named=named,
    )
    kernel.common_runtime_args = [int(cache.buffer_address()), int(kv.buffer_address()), int(select.buffer_address())]
    fp.run_program(
        [kv, select, cache],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 3, cores)]),
        meta=fp.program_meta("ds41_ring_place", "tiles", rows, reads=(kv, select), writes=(cache,), cores=len(work)),
    )
    return cache
