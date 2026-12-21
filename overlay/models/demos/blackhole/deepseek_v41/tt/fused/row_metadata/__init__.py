# SPDX-License-Identifier: Apache-2.0
"""Bit-copy row metadata: exact phase gather and compressed-pair handoff."""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def _check(tensor, layout):
    if tensor.dtype != ttnn.float32 or tensor.layout != layout or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        raise ValueError("Row metadata requires interleaved DRAM FP32 tensors")


def _launch(name, sources, targets, *, units, named, runtime, page, pages):
    mesh = sources[0].device()
    grid = mesh.compute_with_storage_grid_size()
    work = fp.split_work(units, mesh, cores=min(units, grid.x * grid.y))
    cores = fp.core_rectangle(work, mesh)
    base, extra = divmod(units, len(work))
    named = [*named, ("grid_y", grid.y), ("base", base), ("extra", extra)]
    kernel = fp.reader_kernel(
        str(ROOT / (name + ".cpp")),
        cores,
        [*fp.accessor_args(sources[0]), *fp.accessor_args(targets[0])],
        [],
        named=named,
    )
    kernel.common_runtime_args = [
        *runtime,
        *(int(t.buffer_address()) for t in sources),
        *(int(t.buffer_address()) for t in targets),
    ]
    fp.run_program(
        [*sources, *targets],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.float32, page, pages, cores)]),
        meta=fp.program_meta(
            "ds41_" + name, "rows", units, reads=tuple(sources), writes=tuple(targets), cores=len(work)
        ),
    )


def gather_phases(banks, outputs, offset, *, pair=None):
    """Copy 256-byte FP32 rows; pair rows select the even predecessor."""
    if not outputs:
        raise ValueError("Phase gather needs outputs")
    sources, targets, mask = [], [], 0
    rows = next(iter(outputs.values())).shape[2]
    for kind, output in outputs.items():
        sources.append(banks[kind])
        targets.append(output)
    if pair is not None:
        mask = 1 << len(targets)
        sources.append(banks[True])
        targets.append(pair)
    for source, target in zip(sources, targets):
        _check(source, ttnn.ROW_MAJOR_LAYOUT)
        _check(target, ttnn.ROW_MAJOR_LAYOUT)
        if tuple(source.shape)[:2] != (1, 1) or source.shape[-1] != 64 or tuple(target.shape) != (1, 1, rows, 64):
            raise ValueError("Phase gather needs [1,1,R,64] row-major inputs")
        if offset < 0 or offset + rows > source.shape[2] or not 1 <= rows <= 64:
            raise ValueError("Phase gather offset/rows exceed the cache")
    _launch(
        "phase_gather",
        sources,
        targets,
        units=rows * len(targets),
        named=[("rows", rows), ("pairs", len(targets)), ("pair_mask", mask)],
        runtime=[offset],
        page=256,
        pages=1,
    )


def copy_carry(sources, targets, row):
    """One selected logical FP32 row becomes target row zero; all other rows zero."""
    if not sources or len(sources) != len(targets):
        raise ValueError("Carry copy needs matching nonempty source/target lists")
    width = sources[0].shape[-1]
    for source, target in zip(sources, targets):
        _check(source, ttnn.TILE_LAYOUT)
        _check(target, ttnn.TILE_LAYOUT)
        if (
            tuple(source.shape)[:2] != (1, 1)
            or tuple(target.shape)[:2] != (1, 1)
            or source.shape[-1] != width
            or target.shape[-1] != width
            or width % 32
            or not 1 <= source.shape[2] <= 32
            or not 1 <= target.shape[2] <= 32
            or not 0 <= row < source.shape[2]
        ):
            raise ValueError("Carry copy requires a single tile row, aligned width, and a valid carry row")
    _launch(
        "carry_copy",
        sources,
        targets,
        units=len(sources) * (width // 32),
        named=[("pairs", len(sources)), ("wide", width // 32)],
        runtime=[row],
        page=4096,
        pages=2,
    )
