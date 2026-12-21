# SPDX-License-Identifier: Apache-2.0
"""Row and head axes swapped in one data-movement program.

Rows into heads ([1,1,R,H*D] to [1,R,H,D]) and heads back into output groups ([1,R,H,D] to G tensors [1,1,R,H/G*D])
are the same move on tiles: output tile (a, j) takes, in each row i, row a of input tile (i, j). The composed route is
to_layout, reshape, to_layout (and a transpose and slices on the way back), three to six programs on the whole grid.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def _swap(value, inner, outer, group, outputs, tiles_wide):
    mesh = value.device()
    units = outer * tiles_wide
    work = fp.split_work(units, mesh)
    cores = fp.core_rectangle(work, mesh)
    second = outputs[-1]
    named = [("tiles_wide", tiles_wide), ("inner", inner), ("group", group)]
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, 2048, 1, cores), fp.cb_descriptor(1, ttnn.bfloat16, inner * 128, 1, cores)]
    reader = fp.reader_kernel(
        str(ROOT / "swap.cpp"),
        cores,
        [*fp.accessor_args(value), *fp.accessor_args(outputs[0])],
        [
            (w.core, [value.buffer_address(), outputs[0].buffer_address(), second.buffer_address(), w.start, w.count])
            for w in work
        ],
        named=named,
    )
    fp.run_program(
        [value, *outputs],
        fp.program_descriptor([reader], cbs=cbs),
        meta=fp.program_meta("ds41_row_heads", "swap", inner, reads=(value,), writes=outputs, cores=len(work)),
    )
    topology = value.tensor_topology()
    for output in outputs:
        output.update_tensor_topology(topology)


def rows_to_heads(value, heads, head_dim):
    """[1,1,R,H*D] to [1,R,H,D], BF16 TILE in DRAM."""
    shape = tuple(value.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != heads * head_dim or head_dim % 32:
        raise ValueError("Rows into heads needs [1,1,R,H*D] with a tile-aligned D")
    rows = shape[2]
    if not 1 <= rows <= 32 or not 1 <= heads <= 32:
        raise ValueError("Rows into heads fits rows and heads in one tile")
    output = fp.allocate((1, rows, heads, head_dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, value.device())
    _swap(value, heads, rows, rows, [output], head_dim // 32)
    return output


def heads_to_groups(value, groups):
    """[1,R,H,D] to G tensors [1,1,R,H/G*D], BF16 TILE in DRAM."""
    shape = tuple(value.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[-1] % 32 or shape[2] % groups or groups not in (1, 2):
        raise ValueError("Heads into groups needs [1,R,H,D] with a tile-aligned D and at most two groups")
    rows, heads, dim = shape[1], shape[2], shape[3]
    if not 1 <= rows <= 32 or not 1 <= heads <= 32:
        raise ValueError("Heads into groups fits rows and heads in one tile")
    each = heads // groups
    outputs = [fp.allocate((1, 1, rows, each * dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, value.device()) for _ in range(groups)]
    _swap(value, rows, heads, each, outputs, dim // 32)
    return outputs
