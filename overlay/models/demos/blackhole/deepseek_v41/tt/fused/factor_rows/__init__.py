# SPDX-License-Identifier: Apache-2.0
"""One launch writes each factor row into the page the score program reads.

The linear already produces every row. Copying them out was one launch a row.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


# The program cache locks the runtime-arg count on the first launch. A 9-row decode plan
# runs before the 32-row prompt, so every launch passes one address slot per possible row.
SLOTS = 32


def scatter_factor_rows(packed, outputs):
    """``packed`` is [1,1,R,W] BF16 TILE. ``outputs[r]`` is [1,1,1,W], and receives row r at row 0 of its tile."""
    outputs = list(outputs)
    n = len(outputs)
    shape = tuple(packed.shape)
    if packed.dtype != ttnn.bfloat16 or packed.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Factor rows are BF16 TILE")
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[2] != n or not 1 <= n <= 32:
        raise ValueError("Factor rows need [1,1,R,W] with one output page a row, R from 1 to 32")
    padded = tuple(getattr(packed, "padded_shape", shape))
    if padded[2] != 32 or padded[3] % 32:
        raise ValueError("Factor rows are one tile tall and a whole number of tiles wide")
    tiles_wide = padded[3] // 32
    for output in outputs:
        if output.dtype != ttnn.bfloat16 or output.layout != ttnn.TILE_LAYOUT:
            raise ValueError("A factor page is BF16 TILE")
        out_shape = tuple(output.shape)
        out_padded = tuple(getattr(output, "padded_shape", out_shape))
        if out_shape[:3] != (1, 1, 1) or out_shape[3] != shape[3] or out_padded[3] != padded[3]:
            raise ValueError("A factor page is [1,1,1,W] with the packed width")
    mesh = packed.device()
    work = fp.split_work(1, mesh)
    cores = fp.core_rectangle(work, mesh)
    addresses = [item.buffer_address() for item in outputs]
    addresses.extend([0] * (SLOTS - n))
    reader = fp.reader_kernel(
        str(ROOT / "scatter.cpp"),
        cores,
        [*fp.accessor_args(packed), *fp.accessor_args(outputs[0])],
        [(
            work[0].core,
            [packed.buffer_address(), n, tiles_wide, *addresses],
        )],
    )
    fp.run_program(
        [packed, *outputs],
        fp.program_descriptor(
            [reader],
            cbs=[
                fp.cb_descriptor(0, ttnn.bfloat16, 2048, 1, cores),
                fp.cb_descriptor(1, ttnn.bfloat16, 256, 1, cores),
            ],
        ),
        meta=fp.program_meta(
            "ds41_factor_rows", "scatter", n, reads=(packed,), writes=tuple(outputs), cores=1
        ),
    )
