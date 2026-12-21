# SPDX-License-Identifier: Apache-2.0
"""One launch writes each query band into the page the score program reads.

The linear, the head swap and RoPE already cover every row. Copying the bands out was one launch a row.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


# The program cache locks the runtime-arg count on the first launch. A 9-row decode plan
# runs before the 32-row prompt, so every launch passes one address slot per possible row.
SLOTS = 32


def scatter_query_rows(packed, outputs):
    """``packed`` is [1,R,H,D] BF16 TILE. ``outputs[r]`` is [1,1,H,D] and receives band r."""
    outputs = list(outputs)
    n = len(outputs)
    shape = tuple(packed.shape)
    if packed.dtype != ttnn.bfloat16 or packed.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Query rows are BF16 TILE")
    if len(shape) != 4 or shape[0] != 1 or shape[1] != n or not 1 <= n <= 32:
        raise ValueError("Query rows need [1,R,H,D] with one output page a row, R from 1 to 32")
    padded = tuple(getattr(packed, "padded_shape", shape))
    if padded[1] != n or padded[2] % 32 or padded[3] % 32:
        raise ValueError("Query rows keep the batch unpadded and a whole number of tiles")
    tiles_per_row = (padded[2] // 32) * (padded[3] // 32)
    for output in outputs:
        if output.dtype != ttnn.bfloat16 or output.layout != ttnn.TILE_LAYOUT:
            raise ValueError("A query page is BF16 TILE")
        out_shape = tuple(output.shape)
        out_padded = tuple(getattr(output, "padded_shape", out_shape))
        if out_shape != (1, 1, shape[2], shape[3]) or out_padded[2:] != padded[2:]:
            raise ValueError("A query page is [1,1,H,D] with the packed head shape")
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
            [packed.buffer_address(), n, tiles_per_row, *addresses],
        )],
    )
    fp.run_program(
        [packed, *outputs],
        fp.program_descriptor(
            [reader],
            cbs=[fp.cb_descriptor(0, ttnn.bfloat16, 2048, 1, cores)],
        ),
        meta=fp.program_meta(
            "ds41_query_rows", "scatter", n, reads=(packed,), writes=tuple(outputs), cores=1
        ),
    )
