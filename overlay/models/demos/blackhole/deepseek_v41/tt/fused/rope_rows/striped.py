# SPDX-License-Identifier: Apache-2.0
"""Split independent rotary rows while retaining the original SFPU kernel."""

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from . import ROOT


def striped_rope(value, phases, *, inverse, shared, requested=4, coalesced=False):
    _, bands, height, width = tuple(value.shape)
    batched = bands > 1
    count = tuple(phases.shape)[2] if shared else (bands if batched else height)
    mesh = value.device()
    grid = mesh.compute_with_storage_grid_size()
    if requested == 4:
        # Preserve the proven path, including one stripe per unbatched row and
        # its existing fallback for shapes that do not fit the worker grid.
        stripes = min(4, height) if batched else height
    else:
        stripes = min(requested, height, (grid.x * grid.y) // (2 * bands))
        if stripes < 1:
            return None
    if 2 * bands * stripes > grid.x * grid.y:
        return None
    work = fp.split_work(2 * bands * stripes, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = dict(
        batched=int(batched),
        shared=int(shared),
        rows=count,
        height=height,
        inverse=int(inverse),
        tiles_wide=width // 32,
    )
    cbs = [
        fp.cb_descriptor(i, dtype, page, pages, cores)
        for i, dtype, page, pages in (
            (0, ttnn.float32, 4096, 2),
            (1, ttnn.float32, 4096, 1),
            (2, ttnn.bfloat16, 2048, 1),
            (3, ttnn.float32, count * 256, 1),
            (4, ttnn.bfloat16, 2048, 1),
        )
    ]
    readers, writers = [], []
    for i, w in enumerate(work):
        tile, stripe = divmod(i, stripes)
        lo, hi = stripe * height // stripes, (stripe + 1) * height // stripes
        readers.append((w.core, [value.buffer_address(), phases.buffer_address(), tile, lo, hi]))
        writers.append((w.core, [value.buffer_address(), tile, lo, hi]))
    reader_source = "coalesced_reader.cpp" if coalesced else "stripe_reader.cpp"
    writer_source = "coalesced_writer.cpp" if coalesced else "stripe_writer.cpp"
    reader = fp.reader_kernel(
        str(ROOT / reader_source),
        cores,
        [*fp.accessor_args(value), *fp.accessor_args(phases)],
        readers,
        named=named,
    )
    writer = fp.writer_kernel(str(ROOT / writer_source), cores, fp.accessor_args(value), writers, named=named)
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [],
        [(w.core, [1]) for w in work],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(0,),
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    fp.run_program(
        [phases, value],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_rope_rows",
            f"row_stripes{requested}" + ("_coalesced" if coalesced else ""),
            count,
            reads=(phases,),
            writes=(value,),
            cores=len(work),
        ),
    )
    return value
