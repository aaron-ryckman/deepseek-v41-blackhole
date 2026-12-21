# SPDX-License-Identifier: Apache-2.0
"""Direct per-row gather publication into the existing narrow attention buffers.

Reader and tilizer are exactly the legacy slab gather's. Only the writer changes:
slab tiles go straight to [1,R,512,D], the row's own id mask to its 512 columns,
and the ring mask is copied without arithmetic. Half gathers use row_start.
"""

import os

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ..kernel_variants import kernel_variants_enabled

from . import KERNEL_DIR, TILE_BYTES, _ready


def select_row_narrow(ids, kv_cache, slab, mask, valid, *, row_start=0, cores=16):
    """Write len(ids) rows at row_start; rewrite every addressed value and mask tile.

    Persistent outputs and inputs must belong to the same replicated mesh, as in
    RowPlan. Supports the legacy writer's live head range (one 16-row face).
    Other plan modes keep the original gather and publication path.
    """
    ids = list(ids)
    n = len(ids)
    shape, mask_shape, valid_shape = tuple(slab.shape), tuple(mask.shape), tuple(valid.shape)
    if len(shape) != 4 or len(mask_shape) != 4 or len(valid_shape) != 4:
        raise ValueError("Narrow gather requires four-dimensional tensors")
    total, height, width = shape[1:]
    heads, ring = valid_shape[-2:]
    if (
        not 1 <= n <= 32
        or not 1 <= total <= 32
        or not isinstance(row_start, int)
        or row_start < 0
        or row_start + n > total
        or shape[0] != 1
        or height != 512
        or width % 32
        or width < 32
        or not 1 <= heads <= 16
        or ring < 32
        or ring % 32
        or valid_shape != (1, total, heads, ring)
        or mask_shape != (1, total, heads, ring + 512)
    ):
        raise ValueError("Narrow gather requires [1,R,512,D], [1,R,H,ring+512] and a matching ring mask")
    _ready(kv_cache, "KV cache", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    if tuple(kv_cache.shape)[:2] != (1, 1) or tuple(kv_cache.shape)[-1] != width:
        raise ValueError("Narrow gather KV width must match the slab")
    for label, tensor in (("slab", slab), ("mask", mask), ("ring mask", valid)):
        _ready(tensor, label, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if tensor.is_sharded() or tuple(tensor.padded_shape)[-2:] != (
            (tensor.shape[-2] + 31) // 32 * 32,
            tensor.shape[-1],
        ):
            raise ValueError("Narrow gather outputs and ring mask must be standard interleaved tiles")
    for page in ids:
        _ready(page, "ids", ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        if tuple(page.shape) != (1, 1, 1, 512):
            raise ValueError("Narrow gather requires one 512-id page per row")
    capacity, cols, bands = int(kv_cache.shape[-2]), width // 32, n * 16
    mesh = slab.device()
    # Experimental grid override; zero/unset preserves the caller's grid.
    selected_cores = int(os.environ.get("QWEN38_DS41_SELECT_CORES", "0")) if kernel_variants_enabled() else 0
    if selected_cores:
        if not 1 <= selected_cores <= 110:
            raise ValueError("Selection core override must be between 1 and 110")
        device_grid = mesh.compute_with_storage_grid_size()
        cores = min(selected_cores, device_grid.x * device_grid.y)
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
        named=dict(capacity=capacity, cols=cols, segment_bands=16),
    )
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "select_compute.cpp"),
        grid,
        [],
        [(w.core, [w.count]) for w in work],
        named=dict(cols=cols),
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "select_narrow_writer.cpp"),
        grid,
        [*fp.accessor_args(ids[0]), *fp.accessor_args(slab), *fp.accessor_args(mask), *fp.accessor_args(valid)],
        [
            (
                w.core,
                [slab.buffer_address(), mask.buffer_address(), valid.buffer_address(), w.start, w.count, *addresses],
            )
            for w in work
        ],
        named=dict(
            capacity=capacity,
            cols=cols,
            segment_bands=16,
            # GenericOp does not hash per-core runtime-arg lengths. Key the
            # variable id-address list so prompt halves cannot reuse decode RTAs.
            row_count=n,
            row_start=row_start,
            ring_tiles=ring // 32,
            mask_tiles=(ring + 512) // 32,
        ),
    )
    # Reader and writer each reload an id page on every core that owns its bands.
    id_reads = 2 * sum((w.start + w.count - 1) // 16 - w.start // 16 + 1 for w in work)
    fp.run_program(
        [*ids, kv_cache, valid, slab, mask],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_compressed_select_narrow",
            "direct_half" if n < total else "direct_rows",
            n,
            partial=(
                (ids[0], id_reads * TILE_BYTES),
                (kv_cache, n * 512 * width * 2),  # All-valid gather bound; closed ids read no KV bytes.
                (valid, n * (ring // 32) * TILE_BYTES),
                (slab, n * 512 * width * 2),
                (mask, n * ((ring + 512) // 32) * TILE_BYTES),
            ),
            cores=len(work),
            outputs=(),
        ),
    )
