# SPDX-License-Identifier: Apache-2.0
"""Format-preserving attention matmul alternatives."""


def own_qk(q, slab, *, rows, kernel, matmul_kwargs, enabled=False, baseline_matmul=None):
    """Use the matmul reader's transpose for supported owned decode slabs."""
    import ttnn

    use_reader_transpose = (
        enabled
        and rows in (5, 9)
        and tuple(q.shape) == (1, rows, 16, 512)
        and tuple(slab.shape) == (1, rows, 512, 512)
        and q.dtype == ttnn.bfloat16
        and slab.dtype == ttnn.bfloat16
        and q.layout == ttnn.TILE_LAYOUT
        and slab.layout == ttnn.TILE_LAYOUT
        and q.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        and slab.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    )
    if use_reader_transpose:
        # Square tiles and matching batches retain the baseline auto-config.
        return ttnn.matmul(
            q,
            slab,
            transpose_b=True,
            dtype=ttnn.float32,
            compute_kernel_config=kernel,
            **matmul_kwargs,
        )
    return (baseline_matmul or ttnn.matmul)(
        q,
        ttnn.transpose(slab, -1, -2),
        dtype=ttnn.float32,
        compute_kernel_config=kernel,
        **matmul_kwargs,
    )
