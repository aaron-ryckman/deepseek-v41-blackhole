"""One-row decode assembly with explicit attention and FFN dependencies."""

import torch

from .hc import HyperConnections


def row_norm_weight(weight, mesh):
    """Norm weight in the row-major form the sharded norm reads."""
    import ttnn

    return ttnn.from_torch(
        weight.bfloat16().reshape(1, 1, -1, 32).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def row_norm(x, weight, *, epsilon, kernel):
    """RMS norm of one row across 16 cores. The interleaved op runs on one core."""
    import ttnn

    width = x.shape[-1]
    shard = ttnn.create_sharded_memory_config(
        (32, width // 16),
        ttnn.CoreGrid(x=8, y=2),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    program = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(8, 2), subblock_w=1, block_h=1, block_w=width // 32 // 16, inplace=False
    )
    return ttnn.to_memory_config(
        ttnn.rms_norm(
            ttnn.to_memory_config(x, shard),
            epsilon=epsilon,
            weight=weight,
            compute_kernel_config=kernel,
            program_config=program,
            memory_config=shard,
        ),
        ttnn.DRAM_MEMORY_CONFIG,
    )


def hc_pre_norm(pre, streams, previous, weight, *, epsilon, kernel):
    """HC pre followed by native RMSNorm, optionally in one program or into the norm's input shards."""
    import os

    from .fidelity import env_on, note_hc_norm_fuse_apply, note_hc_norm_fuse_fallback
    from .format_fusion import hc_input_shard_enabled

    if env_on("QWEN38_DS41_HC_PRE_NORM_FUSE"):
        from .fused import hc_bands, hc_fast
        from .fused.hc_pre_norm import fuse_fits, pre_norm_fused

        dense = pre is hc_bands.band_pre
        if (dense or pre is hc_fast.hc_pre_rows) and fuse_fits(streams, previous, weight, epsilon, dense=dense):
            note_hc_norm_fuse_apply()
            return pre_norm_fused(streams, previous, weight, epsilon, dense=dense)
        note_hc_norm_fuse_fallback()

    if os.environ.get("QWEN38_DS41_HC_PRE_NORM_SHARD", "0") == "1" or hc_input_shard_enabled(pre, streams):
        from .fused import hc_bands, hc_fast
        from .fused.hc_pre_norm import pre_shard_fits, pre_to_norm_shard

        dense = pre is hc_bands.band_pre
        if (dense or pre is hc_fast.hc_pre_rows) and pre_shard_fits(streams, previous, dense=dense):
            return row_norm(
                pre_to_norm_shard(streams, previous, dense=dense), weight, epsilon=epsilon, kernel=kernel
            )
    return row_norm(pre(streams, previous), weight, epsilon=epsilon, kernel=kernel)


class DumpFFN:
    """Bring-up stand-in: reference FFN rows are prepared outside the device step."""

    def __init__(self, mesh, dim):
        import ttnn

        self.mesh, self.dim = mesh, dim
        self.buffer = ttnn.from_torch(
            torch.zeros(1, 1, 1, dim, dtype=torch.bfloat16),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def prepare(self, dump):
        import ttnn

        row = dump["ffn_output"]
        if row.shape != (1, 1, self.dim):
            raise ValueError("DumpFFN requires exactly one decode row")
        value = ttnn.from_torch(
            row.reshape(1, 1, 1, self.dim),
            device=self.mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy(value, self.buffer)

    def __call__(self, x):
        return self.buffer


class Block:
    def __init__(self, weights, mesh, layer, config, attention, ffn, *, hc_backend="fused"):
        import ttnn

        self.attention, self.ffn, self.config = attention, ffn, config
        self.attn_hc = HyperConnections(weights, mesh, layer, "attn", config, hc_backend=hc_backend)
        self.ffn_hc = HyperConnections(weights, mesh, layer, "ffn", config, hc_backend=hc_backend)
        self.attn_norm = weights.device(f"layers.{layer}.attn_norm.weight", mesh, dtype=ttnn.bfloat16)
        self.ffn_norm = weights.device(f"layers.{layer}.ffn_norm.weight", mesh, dtype=ttnn.bfloat16)
        self.attn_norm_row = row_norm_weight(weights.dense(f"layers.{layer}.attn_norm.weight"), mesh)
        self.ffn_norm_row = row_norm_weight(weights.dense(f"layers.{layer}.ffn_norm.weight"), mesh)

    def __call__(self, stream, previous_pre):
        import ttnn

        attn_pre, post, comb = self.attn_hc.mixes(stream)
        x = self.attn_hc.pre(stream, previous_pre)
        x = ttnn.rms_norm(
            x, epsilon=self.config.norm_eps, weight=self.attn_norm, compute_kernel_config=self.attn_hc.kernel
        )
        stream = self.attn_hc.post(self.attention(x), stream, post, comb)
        ffn_pre, post, comb = self.ffn_hc.mixes(stream)
        x = self.ffn_hc.pre(stream, attn_pre)
        x = ttnn.rms_norm(
            x, epsilon=self.config.norm_eps, weight=self.ffn_norm, compute_kernel_config=self.ffn_hc.kernel
        )
        return self.ffn_hc.post(self.ffn(x), stream, post, comb), ffn_pre


class DecodeModel:
    """All modules must exist before assembly; incomplete compressed layers fail closed.

    Inputs, reference FFN buffers and optional Engram rows are uploaded before
    forward. HC coefficients use the selected fused or explicit host backend.
    """

    def __init__(self, blocks, embedding, head, config, engrams=None):
        if len(blocks) != config.n_layers or any(block is None for block in blocks):
            raise ValueError(f"Expected {config.n_layers} complete blocks")
        self.blocks, self.embedding, self.head, self.config = blocks, embedding, head, config
        self.engrams = engrams or {}
        self.initial_pre = None

    def prepare_initial_pre(self, mesh):
        import ttnn

        pre = torch.zeros(1, 1, 1, self.config.hc_mult)
        pre[..., 0] = 1
        self.initial_pre = ttnn.from_torch(
            pre, device=mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )

    def __call__(self, stream, engram_rows=None):
        if self.initial_pre is None:
            raise RuntimeError("Prepare the initial pre mix before decode")
        pre = self.initial_pre
        for layer, block in enumerate(self.blocks):
            if layer in self.engrams:
                if engram_rows is None or layer not in engram_rows:
                    raise ValueError("Missing prepared Engram rows")
                stream = self.engrams[layer](stream, engram_rows[layer])
            stream, pre = block(stream, pre)
        return self.head(self.blocks[-1].ffn_hc.pre(stream, pre))
