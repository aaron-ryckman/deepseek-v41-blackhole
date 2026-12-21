# SPDX-License-Identifier: Apache-2.0
"""Opt-in real FP8 shared FFN forms; preserve the checkpoint clipping policy."""

import math
import os


def divisor(value, cap):
    return next(d for d in range(min(value, cap), 0, -1) if value % d == 0)


def shared_split_enabled():
    """QWEN38_DS41_SHARED_SPLIT=1: the shared expert split four ways by intermediate column instead of whole on one die."""
    import os

    return (os.environ.get("DS41_SHARED_SPLIT") or os.environ.get("QWEN38_DS41_SHARED_SPLIT", "")) == "1"


def split_shared_shards(w1, w3, w2, mesh, dies=4):
    """Per-die BF8 weights from the whole transposed w1, w3 [D, I] and w2 [I, D]: die d gets w1 and w3 columns
    [dQ, (d+1)Q) side by side, [D, 2Q], and those rows of w2, [Q, D]. Q is a whole number of tiles, so every tile is
    the tile the whole form uploads."""
    import torch
    import ttnn

    quarter = w1.shape[1] // dies
    if quarter % 32 or w3.shape != w1.shape or w2.shape != (w1.shape[1], w1.shape[0]):
        raise ValueError("shared expert split needs whole tiles per die")
    parts = [slice(d * quarter, (d + 1) * quarter) for d in range(dies)]
    up = torch.stack([torch.cat((w1[:, p], w3[:, p]), -1) for p in parts]).unsqueeze(1)
    down = torch.stack([w2[p] for p in parts]).unsqueeze(1)
    return tuple(
        ttnn.from_torch(
            value.contiguous(),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        for value in (up, down)
    )


def interleaved_program(mesh, k, n, block=8):
    """1D multicast program, one output column block a core; ``block`` caps the K tiles a step reads."""
    import ttnn

    grid = mesh.compute_with_storage_grid_size()
    per_n = math.ceil((n // 32) / (grid.x * grid.y))
    used_y = math.ceil(math.ceil((n // 32) / per_n) / grid.x)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid.x, used_y),
        in0_block_w=divisor(k // 32, block),
        out_subblock_h=1,
        out_subblock_w=divisor(per_n, 4),
        per_core_M=1,
        per_core_N=per_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


class InterleavedSharedExpert:
    """1D multicast with L1 activations, exact existing FP8 weight tensors.

    Projection dtype controls only stored gate/up outputs. Accumulation stays
    FP32 at HiFi4, and the final projection emits FP32. The fused activation
    preserves gate min(10), up clamp(-10,10), SiLU and BF16 hidden packing.
    """

    def __init__(self, backend, *, fused_activation=False, projection_dtype="float32"):
        if not 1 <= backend.rows <= 32:
            raise ValueError("shared decode form requires 1..32 rows")
        if projection_dtype not in ("float32", "bfloat16"):
            raise ValueError("projection_dtype must be float32 or bfloat16")
        import ttnn

        self.projection_dtype = getattr(ttnn, projection_dtype)
        self.backend = backend
        self.fused_activation = fused_activation
        self.up = interleaved_program(backend.mesh, 5120, 2304)
        self.down = interleaved_program(backend.mesh, 2304, 5120)
        import os

        self.config = ttnn.init_device_compute_kernel_config(
            backend.mesh.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("DS41_DENSE_FIDELITY", "HiFi4")),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def __call__(self, x):
        import ttnn

        a = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        w1, w3, w2 = self.backend.shared
        common = dict(memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.float32, compute_kernel_config=self.config)
        projection = {**common, "dtype": self.projection_dtype}
        gate = ttnn.linear(a, w1, program_config=self.up, **projection)
        up = ttnn.linear(a, w3, program_config=self.up, **projection)
        if self.fused_activation:
            hidden = ttnn.multiply(
                gate,
                up,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                input_tensor_a_activations=[
                    ttnn.UnaryWithParam(ttnn.UnaryOpType.MINIMUM, 10.0),
                    ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU),
                ],
                input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.CLAMP_TSS, -10.0, 10.0)],
            )
        else:
            hidden = ttnn.multiply(ttnn.silu(ttnn.minimum(gate, 10.0)), ttnn.clamp(up, min=-10.0, max=10.0))
            hidden = ttnn.typecast(hidden, ttnn.bfloat16)
        return ttnn.linear(hidden, w2, program_config=self.down, **common)


class SplitSharedExpert:
    """The shared expert as four quarters, one a die, each returning its partial of the output.

    The serving reduce already sums the four dies' totals, so the quarters add up to the whole expert. Gate and up
    columns are computed exactly as the whole form computes them; the down projection's sum now crosses dies, so the
    result differs from the whole form only by where FP32 partials round.
    """

    def __init__(self, backend):
        import ttnn

        up, down = backend.shared
        self.backend = backend
        self.quarter = up.shape[-1] // 2
        self.up = interleaved_program(backend.mesh, up.shape[-2], up.shape[-1], block=16)
        self.down = interleaved_program(backend.mesh, self.quarter, down.shape[-1], block=9)
        self.config = ttnn.init_device_compute_kernel_config(
            backend.mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def __call__(self, x):
        import ttnn

        a = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        up, down = self.backend.shared
        common = dict(memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.float32, compute_kernel_config=self.config)
        both = ttnn.linear(a, up, program_config=self.up, **common)
        q = self.quarter
        packed = False
        if os.environ.get("QWEN38_DS41_SHARED_PACKED_FUSE") == "1":
            from .fused.shared_packed import shared_packed, shared_packed_supported

            packed = shared_packed_supported(both)
        if packed:
            hidden = shared_packed(both)
        else:
            hidden = ttnn.multiply(
                both[:, :, :, :q],
                both[:, :, :, q:],
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                input_tensor_a_activations=[
                    ttnn.UnaryWithParam(ttnn.UnaryOpType.MINIMUM, 10.0),
                    ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU),
                ],
                input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.CLAMP_TSS, -10.0, 10.0)],
            )
        return ttnn.linear(hidden, down, program_config=self.down, **common)
