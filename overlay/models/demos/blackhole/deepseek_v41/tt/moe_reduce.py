# SPDX-License-Identifier: Apache-2.0
"""Opt-in DRAM gather plus local reduction, reusing the established GR CCL form."""


def gather_reduce(total, *, output_tensor=None):
    """Gather four BF16 owner partials then reduce locally, retaining DRAM output.

    This reuses the same gather-plus-fast-reduce form as the existing GR partial
    reduction. Input cast matches the baseline all-reduce's BF16 contract.
    """
    import ttnn

    shape = tuple(total.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != 5120:
        raise ValueError("unexpected MoE partial reduction shape")
    if total.device().get_num_devices() != 4:
        raise ValueError("MoE reduction requires four expert owners")
    partial = ttnn.typecast(total, ttnn.bfloat16)
    options = {} if output_tensor is None else {"output_tensor": output_tensor}
    gathered = ttnn.all_gather(
        partial, dim=0, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Linear, **options
    )
    reduced = ttnn.experimental.fast_reduce_nc(
        gathered,
        dims=[0],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        ),
    )

    return ttnn.reshape(reduced, total.shape, reduced.padded_shape)



def _persistent_enabled(plan):
    """Only the qualified target plans may retain collective relay storage."""
    import os

    from .fused.kernel_variants import kernel_variants_enabled

    return (
        kernel_variants_enabled()
        and os.environ.get("QWEN38_DS41_MOE_GATHER_PERSIST", "0") == "1"
        and not plan.prefill
        and plan.rows in (5, 9)
        and plan.mesh.get_num_devices() == 4
        and tuple(plan.mesh.shape) == (1, 4)
    )


def prepare_gather_outputs(plan):
    """Allocate every per-layer output before this plan's first collective/walk.

    The plan's existing store retains the slots until its traces are released.
    Plans of different widths and distinct layer calls never share a slot.
    """
    if not _persistent_enabled(plan):
        return
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    for layer, block in enumerate(plan.model.blocks):
        if getattr(block.ffn.backend, "reduce_fn", None) is not gather_reduce:
            continue
        key = ("moe_gather_output", layer)
        if key in plan.store:
            raise RuntimeError("MoE gather output was allocated twice")
        slot = fp.allocate((4, 1, plan.rows, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT, plan.mesh, ttnn.DRAM_MEMORY_CONFIG)
        plan.store[key] = slot


def stamp_gather_outputs(plan):
    """Stamp only topology metadata once the ordinary FFN input exists."""
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    for key, slot in plan.store.items():
        if isinstance(key, tuple) and key[0] == "moe_gather_output":
            fp.stamp_topology(slot, plan.ffn_input)


def gather_reduce_in_plan(plan, layer, total, backend):
    """Reuse the prepared target slot; all other calls retain the original reducer."""
    if not _persistent_enabled(plan) or backend.reduce_fn is not gather_reduce:
        return backend.reduce_fn(total)
    import ttnn

    if (
        tuple(total.shape) != (1, 1, plan.rows, 5120)
        or total.dtype != ttnn.float32
        or total.layout != ttnn.TILE_LAYOUT
        or total.is_sharded()
        or total.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        return backend.reduce_fn(total)
    key = ("moe_gather_output", layer)
    if key not in plan.store:
        raise RuntimeError("MoE gather output must be prepared before capture")
    return gather_reduce(total, output_tensor=plan.store[key])
