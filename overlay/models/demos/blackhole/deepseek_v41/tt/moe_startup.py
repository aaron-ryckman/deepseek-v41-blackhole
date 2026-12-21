# SPDX-License-Identifier: Apache-2.0
"""Default-off startup choices for qualified routed expert calls."""

import os

from .fused.kernel_variants import kernel_variants_enabled


def moe_startup_options(
    *,
    capacity,
    rows,
    intermediate_size,
    ring_size,
    local_output,
    bf4_w01,
    bf4_w2,
    bf2_w2,
    bf16_activations,
    bf16_intermediates,
    fp32_dest_acc_en,
    hidden_size=5120,
    has_bias=False,
    num_shared_experts=0,
    prefill_rings=0,
    compute_only=False,
    helper_cores=False,
):
    """Return only enabled keywords, preserving the original default API contract."""
    direct = os.environ.get("QWEN38_DS41_MOE_DIRECT_SLOT") == "1"
    smaller_grid = os.environ.get("QWEN38_DS41_MOE_SLICE_TILIZE_CORES") == "2"
    if not (direct or smaller_grid):
        return {}
    qualified = (
        kernel_variants_enabled()
        and capacity == 96
        and rows in (5, 9)
        and hidden_size == 5120
        and ring_size == 8
        and local_output
        and bf4_w01
        and bf16_activations
        and bf16_intermediates
        and fp32_dest_acc_en
        and not has_bias
        and not num_shared_experts
        and not prefill_rings
        and not compute_only
    )
    full = intermediate_size == 2304 and bf4_w2 and not bf2_w2
    sliced = intermediate_size == 256 and bf2_w2 and not bf4_w2
    result = {}
    if qualified and (full or sliced) and direct:
        result["direct_slot"] = True
    if qualified and sliced and not helper_cores and smaller_grid:
        result["tilize_cores"] = 2
    return result
