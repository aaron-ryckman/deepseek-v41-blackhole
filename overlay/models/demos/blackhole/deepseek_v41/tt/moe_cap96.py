# SPDX-License-Identifier: Apache-2.0
"""Select paired workers for the supported full-capacity routed expert calls."""

import os

from .fused.kernel_variants import kernel_variants_enabled


def cap96_helper_enabled(
    *,
    capacity,
    rows,
    ring_size,
    local_output,
    bf4_weights,
    bf16_activations,
    bf16_intermediates,
    fp32_dest_acc_en,
    hidden_size=5120,
    intermediate_size=2304,
    has_bias=False,
    num_shared_experts=0,
    prefill_rings=0,
    compute_only=False,
):
    """Keep slices, smaller banks and baseline-scoped draft graphs owner-only."""
    return (
        os.environ.get("QWEN38_DS41_MOE_CAP96") == "1"
        and kernel_variants_enabled()
        and capacity == 96
        and rows in (5, 9)
        and hidden_size == 5120
        and intermediate_size == 2304
        and ring_size == 8
        and local_output
        and bf4_weights
        and bf16_activations
        and bf16_intermediates
        and fp32_dest_acc_en
        and not has_bias
        and not num_shared_experts
        and not prefill_rings
        and not compute_only
    )
