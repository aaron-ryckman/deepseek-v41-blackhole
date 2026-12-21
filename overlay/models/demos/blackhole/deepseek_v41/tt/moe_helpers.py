# SPDX-License-Identifier: Apache-2.0
"""Opt in to paired output-column workers on a qualified full routed call.

The slice call must not use this. An unset switch leaves the native keyword out,
including when capacity-96 pairing has already chosen a value.
"""

import os

from .fused.kernel_variants import kernel_variants_enabled

SWITCH = "QWEN38_DS41_MOE_HELPERS"


def effective_bfp2(tile_bytes, options):
    """Flags the full call will pass: tile-size spread, then explicit options."""
    spread_w01 = False
    spread_w2 = False
    if 320 in tile_bytes.values():
        spread_w01 = tile_bytes["w0_w1"] == 320
        spread_w2 = tile_bytes["w2"] == 320
    return options.get("w0_w1_bfp2", spread_w01), options.get("w2_bfp2", spread_w2)


def formats_match(
    *,
    w0_w1_dtype,
    w2_dtype,
    w0_w1_tile_bytes,
    w2_tile_bytes,
    w0_w1_bfp2,
    w2_bfp2,
    bf4_dtype,
):
    """Both projections BFP2, or both BFP4. Mixed formats stay owner-only."""
    both_bfp2 = (
        w0_w1_bfp2 and w2_bfp2 and w0_w1_tile_bytes == 320 and w2_tile_bytes == 320
    )
    both_bfp4 = (
        not w0_w1_bfp2
        and not w2_bfp2
        and w0_w1_dtype == bf4_dtype
        and w2_dtype == bf4_dtype
        and w0_w1_tile_bytes == 576
        and w2_tile_bytes == 576
    )
    return both_bfp2 or both_bfp4


def paired_helpers_enabled(
    *,
    hidden_size,
    intermediate_size,
    ring_size,
    local_output,
    formats_match,
    bf16_activations,
    bf16_intermediates,
    fp32_dest_acc_en,
    has_bias=False,
    num_shared_experts=0,
    prefill_rings=0,
    compute_only=False,
):
    """True only for the full-call envelope the paired-worker kernel accepts.

    Rows and capacity are not restricted: decode and the 32-row prompt both qualify.
    The env check is first so an off switch does no other work.
    """
    if os.environ.get(SWITCH) != "1":
        return False
    return (
        kernel_variants_enabled()
        and hidden_size == 5120
        and intermediate_size == 2304
        and ring_size == 8
        and local_output
        and formats_match
        and bf16_activations
        and bf16_intermediates
        and fp32_dest_acc_en
        and not has_bias
        and not num_shared_experts
        and not prefill_rings
        and not compute_only
    )
