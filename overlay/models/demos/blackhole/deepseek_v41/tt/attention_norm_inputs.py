# SPDX-License-Identifier: Apache-2.0
"""Default-off tile-column views for the measured attention RMSNorm reader."""

from dataclasses import dataclass
import os

import ttnn

from .fused.kernel_variants import kernel_variants_enabled

SWITCH = "QWEN38_DS41_ATTN_RMS_OFFSET"


@dataclass(frozen=True)
class OffsetNormView:
    """Keep normalization lazy so QA projection and RoPE precede KV normalization."""

    source: object
    owner: object
    weight: object
    rows: int
    width: int
    column_offset: int


def _enabled():
    return os.environ.get(SWITCH, "0") == "1" and kernel_variants_enabled()


def _precision_matches(base):
    kernel = base.kernel
    # DeviceComputeKernelConfig is a signature placeholder in the SDK. The
    # concrete class is shared by its Wormhole and Blackhole aliases.
    return (
        isinstance(kernel, ttnn.WormholeComputeKernelConfig)
        and kernel.math_fidelity == ttnn.MathFidelity.HiFi4
        and kernel.math_approx_mode is False
        and kernel.fp32_dest_acc_en is True
        and kernel.packer_l1_acc is False
        and kernel.dst_full_sync_en is False
        and base.fp32_attention_norm is False
        and base.config.norm_eps == 1e-20
    )


def _tensor_matches(value, shape, mesh):
    return (
        tuple(value.shape) == shape
        and tuple(value.padded_shape) == (*shape[:-2], 32, shape[-1])
        and value.dtype == ttnn.bfloat16
        and value.layout == ttnn.TILE_LAYOUT
        and not value.is_sharded()
        and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        and value.is_allocated()
        and value.device() == mesh
    )


def _base_matches(base, rows):
    return (
        rows in (5, 9)
        and base.wqakv is not None
        and base.config.q_lora_rank == 1280
        and base.config.head_dim == 512
        and _precision_matches(base)
    )


def _materialize(source, column_offset, width):
    # Use the same tensor slicing as WindowAttention._qa_kv, including its
    # unbounded trailing KV slice for the measured final segment.
    return source[:, :, :, column_offset:] if column_offset else source[:, :, :, :width]


def prepare_norm_inputs(base, x, *, rows):
    """Return baseline inputs or two lazy views of one joined projection.

    Unsupported projection outputs are sliced from that already computed tensor;
    they never cause a second projection. No normalization occurs here.
    """
    if not _enabled() or not _base_matches(base, rows):
        return base._qa_kv(x)
    mesh = x.device()
    if not (
        _tensor_matches(x, (1, 1, rows, base.config.dim), mesh)
        and _tensor_matches(base.qnorm, (1, 1, 1, 1280), mesh)
        and _tensor_matches(base.kvnorm, (1, 1, 1, 512), mesh)
    ):
        return base._qa_kv(x)
    source = base._linear(x, base.wqakv, program=base.wqakv_program)
    if not _tensor_matches(source, (1, 1, rows, 1792), mesh):
        return _materialize(source, 0, 1280), _materialize(source, 1280, 512)
    return (
        OffsetNormView(source, base, base.qnorm, rows, 1280, 0),
        OffsetNormView(source, base, base.kvnorm, rows, 512, 1280),
    )


def normalize_input(base, value, weight):
    """Normalize at the original call site, rechecking the current variant scope."""
    if not isinstance(value, OffsetNormView):
        return base._norm(value, weight)
    if (
        _enabled()
        and value.owner is base
        and weight is value.weight
        and _base_matches(base, value.rows)
        and _tensor_matches(value.source, (1, 1, value.rows, 1792), value.source.device())
        and _tensor_matches(weight, (1, 1, 1, value.width), value.source.device())
    ):
        from .fused.rms_rows import rms_rows

        return rms_rows(
            value.source,
            weight,
            epsilon=base.config.norm_eps,
            width=value.width,
            column_offset=value.column_offset,
            source_width=1792,
            row_groups=1,
        )
    return base._norm(_materialize(value.source, value.column_offset, value.width), weight)
