# SPDX-License-Identifier: Apache-2.0
"""Default-off selection of the measured native woB segmented reader."""

import os

from .fused.kernel_variants import kernel_variants_enabled


def _kernel_supported(kernel, ttnn):
    return (
        getattr(kernel, "math_fidelity", None) == ttnn.MathFidelity.HiFi4
        and getattr(kernel, "math_approx_mode", None) is False
        and getattr(kernel, "fp32_dest_acc_en", None) is True
        and getattr(kernel, "packer_l1_acc", None) is False
        and getattr(kernel, "dst_full_sync_en", None) is False
    )


def project_output_parts(base, parts, *, rows):
    """Project woA parts with the original native fallback and compute config.

    The opt-in reader preserves the two original BF16 operands. Joined-input
    activation quantization therefore stays on the original linear path.
    """
    import ttnn

    if (
        os.environ.get("QWEN38_DS41_WOB_PARTS") == "1"
        and kernel_variants_enabled()
        and rows in (5, 9)
        and not base.activation_quantization
        and len(parts) == 2
        and tuple(parts[0].shape) == (1, 1, rows, 1024)
        and isinstance(base.wob_program, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
        and _kernel_supported(base.kernel, ttnn)
    ):
        from .fused.attention_parts import _validate, wo_b_parts

        # This helper only reads metadata. Execution failures below must remain
        # visible instead of silently launching the fallback after device work.
        try:
            _validate(parts, base.wob, base.wob_program)
        except ValueError:
            pass
        else:
            return wo_b_parts(
                parts, base.wob, program_config=base.wob_program, compute_kernel_config=base.kernel
            )
    return base._linear(ttnn.concat(parts, dim=-1), base.wob, program=base.wob_program)
