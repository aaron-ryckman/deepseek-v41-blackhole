# SPDX-License-Identifier: Apache-2.0
"""Routed arithmetic options used by the streaming model."""


def variants():
    # Strings keep CPU-only validation independent of the accelerator extension.
    return [
        ("baseline", {}),
        ("hifi2", {"math_fidelity": "HiFi2"}),
        ("hifi4", {"math_fidelity": "HiFi4"}),
        ("fp32_dest", {"fp32_dest_acc_en": True}),
        ("fp32_intermediate", {"intermediate_dtype": "float32"}),
        ("fp32_activation", {"activation_dtype": "float32"}),
    ]
