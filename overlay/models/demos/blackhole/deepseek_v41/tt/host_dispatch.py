# SPDX-License-Identifier: Apache-2.0
"""Default-off startup control for the native mesh submission thread pool.

The native knob affects all mesh submissions in the process, including the draft
trace. It is a host scheduling choice, not an Engram-only arithmetic variant.
"""

import os
import sys

SWITCH = "QWEN38_DS41_ENGRAM_INLINE_DISPATCH"
NATIVE_SWITCH = "TT_MESH_PASS_THROUGH_THREAD_POOL"


def configure(environ=None, modules=None):
    """Apply explicit startup choice before native imports; absent is a no-op."""
    environ = os.environ if environ is None else environ
    value = environ.get(SWITCH)
    if value is None:
        return None
    if value not in ("0", "1"):
        raise ValueError(SWITCH + " requires 0 or 1")
    modules = sys.modules if modules is None else modules
    initialized = any(name == "ttnn" or name.startswith("ttnn.") or name == "_ttnn" for name in modules)
    previous = environ.get(NATIVE_SWITCH)
    equivalent = previous == value or (value == "0" and previous is None)
    if initialized and not equivalent:
        raise RuntimeError("Mesh submission policy must be selected before importing ttnn")
    environ[NATIVE_SWITCH] = value
    return dict(enabled=value == "1", native_switch=NATIVE_SWITCH, native_value=value,
                scope="all_native_mesh_submissions", arithmetic_changes=False)
