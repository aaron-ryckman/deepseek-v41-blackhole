# SPDX-License-Identifier: Apache-2.0
"""Region writes. The mesh-lock split is off unless QWEN38_DS41_MESH_LOCK_SPLIT=1.

Off calls the native writer with the same positional arguments. On asks that
writer to wait outside the mesh API mutex and requires native-runtime-mesh-lock-1.
A runtime without the extra argument fails closed.
"""

from __future__ import annotations

import os

SWITCH = "QWEN38_DS41_MESH_LOCK_SPLIT"
RUNTIME = "native-runtime-mesh-lock-1"
_logged = False


def write_device_regions(ttnn, tensors, payloads, coords, offsets, cq_id=0):
    """One region batch. The sixth native argument is passed only while the switch is on."""
    native = ttnn._ttnn.tensor.experimental_write_device_regions
    if os.environ.get(SWITCH) != "1":
        return native(tensors, payloads, coords, offsets, cq_id)
    global _logged
    if not _logged:
        print('{"event": "mesh_lock_split"}', flush=True)
        _logged = True
    try:
        result = native(tensors, payloads, coords, offsets, cq_id, True)
    except TypeError as error:
        raise RuntimeError(SWITCH + " requires " + RUNTIME) from error
    from .fidelity import note_mesh_lock_split_wait

    note_mesh_lock_split_wait()
    return result
