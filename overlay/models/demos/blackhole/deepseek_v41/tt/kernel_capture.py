# SPDX-License-Identifier: Apache-2.0
"""Record the kernel path taken by each layer at trace capture.

The fused Engram gate and the striped top-k are chosen while the trace is
captured. Replay does not enter that Python again, so a request counter taken
after ready stays 0 even when the captured program contains the new kernel.
"""

import json
import os

EVENT = "kernel_capture"
_open = None


def begin(*, rows, prefill, dense, kind, index):
    """Start one capture. ``finish`` prints it. A second begin while one is open is a bug."""
    global _open
    if _open is not None:
        raise RuntimeError("trace capture already open")
    _open = {
        "rows": int(rows),
        "prefill": bool(prefill),
        "dense": bool(dense),
        "kind": str(kind),
        "index": None if index is None else int(index),
        "engram": {},
        "topk": {},
        "post": {},
        "layer": None,
    }


def bind_layer(layer):
    """The HC post call does not receive a layer. ``body`` binds one around it."""
    if _open is None:
        return
    _open["layer"] = None if layer is None else int(layer)


def note_engram(layer, path):
    """``off`` switch unset, ``fused`` the device gate, ``chain`` the default norm and sigmoid."""
    if _open is None:
        return
    _open["engram"][str(int(layer))] = path


def record_topk(layer, applied):
    """``off`` switch unset, ``stripes`` the stripe search, ``today`` the switch fell back."""
    if _open is None:
        return
    on = os.environ.get("QWEN38_DS41_TOPK_ROW_STRIPES") == "1"
    if not on:
        path = "off"
    elif applied:
        path = "stripes"
    else:
        path = "today"
    _open["topk"][str(int(layer))] = path


def note_post(path):
    """``off`` switch unset, ``pages`` the page program, ``rows`` the default row program.

    A layer runs post twice. Both paths stay in the list when they differ.
    """
    if _open is None or _open["layer"] is None:
        return
    key = str(_open["layer"])
    got = _open["post"].setdefault(key, [])
    if path not in got:
        got.append(path)


def finish():
    """Print the open capture and close it. A finish with nothing open prints nothing."""
    global _open
    note = _open
    _open = None
    if note is None:
        return None
    body = {
        "event": EVENT,
        "rows": note["rows"],
        "prefill": note["prefill"],
        "dense": note["dense"],
        "kind": note["kind"],
        "index": note["index"],
        "engram": note["engram"],
        "topk": note["topk"],
        "post": note["post"],
    }
    print(json.dumps(body, sort_keys=True), flush=True)
    return body
