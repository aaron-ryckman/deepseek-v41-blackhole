# SPDX-License-Identifier: Apache-2.0
"""Native resident-route booking. Off unless QWEN38_DS41_ROUTE_BOOK_NATIVE=1.

The result is returned to the caller and published on this call's epoch.
A runtime without the symbol fails closed.
"""

from __future__ import annotations

SWITCH = "QWEN38_DS41_ROUTE_BOOK_NATIVE"
RUNTIME = "native-runtime-route-book-1"
_logged = False


def book_resident_routes(rows, fault_rows, maps):
    """Stand-ins for ``rows`` and, when ``fault_rows`` is set, the missing picks.

    ``rows`` and ``maps`` stay in Python object identity. Only the returned
    stand-ins and faults are new.
    """
    from .fidelity import env_on

    if not env_on(SWITCH):
        raise RuntimeError(SWITCH + " is off")
    import ttnn

    native = getattr(getattr(getattr(ttnn, "_ttnn", None), "tensor", None), "experimental_book_resident_routes", None)
    if not callable(native):
        raise RuntimeError(SWITCH + " requires " + RUNTIME)
    global _logged
    if not _logged:
        print('{"event": "route_book_native"}', flush=True)
        _logged = True
    selected, faults = native(rows, maps, fault_rows)
    from .fidelity import note_route_book_native_apply

    note_route_book_native_apply()
    return selected, [] if faults is None else list(faults)
