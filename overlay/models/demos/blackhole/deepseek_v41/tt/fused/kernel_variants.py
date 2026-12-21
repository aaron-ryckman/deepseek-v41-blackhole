# SPDX-License-Identifier: Apache-2.0
"""Scope optional shared-kernel variants while building draft graphs."""

from contextlib import contextmanager
from contextvars import ContextVar

_VARIANTS_ENABLED = ContextVar("ds41_kernel_variants_enabled", default=True)


def kernel_variants_enabled():
    return _VARIANTS_ENABLED.get()


@contextmanager
def baseline_kernel_variants():
    """Keep draft descriptors on baseline without changing process environment."""
    token = _VARIANTS_ENABLED.set(False)
    try:
        yield
    finally:
        _VARIANTS_ENABLED.reset(token)
