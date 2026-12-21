# SPDX-License-Identifier: Apache-2.0
"""Bounded exact phase windows shared by row plans on one decode drive."""

from time import perf_counter

import torch

PHASE_CHUNK = 4096
PHASE_SPAN = PHASE_CHUNK + 64


class DevicePhaseCache:
    """Copy existing FP32 phase bits once per window; gather rows on CQ0.

    The tables' policy is fixed by the drive. Their sequence length only changes
    the number of rows (see precompute_freqs_cis); all row plans share prefix bits.
    Padding covers the largest pass. Neither a gather nor a refill runs on a
    preparation worker or CQ1, so FIFO ordering also protects window replacement.
    """

    def __init__(self, plan):
        import ttnn

        if plan.config.rope_head_dim != 64:
            raise ValueError("Device phase cache requires the 64-wide phase ABI")
        self.banks = {
            kind: plan.upload(
                torch.zeros(1, 1, PHASE_SPAN, 64, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            for kind in (False, True)
        }
        self.base = self.end = None

    def prepare(self, plan, position, outputs, *, pair=None):
        from .fused.row_metadata import gather_phases
        from .row_plan import phase_rows

        started = perf_counter()
        rows = next(iter(outputs.values())).shape[2]
        if position < 0 or not 1 <= rows <= 64:
            raise ValueError("Device phase gather needs a nonnegative position and 1..64 rows")
        tables = {kind: plan._frequencies(kind) for kind in (False, True)}
        limit = min(table.shape[0] for table in tables.values())
        if position + rows > limit:
            raise ValueError("Device phase gather exceeds the exact frequency table")
        base = position // PHASE_CHUNK * PHASE_CHUNK
        refill = base != self.base or position + rows > self.end
        if refill:
            count = min(PHASE_SPAN, limit - base)
            for kind, table in tables.items():
                value = torch.zeros(1, 1, PHASE_SPAN, 64, dtype=torch.float32)
                value[:, :, :count] = phase_rows(table[base : base + count])
                # Both refill and gather use CQ0, even from a CQ1 geometry callback.
                plan.write(value, self.banks[kind])
            self.base, self.end = base, base + count
        gather_phases(self.banks, outputs, position - base, pair=pair)
        plan.budget.update(
            device_phase_cache=1, device_phase_refill=int(refill), device_phase_ms=(perf_counter() - started) * 1000
        )
