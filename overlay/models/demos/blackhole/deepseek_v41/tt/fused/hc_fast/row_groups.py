# SPDX-License-Identifier: Apache-2.0
"""Disjoint contiguous rows for replicated, ordered 32-lane HC reductions."""


def row_groups(rows, groups):
    """Return (first, count) for balanced nonempty contiguous groups."""
    if rows < 1 or not 1 <= groups <= rows:
        raise ValueError("HC row groups must be nonempty and fit the row count")
    base, extra = divmod(rows, groups)
    result, first = [], 0
    for group in range(groups):
        count = base + (group < extra)
        result.append((first, count))
        first += count
    return result
