# SPDX-License-Identifier: Apache-2.0
"""Byte tensor geometry for packed weights without a public TTNN dtype."""

from math import prod


def raw_weight_geometry(shape, tile_bytes):
    if len(shape) != 6 or any(value <= 0 for value in shape):
        raise ValueError("expected positive bank/layer/slot/block/row/column geometry")
    if shape[-2] % 32 or shape[-1] % 32 or tile_bytes != 320:
        raise ValueError("expected tile-aligned BFP2 weight geometry")
    raw = (*shape[:-2], shape[-2] // 32, shape[-1] // 32 * tile_bytes)
    return raw, (prod(raw[1:-1]), raw[-1])
