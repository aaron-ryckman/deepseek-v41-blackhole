# SPDX-License-Identifier: Apache-2.0
"""Compute an expert on the host from the same retained BFP4 pages the cards use."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

TILE_BYTES = 576
HIDDEN, WIDTH = 2304, 5120


def _tasks(entries):
    """Tile records in memory order, split into tasks that share no output tile."""
    entries = sorted(entries)
    tiles = np.zeros(len(entries), dtype=[("place", "<i8"), ("input", "<i4"), ("output", "<i4")])
    starts, last = [0], None
    for index, (key, place, tiles_in, tiles_out) in enumerate(entries):
        if key != last and index:
            starts.append(index)
        last = key
        tiles[index] = (place, tiles_in * 32, tiles_out)
    starts.append(len(entries))
    return tiles, np.array(starts, dtype=np.int32)


def _places(index, per_bank):
    return (int(index // per_bank) << 40) | int((index % per_bank) * TILE_BYTES)


@lru_cache(maxsize=1)
def layout(ring_size=8):
    """Where each tile of an expert lives, found by passing labelled tiles through the store's own layout code."""
    from ttnn.experimental.moe_compute_utils import (
        _shard_tiles,
        _w2_shard_tiles,
        prepare_w0_w1_tensor_for_moe_compute,
        prepare_w2_tensor_for_moe_compute,
    )

    k, n = WIDTH, HIDDEN
    kt, nt = k // 32, n // 32
    grid = lambda rows, columns, first: (
        (torch.arange(rows * columns, dtype=torch.float32) + first).reshape(rows, columns).repeat_interleave(32, 0).repeat_interleave(32, 1)
    )
    shard_map = [_shard_tiles(nt, i, ring_size) for i in range(ring_size)]
    groups = ((kt + ring_size - 1) // ring_size + 3) // 4
    down_map = []
    for i in range(ring_size):
        tiles = _w2_shard_tiles(kt, i, nt, ring_size)
        down_map.append((tiles - (groups - 1) * 4, groups * 4 - tiles))
    pair = prepare_w0_w1_tensor_for_moe_compute(
        grid(kt, nt, 1).reshape(1, 1, k, n), grid(kt, nt, 1 + kt * nt).reshape(1, 1, k, n), 1, 1, k, n, shard_map
    )
    down = prepare_w2_tensor_for_moe_compute(grid(nt, kt, 1).reshape(1, 1, n, k), 1, 1, n, k, down_map, shard_map)
    labels = lambda tensor: tensor[..., ::32, ::32].reshape(-1).numpy().astype(np.int64)
    pair_labels, down_labels = labels(pair), labels(down)
    pair_per_bank, down_per_bank = len(pair_labels) // ring_size, len(down_labels) // ring_size

    # Columns of a bank come as pairs side by side, so a task is one pair: a run of contiguous memory.
    entries, columns = [], {}
    for index, label in enumerate(pair_labels):
        if label:
            value = int(label) - 1
            up = value >= kt * nt
            value -= kt * nt if up else 0
            row, column = value // nt, value % nt
            bank = index // pair_per_bank
            ordinal = columns.setdefault(bank, {}).setdefault(column, len(columns.setdefault(bank, {})))
            entries.append(((bank, ordinal // 2), _places(index, pair_per_bank), row, column * 32 + (HIDDEN if up else 0)))
    pair_tasks = _tasks(entries)
    # Down keeps one block of four output columns together for the same reason.
    entries = []
    blocks = down.shape[3]
    for index, label in enumerate(down_labels):
        if label:
            value = int(label) - 1
            bank = index // down_per_bank
            block = (index % down_per_bank) // (down_per_bank // blocks)
            entries.append(((bank, block), _places(index, down_per_bank), value // kt, (value % kt) * 32))
    down_tasks = _tasks(entries)
    return pair_tasks, down_tasks


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).resolve().parent.parent / "tools/cpu_expert.cpp"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    binary = Path(tempfile.gettempdir()) / f"ds41-cpu-expert-{digest}.so"
    if not binary.exists():
        with tempfile.TemporaryDirectory(prefix=".ds41-cpu-expert-", dir=binary.parent) as directory:
            temporary = Path(directory) / "expert.so"
            subprocess.run(
                ["c++", "-O3", "-std=c++17", "-mavx2", "-mfma", "-fopenmp", "-shared", "-fPIC", str(source), "-o", str(temporary)],
                check=True,
            )
            os.replace(temporary, binary)
    # PyDLL keeps the GIL. A miss runs on the main thread, and giving the GIL up for each expert only costs
    # a wait for it to come back from the pager thread; the workers do not need it.
    loaded = ctypes.PyDLL(str(binary))
    loaded.expert_row.restype = None
    return loaded


def start_pool(cores):
    values = np.array(list(cores), dtype=np.int32)
    library().expert_pool(values.ctypes.data_as(ctypes.c_void_p), len(values))


def expert_row(x, weight, w01_banks, w2_banks, out, scratch):
    """out += weight * expert(x). Bank arguments are one uint8 array per DRAM bank."""
    (pair, pair_starts), (down, down_starts) = layout()
    addresses = lambda parts: (ctypes.c_void_p * len(parts))(*[part.ctypes.data for part in parts])
    library().expert_row(
        x.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_float(weight),
        addresses(w01_banks),
        addresses(w2_banks),
        pair.ctypes.data_as(ctypes.c_void_p),
        pair_starts.ctypes.data_as(ctypes.c_void_p),
        len(pair_starts) - 1,
        down.ctypes.data_as(ctypes.c_void_p),
        down_starts.ctypes.data_as(ctypes.c_void_p),
        len(down_starts) - 1,
        scratch.ctypes.data_as(ctypes.c_void_p),
        out.ctypes.data_as(ctypes.c_void_p),
    )
