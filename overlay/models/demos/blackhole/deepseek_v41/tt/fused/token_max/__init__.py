# SPDX-License-Identifier: Apache-2.0
"""Greedy token without gathering the vocabulary row: each card reports its largest logit."""

import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
CORES = 16


def token_max_result(mesh):
    """Persistent [value bits, index] rows, one per scanning core, on each card."""
    import torch

    return ttnn.from_torch(
        torch.zeros(1, 1, CORES, 2, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def token_max(local, result):
    """Scan the row-one FP32 logits [1,1,1,V/4] on every card."""
    shape = tuple(local.shape)
    if len(shape) != 4 or shape[:3] != (1, 1, 1) or shape[-1] % 32:
        raise ValueError("Local logits must be one tile-aligned row")
    if local.dtype != ttnn.float32 or local.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Local logits must be FP32 TILE")
    mesh = local.device()
    work = fp.split_work(shape[-1] // 32, mesh, cores=CORES)
    grid = fp.core_rectangle(work, mesh)
    kernel = fp.reader_kernel(
        str(KERNEL_DIR / "reader.cpp"),
        grid,
        [*fp.accessor_args(local), *fp.accessor_args(result)],
        [(w.core, [local.buffer_address(), result.buffer_address(), w.start, w.count, i]) for i, w in enumerate(work)],
    )
    fp.run_program(
        [local, result],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.float32, 32 * 128 + 64, 1, grid)]),
        meta=fp.program_meta("ds41_token_max", "row_scan", 1, reads=(local,), writes=(result,), cores=len(work)),
    )


def read_token_max(result, vocabulary_per_card):
    """Winner over cards, in vocabulary order; the host reads a few words per card."""
    best_value, best_token = None, None
    for card, shard in enumerate(ttnn.get_device_tensors(result)):
        for bits, index in ttnn.to_torch(shard).reshape(-1, 2).tolist():
            value = struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]
            token = card * vocabulary_per_card + int(index)
            if best_value is None or value > best_value or (value == best_value and token < best_token):
                best_value, best_token = value, token
    return best_token


def token_max_rows_result(mesh, rows):
    """Persistent [value bits, index] rows, one per scanning core and logit row."""
    import torch

    return ttnn.from_torch(
        torch.zeros(1, 1, CORES * rows, 2, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def token_max_rows(local, result, rows):
    """Scan FP32 logits [1,1,rows,V/4] on every card, row by row."""
    shape = tuple(local.shape)
    if len(shape) != 4 or shape[:3] != (1, 1, rows) or shape[-1] % 32:
        raise ValueError("Local logits must be tile-aligned rows")
    if local.dtype != ttnn.float32 or local.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Local logits must be FP32 TILE")
    mesh = local.device()
    work = fp.split_work(shape[-1] // 32, mesh, cores=CORES)
    grid = fp.core_rectangle(work, mesh)
    kernel = fp.reader_kernel(
        str(KERNEL_DIR / "reader_rows.cpp"),
        grid,
        [*fp.accessor_args(local), *fp.accessor_args(result)],
        [(w.core, [local.buffer_address(), result.buffer_address(), w.start, w.count, i]) for i, w in enumerate(work)],
        named=dict(rows=rows),
    )
    fp.run_program(
        [local, result],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.float32, 32 * 128 + 64, 1, grid)]),
        meta=fp.program_meta("ds41_token_max", "rows_scan", rows, reads=(local,), writes=(result,), cores=len(work)),
    )


def read_token_max_rows(result, vocabulary_per_card, rows):
    """Each row's winner over cards, in vocabulary order."""
    best = [(None, None)] * rows
    for card, shard in enumerate(ttnn.get_device_tensors(result)):
        words = ttnn.to_torch(shard).reshape(-1, rows, 2).tolist()
        for per_core in words:
            for row, (bits, index) in enumerate(per_core):
                value = struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]
                token = card * vocabulary_per_card + int(index)
                held_value, held_token = best[row]
                if held_value is None or value > held_value or (value == held_value and token < held_token):
                    best[row] = (value, token)
    return [token for _, token in best]


TOP_PER_CORE = 8


def top_rows_result(mesh, rows, keep=TOP_PER_CORE):
    """Persistent [value bits, index] pairs per scanning core and logit row."""
    import torch

    return ttnn.from_torch(
        torch.zeros(1, 1, CORES * rows, 2 * keep, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def top_rows(local, result, rows, keep=TOP_PER_CORE):
    """Scan FP32 logits [1,1,rows,V/4] on every card, keeping ``keep`` per core and row."""
    shape = tuple(local.shape)
    if len(shape) != 4 or shape[:3] != (1, 1, rows) or shape[-1] % 32:
        raise ValueError("Local logits must be tile-aligned rows")
    if keep < 1 or keep > 32:
        raise ValueError("draft logit keep must be in 1..32")
    mesh = local.device()
    work = fp.split_work(shape[-1] // 32, mesh, cores=CORES)
    grid = fp.core_rectangle(work, mesh)
    kernel = fp.reader_kernel(
        str(KERNEL_DIR / "reader_top.cpp"),
        grid,
        [*fp.accessor_args(local), *fp.accessor_args(result)],
        [(w.core, [local.buffer_address(), result.buffer_address(), w.start, w.count, i]) for i, w in enumerate(work)],
        named=dict(rows=rows, keep=keep),
    )
    fp.run_program(
        [local, result],
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.float32, 32 * 128 + keep * 8, 1, grid)]),
        meta=fp.program_meta("ds41_token_top", "rows_scan", rows, reads=(local,), writes=(result,), cores=len(work)),
    )


_DRAFT_READ_HOST = {}


def _mesh_candidate_words(result, rows, keep=TOP_PER_CORE):
    """One mesh read of the draft top rows. Card order follows the device tensor."""
    import numpy as np
    import torch

    host = _DRAFT_READ_HOST.get(id(result))
    if host is None:
        shape = tuple(int(n) for n in result.shape)
        host = ttnn.from_torch(
            torch.zeros(shape, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(result.device()),
        )
        _DRAFT_READ_HOST[id(result)] = host
    ttnn.copy_device_to_host_tensor(result, host, blocking=True)
    logical = 1
    for n in result.shape:
        logical *= int(n)
    buf = host.host_buffer()
    words = []
    for coord in result.device_coords():
        shard = buf.get_shard(coord)
        if shard is None:
            return None
        raw = torch.from_dlpack(shard).reshape(-1)
        if raw.numel() != logical * 4:
            return None
        words.append(raw.view(torch.int32).numpy().view(np.uint32).reshape(-1, rows, keep, 2))
    return words


def read_top_rows(result, vocabulary_per_card, rows, keep=TOP_PER_CORE):
    """Every core's kept values and tokens per row, unsorted, for a caller that re-ranks them."""
    import json
    import os

    import numpy as np
    import torch

    values, tokens = [[] for _ in range(rows)], [[] for _ in range(rows)]
    meshes = os.environ.get("QWEN38_DS41_DRAFT_READ") == "1" and not getattr(read_top_rows, "_bad", False)
    cards = None
    if meshes:
        cards = _mesh_candidate_words(result, rows, keep)
        if cards is None:
            read_top_rows._bad = True
            if not getattr(read_top_rows, "_logged", False):
                read_top_rows._logged = True
                print('{"event": "draft_read", "skip": "shape"}', flush=True)
        elif not getattr(read_top_rows, "_logged", False):
            read_top_rows._logged = True
            print(json.dumps({"event": "draft_read", "cards": len(cards)}), flush=True)
    if cards is None:
        cards = []
        for shard in ttnn.get_device_tensors(result):
            cards.append(ttnn.to_torch(shard).numpy().astype(np.uint32).reshape(-1, rows, keep, 2))
    for card, words in enumerate(cards):
        for row in range(rows):
            bits = words[:, row, :, 0].reshape(-1)
            indices = words[:, row, :, 1].reshape(-1)
            values[row].append(torch.from_numpy(bits.view(np.float32).copy()))
            tokens[row].append(torch.from_numpy(indices.astype(np.int64)) + card * vocabulary_per_card)
    return [(torch.cat(v), torch.cat(t)) for v, t in zip(values, tokens)]
