# SPDX-License-Identifier: Apache-2.0
"""HC pre in the native row RMSNorm's L1 width-sharded input layout.

This first slice retains both pre arithmetic and native RMSNorm. It replaces the
interleaved pre destination, eliminating the norm's input reshard program. The
existing reader, compute and writer kernels are reused without source changes;
TensorAccessor maps writer tile ids to the width-sharded L1 allocation.
"""

import math
import os
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


def pre_shard_fits(streams, previous, *, dense=False):
    shape = tuple(streams.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1 if dense else 2] != 4:
        return False
    rows, width = shape[2 if dense else 1], shape[-1]
    return (
        1 <= rows <= 32
        and width >= 512
        and width % 512 == 0
        and streams.dtype == ttnn.bfloat16
        and streams.layout == ttnn.TILE_LAYOUT
        and tuple(previous.shape) == (1, 1, rows, 32)
        and previous.dtype == ttnn.float32
        and previous.layout == ttnn.TILE_LAYOUT
    )


def pre_to_norm_shard(streams, previous, *, dense=False):
    """Use the same pre kernel/rounding and return BF16 [1,1,R,D] in the norm's exact layout."""
    if not pre_shard_fits(streams, previous, dense=dense):
        raise ValueError("HC pre shard requires BF16 4-stream tiles, R<=32 and D divisible by 512")
    rows, width = int(streams.shape[2 if dense else 1]), int(streams.shape[-1])
    shard = ttnn.create_sharded_memory_config(
        (32, width // 16),
        ttnn.CoreGrid(x=8, y=2),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    output = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, streams.device(), shard)
    if not dense:
        from .. import hc_fast

        return hc_fast._program(
            "ds41_hc_pre_norm_shard",
            output,
            (streams, previous),
            (streams, previous),
            [streams.buffer_address(), previous.buffer_address()],
            rows,
            width,
            False,
        )
    return _band_pre(streams, previous, output, rows, width)


def _band_pre(streams, previous, output, rows, width):
    # Same _combine descriptor as band_pre: only the output allocation and metadata differ.
    from ..hc_bands import ROOT

    mesh, tiles = streams.device(), width // 32
    work = fp.split_work(tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = dict(width=tiles, bands=1, outputs=1, inputs=4)
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, 2048, 4, cores),
        fp.cb_descriptor(1, ttnn.float32, 4096, 4, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, 2048, 1, cores),
        fp.cb_descriptor(3, ttnn.float32, 4096, 1, cores),
    ]
    inputs = [streams, previous]
    reader = fp.reader_kernel(
        str(ROOT / "pre_reader.cpp"),
        cores,
        [a for tensor in inputs for a in fp.accessor_args(tensor)],
        [(w.core, [w.start, w.count, streams.buffer_address(), previous.buffer_address()]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        fp.accessor_args(output),
        [(w.core, [w.start, w.count, output.buffer_address()]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fp32_dest=True,
        dst_full_sync=False,
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    fp.run_program(
        [*inputs, output],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_hc_pre_norm_shard",
            "dense_pre",
            rows,
            reads=inputs,
            writes=(output,),
            cores=len(work),
            outputs=((output, None),),
        ),
    )
    return output


# One program: the same HC pre, then RMSNorm of the packed BF16 tiles. Off unless the switch is 1.
# A tensor this refuses keeps the default shard or unfused path. The mailbox layout matches writer.cpp:
# 128 bytes of partials per core, and the scale row at byte 14336, so 112 cores is the last fit.
# The writer runtime arguments are NoC coordinates from the mesh probe, not logical core coordinates.
SWITCH = "QWEN38_DS41_HC_PRE_NORM_FUSE"
KERNELS = Path(__file__).resolve().parent / "kernels"
PAGE = 2048
FP32_TILE = 4096
MAILBOX = 16384
SLOT = 128
SCALE_AT = 14336
MAX_CORES = SCALE_AT // SLOT


def _epsilon_ok(epsilon):
    if isinstance(epsilon, bool):
        return False
    try:
        value = float(epsilon)
    except (TypeError, ValueError):
        return False
    # eps <= 0 makes an all-zero row rsqrt(0). The unfused norm returns inf; this kernel returns 0.
    return math.isfinite(value) and value > 0.0


def _device_of(tensor):
    try:
        return tensor.device()
    except (AttributeError, RuntimeError, TypeError):
        return None


def weight_fits(weight, width):
    """Served norm weight: BF16 row-major DRAM [1, 1, width/32, 32], one tight row per hidden tile."""
    if not isinstance(width, int) or width % 32 != 0:
        return False
    try:
        memory = weight.memory_config()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    try:
        shape = tuple(weight.shape)
        dtype, layout = weight.dtype, weight.layout
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return (
        shape == (1, 1, width // 32, 32)
        and dtype == ttnn.bfloat16
        and layout == ttnn.ROW_MAJOR_LAYOUT
        and memory == ttnn.DRAM_MEMORY_CONFIG
    )


def fuse_fits(streams, previous, weight, epsilon, *, dense=False):
    """True when one fused launch can replace pre plus native RMSNorm."""
    if not pre_shard_fits(streams, previous, dense=dense) or not _epsilon_ok(epsilon):
        return False
    width = int(streams.shape[-1])
    if not weight_fits(weight, width):
        return False
    device = _device_of(streams)
    if device is None or _device_of(previous) != device or _device_of(weight) != device:
        return False
    try:
        work = fp.split_work(width // 32, device)
    except (ValueError, AttributeError, RuntimeError, TypeError):
        return False
    return 1 <= len(work) <= MAX_CORES


def _rne_enabled():
    return os.environ.get("DS41_HC_FAST_RNE") == "1" or os.environ.get("QWEN38_DS41_HC_FAST_RNE") == "1"


def _as_pair(value):
    x, y = value
    return (int(x), int(y))


def _noc_of(mesh, pairs):
    """Logical (x, y) to NoC (x, y). Identity only for the CPU stand-in mesh.

    A real mesh that cannot be probed raises. Falling back to logical coordinates hangs:
    the writer waits for an exact semaphore value, and a missed increment never completes.
    """
    wanted = [_as_pair(pair) for pair in pairs]
    if type(mesh).__name__ == "SimpleNamespace":
        return {pair: pair for pair in wanted}
    from ..hc_fast import _noc_map

    found = _noc_map(mesh)
    missing = [pair for pair in wanted if pair not in found]
    if missing:
        raise RuntimeError(f"NoC probe has no coordinate for {missing[0]}")
    return {pair: _as_pair(found[pair]) for pair in wanted}


def writer_coords(work, noc_of):
    """NoC coordinates in the order writer.cpp reads. Lane 0 is the master; the peer list includes it."""
    mapped = [_as_pair(noc_of[(item.core.x, item.core.y)]) for item in work]
    return mapped[0], [axis for pair in mapped for axis in pair]


def audit_reduce(
    work, *, grid_y, rows, dense, noc_of, master, embedded, output_pages, gamma_pages, stream_pages
):
    """Producer/consumer check of the writer reduce. Raises ValueError instead of launching.

    writer.cpp: lane 0 waits for ncores-1 increments when more than one core runs. Every other lane
    increments that master once, then waits for 1. Lane 0 then increments each embedded peer once.
    noc_semaphore_wait compares for equality. An increment aimed outside the launched NoC set leaves
    the master at 0 forever.
    """
    if isinstance(grid_y, bool) or not isinstance(grid_y, int) or grid_y < 1:
        raise ValueError("HC pre+norm reduce needs the compute grid height")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("HC pre+norm reduce needs at least one row")
    ncores = len(work)
    if ncores < 1 or ncores > MAX_CORES or ncores * SLOT > SCALE_AT:
        raise ValueError(f"HC pre+norm reduce does not fit {ncores} cores in the {MAX_CORES}-core mailbox")
    logical = []
    max_count = 0
    for lane, item in enumerate(work):
        pair = (int(item.core.x), int(item.core.y))
        if pair != (lane // grid_y, lane % grid_y):
            raise ValueError("work order is not the launched column-major split")
        logical.append(pair)
        if item.count > max_count:
            max_count = item.count
    if output_pages < max_count or gamma_pages < max_count:
        raise ValueError(
            "output or gamma circular buffer is smaller than the tiles this core holds until the reduce"
        )
    if stream_pages < (4 if dense else rows):
        raise ValueError("stream circular buffer is smaller than the pages one tile waits for")
    missing = [pair for pair in logical if pair not in noc_of]
    if missing:
        raise ValueError(f"NoC map is missing launched core {missing[0]}")
    lane_noc = [_as_pair(noc_of[pair]) for pair in logical]
    launched = set(lane_noc)
    if len(launched) != ncores:
        raise ValueError("two launched cores share a NoC coordinate")
    master_noc = _as_pair(master)
    peers = [_as_pair(item) for item in embedded]
    if len(peers) != ncores:
        raise ValueError("peer list length is not the launched core count")
    incoming = {core: 0 for core in launched}

    def add(target):
        if target not in launched:
            raise ValueError(f"semaphore increment targets {target}, which is not a launched core")
        incoming[target] += 1

    waiting = {core: 0 for core in launched}
    for lane, core in enumerate(lane_noc):
        if lane == 0:
            if ncores > 1:
                waiting[core] = ncores - 1
        else:
            waiting[core] += 1
            add(master_noc)
    if ncores > 1:
        for peer in peers[1:]:
            add(peer)
    for core, need in waiting.items():
        got = incoming[core]
        if got != need:
            raise ValueError(f"core {core} waits for {need} semaphore increments and receives {got}")
    if master_noc != lane_noc[0] or peers != lane_noc:
        raise ValueError("writer coordinates are not the NoC coordinates of the launched cores")


def pre_norm_fused(streams, previous, weight, epsilon, *, dense=False):
    """HC pre and RMSNorm in one program. Output is BF16 TILE DRAM [1, 1, R, D]."""
    if not fuse_fits(streams, previous, weight, epsilon, dense=dense):
        raise ValueError("HC pre+norm fuse does not fit these tensors")
    rows, width = int(streams.shape[2 if dense else 1]), int(streams.shape[-1])
    mesh = streams.device()
    work = fp.split_work(width // 32, mesh)
    cores = fp.core_rectangle(work, mesh)
    max_count = max(item.count for item in work)
    eps_bits = struct.unpack("<I", struct.pack("<f", float(epsilon)))[0]
    defines = [("DENSE_PRE", "1")] if dense else []
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 8 if dense else 2 * rows, cores),
        fp.cb_descriptor(1, ttnn.float32, FP32_TILE, 4 if dense else 1, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, PAGE, max_count, cores),
        fp.cb_descriptor(3, ttnn.bfloat16, 64, max_count, cores),
        fp.cb_descriptor(4, ttnn.float32, MAILBOX, 1, cores),
    ]
    if dense:
        cbs.append(fp.cb_descriptor(5, ttnn.float32, FP32_TILE, 1, cores))
    output = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    noc = _noc_of(mesh, [(item.core.x, item.core.y) for item in work])
    master, coords = writer_coords(work, noc)
    audit_reduce(
        work,
        grid_y=int(mesh.compute_with_storage_grid_size().y),
        rows=rows,
        dense=dense,
        noc_of=noc,
        master=master,
        embedded=list(zip(coords[0::2], coords[1::2])),
        output_pages=max_count,
        gamma_pages=max_count,
        stream_pages=8 if dense else 2 * rows,
    )
    ncores = len(work)
    addresses = [streams.buffer_address(), previous.buffer_address(), weight.buffer_address()]
    reader = fp.reader_kernel(
        str(KERNELS / "reader.cpp"),
        cores,
        [arg for tensor in (streams, previous, weight) for arg in fp.accessor_args(tensor)],
        [(item.core, [item.start, item.count, *addresses]) for item in work],
        defines=defines,
        named={"rows": rows, "width": width // 32},
    )
    writer = fp.writer_kernel(
        str(KERNELS / "writer.cpp"),
        cores,
        fp.accessor_args(output),
        [
            (
                item.core,
                [
                    item.start,
                    item.count,
                    output.buffer_address(),
                    lane,
                    master[0],
                    master[1],
                    ncores,
                    *coords,
                ],
            )
            for lane, item in enumerate(work)
        ],
        defines=defines,
        named={"rows": rows, "hidden": width, "eps": eps_bits},
    )
    compute = fp.compute_kernel(
        str(KERNELS / "compute.cpp"),
        cores,
        [],
        [(item.core, [item.count]) for item in work],
        defines=defines,
        named={"rows": rows, "rne": int(_rne_enabled())},
        fp32_dest=True,
        dst_full_sync=False,
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    inputs = (streams, previous, weight)
    fp.run_program(
        [*inputs, output],
        fp.program_descriptor(
            [reader, writer, compute],
            cbs=cbs,
            semaphores=[fp.semaphore_descriptor(0, cores, 0)],
        ),
        meta=fp.program_meta(
            "ds41_hc_pre_norm_fuse",
            "dense_pre" if dense else "fast_pre",
            rows,
            reads=inputs,
            writes=(output,),
            cores=ncores,
            outputs=((output, None),),
        ),
    )
    return output
