# SPDX-License-Identifier: Apache-2.0
"""One program for sqrtsoftplus, biased top-6 and unbiased normalization.

The reader extracts each lane's live logits into a compact FP32 tile. SFPU
runs the standard softplus and sqrt APIs with exact FP32 unpack. The writer ranks
FP32 score+bias, retaining unbiased scores, and emits BF16 weights/uint16 ids.
Each token uses three cores over disjoint 128-expert ranges. The first core
merges their six-candidate lists through NoC mailboxes and a semaphore. Ties
select the lower expert id. Padded experts never
participate. This intentionally avoids the BF16 score quantization required by
generalized_moe_gate; the Qwen tail's softmax ranks cannot express correction bias.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL_DIR = Path("models/demos/blackhole/deepseek_v41/tt/fused/router_tail/kernels")
CBS = (("cb_in", 0), ("cb_bias", 1), ("cb_scores", 2), ("cb_stage", 3))


_NOC_MAPS = {}
_CORE_GRIDS = {}


def router_tail_prepare(mesh):
    """Probe NoC coordinates once before trace capture, reusing the Qwen helper."""
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.gr_read import noc_map

    _NOC_MAPS[id(mesh)] = noc_map(mesh)
    grid = mesh.compute_with_storage_grid_size()
    _CORE_GRIDS[id(mesh)] = (grid.x, grid.y)


def _validate_routing_outputs(routing_outputs, rows, mesh):
    if not isinstance(routing_outputs, (tuple, list)) or len(routing_outputs) != 2:
        raise ValueError("routing outputs must be a weights/picks pair")
    required = ("shape", "dtype", "layout", "device", "is_allocated", "memory_config")
    if any(not all(hasattr(tensor, name) for name in required) for tensor in routing_outputs):
        raise ValueError("routing outputs must be allocated device tensors")
    memory = routing_outputs[0].memory_config()
    if (memory.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            or memory.buffer_type != ttnn.BufferType.L1):
        raise ValueError("routing outputs must be height-sharded L1")
    shard = memory.shard_spec
    if (shard is None or tuple(shard.shape) != (rows, 6)
            or shard.orientation != ttnn.ShardOrientation.ROW_MAJOR
            or len(ttnn.corerange_to_cores(shard.grid)) != 1):
        raise ValueError("routing outputs require one row-major [rows,6] shard")
    for tensor, dtype in zip(routing_outputs, (ttnn.bfloat16, ttnn.uint16)):
        if (tuple(tensor.shape) != (rows, 6) or tensor.dtype != dtype
                or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
                or tensor.device() != mesh or not tensor.is_allocated()
                or tensor.memory_config() != memory):
            raise ValueError("routing output tensor contract differs")


def _validate_router_io(tensors, mesh):
    if mesh is None or len(tensors) < 2:
        raise ValueError("router GenericOp requires an input and an output")
    if any(tensor.device() != mesh or not tensor.is_allocated() for tensor in tensors):
        raise ValueError("router GenericOp tensors must be allocated on the same device")


def fused_router_tail(logits, bias, *, lanes=3, top_k=6, debug_scores=False, picks_output=None, weights_output=None,
                      routing_outputs=None):
    shape = tuple(int(v) for v in logits.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != 512 or not 1 <= shape[-2] <= 32:
        raise ValueError("router logits must have shape [1,1,rows (1..32),512]")
    if logits.dtype != ttnn.float32 or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError("router logits must be FP32 TILE")
    if tuple(bias.shape) != (1, 1, 1, 512) or bias.dtype != ttnn.float32 or bias.layout != ttnn.TILE_LAYOUT:
        raise ValueError("router bias must be FP32 TILE [1,1,1,512]")
    if lanes not in (1, 3):
        raise ValueError("router tail lanes must be 1 or 3")
    if not 6 <= top_k <= 16:
        raise ValueError("top_k must be in 6..16")
    rows = shape[-2]
    mesh = logits.device()
    if routing_outputs is not None:
        _validate_routing_outputs(routing_outputs, rows, mesh)
    if id(mesh) not in _NOC_MAPS:
        raise RuntimeError("call router_tail_prepare(mesh) before fused router execution")
    noc = _NOC_MAPS.get(id(mesh), {})
    weights = (
        fp.allocate((rows, 1, 1, 6), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh) if weights_output is None else weights_output
    )
    picks = (
        fp.allocate((rows, 1, 1, 6), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh) if picks_output is None else picks_output
    )
    topk = picks if top_k == 6 else fp.allocate((rows, 1, 1, top_k), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    score_output = fp.allocate((rows, 1, 1, 384), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh) if debug_scores else None
    grid_width, grid_height = _CORE_GRIDS[id(mesh)]
    if rows * lanes > grid_width * grid_height:
        raise ValueError("router tail requires more worker cores than available")
    width = min(rows * lanes, grid_width)
    core_list = [ttnn.CoreCoord(i % width, i // width) for i in range(rows * lanes)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
    cbs = [fp.cb_descriptor(index, ttnn.float32, 4096, 1, grid) for _, index in CBS]
    named = [*CBS, ("experts_per_lane", 384 // lanes), ("lanes", lanes), ("top_k", top_k)]
    reader = fp.reader_kernel(
        str(KERNEL_DIR / "reader.cpp"),
        grid,
        [*fp.accessor_args(logits), *fp.accessor_args(bias)],
        [(c, [logits.buffer_address(), bias.buffer_address(), r // lanes, r % lanes]) for r, c in enumerate(core_list)],
        named=named,
    )
    writer = fp.writer_kernel(
        str(KERNEL_DIR / "writer.cpp"),
        grid,
        [
            *fp.accessor_args(weights),
            *fp.accessor_args(picks),
            *fp.accessor_args(topk),
            *(fp.accessor_args(score_output) if debug_scores else []),
            *(argument for tensor in (routing_outputs or ()) for argument in fp.accessor_args(tensor)),
        ],
        [
            (
                c,
                [
                    weights.buffer_address(),
                    picks.buffer_address(),
                    r // lanes,
                    r % lanes,
                    noc.get((core_list[(r // lanes) * lanes].x, core_list[(r // lanes) * lanes].y), (0, 0))[0],
                    noc.get((core_list[(r // lanes) * lanes].x, core_list[(r // lanes) * lanes].y), (0, 0))[1],
                    topk.buffer_address(),
                    *([score_output.buffer_address()] if debug_scores else []),
                    *([tensor.buffer_address() for tensor in routing_outputs] if routing_outputs is not None else []),
                ],
            )
            for r, c in enumerate(core_list)
        ],
        named=named,
        defines=([("DEBUG_SCORES", "1")] if debug_scores else [])
        + ([("ROUTING_OUTPUTS", "1")] if routing_outputs is not None else []),
    )
    compute = fp.compute_kernel(
        str(KERNEL_DIR / "compute.cpp"),
        grid,
        [],
        named=named,
        defines=[("INP_FLOAT32", "1")],
        fp32_dest=True,
        approx=False,
        unpack_to_dest_fp32=(0,),
    )
    outputs = (weights, picks) if top_k == 6 else (weights, picks, topk)
    if debug_scores:
        outputs = (*outputs, score_output)
    writes = (*outputs, *(routing_outputs or ()))
    meta = fp.program_meta(
        "ds41_router_tail",
        f"{lanes}_cores_per_row_top{top_k}" + ("_debug_scores" if debug_scores else ""),
        rows,
        partial=((logits, rows * 384 * 4), (bias, rows * 384 * 4)),
        writes=writes,
        cores=rows * lanes,
        outputs=tuple((value, None) for value in writes),
    )
    io_tensors = [logits, bias, *writes]
    _validate_router_io(io_tensors, mesh)
    fp.run_program(
        io_tensors,
        fp.program_descriptor([reader, writer, compute], cbs=cbs, semaphores=[fp.semaphore_descriptor(0, grid)]),
        meta=meta,
    )
    return outputs
