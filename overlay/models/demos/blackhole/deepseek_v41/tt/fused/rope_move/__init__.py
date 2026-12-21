# SPDX-License-Identifier: Apache-2.0
"""Copy row/head tiles and rotate their final 64 channels in one program.

The prefix is a BF16 bit copy. The tail uses the existing RoPE SFPI pair
instructions and explicit BF16 nearest-even rounding at the original boundary.
Inputs and outputs are distinct; each output tile has exactly one owner.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"


def fits(value, phases, *, heads=None, head_dim=None, groups=None):
    """Check the interleaved DRAM geometry before replacing an adjacent pair.

    ``heads`` and ``head_dim`` select rows-to-heads; ``groups`` selects the
    inverse heads-to-groups move. The caller owns the feature switch.
    """
    shape = tuple(value.shape)
    if len(shape) != 4 or shape[0] != 1:
        return False
    if groups is None:
        if not isinstance(heads, int) or not isinstance(head_dim, int):
            return False
        rows, dim = shape[2], head_dim
        if shape[1] != 1 or shape[3] != heads * dim:
            return False
    else:
        if not isinstance(groups, int) or groups not in (1, 2) or heads is not None or head_dim is not None:
            return False
        rows, heads, dim = shape[1:]
        if heads % groups:
            return False
    padded = (1, 1, 32, heads * dim) if groups is None else (1, rows, 32, dim)
    return (
        tuple(value.padded_shape) == padded
        and 1 <= rows <= 32
        and 1 <= heads <= 32
        and 64 <= dim <= 512
        and dim % 32 == 0
        and value.dtype == ttnn.bfloat16
        and value.layout == ttnn.TILE_LAYOUT
        and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        and tuple(phases.shape) == (1, 1, rows, 64)
        and phases.dtype == ttnn.float32
        and phases.layout == ttnn.ROW_MAJOR_LAYOUT
        and phases.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        and value.device() == phases.device()
    )


def _run(value, phases, outputs, *, rows, inner, outer, dim, group, inverse):
    mesh = value.device()
    # Preserve the copy mover's tile parallelism. Only the two tail tiles
    # per band enter compute; prefix-only owners have zero compute work.
    tiles_wide = dim // 32
    work = fp.split_work(outer * tiles_wide, mesh)
    tail_counts = [sum(unit % tiles_wide >= tiles_wide - 2 for unit in range(w.start, w.start + w.count)) for w in work]
    cores = fp.core_rectangle(work, mesh)
    named = [
        ("inner", inner),
        ("outer", outer),
        ("group", group),
        ("rows", rows),
        ("tiles_wide", dim // 32),
        ("inverse", int(inverse)),
    ]
    cbs = [
        fp.cb_descriptor(0, ttnn.float32, 4096, 2, cores),
        fp.cb_descriptor(1, ttnn.float32, 4096, 1, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, 2048, 1, cores),
        fp.cb_descriptor(3, ttnn.float32, rows * 256, 1, cores),
        fp.cb_descriptor(4, ttnn.bfloat16, 2048, 1, cores),
        fp.cb_descriptor(5, ttnn.bfloat16, inner * 128, 1, cores),
    ]
    output_args = [outputs[0].buffer_address(), outputs[-1].buffer_address()]
    reader = fp.reader_kernel(
        str(ROOT / "reader.cpp"),
        cores,
        [*fp.accessor_args(value), *fp.accessor_args(phases), *fp.accessor_args(outputs[0])],
        [(w.core, [value.buffer_address(), phases.buffer_address(), *output_args, w.start, w.count]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        fp.accessor_args(outputs[0]),
        [(w.core, [*output_args, w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"),
        cores,
        [],
        [(w.core, [count]) for w, count in zip(work, tail_counts)],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(0,),
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    # Every gathered BF16 half-face reads a 64-byte aligned pair of rows and
    # retains one 32-byte row. Phases are reread once per active core.
    fp.run_program(
        [value, phases, *outputs],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_rope_move",
            "heads_to_groups" if inverse else "rows_to_heads",
            rows,
            partial=(
                (value, outer * (dim // 32) * inner * 128),
                (phases, sum(count > 0 for count in tail_counts) * rows * 256),
            ),
            writes=outputs,
            cores=len(work),
        ),
    )
    topology = value.tensor_topology()
    for output in outputs:
        output.update_tensor_topology(topology)


def rope_rows_to_heads(value, phases, heads, head_dim):
    """[1,1,R,H*D] -> [1,R,H,D], with forward RoPE on the tail."""
    if not fits(value, phases, heads=heads, head_dim=head_dim):
        raise ValueError("RoPE rows-to-heads requires BF16 DRAM tiles and matching FP32 phase rows")
    rows = value.shape[2]
    output = fp.allocate((1, rows, heads, head_dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, value.device())
    _run(value, phases, [output], rows=rows, inner=heads, outer=rows, dim=head_dim, group=rows, inverse=False)
    return output


def rope_heads_to_groups(value, phases, groups):
    """[1,R,H,D] -> G [1,1,R,H/G*D] tensors, with inverse tail RoPE."""
    if not fits(value, phases, groups=groups):
        raise ValueError("RoPE heads-to-groups requires BF16 DRAM tiles and one or two equal groups")
    _, rows, heads, dim = tuple(value.shape)
    each = heads // groups
    outputs = [
        fp.allocate((1, 1, rows, each * dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, value.device()) for _ in range(groups)
    ]
    _run(value, phases, outputs, rows=rows, inner=rows, outer=heads, dim=dim, group=each, inverse=True)
    return outputs
