# SPDX-License-Identifier: Apache-2.0
"""HC pre and post over R rows with the same tensors as ``hc_rows`` and no RISC-V loops over values.

The reader moves whole pages and the writer writes them; everything between happens in dest with the SFPU. See
``kernels/compute.cpp``. Results round to nearest with ties away from zero, where ``hc_rows`` ties to even.
"""

import os
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ..kernel_variants import kernel_variants_enabled

from ..hc_rows import _check_stream
from .row_groups import row_groups

ROOT = Path(__file__).resolve().parent / "kernels"
# Zero every padding row the way hc_rows does: post's stream rows 4-31, the Sinkhorn tiles below the live rows.
PAD = (os.environ.get("DS41_HC_FAST_PAD") or os.environ.get("QWEN38_DS41_HC_FAST_PAD", "0")) == "1"
# Per-core runtime args for pre and post, as hc_rows has them.
RTA = (os.environ.get("DS41_HC_FAST_RTA") or os.environ.get("QWEN38_DS41_HC_FAST_RTA", "0")) == "1"
# Bench only: microseconds pre and post hold their cores, to slow a pass with the same arithmetic.
RNE = (os.environ.get("DS41_HC_FAST_RNE") or os.environ.get("QWEN38_DS41_HC_FAST_RNE", "0")) == "1"
DELAY_US = int(os.environ.get("DS41_HC_FAST_DELAY_US") or os.environ.get("QWEN38_DS41_HC_FAST_DELAY_US", "0"))
PAGE = 2048
FP32_TILE = 4096


def _program(name, out, tensors, reads, addresses, rows, width, post):
    mesh = out.device()
    tiles = width // 32
    work = fp.split_work(tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    base, extra = divmod(tiles, len(work))
    grid_y = mesh.compute_with_storage_grid_size().y
    named = [
        ("rows", rows),
        ("width", tiles),
        ("post", int(post)),
        ("pad", int(PAD)),
        ("rta", int(RTA)),
        ("delay", DELAY_US * 1350),
        ("rne", int(RNE)),
        ("grid_y", grid_y),
        ("base", base),
        ("extra", extra),
    ]
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 2 * rows, cores),
        fp.cb_descriptor(1, ttnn.float32, FP32_TILE * (2 if post else 1), 1, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, PAGE, 2, cores),
    ]
    if post:
        cbs.append(fp.cb_descriptor(3, ttnn.bfloat16, PAGE, 1, cores))
    reader = fp.reader_kernel(
        str(ROOT / ("reader_post.cpp" if post else "reader_pre.cpp")),
        cores,
        [argument for tensor in reads for argument in fp.accessor_args(tensor)],
        [(w.core, [w.start, w.count, *addresses]) for w in work] if RTA else [],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [w.start, w.count, out.buffer_address()]) for w in work] if RTA else [],
        named=named,
    )
    if not RTA:
        reader.common_runtime_args = [int(a) for a in addresses]
        writer.common_runtime_args = [int(out.buffer_address())]
    compute = fp.compute_kernel(
        str(ROOT / "compute.cpp"), cores, [], [(w.core, [w.count]) for w in work] if RTA else [], named=named, fp32_dest=True
    )
    fp.run_program(
        [*tensors, out],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(name, "hidden_tiles", rows, reads=reads, writes=(out,), cores=len(work), outputs=((out, None),)),
    )
    return out


def hc_pre_rows(streams, previous):
    rows, width = _check_stream(streams), streams.shape[-1]
    out = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, streams.device(), ttnn.DRAM_MEMORY_CONFIG)
    reads = (streams, previous)
    return _program("hc_pre_fast", out, reads, reads, [t.buffer_address() for t in reads], rows, width, False)


def hc_post_rows(x, residuals, post, comb):
    from ...kernel_capture import note_post

    if os.environ.get("QWEN38_DS41_TOPK_ROW_STRIPES") == "1":
        from ..hc_post_pages import launch as page_launch

        launched = page_launch(x, residuals, post, comb)
        if launched is not None:
            note_post("pages")
            return launched
        note_post("rows")
    else:
        note_post("off")
    rows, width = _check_stream(residuals), residuals.shape[-1]
    if tuple(x.shape) != (1, 1, rows, width) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError("HC post rows requires BF16 TILE [1,1,R,D]")
    output = fp.allocate((1, rows, 4, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG)
    reads = (residuals, post, comb, x)
    return _program("hc_post_fast", output, reads, reads, [t.buffer_address() for t in reads], rows, width, True)


def hc_project_rows(streams, columns, *, norm_eps=1e-20, variant="baseline", zones=False):
    """Mixes FP32 TILE [1,1,R,32] from BF16 streams [1,R,4,D]. ``columns`` is the projection as FP32 [24,20480]."""
    if variant not in ("baseline", "static_sfpu", "row_groups_2", "row_groups_3", "shared_weights_3"):
        raise ValueError("Unknown HC projection variant")
    if (
        variant == "baseline"
        and kernel_variants_enabled()
        and os.environ.get("QWEN38_DS41_HC_ROW_GROUPS", "0") == "3"
    ):
        variant = "row_groups_3"
    defines = [("HC_PROJECT_ZONES", "1")] if zones else []
    rows, width = _check_stream(streams), streams.shape[-1]
    if tuple(columns.shape)[-2:] != (24, 20480) or width != 5120:
        raise ValueError("HC projection requires [24,20480] weights and D=5120")
    if (variant == "row_groups_3" and rows in (5, 9) and kernel_variants_enabled()
            and os.environ.get("QWEN38_DS41_HC_WEIGHT_SHARE", "0") == "1"):
        variant = "shared_weights_3"
    if variant == "shared_weights_3":
        if rows not in (5, 9):
            raise ValueError("Shared HC weights require 5 or 9 rows")
        return _project_grouped(streams, columns, rows, width, norm_eps, 3, zones, shared_weights=True)
    if variant in ("row_groups_2", "row_groups_3") and rows in (5, 9):
        return _project_grouped(streams, columns, rows, width, norm_eps, int(variant[-1]), zones)
    if variant.startswith("row_groups_"):
        variant = "baseline"
    mesh = streams.device()
    work = fp.split_work(32, mesh, cores=32)
    cores = fp.core_rectangle(work, mesh)
    master = _noc_map(mesh)[(work[0].core.x, work[0].core.y)]
    out = fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    pages = ((1, FP32_TILE, 20), (4, FP32_TILE, 1), (8, FP32_TILE, 2 * rows), (9, FP32_TILE, 1), (10, 128, 1), (11, FP32_TILE, 1))
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 5, cores)]
    cbs += [fp.cb_descriptor(i, ttnn.float32, size, n, cores) for i, size, n in pages]
    eps_bits = struct.unpack("I", struct.pack("f", norm_eps))[0]
    named = [("rows", rows), ("width", width // 32), ("eps", eps_bits)]
    reader = fp.reader_kernel(
        str(ROOT / "project_reader.cpp"),
        cores,
        [*fp.accessor_args(streams), *fp.accessor_args(columns)],
        [(w.core, [columns.buffer_address(), i, streams.buffer_address()]) for i, w in enumerate(work)],
        named=named,
        defines=defines,
    )
    compute = fp.compute_kernel(
        str(ROOT / ("project_static_compute.cpp" if variant == "static_sfpu" else "project_compute.cpp")),
        cores,
        [],
        runtime_args=[(w.core, [i]) for i, w in enumerate(work)],
        named=named,
        defines=defines,
        fp32_dest=True,
        unpack_to_dest_fp32=(1, 8),
    )
    writer = fp.writer_kernel(
        str(ROOT / "project_writer.cpp"),
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), i, *master]) for i, w in enumerate(work)],
        named=named,
        defines=defines,
    )
    fp.run_program(
        [streams, columns, out],
        fp.program_descriptor(
            [reader, compute, writer],
            cbs=cbs,
            semaphores=[fp.semaphore_descriptor(0, cores), fp.semaphore_descriptor(1, cores)],
        ),
        meta=fp.program_meta(
            "hc_project_fast" if variant == "baseline" else "hc_project_static", "split_hidden_32", rows, reads=(streams, columns), writes=(out,), cores=32, outputs=((out, None),)
        ),
    )
    return out



def _project_grouped(streams, columns, rows, width, norm_eps, groups, zones, *, shared_weights=False):
    """Replicate the ordered 32-lane reduction over disjoint contiguous row groups."""
    mesh = streams.device()
    work = fp.split_work(32 * groups, mesh, cores=32 * groups)
    cores = fp.core_rectangle(work, mesh)
    schedule = row_groups(rows, groups)
    capacity = max(count for _, count in schedule)
    noc = _noc_map(mesh)
    masters = [noc[(work[32 * group].core.x, work[32 * group].core.y)] for group in range(groups)]
    out = fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    pages = ((1, FP32_TILE, 20), (4, FP32_TILE, 1), (8, FP32_TILE, 2 * capacity),
             (9, FP32_TILE, 1), (10, 128, 1), (11, FP32_TILE, 1))
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, PAGE, 5, cores)]
    cbs += [fp.cb_descriptor(index, ttnn.float32, size, count, cores) for index, size, count in pages]
    eps_bits = struct.unpack("I", struct.pack("f", norm_eps))[0]
    named = [("rows", capacity), ("global_rows", rows), ("width", width // 32), ("eps", eps_bits)]
    defines = [("HC_PROJECT_ZONES", "1")] if zones else []
    reader_args, compute_args, writer_args = [], [], []
    for index, worker in enumerate(work):
        group, lane = divmod(index, 32)
        first, count = schedule[group]
        args = [columns.buffer_address(), lane, streams.buffer_address(), count, first]
        if shared_weights:
            # Every core has the same CB layout. Only group zero publishes each
            # shard; peers use physical coordinates on the reader's NoC zero.
            peers = [noc[(work[32 * peer + lane].core.x, work[32 * peer + lane].core.y)] for peer in (1, 2)]
            args += [group, *peers[0], *peers[1]]
        reader_args.append((worker.core, args))
        compute_args.append((worker.core, [lane, count]))
        writer_args.append((worker.core, [out.buffer_address(), lane, *masters[group], count, first]))
    reader_source = "project_shared_reader.cpp" if shared_weights else "project_group_reader.cpp"
    reader = fp.reader_kernel(str(ROOT / reader_source), cores,
        [*fp.accessor_args(streams), *fp.accessor_args(columns)], reader_args, named=named, defines=defines)
    compute = fp.compute_kernel(str(ROOT / "project_group_compute.cpp"), cores, [], compute_args,
        named=named, defines=defines, fp32_dest=True, unpack_to_dest_fp32=(1, 8))
    writer = fp.writer_kernel(str(ROOT / "project_group_writer.cpp"), cores, fp.accessor_args(out), writer_args,
        named=named, defines=defines)
    semaphores = [fp.semaphore_descriptor(0, cores), fp.semaphore_descriptor(1, cores)]
    if shared_weights:
        semaphores.append(fp.semaphore_descriptor(2, cores))
    fp.run_program([streams, columns, out], fp.program_descriptor([reader, compute, writer], cbs=cbs,
        semaphores=semaphores),
        meta=fp.program_meta("hc_project_shared_weights_3" if shared_weights else "hc_project_groups_" + str(groups), "replicated_hidden_32", rows,
            reads=(streams, columns), writes=(out,), cores=32 * groups, outputs=((out, None),)))
    return out

_NOC = {}


def _noc_map(mesh):
    if id(mesh) not in _NOC:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused.gr_read import noc_map

        _NOC[id(mesh)] = noc_map(mesh)
    return _NOC[id(mesh)]


def hc_split_sinkhorn(mixes, scale, base, *, prompt=False):
    """Same results as ``hc_sinkhorn``. The affine runs in the SFPU, since a float on a data core is a library call, and
    only live rows are moved: the coefficient tiles hold garbage below them."""
    rows = tuple(mixes.shape)[-2]
    if (
        kernel_variants_enabled()
        and os.environ.get("QWEN38_DS41_HC_SINKHORN_ROW_PARALLEL", "0") == "1"
        and rows in (5, 9)
        and not PAD
    ):
        from .sinkhorn_parallel import run

        return run(mixes, scale, base)
    if (
        prompt
        and kernel_variants_enabled()
        and os.environ.get("QWEN38_DS41_HC_PROMPT_SINKHORN_ROWS", "0") == "1"
        and rows == 32
        and not PAD
    ):
        from .sinkhorn_parallel import run

        return run(mixes, scale, base)
    mesh = mixes.device()
    outs = [fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh) for _ in range(3)]
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    named = [("rows", rows), ("cb_work", 1), ("cb_out", 2), ("pad", int(PAD))]
    cbs = [fp.cb_descriptor(i, ttnn.float32, FP32_TILE, 1, cores) for i in (0, 1, 2)]
    cbs.append(fp.cb_descriptor(4, ttnn.float32, 256, 1, cores))
    inputs = (mixes, scale, base)
    reader = fp.reader_kernel(
        str(ROOT / "sinkhorn_reader.cpp"),
        cores,
        [argument for tensor in inputs for argument in fp.accessor_args(tensor)],
        [(core, [t.buffer_address() for t in inputs])],
        named=named,
    )
    writer = fp.writer_kernel(
        str(ROOT / "sinkhorn_writer.cpp"),
        cores,
        [argument for tensor in outs for argument in fp.accessor_args(tensor)],
        [(core, [t.buffer_address() for t in outs])],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT.parent.parent / "hc_sinkhorn/kernels/compute.cpp"),
        cores,
        [],
        [(core, [1])],
        defines=[("HC_SINKHORN_AFFINE", "1")],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(1,),
    )
    fp.run_program(
        [*inputs, *outs],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "hc_sinkhorn_fast", "one_core", rows, reads=inputs, writes=outs, cores=1, outputs=tuple((t, None) for t in outs)
        ),
    )
    return tuple(outs)


def hc_mixes_rows(streams, hc):
    """Joint FP32 pre, post and comb [1,1,R,32], one Sinkhorn program for all rows. QWEN38_DS41_HC_FAST_OPS with
    ``project`` or ``sinkhorn`` (and not ``mixes``) keeps the other one on the row kernels."""
    from .. import hc_rows
    from ..hc_sinkhorn import hc_split_sinkhorn as rows_sinkhorn

    ops = os.environ.get("DS41_HC_FAST_OPS") or os.environ.get("QWEN38_DS41_HC_FAST_OPS", "mixes,pre,post")
    fast_project = "mixes" in ops or "project" in ops
    fast_sinkhorn = "mixes" in ops or "sinkhorn" in ops
    if fast_project:
        mixes = hc_project_rows(streams, hc.fn_columns, norm_eps=hc.config.norm_eps)
    else:
        mixes = hc_rows.hc_project_rows(streams, hc.fn, norm_eps=hc.config.norm_eps)
    return (hc_split_sinkhorn if fast_sinkhorn else rows_sinkhorn)(mixes, hc.fused_scale, hc.fused_base)
