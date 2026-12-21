# SPDX-License-Identifier: Apache-2.0
"""HC over whole tile bands of a prompt pass, on streams kept as [1,4,R,D].

A row of tile holds 32 tokens, so a stream's hidden tile carries a band of tokens and one
pass over the tile serves them all. The per-token kernels in ``hc_rows`` keep [1,R,4,D] and
take a page per token. Coefficients are FPU broadcasts, so they lose their low bits: this
path is for prompt rows, and is not bit-exact with ``hc_rows``.
"""

import os
import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from ..kernel_variants import kernel_variants_enabled

ROOT = Path(__file__).resolve().parent / "kernels"
STREAMS = 4
LANES = 32
TILE_BYTES = 2048
FP32_BYTES = 4096


def _bands(rows):
    return (rows + 31) // 32


def _combine(streams, x, coefficients, outputs, output, reader_source, *, rows):
    """One program: each hidden tile reads the stream tiles, and x if any, and writes ``outputs`` tiles."""
    width = tuple(streams.shape)[-1] // 32
    bands = _bands(rows)
    mesh = streams.device()
    work = fp.split_work(width, mesh)
    cores = fp.core_rectangle(work, mesh)
    inputs = STREAMS + int(x is not None)
    named = [("width", width), ("bands", bands), ("outputs", outputs), ("inputs", inputs)]
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, inputs, cores),
        fp.cb_descriptor(1, ttnn.float32, FP32_BYTES, outputs * inputs, cores),
        fp.cb_descriptor(2, ttnn.bfloat16, TILE_BYTES, outputs, cores),
        fp.cb_descriptor(3, ttnn.float32, FP32_BYTES, len(coefficients), cores),
    ]
    tensors = [streams, *([x] if x is not None else []), *coefficients]
    reader = fp.reader_kernel(
        str(ROOT / reader_source),
        cores,
        [argument for tensor in tensors for argument in fp.accessor_args(tensor)],
        [(w.core, [w.start, w.count, *[tensor.buffer_address() for tensor in tensors]]) for w in work],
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
        dst_full_sync=inputs == 5,
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    fp.run_program(
        [*tensors, output],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_hc_bands",
            "hidden_tiles",
            rows,
            reads=tensors,
            writes=(output,),
            cores=len(work),
            outputs=((output, None),),
        ),
    )
    return output


def band_pre(streams, previous):
    """Collapse streams [1,4,R,D] into BF16 [1,1,R,D]; ``previous`` is FP32 [1,1,R,32]."""
    _, _, rows, width = tuple(streams.shape)
    out = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, streams.device(), ttnn.DRAM_MEMORY_CONFIG)
    return _combine(streams, None, [previous], 1, out, "pre_reader.cpp", rows=rows)


def band_post(x, residual, post, comb):
    """New streams from BF16 [1,1,R,D] and [1,4,R,D]; post and comb are FP32 [1,1,R,32]."""
    _, _, rows, width = tuple(residual.shape)
    mesh = residual.device()
    out = fp.allocate((1, STREAMS, rows, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    return _combine(residual, x, [post, comb], STREAMS, out, "post_reader.cpp", rows=rows)


def band_project(streams, fn, *, norm_eps=1e-20, _sinkhorn=None, prompt=False):
    """Mixes FP32 [1,1,R,32] from streams [1,4,R,D].

    Lanes keep a matmul per K tile and each token's energy. The internal
    ``_sinkhorn`` tail returns coefficient tensors directly from the partials.
    """
    _, _, rows, width = tuple(streams.shape)
    size = STREAMS * width
    if tuple(fn.shape)[-2:] != (size, 24):
        raise ValueError("HC projection requires transposed [K,24] weights")
    mesh = streams.device()
    bands = _bands(rows)
    tiles = width // 32
    work = fp.split_work(LANES, mesh, cores=LANES)
    cores = fp.core_rectangle(work, mesh)
    partial = fp.allocate((1, LANES, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    named = [("bands", bands), ("width", tiles)]
    pages = ((1, 20), (2, 1), (3, 20), (4, 1), (6, 1))
    cbs = [
        fp.cb_descriptor(0, ttnn.bfloat16, TILE_BYTES, 20, cores),
        *[fp.cb_descriptor(i, ttnn.float32, FP32_BYTES, n, cores) for i, n in pages],
    ]
    reader = fp.reader_kernel(
        str(ROOT / "project_reader.cpp"),
        cores,
        [*fp.accessor_args(streams), *fp.accessor_args(fn)],
        [(w.core, [streams.buffer_address(), fn.buffer_address(), i]) for i, w in enumerate(work)],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "project_compute.cpp"),
        cores,
        [],
        [],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(3,),
        fidelity=ttnn.MathFidelity.HiFi4,
    )
    writer = fp.writer_kernel(
        str(ROOT / "project_writer.cpp"),
        cores,
        fp.accessor_args(partial),
        [(w.core, [partial.buffer_address(), i]) for i, w in enumerate(work)],
        named=named,
    )
    fp.run_program(
        [streams, fn, partial],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_hc_band_project",
            "split_k_32",
            rows,
            reads=(streams, fn),
            writes=(partial,),
            cores=LANES,
            outputs=((partial, None),),
        ),
    )
    if _sinkhorn is not None:
        from ..hc_fold_sinkhorn import fold_sinkhorn

        return fold_sinkhorn(partial, *_sinkhorn, rows=rows, size=size, norm_eps=norm_eps)
    return _fold(partial, rows, bands, size, norm_eps, **({"prompt": True} if prompt else {}))


def _fold(partial, rows, bands, size, norm_eps, *, prompt=False):
    """One core per band sums the lanes and normalizes by each token's root mean square."""
    mesh = partial.device()
    out = fp.allocate((1, 1, rows, 32), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    row_shards = int(os.environ.get("QWEN38_DS41_HC_BAND_FOLD_SHARDS", "1"))
    if (
        prompt
        and kernel_variants_enabled()
        and rows == 32
        and bands == 1
        and size == 20480
        and os.environ.get("QWEN38_DS41_HC_PROMPT_FOLD_SHARDS", "0") == "32"
    ):
        row_shards = 32
    if row_shards not in (1, 2, 4, 8, 16, 32):
        raise ValueError("HC band fold shards must divide a tile into powers of two")
    work = fp.split_work(bands * row_shards, mesh, cores=bands * row_shards)
    cores = fp.core_rectangle(work, mesh)
    named = [("bands", bands), ("lanes", LANES)]
    cbs = [fp.cb_descriptor(i, ttnn.float32, FP32_BYTES, 1, cores) for i in (0, 1)]
    reader = fp.reader_kernel(
        str(ROOT / "fold_reader.cpp"),
        cores,
        fp.accessor_args(partial),
        [(w.core, [partial.buffer_address(), w.start // row_shards]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        str(ROOT / "fold_compute.cpp"), cores, [], [], named=named, fp32_dest=True, unpack_to_dest_fp32=(0,)
    )
    bits = [struct.unpack("I", struct.pack("f", value))[0] for value in (1.0 / size, norm_eps)]
    writer = fp.writer_kernel(
        str(ROOT / ("fold_writer.cpp" if row_shards == 1 else "fold_row_shards_writer.cpp")),
        cores,
        fp.accessor_args(out),
        [
            (
                w.core,
                [out.buffer_address(), w.start // row_shards, *bits]
                + ([] if row_shards == 1 else [(w.start % row_shards) * (32 // row_shards), 32 // row_shards]),
            )
            for w in work
        ],
        named=named,
    )
    fp.run_program(
        [partial, out],
        fp.program_descriptor([reader, compute, writer], cbs=cbs),
        meta=fp.program_meta(
            "ds41_hc_band_fold",
            "bands" if row_shards == 1 else "band_row_shards",
            rows,
            reads=(partial,),
            writes=(out,),
            cores=len(work),
            outputs=((out, None),)
        ),
    )
    return out


def band_mixes(streams, hc, *, prompt=False):
    """Joint FP32 pre, post and comb [1,1,R,32], one Sinkhorn program for all rows."""
    from ..hc_sinkhorn import hc_split_sinkhorn

    # Fold sharding uses its own program.
    if (
        os.environ.get("QWEN38_DS41_HC_FOLD_SINKHORN") == "1"
        and os.environ.get("QWEN38_DS41_HC_BAND_FOLD_SHARDS", "1") == "1"
    ):
        return band_project(
            streams, hc.fn, norm_eps=hc.config.norm_eps, _sinkhorn=(hc.fused_scale, hc.fused_base)
        )

    # Same coefficient-tile contract; keep the existing path for other band counts.
    enabled = os.environ.get("QWEN38_DS41_HC_BAND_FAST_SINKHORN", "0") == "1"
    if enabled and 1 <= int(streams.shape[-2]) <= 32:
        from ..hc_fast import hc_split_sinkhorn as hc_split_sinkhorn_fast

        hc_split_sinkhorn = hc_split_sinkhorn_fast
    mixes = band_project(streams, hc.fn, norm_eps=hc.config.norm_eps, **({"prompt": True} if prompt else {}))
    extra = {"prompt": True} if prompt and enabled and 1 <= int(streams.shape[-2]) <= 32 else {}
    return hc_split_sinkhorn(mixes, hc.fused_scale, hc.fused_base, **extra)
