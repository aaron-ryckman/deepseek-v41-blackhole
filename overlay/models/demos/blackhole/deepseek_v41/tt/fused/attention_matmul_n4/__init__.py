# SPDX-License-Identifier: Apache-2.0
"""Own-slab matmul with four output-column workers and native K1 arithmetic."""

import os
from pathlib import Path

from ..kernel_variants import kernel_variants_enabled

SWITCH = "QWEN38_DS41_QKPV_JIT_N4"
ROOT = Path(__file__).resolve().parent
NATIVE_COMPUTE = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp"
NAMED = dict(cb_in0=0, cb_in1=1, cb_bias=3, cb_out=4, cb_intermed0=5, cb_in0_transposed=10)


def enabled(env=None):
    values = os.environ if env is None else env
    return kernel_variants_enabled() and values.get(SWITCH) == "1"


def compute_args():
    """Native reuse K1, M1/N4, subblock1x4, one matrix per worker."""
    return [1, 1, 1, 1, 1, 4, 4, 16, 1, 1, 1, 4, 4, 1, 4, 0, 0, 0]


def tile_ids(row, shard):
    """Canonical physical tile ownership, also used by host descriptor tests."""
    if row < 0 or not 0 <= shard < 4:
        raise ValueError("row must be nonnegative and shard must be 0..3")
    return (
        [row * 16 + k for k in range(16)],
        [[row * 256 + k * 16 + shard * 4 + n for n in range(4)] for k in range(16)],
        [row * 16 + shard * 4 + n for n in range(4)],
    )


def fits(left, right):
    import ttnn

    a, b = tuple(left.shape), tuple(right.shape)
    if len(a) != 4 or len(b) != 4 or a[0] != 1 or not 1 <= a[1] <= 32:
        return False
    if a[2:] != (16, 512) or b != (1, a[1], 512, 512):
        return False
    if tuple(left.padded_shape) != (1, a[1], 32, 512) or tuple(right.padded_shape) != b:
        return False
    if left.dtype not in (ttnn.bfloat16, ttnn.float32) or right.dtype != ttnn.bfloat16:
        return False
    for tensor in (left, right):
        if tensor.layout != ttnn.TILE_LAYOUT or tensor.is_sharded():
            return False
        if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            return False
    if left.device() != right.device():
        return False
    grid = left.device().compute_with_storage_grid_size()
    return a[1] * 4 <= grid.x * grid.y


def attention_matmul_n4(left, right):
    """Return FP32 DRAM output; retain all sixteen native K1 spill/reload steps.

    The compute source, subblock width, fidelity and intermediate unpack mode
    match native own-slab reuse matmul, including its default TF32 partial reload. Only independent N ownership changes.
    Four consecutive work indices form a query's WS4-compatible peer group;
    no cross-worker reduction or communication occurs in this program.
    """
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if not fits(left, right):
        raise ValueError("N4 requires interleaved DRAM own-slab TILE [1,R,16,512] x [1,R,512,512]")
    mesh, rows = left.device(), left.shape[1]
    output = fp.allocate((1, rows, 16, 512), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(rows * 4, mesh)
    cores = fp.core_rectangle(work, mesh)
    # Both input CBs retain native K1 double buffering. Output/intermediate
    # indices alias one allocation, as in the native reuse factory.
    cbs = [
        fp.cb_descriptor(0, left.dtype, fp.TILE_BYTES[left.dtype], 2, cores),
        fp.cb_descriptor(1, right.dtype, fp.TILE_BYTES[right.dtype], 8, cores),
        ttnn.CBDescriptor(
            total_size=4 * 4096,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096) for i in (4, 5)
            ],
        ),
    ]
    reader = fp.reader_kernel(
        str(ROOT / "kernels/reader.cpp"),
        cores,
        [*fp.accessor_args(left), *fp.accessor_args(right)],
        [(w.core, [w.start // 4, w.start % 4, left.buffer_address(), right.buffer_address()]) for w in work],
        named=dict(lhs_page=fp.TILE_BYTES[left.dtype]),
    )
    writer = fp.writer_kernel(
        str(ROOT / "kernels/writer.cpp"),
        cores,
        fp.accessor_args(output),
        [(w.core, [w.start // 4, w.start % 4, output.buffer_address()]) for w in work],
    )
    compute = fp.compute_kernel(
        str(fp.REPO_ROOT / NATIVE_COMPUTE),
        cores,
        compute_args(),
        defines=(("FP32_DEST_ACC_EN", "1"),),
        named=NAMED,
        fp32_dest=True,
        approx=False,
    )
    fp.run_program(
        [left, right, output],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_attention_matmul_n4",
            "native_k1_n4",
            rows,
            reads=(right,),
            partial=((left, rows * 4 * 16 * fp.TILE_BYTES[left.dtype]),),
            writes=(output,),
            cores=len(work),
            outputs=((output, left),),
        ),
    )
    return output
