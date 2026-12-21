# SPDX-License-Identifier: Apache-2.0
"""Four N workers with K2/full-FP32 partials; explicit-grid use changes precision."""

import os

from . import NAMED, NATIVE_COMPUTE, ROOT, enabled as legacy_enabled, fits

SWITCH = "QWEN38_DS41_QKPV_NATIVE_N4"
MODES = ("k1_fp32", "k2_fp32")


def native_enabled(env=None):
    values = os.environ if env is None else env
    return legacy_enabled(values) and values.get(SWITCH) == "1"


def native_kwargs_match(kwargs):
    """Require compatible output and compute settings before full-FP32 dispatch."""
    import ttnn

    if set(kwargs) - {"dtype", "compute_kernel_config", "core_grid", "memory_config"}:
        return False
    if (
        kwargs.get("dtype") != ttnn.float32
        or kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG) != ttnn.DRAM_MEMORY_CONFIG
    ):
        return False
    compute = kwargs.get("compute_kernel_config")
    return compute is not None and (
        getattr(compute, "math_fidelity", None) == ttnn.MathFidelity.HiFi4
        and getattr(compute, "math_approx_mode", None) is False
        and getattr(compute, "fp32_dest_acc_en", None) is True
        and getattr(compute, "packer_l1_acc", False) is False
        and getattr(compute, "dst_full_sync_en", False) is False
    )


def compute_args(mode="k2_fp32"):
    if mode == "k1_fp32":
        return [1, 1, 1, 1, 1, 4, 4, 16, 1, 1, 1, 4, 4, 1, 4, 0, 0, 0]
    if mode == "k2_fp32":
        return [2, 1, 2, 2, 1, 8, 4, 8, 1, 1, 1, 4, 4, 1, 4, 0, 0, 0]
    raise ValueError("Unknown native N4 precision mode")


def tile_ids(row, shard, mode="k2_fp32"):
    """Return LHS tiles, ordered RHS K blocks, and final output tile ownership."""
    compute_args(mode)
    if row < 0 or not 0 <= shard < 4:
        raise ValueError("row must be nonnegative and shard must be in 0..3")
    width = 2 if mode == "k2_fp32" else 1
    return (
        [row * 16 + k for k in range(16)],
        [
            [row * 256 + k * 16 + shard * 4 + n for k in range(start, start + width) for n in range(4)]
            for start in range(0, 16, width)
        ],
        [row * 16 + shard * 4 + n for n in range(4)],
    )


def native_attention_matmul_n4(left, right, mode="k2_fp32"):
    """Use native compute and full FP32 CB5 reloads, with K2 or diagnostic K1."""
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    args = compute_args(mode)
    if not fits(left, right) or left.shape[1] not in (5, 9):
        raise ValueError("Native N4 requires served R5/R9 interleaved DRAM own-slab TILE operands")
    mesh, rows = left.device(), left.shape[1]
    block = 2 if mode == "k2_fp32" else 1
    output = fp.allocate((1, rows, 16, 512), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(rows * 4, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, left.dtype, fp.TILE_BYTES[left.dtype], 2 * block, cores),
        fp.cb_descriptor(1, right.dtype, fp.TILE_BYTES[right.dtype], 8 * block, cores),
        ttnn.CBDescriptor(
            total_size=4 * 4096,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096) for i in (4, 5)
            ],
        ),
    ]
    reader = fp.reader_kernel(
        str(ROOT / "kernels" / ("reader_native_k2.cpp" if block == 2 else "reader.cpp")),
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
        args,
        defines=(("FP32_DEST_ACC_EN", "1"),),
        named=NAMED,
        fp32_dest=True,
        approx=False,
        unpack_to_dest_fp32=(5,),
    )
    fp.run_program(
        [left, right, output],
        fp.program_descriptor([reader, writer, compute], cbs=cbs),
        meta=fp.program_meta(
            "ds41_attention_matmul_n4",
            mode,
            rows,
            reads=(right,),
            partial=((left, rows * 4 * 16 * fp.TILE_BYTES[left.dtype]),),
            writes=(output,),
            cores=len(work),
            outputs=((output, left),),
        ),
    )
    return output
