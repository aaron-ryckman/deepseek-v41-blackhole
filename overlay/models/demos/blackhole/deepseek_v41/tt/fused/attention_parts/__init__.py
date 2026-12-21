# SPDX-License-Identifier: Apache-2.0
"""Feed two woA projections to the native woB matmul without a concat dispatch.

The native MultiCast1D factory remains authoritative for blocking, compute,
weight reads, output writes, precision, semaphores and physical core routing.
Only its activation sender's tile addresses change. Device bit equality and
timing remain separate gates; descriptor construction proves neither.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ROOT = Path(__file__).resolve().parent / "kernels"
NATIVE_SENDER = "reader_bmm_tile_layout_in0_sender_padding.cpp"


def served_program(mesh):
    """The existing woB program configuration, including its block-four K loop."""
    from ...moe_shared import interleaved_program

    return interleaved_program(mesh, 2048, 5120, block=4)


def _validate(parts, weight, program_config):
    if len(parts) != 2:
        raise ValueError("woB requires exactly two projection parts")
    if any(not tensor.is_allocated() for tensor in (*parts, weight)):
        raise ValueError("woB parts and weight must have allocated device buffers")
    rows = int(parts[0].shape[-2])
    mesh = parts[0].device()
    for part in parts:
        if (
            tuple(part.shape) != (1, 1, rows, 1024)
            or tuple(part.padded_shape) != (1, 1, 32, 1024)
            or part.dtype != ttnn.bfloat16
            or part.layout != ttnn.TILE_LAYOUT
            or part.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or part.device() != mesh
        ):
            raise ValueError("woB parts require same-mesh BF16 TILE DRAM [1,1,R,1024]")
    if rows not in (5, 9):
        raise ValueError("woB parts are restricted to served R5/R9")
    if (
        tuple(weight.shape) != (1, 1, 2048, 5120)
        or tuple(weight.padded_shape) != (1, 1, 2048, 5120)
        or weight.dtype != ttnn.bfloat8_b
        or weight.layout != ttnn.TILE_LAYOUT
        or weight.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        or weight.device() != mesh
    ):
        raise ValueError("woB weight requires same-mesh BF8 TILE DRAM [1,1,2048,5120]")
    expected = served_program(mesh)
    # Restrict to the served native program rather than selecting a new tuning.
    if program_config.to_json() != expected.to_json():
        raise ValueError("woB parts requires the existing served MultiCast1D program")
    return rows, mesh


def segmented_sender_descriptor(native, *, part0_address, part1_address, part0_accessor, part1_accessor):
    """Clone a native sender with segmented addresses; also usable for offline preparation.

    A fresh KernelDescriptor deliberately drops the native template's buffer
    binding. Its runtime arguments then point only to the two actual operands.
    All native kernel configuration and non-address arguments are retained.
    """
    if Path(native.kernel_source).name != NATIVE_SENDER:
        raise ValueError("Expected the interleaved native MultiCast1D activation sender")
    ct = list(native.compile_time_args)
    a0, a1 = list(part0_accessor), list(part1_accessor)
    if len(ct) != 28 + len(a0) + 3 or ct[28 : 28 + len(a0)] != a0:
        raise ValueError("Native template and part-zero accessor layouts differ")
    # No sparsity accessor and no data-dependent batch count. Their placeholders
    # occupy the last three words before the newly appended second accessor.
    if ct[-3:] != [0, 0, 0]:
        raise ValueError("woB parts does not support sparse activation senders")
    expected = {
        0: 1, 1: 64, 2: 4, 3: 64, 4: 4, 5: 1, 6: 4, 7: 0, 8: 0,
        9: 0, 10: 0, 11: 0, 12: 16, 13: 1, 14: 1,
        19: 64, 20: 1, 21: 1, 22: 0, 23: 0, 24: 0, 25: 1, 26: 0, 27: 0,
    }
    if any(ct[index] != value for index, value in expected.items()):
        raise ValueError("Native sender is outside the served block-four woB contract")
    # The runtime getter is a dynamic [x][y] table. Iterating its outer
    # dimension can auto-expand forever; enumerate the declared cores instead.
    cores = ttnn.corerange_to_cores(native.core_ranges)
    if len(cores) != 1:
        raise ValueError("Expected exactly one native activation sender")
    core = cores[0]
    args = list(native.runtime_args[core.x][core.y])
    if len(args) != 8:
        raise ValueError("Expected eight native activation sender runtime arguments")
    if args[1] != 0 or args[6:] != [1, 0]:
        raise ValueError("Native activation sender start/padding/sparsity differs")
    args[0] = int(part0_address)
    args.append(int(part1_address))
    if list(native.common_runtime_args):
        raise ValueError("woB parts does not support sender common runtime arguments")
    return ttnn.KernelDescriptor(
        kernel_source=str(ROOT / "segmented_in0_sender.cpp"),
        source_type=native.source_type,
        core_ranges=native.core_ranges,
        compile_time_args=[*ct, *a1],
        named_compile_time_args=list(native.named_compile_time_args),
        defines=list(native.defines),
        runtime_args=[(core, args)],
        common_runtime_args=[],
        config=native.config,
        compiler_include_paths=list(native.compiler_include_paths),
    )


def prepare_wo_b_parts(parts, weight, *, program_config, compute_kernel_config, output=None):
    """Return ``(io, descriptor, output)`` without launching a device operation.

    An uninitialized joined-shape allocation provides metadata to the native
    factory; its contents are never read or written. Replacing the sender with
    a fresh descriptor removes the allocation's only buffer binding. It can
    then be released. No materialized joined activation survives this call.
    """
    rows, mesh = _validate(parts, weight, program_config)
    template = fp.allocate((1, 1, rows, 2048), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    if output is None:
        output = fp.allocate((1, 1, rows, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    elif (
        not output.is_allocated()
        or tuple(output.shape) != (1, 1, rows, 5120)
        or tuple(output.padded_shape) != (1, 1, 32, 5120)
        or output.dtype != ttnn.bfloat16
        or output.layout != ttnn.TILE_LAYOUT
        or output.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        or output.device() != mesh
    ):
        raise ValueError("woB output requires same-mesh BF16 TILE DRAM [1,1,R,5120]")
    params = ttnn.MatmulParams()
    params.program_config = program_config
    params.compute_kernel_config = compute_kernel_config
    params.output_mem_config = ttnn.DRAM_MEMORY_CONFIG
    params.output_dtype = ttnn.bfloat16
    params.untilize_out = False
    params.transpose_a = False
    params.transpose_b = False
    attributes = ttnn.create_matmul_attributes(template, weight, params, [output])
    inputs = ttnn.MatmulInputs()
    inputs.input_tensors = [template, weight]
    inputs.optional_input_tensors = [None]
    inputs.optional_output_tensors = [output]
    factory = ttnn._ttnn.operations.matmul.MatmulMultiCoreReuseMcast1DProgramFactory
    native = factory.create_descriptor(attributes, inputs, [output])
    kernels = list(native.kernels)
    senders = [i for i, kernel in enumerate(kernels) if Path(kernel.kernel_source).name == NATIVE_SENDER]
    if len(senders) != 1:
        raise ValueError("Expected one native interleaved activation sender")
    index = senders[0]
    if fp.accessor_args(template) != fp.accessor_args(parts[0]):
        raise ValueError("Native joined template and part-zero accessors differ")
    kernels[index] = segmented_sender_descriptor(
        kernels[index],
        part0_address=parts[0].buffer_address(),
        part1_address=parts[1].buffer_address(),
        part0_accessor=fp.accessor_args(parts[0]),
        part1_accessor=fp.accessor_args(parts[1]),
    )
    native.kernels = kernels
    return [*parts, weight, output], native, output


def wo_b_parts(parts, weight, *, program_config, compute_kernel_config):
    """Run the native woB arithmetic with the two original BF16 projection inputs."""
    io, descriptor, output = prepare_wo_b_parts(
        parts, weight, program_config=program_config, compute_kernel_config=compute_kernel_config
    )
    fp.run_program(
        io,
        descriptor,
        meta=fp.program_meta(
            "ds41_wo_b_parts", "native_mcast1d_block4", int(parts[0].shape[-2]),
            reads=(*parts, weight), writes=(output,),
            outputs=((output, parts[0]),),
        ),
    )
    return output
