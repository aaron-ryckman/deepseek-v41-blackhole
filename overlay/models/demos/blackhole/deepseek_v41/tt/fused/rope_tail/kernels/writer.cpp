// SPDX-License-Identifier: Apache-2.0
// Copies the untouched head tiles straight through and writes the two rotated tail tiles after them.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<0, 0>();
    constexpr auto output_args =
        TensorAccessorArgs<input_args.next_compile_time_args_offset(), input_args.next_common_runtime_args_offset()>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1));
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr uint32_t TILE_BYTES = 2048;
    DataflowBuffer scratch(2);
    DataflowBuffer rotated(16);
    scratch.reserve_back(1);
    const uint32_t l1 = scratch.get_write_ptr();
    for (uint32_t t = 0; t + 2 < width; ++t) {
        noc_async_read(input.get_noc_addr(t), l1, TILE_BYTES);
        noc_async_read_barrier();
        noc_async_write(l1, output.get_noc_addr(t), TILE_BYTES);
        noc_async_write_barrier();
    }
    rotated.wait_front(2);
    const uint32_t tail = rotated.get_read_ptr();
    noc_async_write(tail, output.get_noc_addr(width - 2), TILE_BYTES);
    noc_async_write(tail + TILE_BYTES, output.get_noc_addr(width - 1), TILE_BYTES);
    noc_async_write_barrier();
    rotated.pop_front(2);
}
