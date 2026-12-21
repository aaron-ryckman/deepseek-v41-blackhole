// SPDX-License-Identifier: Apache-2.0
// Packed [gate tiles, up tiles], one tile row; every core owns disjoint output columns.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<0, 0>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    constexpr uint32_t HALF = get_named_compile_time_arg_val("half_tiles");
    constexpr uint32_t BYTES = 4096;
    DataflowBuffer gate(0);
    DataflowBuffer up(1);
    for (uint32_t t = start; t < start + count; ++t) {
        gate.reserve_back(1);
        up.reserve_back(1);
        noc_async_read(input.get_noc_addr(t), gate.get_write_ptr(), BYTES);
        noc_async_read(input.get_noc_addr(t + HALF), up.get_write_ptr(), BYTES);
        noc_async_read_barrier();
        gate.push_back(1);
        up.push_back(1);
    }
}
