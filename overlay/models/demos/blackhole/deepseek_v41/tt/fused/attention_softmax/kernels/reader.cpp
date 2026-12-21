// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t HEADS = get_named_compile_time_arg_val("head_tiles");
constexpr uint32_t PAGE = 4096;
void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto scores = TensorAccessor(a0, get_arg_val<uint32_t>(2));
    const auto sink = TensorAccessor(a1, get_arg_val<uint32_t>(3));
    DataflowBuffer input(0), sinks(1);
    for (uint32_t unit = start; unit < start + count; ++unit) {
        input.reserve_back(WIDTH);
        sinks.reserve_back(1);
        const uint32_t target = input.get_write_ptr();
        for (uint32_t t = 0; t < WIDTH; ++t) {
            noc_async_read(scores.get_noc_addr(unit * WIDTH + t), target + t * PAGE, PAGE);
        }
        noc_async_read(sink.get_noc_addr(unit % HEADS), sinks.get_write_ptr(), PAGE);
        noc_async_read_barrier();
        input.push_back(WIDTH);
        sinks.push_back(1);
    }
}
