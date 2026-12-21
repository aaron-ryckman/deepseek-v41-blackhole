// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t HEADS = get_named_compile_time_arg_val("head_tiles");
constexpr uint32_t SHARDS = get_named_compile_time_arg_val("shards");
constexpr uint32_t PAGE = 4096;
void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    const uint32_t unit = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2), shard = get_arg_val<uint32_t>(3);
    const auto scores = TensorAccessor(a0, get_arg_val<uint32_t>(4));
    const auto sink = TensorAccessor(a1, get_arg_val<uint32_t>(5));
    DataflowBuffer input(0), sinks(1), maximum(2), maxima(6), exponents(8);
    Semaphore<> maxima_ready(0), maximum_ready(1), exponents_ready(2);
    // Semaphores are initialized by the program on each launch. Only the reader
    // consumes them; writers always use NoC atomics, including self-targets.
    maximum.reserve_back(1);
    if (shard == 0) {
        maxima.reserve_back(SHARDS);
        exponents.reserve_back(WIDTH);
        sinks.reserve_back(1);
        noc_async_read(sink.get_noc_addr(unit % HEADS), sinks.get_write_ptr(), PAGE);
    }
    input.reserve_back(count);
    for (uint32_t t = 0; t < count; ++t) {
        noc_async_read(scores.get_noc_addr(unit * WIDTH + start + t), input.get_write_ptr() + t * PAGE, PAGE);
    }
    noc_async_read_barrier();
    input.push_back(count);
    if (shard == 0) {
        sinks.push_back(1);
        maxima_ready.wait(SHARDS);
        maxima_ready.set(0);
        maxima.push_back(SHARDS);
    }
    maximum_ready.wait(1);
    maximum_ready.set(0);
    maximum.push_back(1);
    if (shard == 0) {
        exponents_ready.wait(SHARDS);
        exponents_ready.set(0);
        exponents.push_back(WIDTH);
    }
}
