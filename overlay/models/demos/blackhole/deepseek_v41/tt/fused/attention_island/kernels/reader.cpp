// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t FIRST = get_named_compile_time_arg_val("first_tiles");
constexpr uint32_t DIM = get_named_compile_time_arg_val("dim_tiles");
constexpr uint32_t HEADS = get_named_compile_time_arg_val("head_tiles");
constexpr uint32_t MASK_PAGE = get_named_compile_time_arg_val("mask_page");
constexpr bool SPLIT = get_named_compile_time_arg_val("split") != 0;
constexpr bool SHARED0 = get_named_compile_time_arg_val("first_value_rows") == 1;
constexpr bool SHARED1 = get_named_compile_time_arg_val("second_value_rows") == 1;

void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset(), a1.next_common_runtime_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset(), a2.next_common_runtime_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset(), a3.next_common_runtime_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset(), a4.next_common_runtime_args_offset()>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto raw0 = TensorAccessor(a0, get_arg_val<uint32_t>(2));
    const auto raw1 = TensorAccessor(a1, get_arg_val<uint32_t>(3));
    const auto mask = TensorAccessor(a2, get_arg_val<uint32_t>(4));
    const auto sink = TensorAccessor(a3, get_arg_val<uint32_t>(5));
    const auto value0 = TensorAccessor(a4, get_arg_val<uint32_t>(6));
    const auto value1 = TensorAccessor(a5, get_arg_val<uint32_t>(7));
    DataflowBuffer raw(0), sinks(1), masks(6), values(8);
    for (uint32_t unit = start; unit < start + count; ++unit) {
        const uint32_t row_head = unit / DIM, channel = unit % DIM, row = row_head / HEADS;
        sinks.reserve_back(1);
        noc_async_read(sink.get_noc_addr(row_head % HEADS), sinks.get_write_ptr(), 4096);
        noc_async_read_barrier();
        sinks.push_back(1);
        for (uint32_t t = 0; t < WIDTH; ++t) {
            raw.reserve_back(1);
            masks.reserve_back(1);
            uint64_t address;
            if constexpr (SPLIT) {
                address = t < FIRST ? raw0.get_noc_addr(row_head * FIRST + t)
                                    : raw1.get_noc_addr(row_head * (WIDTH - FIRST) + t - FIRST);
            } else {
                address = raw0.get_noc_addr(row_head * WIDTH + t);
            }
            noc_async_read(address, raw.get_write_ptr(), 4096);
            noc_async_read(mask.get_noc_addr(row_head * WIDTH + t), masks.get_write_ptr(), MASK_PAGE);
            noc_async_read_barrier();
            raw.push_back(1);
            masks.push_back(1);
        }
        // One channel tile per work unit. Independent value batch strides avoid
        // both broadcast materialization and a concatenated ring/slab tensor.
        for (uint32_t t = 0; t < WIDTH; ++t) {
            values.reserve_back(1);
            uint64_t address;
            if constexpr (SPLIT) {
                address = t < FIRST ? value0.get_noc_addr(((SHARED0 ? 0 : row) * FIRST + t) * DIM + channel)
                    : value1.get_noc_addr(((SHARED1 ? 0 : row) * (WIDTH - FIRST) + t - FIRST) * DIM + channel);
            } else {
                address = value0.get_noc_addr(((SHARED0 ? 0 : row) * WIDTH + t) * DIM + channel);
            }
            noc_async_read(address, values.get_write_ptr(), 2048);
            noc_async_read_barrier();
            values.push_back(1);
        }
    }
}
