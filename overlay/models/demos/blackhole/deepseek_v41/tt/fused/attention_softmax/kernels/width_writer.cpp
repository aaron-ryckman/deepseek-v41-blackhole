// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t FIRST = get_named_compile_time_arg_val("first_tiles");
constexpr bool SPLIT = get_named_compile_time_arg_val("split") != 0;
constexpr uint32_t SHARDS = get_named_compile_time_arg_val("shards");
constexpr uint32_t PAGE = 4096;
void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset(), a1.next_common_runtime_args_offset()>();
    const uint32_t unit = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2), shard = get_arg_val<uint32_t>(3);
    const auto first = TensorAccessor(a0, get_arg_val<uint32_t>(4));
    const auto second = TensorAccessor(a1, get_arg_val<uint32_t>(5));
    const auto denominator = TensorAccessor(a2, get_arg_val<uint32_t>(6));
    const uint32_t leader_x = get_arg_val<uint32_t>(7), leader_y = get_arg_val<uint32_t>(8);
    DataflowBuffer local_max(4), maximum(2), broadcast_max(7), maxima(6), exponents(3), gathered(8), denom(5);
    Semaphore<> maxima_ready(0), maximum_ready(1), exponents_ready(2);
    Noc noc;
    UnicastEndpoint remote;
    local_max.wait_front(1);
    noc.async_write(CoreLocalMem<uint32_t>(local_max.get_read_ptr()), remote, PAGE, {},
        {.noc_x=leader_x, .noc_y=leader_y, .addr=maxima.get_write_ptr()+shard*PAGE});
    noc.async_write_barrier();
    maxima_ready.up(noc, leader_x, leader_y, 1);
    local_max.pop_front(1);
    if (shard == 0) {
        broadcast_max.wait_front(1);
        for (uint32_t j = 0; j < SHARDS; ++j) {
            noc.async_write(CoreLocalMem<uint32_t>(broadcast_max.get_read_ptr()), remote, PAGE, {},
                {.noc_x=get_arg_val<uint32_t>(7+2*j), .noc_y=get_arg_val<uint32_t>(8+2*j),
                 .addr=maximum.get_write_ptr()});
        }
        noc.async_write_barrier();
        for (uint32_t j = 0; j < SHARDS; ++j) {
            maximum_ready.up(noc, get_arg_val<uint32_t>(7+2*j), get_arg_val<uint32_t>(8+2*j), 1);
        }
        broadcast_max.pop_front(1);
    }
    exponents.wait_front(count);
    const uint32_t source = exponents.get_read_ptr();
    noc.async_write(CoreLocalMem<uint32_t>(source), remote, count*PAGE, {},
        {.noc_x=leader_x, .noc_y=leader_y, .addr=gathered.get_write_ptr()+start*PAGE});
    noc.async_write_barrier();
    exponents_ready.up(noc, leader_x, leader_y, 1);
    // Output writes overlap the leader's exact-order denominator fold.
    for (uint32_t t = 0; t < count; ++t) {
        const uint32_t column = start+t;
        uint64_t target;
        if constexpr (SPLIT) {
            target = column < FIRST ? first.get_noc_addr(unit*FIRST+column)
                : second.get_noc_addr(unit*(WIDTH-FIRST)+column-FIRST);
        } else {
            target = first.get_noc_addr(unit*WIDTH+column);
        }
        noc_async_write(source+t*PAGE, target, PAGE);
    }
    noc_async_write_barrier();
    exponents.pop_front(count);
    if (shard == 0) {
        denom.wait_front(1);
        noc_async_write(denom.get_read_ptr(), denominator.get_noc_addr(unit), PAGE);
        noc_async_write_barrier();
        denom.pop_front(1);
    }
    noc.async_atomic_barrier();
}
