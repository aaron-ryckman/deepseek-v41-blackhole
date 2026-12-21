// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t FIRST = get_named_compile_time_arg_val("first_tiles");
constexpr bool SPLIT = get_named_compile_time_arg_val("split") != 0;
constexpr uint32_t PAGE = 4096;
void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset(), a1.next_common_runtime_args_offset()>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto first = TensorAccessor(a0, get_arg_val<uint32_t>(2));
    const auto second = TensorAccessor(a1, get_arg_val<uint32_t>(3));
    const auto denominator = TensorAccessor(a2, get_arg_val<uint32_t>(4));
    DataflowBuffer exponents(3), denom(5);
    for (uint32_t unit = start; unit < start + count; ++unit) {
        // Compute needs the FP32 exponents for its sum. The denominator is its release signal.
        denom.wait_front(1);
        exponents.wait_front(WIDTH);
        const uint32_t source = exponents.get_read_ptr();
        for (uint32_t t = 0; t < WIDTH; ++t) {
            if constexpr (SPLIT) {
                const uint64_t to = t < FIRST ? first.get_noc_addr(unit * FIRST + t)
                    : second.get_noc_addr(unit * (WIDTH - FIRST) + t - FIRST);
                noc_async_write(source + t * PAGE, to, PAGE);
            } else {
                noc_async_write(source + t * PAGE, first.get_noc_addr(unit * WIDTH + t), PAGE);
            }
        }
        noc_async_write(denom.get_read_ptr(), denominator.get_noc_addr(unit), PAGE);
        noc_async_write_barrier();
        exponents.pop_front(WIDTH);
        denom.pop_front(1);
    }
}
