// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t LHS_PAGE = get_named_compile_time_arg_val("lhs_page");

void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    const uint32_t row = get_arg_val<uint32_t>(0), shard = get_arg_val<uint32_t>(1);
    const auto left = TensorAccessor(a0, get_arg_val<uint32_t>(2));
    const auto right = TensorAccessor(a1, get_arg_val<uint32_t>(3));
    DataflowBuffer lhs(0), rhs(1);
    for (uint32_t k = 0; k < 16; k += 2) {
        lhs.reserve_back(2);
        rhs.reserve_back(8);
        const uint32_t lhs_target = lhs.get_write_ptr(), rhs_target = rhs.get_write_ptr();
        for (uint32_t inner = 0; inner < 2; ++inner) {
            noc_async_read(left.get_noc_addr(row * 16 + k + inner), lhs_target + inner * LHS_PAGE, LHS_PAGE);
            const uint32_t rhs_base = row * 256 + (k + inner) * 16 + shard * 4;
            for (uint32_t n = 0; n < 4; ++n) {
                noc_async_read(right.get_noc_addr(rhs_base + n), rhs_target + (inner * 4 + n) * 2048, 2048);
            }
        }
        noc_async_read_barrier();
        lhs.push_back(2);
        rhs.push_back(8);
    }
}
