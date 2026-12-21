// SPDX-License-Identifier: Apache-2.0
// Emit one disjoint 64-byte row span per output. Unused columns match the original staging reuse.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
static_assert(ROWS == 5 || ROWS == 9 || ROWS == 32, "Parallel Sinkhorn uses served decode or prompt widths");
constexpr uint32_t feature_index(uint32_t f, uint32_t t) {
    return (f >> 3) * 256 + (4 * ((f & 7) >> 1) + (t & 3)) * 16 + 2 * (t >> 2) + (f & 1);
}
constexpr uint32_t row_start(uint32_t r) { return (r >> 4) * 512 + (r & 15) * 16; }
void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset(), a0.next_common_runtime_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset(), a1.next_common_runtime_args_offset()>();
    const auto pre = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto post = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto comb = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const uint32_t row = get_arg_val<uint32_t>(3);
    DataflowBuffer result(2);
    result.wait_front(1);
    auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result.get_read_ptr());
    DataflowBuffer stage(0);
    const uint32_t sp = stage.get_write_ptr();
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp);
    const uint32_t at = row_start(row), offset = at * sizeof(uint32_t);
    for (uint32_t c = 0; c < 16; ++c) {
        out[at + c] = src[feature_index(8 + c, row)];
    }
    noc_async_write(sp + offset, comb.get_noc_addr(0) + offset, 64);
    noc_async_write_barrier();
    for (uint32_t c = 0; c < 4; ++c) {
        out[at + c] = src[feature_index(c, row)];
    }
    noc_async_write(sp + offset, pre.get_noc_addr(0) + offset, 64);
    noc_async_write_barrier();
    for (uint32_t c = 0; c < 4; ++c) {
        out[at + c] = src[feature_index(4 + c, row)];
    }
    noc_async_write(sp + offset, post.get_noc_addr(0) + offset, 64);
    noc_async_write_barrier();
    result.pop_front(1);
}
