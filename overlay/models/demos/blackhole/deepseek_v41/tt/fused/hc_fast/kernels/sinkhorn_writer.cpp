// SPDX-License-Identifier: Apache-2.0
// Dest order to pre, post and comb: live rows only, columns 0-3 of pre and post and 0-15 of comb.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr bool PAD = get_named_compile_time_arg_val("pad") != 0;
// With PAD, whole zero-padded tiles, as hc_sinkhorn writes them.
constexpr uint32_t TOP = PAD ? 64 : (ROWS < 16 ? ROWS : 16), BOTTOM = PAD ? 0 : ROWS - TOP, SIZE = 4096, BYTES = TOP * 64;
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
    DataflowBuffer result(2);
    result.wait_front(1);
    const uint32_t rp = result.get_read_ptr();
    auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rp);
    // All three go in one local page, side by side, so nothing here depends on the output tiles' padding.
    DataflowBuffer stage(0);
    const uint32_t sp = stage.get_write_ptr();
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp);
    if constexpr (PAD) {
        for (uint32_t i = 0; i < 1024; ++i) {
            out[i] = 0;
        }
    }
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t at = row_start(r);
        for (uint32_t c = 0; c < 16; ++c) {
            out[at + c] = src[feature_index(8 + c, r)];
        }
    }
    noc_async_write(sp, comb.get_noc_addr(0), BYTES);
    if constexpr (BOTTOM > 0) {
        noc_async_write(sp + 2048, comb.get_noc_addr(0) + 2048, BOTTOM * 64);
    }
    noc_async_write_barrier();
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t at = row_start(r);
        for (uint32_t c = 0; c < 4; ++c) {
            out[at + c] = src[feature_index(c, r)];
        }
        if constexpr (PAD) {
            for (uint32_t c = 4; c < 16; ++c) {
                out[at + c] = 0;
            }
        }
    }
    noc_async_write(sp, pre.get_noc_addr(0), BYTES);
    if constexpr (BOTTOM > 0) {
        noc_async_write(sp + 2048, pre.get_noc_addr(0) + 2048, BOTTOM * 64);
    }
    noc_async_write_barrier();
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t at = row_start(r);
        for (uint32_t c = 0; c < 4; ++c) {
            out[at + c] = src[feature_index(4 + c, r)];
        }
    }
    noc_async_write(sp, post.get_noc_addr(0), BYTES);
    if constexpr (BOTTOM > 0) {
        noc_async_write(sp + 2048, post.get_noc_addr(0) + 2048, BOTTOM * 64);
    }
    noc_async_write_barrier();
    result.pop_front(1);
}
