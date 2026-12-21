// SPDX-License-Identifier: Apache-2.0
// Mixes [R,32] into dest order, feature f in dest vector f and one SFPU lane per token. No arithmetic: a float here would
// be a library call. CB 4 takes the scale and base rows for the math thread.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr bool PAD = get_named_compile_time_arg_val("pad") != 0;
constexpr uint32_t TOP = ROWS < 16 ? ROWS : 16, BOTTOM = ROWS - TOP;
constexpr uint32_t feature_index(uint32_t f, uint32_t t) {
    return (f >> 3) * 256 + (4 * ((f & 7) >> 1) + (t & 3)) * 16 + 2 * (t >> 2) + (f & 1);
}
constexpr uint32_t tile_index(uint32_t r, uint32_t c) {
    return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15);
}
void kernel_main() {
    constexpr auto margs = TensorAccessorArgs<0, 0>();
    constexpr auto sargs =
        TensorAccessorArgs<margs.next_compile_time_args_offset(), margs.next_common_runtime_args_offset()>();
    constexpr auto bargs =
        TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    const auto mixes = TensorAccessor(margs, get_arg_val<uint32_t>(0));
    const auto scale = TensorAccessor(sargs, get_arg_val<uint32_t>(1));
    const auto base = TensorAccessor(bargs, get_arg_val<uint32_t>(2));
    DataflowBuffer stage(0), work(1), consts(4);
    consts.reserve_back(1);
    stage.reserve_back(1);
    const uint32_t cp = consts.get_write_ptr(), sp = stage.get_write_ptr();
    noc_async_read(scale.get_noc_addr(0), cp, 16);
    noc_async_read(base.get_noc_addr(0), cp + 128, 128);
    const uint64_t from = mixes.get_noc_addr(0);
    noc_async_read(from, sp, TOP * 64);
    noc_async_read(from + 1024, sp + 1024, TOP * 64);
    if constexpr (BOTTOM > 0) {
        noc_async_read(from + 2048, sp + 2048, BOTTOM * 64);
        noc_async_read(from + 3072, sp + 3072, BOTTOM * 64);
    }
    noc_async_read_barrier();
    consts.push_back(1);
    work.reserve_back(1);
    auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp);
    auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work.get_write_ptr());
    if constexpr (PAD) {
        for (uint32_t i = 0; i < 1024; ++i) {
            dst[i] = 0;
        }
    }
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t f = 0; f < 24; ++f) {
            dst[feature_index(f, r)] = src[tile_index(r, f)];
        }
    }
    work.push_back(1);
}
