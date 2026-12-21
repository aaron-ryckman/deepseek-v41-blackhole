// SPDX-License-Identifier: Apache-2.0
// Copy a committed compressor row into row zero of the new plan, zeroing the rest.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t PAIRS = get_named_compile_time_arg_val("pairs"), WIDE = get_named_compile_time_arg_val("wide");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base"), EXTRA = get_named_compile_time_arg_val("extra");
constexpr uint32_t PAGE = 4096, FACE = 1024, FACE_ROW = 64;
inline uint32_t face_row(uint32_t row, uint32_t half) {
    return ((row >> 4) * 2 + half) * FACE + (row & 15) * FACE_ROW;
}
void kernel_main() {
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = BASE + (core < EXTRA ? 1 : 0);
    const uint32_t first = core * BASE + (core < EXTRA ? core : EXTRA);
    const uint32_t row = get_common_arg_val<uint32_t>(0);
    constexpr auto sargs = TensorAccessorArgs<0, 0>();
    constexpr auto dargs = TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    DataflowBuffer scratch(0);
    scratch.reserve_back(2);
    const uint32_t read_at = scratch.get_write_ptr(), write_at = read_at + PAGE;
    for (uint32_t unit = first; unit < first + count; ++unit) {
        const uint32_t which = unit / WIDE, column = unit % WIDE;
        const auto source = TensorAccessor(sargs, get_common_arg_val<uint32_t>(1 + which));
        const auto target = TensorAccessor(dargs, get_common_arg_val<uint32_t>(1 + PAIRS + which));
        noc_async_read(source.get_noc_addr(column), read_at, PAGE);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto output = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(write_at);
        for (uint32_t word = 0; word < PAGE / 4; ++word) output[word] = 0;
        for (uint32_t half = 0; half < 2; ++half) {
            auto from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(read_at + face_row(row, half));
            auto to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(write_at + face_row(0, half));
            for (uint32_t word = 0; word < FACE_ROW / 4; ++word) to[word] = from[word];
        }
        noc_async_write(write_at, target.get_noc_addr(column), PAGE);
        noc_async_write_barrier();
    }
}
