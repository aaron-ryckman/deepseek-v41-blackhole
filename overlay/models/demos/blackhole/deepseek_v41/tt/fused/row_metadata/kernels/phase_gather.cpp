// SPDX-License-Identifier: Apache-2.0
// Copy original FP32 phase bits. Cache chunks start at even positions.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t PAIRS = get_named_compile_time_arg_val("pairs");
constexpr uint32_t PAIR_MASK = get_named_compile_time_arg_val("pair_mask");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base"), EXTRA = get_named_compile_time_arg_val("extra");
void kernel_main() {
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = BASE + (core < EXTRA ? 1 : 0);
    const uint32_t first = core * BASE + (core < EXTRA ? core : EXTRA);
    const uint32_t offset = get_common_arg_val<uint32_t>(0);
    constexpr auto sargs = TensorAccessorArgs<0, 0>();
    constexpr auto dargs = TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    DataflowBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t at = scratch.get_write_ptr();
    for (uint32_t unit = first; unit < first + count; ++unit) {
        const uint32_t which = unit / ROWS, row = unit % ROWS;
        const auto source = TensorAccessor(sargs, get_common_arg_val<uint32_t>(1 + which));
        const auto target = TensorAccessor(dargs, get_common_arg_val<uint32_t>(1 + PAIRS + which));
        uint32_t source_row = offset + row;
        if (PAIR_MASK & (1u << which)) source_row &= ~1u;
        noc_async_read(source.get_noc_addr(source_row), at, 256);
        noc_async_read_barrier();
        noc_async_write(at, target.get_noc_addr(row), 256);
        noc_async_write_barrier();
    }
}
