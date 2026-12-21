// SPDX-License-Identifier: Apache-2.0
// Moves pages only: the coefficient rows, in tile layout, to CB 1, then the R stream pages of each hidden tile to CB 0.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base"), EXTRA = get_named_compile_time_arg_val("extra");
// With RTA, per-core args as hc_rows passes them: start and count, then the addresses.
constexpr bool RTA = get_named_compile_time_arg_val("rta") != 0;
constexpr uint32_t PAGE = 2048, TOP = ROWS < 16 ? ROWS : 16, BOTTOM = ROWS - TOP;
void kernel_main() {
    // Avoid the dispatch overhead of per-core arguments.
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = RTA ? get_arg_val<uint32_t>(1) : BASE + (core < EXTRA ? 1 : 0);
    const uint32_t first = RTA ? get_arg_val<uint32_t>(0) : core * BASE + (core < EXTRA ? core : EXTRA);
    constexpr auto sargs = TensorAccessorArgs<0, 0>();
    constexpr auto cargs =
        TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    const auto stream = TensorAccessor(sargs, (RTA ? get_arg_val<uint32_t>(2) : get_common_arg_val<uint32_t>(0)));
    const auto coeff = TensorAccessor(cargs, (RTA ? get_arg_val<uint32_t>(3) : get_common_arg_val<uint32_t>(1)));
    DataflowBuffer pages(0), coefficients(1);
    coefficients.reserve_back(1);
    const uint32_t cp = coefficients.get_write_ptr();
    // Rows 0-15 open the tile, rows 16-31 start at its third face.
    noc_async_read(coeff.get_noc_addr(0), cp, TOP * 64);
    if constexpr (BOTTOM > 0) {
        noc_async_read(coeff.get_noc_addr(0) + 2048, cp + 2048, BOTTOM * 64);
    }
    noc_async_read_barrier();
    coefficients.push_back(1);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        pages.reserve_back(ROWS);
        const uint32_t to = pages.get_write_ptr();
        for (uint32_t j = 0; j < ROWS; ++j) {
            noc_async_read(stream.get_noc_addr(j * WIDTH + tile), to + j * PAGE, PAGE);
        }
        noc_async_read_barrier();
        pages.push_back(ROWS);
    }
}
