// SPDX-License-Identifier: Apache-2.0
// Moves pages only: post and comb rows, in tile layout, to CB 1, then each hidden tile's x tile to CB 3 and its R
// residual pages to CB 0.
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
constexpr uint32_t PAGE = 2048, FP32_TILE = 4096, TOP = ROWS < 16 ? ROWS : 16, BOTTOM = ROWS - TOP;
void kernel_main() {
    // Avoid the dispatch overhead of per-core arguments.
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = RTA ? get_arg_val<uint32_t>(1) : BASE + (core < EXTRA ? 1 : 0);
    const uint32_t first = RTA ? get_arg_val<uint32_t>(0) : core * BASE + (core < EXTRA ? core : EXTRA);
    constexpr auto sargs = TensorAccessorArgs<0, 0>();
    constexpr auto pargs =
        TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    constexpr auto cargs =
        TensorAccessorArgs<pargs.next_compile_time_args_offset(), pargs.next_common_runtime_args_offset()>();
    constexpr auto xargs =
        TensorAccessorArgs<cargs.next_compile_time_args_offset(), cargs.next_common_runtime_args_offset()>();
    const auto stream = TensorAccessor(sargs, (RTA ? get_arg_val<uint32_t>(2) : get_common_arg_val<uint32_t>(0)));
    const auto post = TensorAccessor(pargs, (RTA ? get_arg_val<uint32_t>(3) : get_common_arg_val<uint32_t>(1)));
    const auto comb = TensorAccessor(cargs, (RTA ? get_arg_val<uint32_t>(4) : get_common_arg_val<uint32_t>(2)));
    const auto x = TensorAccessor(xargs, (RTA ? get_arg_val<uint32_t>(5) : get_common_arg_val<uint32_t>(3)));
    DataflowBuffer pages(0), coefficients(1), xs(3);
    coefficients.reserve_back(1);
    const uint32_t cp = coefficients.get_write_ptr();
    noc_async_read(post.get_noc_addr(0), cp, TOP * 64);
    noc_async_read(comb.get_noc_addr(0), cp + FP32_TILE, TOP * 64);
    if constexpr (BOTTOM > 0) {
        noc_async_read(post.get_noc_addr(0) + 2048, cp + 2048, BOTTOM * 64);
        noc_async_read(comb.get_noc_addr(0) + 2048, cp + FP32_TILE + 2048, BOTTOM * 64);
    }
    noc_async_read_barrier();
    coefficients.push_back(1);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        xs.reserve_back(1);
        pages.reserve_back(ROWS);
        noc_async_read(x.get_noc_addr(tile), xs.get_write_ptr(), PAGE);
        const uint32_t to = pages.get_write_ptr();
        for (uint32_t j = 0; j < ROWS; ++j) {
            noc_async_read(stream.get_noc_addr(j * WIDTH + tile), to + j * PAGE, PAGE);
        }
        noc_async_read_barrier();
        xs.push_back(1);
        pages.push_back(ROWS);
    }
}
