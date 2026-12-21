// SPDX-License-Identifier: Apache-2.0
// Writes finished pages. Pre leaves one page per hidden tile, post one per row of each hidden tile.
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
constexpr bool POST = get_named_compile_time_arg_val("post") != 0;
constexpr uint32_t PAGE = 2048;
// Bench only: hold the op this many cycles, to slow a pass without changing a value.
constexpr uint32_t DELAY = get_named_compile_time_arg_val("delay");
void kernel_main() {
    // Avoid the dispatch overhead of per-core arguments.
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = RTA ? get_arg_val<uint32_t>(1) : BASE + (core < EXTRA ? 1 : 0);
    const uint32_t first = RTA ? get_arg_val<uint32_t>(0) : core * BASE + (core < EXTRA ? core : EXTRA);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, (RTA ? get_arg_val<uint32_t>(2) : get_common_arg_val<uint32_t>(0)));
    DataflowBuffer result(2);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        for (uint32_t j = 0; j < (POST ? ROWS : 1); ++j) {
            result.wait_front(1);
            noc_async_write(result.get_read_ptr(), output.get_noc_addr(POST ? j * WIDTH + tile : tile), PAGE);
            noc_async_writes_flushed();
            result.pop_front(1);
        }
    }
    noc_async_write_barrier();
    if constexpr (DELAY > 0) {
        riscv_wait(DELAY);
    }
}
