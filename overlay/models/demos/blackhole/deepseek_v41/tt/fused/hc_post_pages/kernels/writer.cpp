// SPDX-License-Identifier: Apache-2.0
// One finished post page per unit, at the same address the fast post writer uses: row * tiles + tile.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base"), EXTRA = get_named_compile_time_arg_val("extra");
constexpr uint32_t PAGE = 2048;
void kernel_main() {
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = BASE + (core < EXTRA ? 1u : 0u);
    const uint32_t first = core * BASE + (core < EXTRA ? core : EXTRA);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, get_common_arg_val<uint32_t>(0));
    DataflowBuffer result(2);
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t unit = first + n;
        const uint32_t row = unit / WIDTH;
        const uint32_t tile = unit - row * WIDTH;
        result.wait_front(1);
        noc_async_write(result.get_read_ptr(), output.get_noc_addr(row * WIDTH + tile), PAGE);
        noc_async_writes_flushed();
        result.pop_front(1);
    }
    noc_async_write_barrier();
}
