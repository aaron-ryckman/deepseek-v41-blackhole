// SPDX-License-Identifier: Apache-2.0
// Moves pages only. Lane L owns hidden tiles L*5 onward, so one stream page brings the four K tiles a row needs from it.
// Weights are columns: [24,K], page K/32, one tile per stream of each hidden tile.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
#if defined(HC_PROJECT_ZONES)
#include "tools/profiler/kernel_profiler.hpp"
#define HC_ZONE(name) DeviceZoneScopedN(name)
#else
#define HC_ZONE(name)
#endif
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t HIDDEN = 5, STREAMS = 4, PAGE = 2048, FP32_TILE = 4096;
void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0, 0>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset(), xa.next_common_runtime_args_offset()>();
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    const uint32_t row_count = get_arg_val<uint32_t>(3);
    const uint32_t first_row = get_arg_val<uint32_t>(4);
    DataflowBuffer xb(0), wb(1);
    {
    HC_ZONE("HC_WEIGHT_READ");
    wb.reserve_back(HIDDEN * STREAMS);
    const uint32_t wp = wb.get_write_ptr();
    for (uint32_t t = 0; t < HIDDEN; ++t) {
        for (uint32_t s = 0; s < STREAMS; ++s) {
            noc_async_read(w.get_noc_addr(s * WIDTH + lane * HIDDEN + t), wp + (t * STREAMS + s) * FP32_TILE, FP32_TILE);
        }
    }
    noc_async_read_barrier();
    wb.push_back(HIDDEN * STREAMS);
    }
    for (uint32_t j = 0; j < row_count; ++j) {
        HC_ZONE("HC_INPUT_READ");
        xb.reserve_back(HIDDEN);
        const uint32_t xp = xb.get_write_ptr();
        for (uint32_t t = 0; t < HIDDEN; ++t) {
            noc_async_read(x.get_noc_addr((first_row + j) * WIDTH + lane * HIDDEN + t), xp + t * PAGE, PAGE);
        }
        noc_async_read_barrier();
        xb.push_back(HIDDEN);
    }
}
