// SPDX-License-Identifier: Apache-2.0
// Moves tail tiles of bands first..first+count to the compute kernel in natural tile order, with a second tile of
// cosines and sines at the same positions: a complex pair sits in an even and the next odd column, which is where the
// SFPU's even and odd lanes already are. Only valid rows are touched, so a tile costs rows, not 1024 permuted words.
// Work index w covers band w / 2, tail tile w % 2.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr bool BATCHED = get_named_compile_time_arg_val("batched") != 0;
constexpr bool SHARED = get_named_compile_time_arg_val("shared") != 0;
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t HEIGHT = get_named_compile_time_arg_val("height");
constexpr uint32_t TILES_WIDE = get_named_compile_time_arg_val("tiles_wide");
constexpr uint32_t FIRST_TAIL = TILES_WIDE - 2, PAIRS_PER_FACE = 8, FACE = 16;
void kernel_main() {
    const uint32_t value_addr = get_arg_val<uint32_t>(0), phase_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr auto vargs = TensorAccessorArgs<0, 0>();
    constexpr auto pargs =
        TensorAccessorArgs<vargs.next_compile_time_args_offset(), vargs.next_common_runtime_args_offset()>();
    const auto value = TensorAccessor(vargs, value_addr);
    const auto phases = TensorAccessor(pargs, phase_addr);
    Noc noc;
    DataflowBuffer work(0), band(2), stage(3);
    // Stage holds every phase row: 64 FP32 values each.
    stage.reserve_back(1);
    const uint32_t phase_base = stage.get_write_ptr();
    for (uint32_t row = 0; row < ROWS; ++row) {
        noc.async_read(phases, CoreLocalMem<uint32_t>(phase_base + row * 256), 256, {.page_id = row}, {});
    }
    band.reserve_back(1);
    auto source = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(band.get_write_ptr());
    // Up to 16 rows live in the tile's upper two faces. The writer leaves the rest of the page alone.
    const uint32_t bytes = HEIGHT <= FACE ? 1024 : 2048;
    for (uint32_t w = first; w < first + count; ++w) {
        const uint32_t which = w & 1, page = (w >> 1) * TILES_WIDE + FIRST_TAIL + which;
        noc.async_read(value, CoreLocalMem<uint32_t>(reinterpret_cast<uint32_t>(source)), bytes, {.page_id = page}, {});
        noc.async_read_barrier();
        work.reserve_back(2);
        auto v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work.get_write_ptr());
        auto p = v + 1024;
        for (uint32_t t = 0; t < HEIGHT; ++t) {
            const uint32_t row = SHARED ? 0 : (BATCHED ? (w >> 1) : t);
            const auto values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(phase_base) + row * 64;
            const uint32_t left = (t >> 4) * 512 + (t & 15) * FACE;
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t at = left + side * 256;
                for (uint32_t c = 0; c < FACE; ++c) {
                    v[at + c] = uint32_t(source[at + c]) << 16;
                }
                if (row < ROWS) {
                    const uint32_t pairs = which * 16 + side * PAIRS_PER_FACE;
                    for (uint32_t i = 0; i < PAIRS_PER_FACE; ++i) {
                        p[at + 2 * i] = values[pairs + i];
                        p[at + 2 * i + 1] = values[32 + pairs + i];
                    }
                }
            }
        }
        work.push_back(2);
    }
}
