// SPDX-License-Identifier: Apache-2.0
// One worker owns a stripe of rows in one tail tile. Row-sized reads and
// writes have disjoint 32-byte aligned ownership even for in-place rotation.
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
    const uint32_t w = get_arg_val<uint32_t>(2), lo = get_arg_val<uint32_t>(3), hi = get_arg_val<uint32_t>(4);
    constexpr auto vargs = TensorAccessorArgs<0, 0>();
    constexpr auto pargs =
        TensorAccessorArgs<vargs.next_compile_time_args_offset(), vargs.next_common_runtime_args_offset()>();
    const auto value = TensorAccessor(vargs, value_addr);
    const auto phases = TensorAccessor(pargs, phase_addr);
    Noc noc;
    DataflowBuffer work(0), band(2), stage(3);
    stage.reserve_back(1);
    const uint32_t phase_base = stage.get_write_ptr();
    const uint32_t phase_first = SHARED ? 0 : (BATCHED ? (w >> 1) : lo);
    const uint32_t phase_last = (SHARED || BATCHED) ? phase_first + 1 : hi;
    for (uint32_t row = phase_first; row < phase_last; ++row) {
        noc.async_read(phases, CoreLocalMem<uint32_t>(phase_base + row * 256), 256, {.page_id = row}, {});
    }
    band.reserve_back(1);
    auto source = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(band.get_write_ptr());
    const uint32_t which = w & 1, page = (w >> 1) * TILES_WIDE + FIRST_TAIL + which;
    // Rows are contiguous inside a face. Split at each 16-row boundary so
    // every transaction stays inside its assigned face-row interval.
    for (uint32_t row = lo; row < hi;) {
        const uint32_t boundary = ((row >> 4) + 1) * FACE;
        const uint32_t end = hi < boundary ? hi : boundary;
        const uint32_t left = (row >> 4) * 512 + (row & 15) * FACE;
        const uint32_t bytes = (end - row) * 32;
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t offset = (left + side * 256) * 2;
            noc_async_read(value.get_noc_addr(page) + offset, band.get_write_ptr() + offset, bytes);
        }
        row = end;
    }
    noc.async_read_barrier();
    work.reserve_back(2);
    auto v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work.get_write_ptr());
    auto p = v + 1024;
    for (uint32_t t = lo; t < hi; ++t) {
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
