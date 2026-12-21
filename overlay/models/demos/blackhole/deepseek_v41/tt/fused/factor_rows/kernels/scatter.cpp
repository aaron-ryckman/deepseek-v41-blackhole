// SPDX-License-Identifier: Apache-2.0
// Each row of a [1,1,R,W] BF16 tile tensor becomes row 0 of its own [1,1,1,W] tensor.
// R fits in one tile, so row r is one row of that tile. The other 31 rows of the output tile are zero.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t OUT_SIZE = 2048, FACE_BYTES = 512, ROW_BYTES = 32, SPAN = 64;
constexpr uint32_t row_offset(uint32_t row) { return (row >> 4) * 1024 + (row & 15) * ROW_BYTES; }

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0, 0>();
    constexpr auto out_args =
        TensorAccessorArgs<in_args.next_compile_time_args_offset(), in_args.next_common_runtime_args_offset()>();
    const uint32_t source_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    const uint32_t tiles_wide = get_arg_val<uint32_t>(2);
    const auto source = TensorAccessor(in_args, source_addr);
    Noc noc;
    DataflowBuffer band(0), stage(1);
    band.reserve_back(1);
    stage.reserve_back(1);
    const uint32_t out = band.get_write_ptr();
    const uint32_t base = stage.get_write_ptr();
    auto words = reinterpret_cast<uint32_t*>(out);
    for (uint32_t i = 0; i < OUT_SIZE / 4; ++i) {
        words[i] = 0;
    }
    for (uint32_t row = 0; row < n_rows; ++row) {
        const auto dest = TensorAccessor(out_args, get_arg_val<uint32_t>(3 + row));
        const uint32_t from = row_offset(row);
        const uint32_t span = from & ~(SPAN - 1);
        const uint32_t pick = from & (SPAN - 1);
        for (uint32_t tile = 0; tile < tiles_wide; ++tile) {
            // DRAM reads want 64-byte alignment: stage the pair, then keep this row.
            noc.async_read(source, CoreLocalMem<uint32_t>(base), SPAN, {.page_id = tile, .offset_bytes = span}, {});
            noc.async_read(
                source,
                CoreLocalMem<uint32_t>(base + SPAN),
                SPAN,
                {.page_id = tile, .offset_bytes = span + FACE_BYTES},
                {});
            noc.async_read_barrier();
            auto left = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + pick);
            auto right = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + pick + SPAN);
            auto to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + row_offset(0));
            auto to_right = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + row_offset(0) + FACE_BYTES);
            for (uint32_t k = 0; k < ROW_BYTES / 4; ++k) {
                to[k] = left[k];
            }
            for (uint32_t k = 0; k < ROW_BYTES / 4; ++k) {
                to_right[k] = right[k];
            }
            noc.async_write(band, dest, OUT_SIZE, {.offset_bytes = 0}, {.page_id = tile});
            noc.async_write_barrier();
        }
    }
}
