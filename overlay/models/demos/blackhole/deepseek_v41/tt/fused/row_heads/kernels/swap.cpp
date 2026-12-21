// SPDX-License-Identifier: Apache-2.0
// Swaps the row axis with the outer axis of a BF16 tensor, tile by tile: output tile (a, j) holds, in row i, row a of
// input tile (i, j). One RISC-V, no compute: rows are NoC reads, so a tile costs its live rows and nothing else.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t TILES_WIDE = get_named_compile_time_arg_val("tiles_wide");
constexpr uint32_t INNER = get_named_compile_time_arg_val("inner");
constexpr uint32_t GROUP = get_named_compile_time_arg_val("group");
constexpr uint32_t OUT_SIZE = 2048, FACE_BYTES = 512, ROW_BYTES = 32, SPAN = 64;
constexpr uint32_t row_offset(uint32_t row) { return (row >> 4) * 1024 + (row & 15) * ROW_BYTES; }
void kernel_main() {
    const uint32_t source_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_addr = get_arg_val<uint32_t>(1), second_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3), count = get_arg_val<uint32_t>(4);
    constexpr auto in_args = TensorAccessorArgs<0, 0>();
    constexpr auto out_args =
        TensorAccessorArgs<in_args.next_compile_time_args_offset(), in_args.next_common_runtime_args_offset()>();
    const auto source = TensorAccessor(in_args, source_addr);
    const auto output_a = TensorAccessor(out_args, first_addr);
    const auto output_b = TensorAccessor(out_args, second_addr);
    Noc noc;
    DataflowBuffer band(0), stage(1);
    band.reserve_back(1);
    stage.reserve_back(1);
    const uint32_t out = band.get_write_ptr(), base = stage.get_write_ptr();
    auto words = reinterpret_cast<uint32_t*>(out);
    for (uint32_t i = 0; i < OUT_SIZE / 4; ++i) {
        words[i] = 0;
    }
    for (uint32_t w = first; w < first + count; ++w) {
        const uint32_t outer = w / TILES_WIDE, tile = w % TILES_WIDE;
        const uint32_t from = row_offset(outer), span = from & ~(SPAN - 1), pick = from & (SPAN - 1);
        // DRAM reads want 64-byte alignment: stage the pair of rows, then keep one.
        for (uint32_t i = 0; i < INNER; ++i) {
            const uint32_t page = i * TILES_WIDE + tile, at = base + i * 2 * SPAN;
            noc.async_read(source, CoreLocalMem<uint32_t>(at), SPAN, {.page_id = page, .offset_bytes = span}, {});
            noc.async_read(
                source, CoreLocalMem<uint32_t>(at + SPAN), SPAN, {.page_id = page, .offset_bytes = span + FACE_BYTES}, {});
        }
        noc.async_read_barrier();
        for (uint32_t i = 0; i < INNER; ++i) {
            const uint32_t at = base + i * 2 * SPAN + pick;
            auto left = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
            auto right = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at + SPAN);
            auto to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + row_offset(i));
            auto to_right = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + row_offset(i) + FACE_BYTES);
            for (uint32_t k = 0; k < ROW_BYTES / 4; ++k) {
                to[k] = left[k];
            }
            for (uint32_t k = 0; k < ROW_BYTES / 4; ++k) {
                to_right[k] = right[k];
            }
        }
        const uint32_t page = (outer % GROUP) * TILES_WIDE + tile;
        if (outer / GROUP == 0) {
            noc.async_write(band, output_a, OUT_SIZE, {.offset_bytes = 0}, {.page_id = page});
        } else {
            noc.async_write(band, output_b, OUT_SIZE, {.offset_bytes = 0}, {.page_id = page});
        }
        noc.async_write_barrier();
    }
}
