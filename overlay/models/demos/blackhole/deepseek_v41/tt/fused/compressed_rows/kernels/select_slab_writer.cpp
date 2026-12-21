// SPDX-License-Identifier: Apache-2.0
// Writes this core's tiled bands into the R x 512 slab, then the block-diagonal mask.
// Width tile b is open on verify row b / 16 and -inf on every other verify row. An id at or past
// capacity is -inf on its own row too, the same rule as the one-row select.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto ids_args = TensorAccessorArgs<0, 0>();
    constexpr auto rows_args =
        TensorAccessorArgs<ids_args.next_compile_time_args_offset(), ids_args.next_common_runtime_args_offset()>();
    constexpr auto mask_args =
        TensorAccessorArgs<rows_args.next_compile_time_args_offset(), rows_args.next_common_runtime_args_offset()>();
    const auto rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(0));
    const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(1));
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    constexpr uint32_t capacity = get_named_compile_time_arg_val("capacity");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t segment_bands = get_named_compile_time_arg_val("segment_bands");
    constexpr uint32_t row_count = get_named_compile_time_arg_val("row_count");
    constexpr uint32_t head_tiles = get_named_compile_time_arg_val("head_tiles");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t id_bytes = segment_bands * 128;
    constexpr uint16_t NEGATIVE_INFINITY = 0xFF80;

    DataflowBuffer out(16);
    for (uint32_t band = first; band < first + count; ++band) {
        for (uint32_t c = 0; c < cols; ++c) {
            out.wait_front(1);
            noc_async_write(out.get_read_ptr(), rows.get_noc_addr(band * cols + c), TILE_BYTES);
            noc_async_write_barrier();
            out.pop_front(1);
        }
    }

    DataflowBuffer scratch(2);
    scratch.reserve_back(1);
    const uint32_t id_l1 = scratch.get_write_ptr();
    const uint32_t open_l1 = id_l1 + TILE_BYTES;
    const uint32_t closed_l1 = id_l1 + 2 * TILE_BYTES;
    auto* picked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_l1);
    auto* open = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(open_l1);
    auto* closed = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(closed_l1);
    for (uint32_t i = 0; i < TILE_BYTES / 2; ++i) {
        closed[i] = NEGATIVE_INFINITY;
    }
    uint32_t loaded = 0xffffffff;

    for (uint32_t band = first; band < first + count; ++band) {
        const uint32_t row = band / segment_bands;
        const uint32_t local = band - row * segment_bands;
        if (row != loaded) {
            const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(4 + row));
            noc_async_read(ids.get_noc_addr(0), id_l1, id_bytes);
            noc_async_read_barrier();
            loaded = row;
        }
        for (uint32_t c = 0; c < 32; ++c) {
            const uint16_t value = picked[local * 32 + c] < capacity ? 0 : NEGATIVE_INFINITY;
            const uint32_t face = c / 16;
            const uint32_t column = c % 16;
            for (uint32_t r = 0; r < 16; ++r) {
                open[face * 256 + r * 16 + column] = value;
            }
        }
        for (uint32_t q = 0; q < row_count; ++q) {
            const uint32_t tile_l1 = q == row ? open_l1 : closed_l1;
            for (uint32_t h = 0; h < head_tiles; ++h) {
                const uint32_t page = (q * head_tiles + h) * width_tiles + band;
                noc_async_write(tile_l1, mask.get_noc_addr(page), TILE_BYTES);
                noc_async_write_barrier();
            }
        }
    }
}
