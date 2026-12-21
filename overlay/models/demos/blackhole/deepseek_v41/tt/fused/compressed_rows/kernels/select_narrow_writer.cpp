// SPDX-License-Identifier: Apache-2.0
// Reuse the slab gather's reader and tilizer. Copy its BF16 tiles directly to
// [1,R,512,D], publish only each row's own id mask, and copy its ring-mask prefix.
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
    constexpr auto valid_args =
        TensorAccessorArgs<mask_args.next_compile_time_args_offset(), mask_args.next_common_runtime_args_offset()>();
    const auto rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(0));
    const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(1));
    const auto valid = TensorAccessor(valid_args, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3), count = get_arg_val<uint32_t>(4);
    constexpr uint32_t capacity = get_named_compile_time_arg_val("capacity");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t segment_bands = get_named_compile_time_arg_val("segment_bands");
    constexpr uint32_t row_start = get_named_compile_time_arg_val("row_start");
    constexpr uint32_t ring_tiles = get_named_compile_time_arg_val("ring_tiles");
    constexpr uint32_t mask_tiles = get_named_compile_time_arg_val("mask_tiles");
    constexpr uint32_t TILE_BYTES = 2048, id_bytes = segment_bands * 128;
    constexpr uint16_t NEGATIVE_INFINITY = 0xFF80;

    DataflowBuffer out(16);
    for (uint32_t band = first; band < first + count; ++band) {
        for (uint32_t c = 0; c < cols; ++c) {
            out.wait_front(1);
            const uint32_t page = (row_start * segment_bands + band) * cols + c;
            noc_async_write(out.get_read_ptr(), rows.get_noc_addr(page), TILE_BYTES);
            noc_async_write_barrier();
            out.pop_front(1);
        }
    }

    DataflowBuffer scratch(2);
    scratch.reserve_back(1);
    const uint32_t id_l1 = scratch.get_write_ptr();
    const uint32_t open_l1 = id_l1 + TILE_BYTES, window_l1 = id_l1 + 2 * TILE_BYTES;
    auto* picked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_l1);
    auto* open = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(open_l1);
    for (uint32_t i = 0; i < TILE_BYTES / 2; ++i) {
        open[i] = NEGATIVE_INFINITY;
    }
    uint32_t loaded = 0xffffffff;
    for (uint32_t band = first; band < first + count; ++band) {
        const uint32_t row = band / segment_bands;
        const uint32_t local = band - row * segment_bands;
        const uint32_t global_row = row_start + row;
        if (row != loaded) {
            const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(5 + row));
            noc_async_read(ids.get_noc_addr(0), id_l1, id_bytes);
            noc_async_read_barrier();
            loaded = row;
        }
        for (uint32_t c = 0; c < 32; ++c) {
            const uint16_t value = picked[local * 32 + c] < capacity ? 0 : NEGATIVE_INFINITY;
            const uint32_t face = c / 16, column = c % 16;
            for (uint32_t h = 0; h < 16; ++h) {
                open[face * 256 + h * 16 + column] = value;
            }
        }
        const uint32_t page = global_row * mask_tiles + ring_tiles + local;
        noc_async_write(open_l1, mask.get_noc_addr(page), TILE_BYTES);
        noc_async_write_barrier();
        // Only the unique owner of local band zero writes this row's ring prefix.
        if (local == 0) {
            for (uint32_t t = 0; t < ring_tiles; ++t) {
                noc_async_read(valid.get_noc_addr(global_row * ring_tiles + t), window_l1, TILE_BYTES);
                noc_async_read_barrier();
                noc_async_write(window_l1, mask.get_noc_addr(global_row * mask_tiles + t), TILE_BYTES);
                noc_async_write_barrier();
            }
        }
    }
}
