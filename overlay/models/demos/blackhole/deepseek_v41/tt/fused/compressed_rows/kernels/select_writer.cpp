// SPDX-License-Identifier: Apache-2.0
// Writes this core's tiled bands. The first core also writes the additive row mask: zero for a chosen row, -inf for
// an unfilled one, repeated over the local heads.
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
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(0));
    const auto rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(1));
    const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t writes_mask = get_arg_val<uint32_t>(5);
    constexpr uint32_t capacity = get_named_compile_time_arg_val("capacity");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t TILE_BYTES = 2048;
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
    if (writes_mask) {
        DataflowBuffer scratch(2);
        scratch.reserve_back(1);
        const uint32_t id_l1 = scratch.get_write_ptr();
        const uint32_t tile_l1 = id_l1 + 2048;
        noc_async_read(ids.get_noc_addr(0), id_l1, 2048);
        noc_async_read_barrier();
        auto* picked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_l1);
        auto* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_l1);
        for (uint32_t t = 0; t < bands; ++t) {
            for (uint32_t c = 0; c < 32; ++c) {
                const uint16_t value = picked[t * 32 + c] < capacity ? 0 : NEGATIVE_INFINITY;
                const uint32_t face = c / 16;
                const uint32_t column = c % 16;
                for (uint32_t r = 0; r < 16; ++r) {
                    tile[face * 256 + r * 16 + column] = value;
                }
            }
            noc_async_write(tile_l1, mask.get_noc_addr(t), TILE_BYTES);
            noc_async_write_barrier();
        }
    }
}
