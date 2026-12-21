// SPDX-License-Identifier: Apache-2.0
// One core, data movement only. Writes row zero of a one-row tiled tensor into the row of a tiled ring named by the
// per-token slot tensor, leaving the other 31 rows of that tile band as they are.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto slot_args = TensorAccessorArgs<0, 0>();
    constexpr auto row_args =
        TensorAccessorArgs<slot_args.next_compile_time_args_offset(), slot_args.next_common_runtime_args_offset()>();
    constexpr auto ring_args =
        TensorAccessorArgs<row_args.next_compile_time_args_offset(), row_args.next_common_runtime_args_offset()>();
    const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(0));
    const auto row = TensorAccessor(row_args, get_arg_val<uint32_t>(1));
    const auto ring = TensorAccessor(ring_args, get_arg_val<uint32_t>(2));
    constexpr uint32_t slot_index = get_named_compile_time_arg_val("slot_index");
    constexpr uint32_t tiles = get_named_compile_time_arg_val("tiles");
    constexpr uint32_t TILE_BYTES = 2048, FACE_BYTES = 512, FACE_ROW_WORDS = 8;

    DataflowBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    noc_async_read(slot.get_noc_addr(0), base, 64);
    noc_async_read_barrier();
    const uint32_t target = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base)[slot_index];
    const uint32_t band = target / 32, y = target % 32;
    const uint32_t row_l1 = base + 64, band_l1 = row_l1 + tiles * TILE_BYTES;
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_read(row.get_noc_addr(t), row_l1 + t * TILE_BYTES, TILE_BYTES);
        noc_async_read(ring.get_noc_addr(band * tiles + t), band_l1 + t * TILE_BYTES, TILE_BYTES);
    }
    noc_async_read_barrier();
    const uint32_t offset = (y / 16) * (2 * FACE_BYTES) + (y % 16) * 32;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t tile = band_l1 + t * TILE_BYTES;
        for (uint32_t face = 0; face < 2; ++face) {
            auto* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1 + t * TILE_BYTES + face * FACE_BYTES);
            auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + offset + face * FACE_BYTES);
            for (uint32_t w = 0; w < FACE_ROW_WORDS; ++w) {
                to[w] = from[w];
            }
        }
        noc_async_write(tile, ring.get_noc_addr(band * tiles + t), TILE_BYTES);
    }
    noc_async_write_barrier();
}
