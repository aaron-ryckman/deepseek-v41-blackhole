// SPDX-License-Identifier: Apache-2.0
// Ring write in place, one cache tile per unit: kv row r lands in ring slot s where select[s][r] is nonzero.
// Reads the unit's select band, its kv column tile and its cache tile together, finds the selected slots in the
// band, copies each one's two 32-byte face rows from kv, and writes the cache tile back if anything changed.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDE = get_named_compile_time_arg_val("wide");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base"), EXTRA = get_named_compile_time_arg_val("extra");
constexpr uint32_t PAGE = 2048, FACE = 512, FACE_ROW = 32;

// Byte offset of tile row ``row``, columns 16h..16h+15, inside a 32x32 BF16 tile.
inline uint32_t face_row(uint32_t row, uint32_t h) { return ((row >> 4) * 2 + h) * FACE + (row & 15) * FACE_ROW; }

void kernel_main() {
    // Avoid the dispatch overhead of per-core arguments.
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = BASE + (core < EXTRA ? 1 : 0);
    const uint32_t first = core * BASE + (core < EXTRA ? core : EXTRA);
    constexpr auto cargs = TensorAccessorArgs<0, 0>();
    constexpr auto kargs =
        TensorAccessorArgs<cargs.next_compile_time_args_offset(), cargs.next_common_runtime_args_offset()>();
    constexpr auto sargs =
        TensorAccessorArgs<kargs.next_compile_time_args_offset(), kargs.next_common_runtime_args_offset()>();
    const auto cache = TensorAccessor(cargs, get_common_arg_val<uint32_t>(0));
    const auto kv = TensorAccessor(kargs, get_common_arg_val<uint32_t>(1));
    const auto select = TensorAccessor(sargs, get_common_arg_val<uint32_t>(2));
    DataflowBuffer scratch(0);
    scratch.reserve_back(3);
    const uint32_t tile_at = scratch.get_write_ptr(), kv_at = tile_at + PAGE, select_at = kv_at + PAGE;
    for (uint32_t unit = first; unit < first + count; ++unit) {
        const uint32_t band = unit / WIDE, column = unit % WIDE;
        noc_async_read(select.get_noc_addr(band), select_at, PAGE);
        noc_async_read(kv.get_noc_addr(column), kv_at, PAGE);
        noc_async_read(cache.get_noc_addr(unit), tile_at, PAGE);
        noc_async_read_barrier();
        invalidate_l1_cache();
        bool changed = false;
        for (uint32_t slot = 0; slot < 32; ++slot) {
            // Two BF16 columns a word, low half first. The first selected column wins; the matmul it replaces
            // would sum several, which no caller asks for.
            int32_t source = -1;
            for (uint32_t r = 0; r < ROWS && source < 0; r += 2) {
                uint32_t word = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    select_at + face_row(slot, r >> 4) + (r & 15) * 2);
                word &= (r + 1 < ROWS) ? 0x7fff7fffu : 0x7fffu;
                if (word) {
                    source = (word & 0x7fffu) ? r : r + 1;
                }
            }
            if (source < 0) {
                continue;
            }
            changed = true;
            for (uint32_t h = 0; h < 2; ++h) {
                auto from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kv_at + face_row(source, h));
                auto to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_at + face_row(slot, h));
                for (uint32_t w = 0; w < FACE_ROW / 4; ++w) {
                    to[w] = from[w];
                }
            }
        }
        if (changed) {
            noc_async_write(tile_at, cache.get_noc_addr(unit), PAGE);
            noc_async_write_barrier();
        }
    }
}
