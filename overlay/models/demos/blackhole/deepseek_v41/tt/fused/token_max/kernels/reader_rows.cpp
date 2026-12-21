// SPDX-License-Identifier: Apache-2.0
// token_max over R rows of one tiled logit tensor: each core reports each row's largest value and index.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<0, 0>();
    constexpr auto output_args =
        TensorAccessorArgs<input_args.next_compile_time_args_offset(), input_args.next_common_runtime_args_offset()>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1));
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
    constexpr uint32_t BATCH = 32, TILE_ROW_BYTES = 128, FACE_ROW_BYTES = 64, FACE_BYTES = 1024, VALUES = 32;

    DataflowBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    auto* result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + BATCH * TILE_ROW_BYTES);
    for (uint32_t row = 0; row < ROWS; ++row) {
        uint32_t best_key = 0, best_bits = 0, best_index = 0;
        for (uint32_t done = 0; done < count; done += BATCH) {
            const uint32_t tiles = count - done < BATCH ? count - done : BATCH;
            for (uint32_t j = 0; j < tiles; ++j) {
                // Rows from 16 on sit in the tile's lower two faces.
                const uint64_t tile =
                    input.get_noc_addr(first + done + j) + (row >> 4) * 2 * FACE_BYTES + (row & 15) * FACE_ROW_BYTES;
                noc_async_read(tile, base + j * TILE_ROW_BYTES, FACE_ROW_BYTES);
                noc_async_read(tile + FACE_BYTES, base + j * TILE_ROW_BYTES + FACE_ROW_BYTES, FACE_ROW_BYTES);
            }
            noc_async_read_barrier();
            for (uint32_t v = 0; v < tiles * VALUES; ++v) {
                const uint32_t bits = words[v];
                const uint32_t key = bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
                if (key > best_key) {
                    best_key = key;
                    best_bits = bits;
                    best_index = (first + done) * VALUES + v;
                }
            }
        }
        result[0] = best_bits;
        result[1] = best_index;
        noc_async_write(base + BATCH * TILE_ROW_BYTES, output.get_noc_addr(core * ROWS + row), 64);
        noc_async_write_barrier();
    }
}
