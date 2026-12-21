// SPDX-License-Identifier: Apache-2.0
// Each core reports the largest logits of its share, per row. Frequent tokens sit together in the vocabulary,
// so a short list drops most of the plausible drafts before the Markov step re-ranks them.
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
    constexpr uint32_t KEEP = get_named_compile_time_arg_val("keep");
    constexpr uint32_t CAP = 32;
    constexpr uint32_t BATCH = 32, TILE_ROW_BYTES = 128, FACE_ROW_BYTES = 64, FACE_BYTES = 1024, VALUES = 32;

    DataflowBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    auto* result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + BATCH * TILE_ROW_BYTES);
    for (uint32_t row = 0; row < ROWS; ++row) {
        uint32_t keys[CAP] = {0}, bits[CAP] = {0}, indices[CAP] = {0};
        uint32_t lowest = 0, lowest_key = 0;
        for (uint32_t done = 0; done < count; done += BATCH) {
            const uint32_t tiles = count - done < BATCH ? count - done : BATCH;
            for (uint32_t j = 0; j < tiles; ++j) {
                const uint64_t tile = input.get_noc_addr(first + done + j) + row * FACE_ROW_BYTES;
                noc_async_read(tile, base + j * TILE_ROW_BYTES, FACE_ROW_BYTES);
                noc_async_read(tile + FACE_BYTES, base + j * TILE_ROW_BYTES + FACE_ROW_BYTES, FACE_ROW_BYTES);
            }
            noc_async_read_barrier();
            for (uint32_t v = 0; v < tiles * VALUES; ++v) {
                const uint32_t word = words[v];
                const uint32_t key = word ^ (static_cast<uint32_t>(static_cast<int32_t>(word) >> 31) | 0x80000000u);
                if (key > lowest_key) {
                    keys[lowest] = key;
                    bits[lowest] = word;
                    indices[lowest] = (first + done) * VALUES + v;
                    lowest_key = keys[0];
                    lowest = 0;
                    for (uint32_t k = 1; k < KEEP; ++k) {
                        if (keys[k] < lowest_key) {
                            lowest_key = keys[k];
                            lowest = k;
                        }
                    }
                }
            }
        }
        for (uint32_t k = 0; k < KEEP; ++k) {
            result[2 * k] = bits[k];
            result[2 * k + 1] = indices[k];
        }
        noc_async_write(base + BATCH * TILE_ROW_BYTES, output.get_noc_addr(core * ROWS + row), KEEP * 8);
        noc_async_write_barrier();
    }
}
