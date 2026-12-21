// SPDX-License-Identifier: Apache-2.0
// topk_live reader for one stripe of chunks. The mailbox chunk count is how many chunks this core pushes.
// Local chunk 0 is absolute chunk `chunk_begin`. The merge adds chunk_begin * K to each index.
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t max_chunks = get_arg_val<uint32_t>(3);
    const uint32_t input_page_bytes = get_arg_val<uint32_t>(5);
    const uint32_t length_addr = get_arg_val<uint32_t>(6);
    const uint32_t chunk_begin = get_arg_val<uint32_t>(7);
    const uint32_t chunk_end = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_chunk = get_compile_time_arg_val(3);
    constexpr uint32_t k = get_compile_time_arg_val(4);
    constexpr auto input_args = TensorAccessorArgs<5>();
    constexpr auto length_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();

    const auto input = TensorAccessor(input_args, src_addr, input_page_bytes);
    const auto length_word = TensorAccessor(length_args, length_addr);
    CircularBuffer input_cb(cb_in);
    CircularBuffer control(3);
    Noc noc;

    control.reserve_back(1);
    const uint32_t base = control.get_write_ptr();
    const uint32_t stage = (base + 63) & ~static_cast<uint32_t>(63);
    noc_async_read(length_word.get_noc_addr(0), stage, 64);
    noc_async_read_barrier();
    const uint32_t length = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    uint32_t live = (length + k - 1) / k;
    live = live < 1 ? 1 : (live > max_chunks ? max_chunks : live);
    uint32_t begin = chunk_begin;
    uint32_t end = chunk_end < live ? chunk_end : live;
    // A stripe past the live cut still runs one chunk. Those scores are already -inf, so the indices come out invalid.
    if (begin >= end) {
        begin = chunk_begin < max_chunks ? chunk_begin : (max_chunks > 0 ? max_chunks - 1 : 0);
        end = begin + 1;
    }
    const uint32_t num_chunks = end - begin;
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    words[0] = num_chunks;
    words[1] = k;
    control.push_back(1);

    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const uint32_t row = start_row + local_row;
        for (uint32_t chunk = begin; chunk < end; ++chunk) {
            input_cb.reserve_back(tiles_per_chunk);
            for (uint32_t tile = 0; tile < tiles_per_chunk; ++tile) {
                const uint32_t tile_offset = tile * tile_bytes;
                const uint32_t read_bytes =
                    tile_offset < chunk_bytes ? (chunk_bytes - tile_offset < tile_bytes ? chunk_bytes - tile_offset : tile_bytes) : 0;
                if (read_bytes != 0) {
                    noc.async_read(
                        input,
                        input_cb,
                        read_bytes,
                        {.page_id = row, .offset_bytes = chunk * chunk_bytes + tile_offset},
                        {.offset_bytes = tile_offset});
                }
            }
            noc.async_read_barrier();
            input_cb.push_back(tiles_per_chunk);
        }
    }
}
