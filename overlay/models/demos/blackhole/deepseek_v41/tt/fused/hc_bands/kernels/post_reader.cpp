// SPDX-License-Identifier: Apache-2.0
// Residual streams [1,4,R,D], x [1,1,R,D], post and comb FP32 [1,1,R,32]. Output J mixes the streams by comb columns
// L*4+J and x by post column J. Twenty coefficient tiles per band, then five input tiles per hidden tile.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t row_word(uint32_t row, uint32_t column) {
    return (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr auto streams_args = TensorAccessorArgs<0, 0>();
    constexpr auto x_args = TensorAccessorArgs<
        streams_args.next_compile_time_args_offset(),
        streams_args.next_common_runtime_args_offset()>();
    constexpr auto post_args =
        TensorAccessorArgs<x_args.next_compile_time_args_offset(), x_args.next_common_runtime_args_offset()>();
    constexpr auto comb_args =
        TensorAccessorArgs<post_args.next_compile_time_args_offset(), post_args.next_common_runtime_args_offset()>();
    const auto streams = TensorAccessor(streams_args, get_arg_val<uint32_t>(2));
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(3));
    const auto post = TensorAccessor(post_args, get_arg_val<uint32_t>(4));
    const auto comb = TensorAccessor(comb_args, get_arg_val<uint32_t>(5));
    DataflowBuffer stage(0), coefficients(1), scratch(3);
    scratch.reserve_back(2);
    const uint32_t post_l1 = scratch.get_write_ptr(), comb_l1 = post_l1 + 4096;
    auto* post_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(post_l1);
    auto* comb_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(comb_l1);
    for (uint32_t band = 0; band < BANDS; ++band) {
        noc_async_read(post.get_noc_addr(band), post_l1, 4096);
        noc_async_read(comb.get_noc_addr(band), comb_l1, 4096);
        noc_async_read_barrier();
        coefficients.reserve_back(20);
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefficients.get_write_ptr());
        for (uint32_t output = 0; output < 4; ++output) {
            for (uint32_t row = 0; row < 32; ++row) {
                for (uint32_t stream = 0; stream < 4; ++stream) {
                    out[(output * 5 + stream) * 1024 + row_word(row, 0)] = comb_words[row_word(row, stream * 4 + output)];
                }
                out[(output * 5 + 4) * 1024 + row_word(row, 0)] = post_words[row_word(row, output)];
            }
        }
        coefficients.push_back(20);
        for (uint32_t tile = first; tile < first + count; ++tile) {
            stage.reserve_back(5);
            const uint32_t ptr = stage.get_write_ptr();
            for (uint32_t stream = 0; stream < 4; ++stream) {
                noc_async_read(streams.get_noc_addr((stream * BANDS + band) * WIDTH + tile), ptr + stream * 2048, 2048);
            }
            noc_async_read(x.get_noc_addr(band * WIDTH + tile), ptr + 4 * 2048, 2048);
            noc_async_read_barrier();
            stage.push_back(5);
        }
    }
}
