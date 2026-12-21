// SPDX-License-Identifier: Apache-2.0
// Streams [1,4,R,D] and FP32 coefficients [1,1,R,32], columns 0-3. One coefficient tile per stream, its first column
// holding that column of ``previous``, then the four stream tiles of each hidden tile.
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
    constexpr auto previous_args = TensorAccessorArgs<
        streams_args.next_compile_time_args_offset(),
        streams_args.next_common_runtime_args_offset()>();
    const auto streams = TensorAccessor(streams_args, get_arg_val<uint32_t>(2));
    const auto previous = TensorAccessor(previous_args, get_arg_val<uint32_t>(3));
    DataflowBuffer stage(0), coefficients(1), scratch(3);
    scratch.reserve_back(1);
    const uint32_t source_l1 = scratch.get_write_ptr();
    auto* source = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source_l1);
    for (uint32_t band = 0; band < BANDS; ++band) {
        noc_async_read(previous.get_noc_addr(band), source_l1, 4096);
        noc_async_read_barrier();
        coefficients.reserve_back(4);
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefficients.get_write_ptr());
        for (uint32_t stream = 0; stream < 4; ++stream) {
            for (uint32_t row = 0; row < 32; ++row) {
                out[stream * 1024 + row_word(row, 0)] = source[row_word(row, stream)];
            }
        }
        coefficients.push_back(4);
        for (uint32_t tile = first; tile < first + count; ++tile) {
            stage.reserve_back(4);
            const uint32_t ptr = stage.get_write_ptr();
            for (uint32_t stream = 0; stream < 4; ++stream) {
                noc_async_read(streams.get_noc_addr((stream * BANDS + band) * WIDTH + tile), ptr + stream * 2048, 2048);
            }
            noc_async_read_barrier();
            stage.push_back(4);
        }
    }
}
