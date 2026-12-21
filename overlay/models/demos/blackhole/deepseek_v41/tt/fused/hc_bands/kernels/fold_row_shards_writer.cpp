// SPDX-License-Identifier: Apache-2.0
// Same ordered fold normalization, with disjoint ownership of complete face rows.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t tile_word(uint32_t row, uint32_t column) {
    return (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15);
}

union Bits {
    uint32_t u;
    float f;
};

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t band = get_arg_val<uint32_t>(1);
    const Bits per_value{get_arg_val<uint32_t>(2)}, eps{get_arg_val<uint32_t>(3)};
    const uint32_t first_row = get_arg_val<uint32_t>(4), row_count = get_arg_val<uint32_t>(5);
    DataflowBuffer sum(1);
    sum.wait_front(1);
    auto* words = reinterpret_cast<volatile tt_l1_ptr float*>(sum.get_read_ptr());
    for (uint32_t row = first_row; row < first_row + row_count; ++row) {
        const float mean = words[tile_word(row, 24)] * per_value.f + eps.f;
        Bits inverse{.f = mean};
        inverse.u = 0x5f375a86u - (inverse.u >> 1);
        for (uint32_t i = 0; i < 5; ++i) {
            inverse.f *= 1.5f - 0.5f * mean * inverse.f * inverse.f;
        }
        for (uint32_t column = 0; column < 24; ++column) {
            words[tile_word(row, column)] *= inverse.f;
        }
        words[tile_word(row, 24)] = 0.0f;
    }
    // Every writer owns complete face rows. No full-tile writes overlap another worker.
    for (uint32_t row = first_row; row < first_row + row_count; ++row) {
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t offset = tile_word(row, face * 16) * sizeof(float);
            noc_async_write(sum.get_read_ptr() + offset, output.get_noc_addr(band) + offset, 64);
        }
    }
    noc_async_write_barrier();
    sum.pop_front(1);
}
