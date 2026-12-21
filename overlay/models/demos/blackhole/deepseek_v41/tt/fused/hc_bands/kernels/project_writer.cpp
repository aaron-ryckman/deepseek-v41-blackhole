// SPDX-License-Identifier: Apache-2.0
// Each lane writes its partial mixes to its own batch, with its energy per token in the first padded column.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t tile_word(uint32_t row, uint32_t column) {
    return (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15);
}

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1);
    DataflowBuffer mix(2), energy(4);
    for (uint32_t band = 0; band < BANDS; ++band) {
        mix.wait_front(1);
        energy.wait_front(1);
        auto* mixes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mix.get_read_ptr());
        auto* energies = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(energy.get_read_ptr());
        for (uint32_t row = 0; row < 32; ++row) {
            mixes[tile_word(row, 24)] = energies[tile_word(row, 0)];
        }
        noc_async_write(mix.get_read_ptr(), output.get_noc_addr(lane * BANDS + band), 4096);
        noc_async_write_barrier();
        energy.pop_front(1);
        mix.pop_front(1);
    }
}
