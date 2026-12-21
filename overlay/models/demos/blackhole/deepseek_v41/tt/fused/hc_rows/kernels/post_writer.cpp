// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t feature_index(uint32_t f, uint32_t t) {
    return (f >> 3) * 256 + (4 * ((f & 7) >> 1) + (t & 3)) * 16 + 2 * (t >> 2) + (f & 1);
}
constexpr uint32_t tile_index(uint32_t r, uint32_t c) {
    return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15);
}
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(2));
    Noc noc;
    DataflowBuffer result(2), stage(3);
    stage.reserve_back(1);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage.get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        out[i] = 0;
    }
    for (uint32_t tile = first; tile < first + count; ++tile) {
        for (uint32_t j = 0; j < ROWS; ++j) {
            result.wait_front(1);
            auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result.get_read_ptr());
            for (uint32_t k = 0; k < 4; ++k) {
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t bits = src[feature_index(26 + k, t)];
                    out[tile_index(k, t)] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
                }
            }
            noc.async_write(stage, output, 2048, {.offset_bytes = 0}, {.page_id = j * WIDTH + tile});
            noc.async_write_barrier();
            result.pop_front(1);
        }
    }
}
