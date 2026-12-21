// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t INNER = get_named_compile_time_arg_val("inner");
constexpr uint32_t GROUP = get_named_compile_time_arg_val("group");
constexpr uint32_t TILES_WIDE = get_named_compile_time_arg_val("tiles_wide");
constexpr uint32_t row_offset(uint32_t row) { return (row >> 4) * 1024 + (row & 15) * 32; }
void kernel_main() {
    const uint32_t first_addr = get_arg_val<uint32_t>(0), second_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output_a = TensorAccessor(args, first_addr);
    const auto output_b = TensorAccessor(args, second_addr);
    Noc noc;
    DataflowBuffer result(1), band(4);
    band.reserve_back(1);
    const uint32_t base = band.get_write_ptr();
    auto zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t i = 0; i < 2048 / 4; ++i) {
        zero[i] = 0;
    }
    auto out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
    for (uint32_t w = first; w < first + count; ++w) {
        const uint32_t outer = w / TILES_WIDE, tile = w % TILES_WIDE;
        if (tile < TILES_WIDE - 2) {
            continue;
        }
        const uint32_t page = (outer % GROUP) * TILES_WIDE + tile;
        result.wait_front(1);
        auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result.get_read_ptr());
        for (uint32_t i = 0; i < INNER; ++i) {
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t at = row_offset(i) / 2 + side * 256;
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t bits = src[at + c];
                    out[at + c] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
                }
            }
        }
        if (outer / GROUP == 0) {
            noc.async_write(band, output_a, 2048, {.offset_bytes = 0}, {.page_id = page});
        } else {
            noc.async_write(band, output_b, 2048, {.offset_bytes = 0}, {.page_id = page});
        }
        noc.async_write_barrier();
        result.pop_front(1);
    }
}
