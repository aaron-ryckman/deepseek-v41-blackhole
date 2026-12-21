// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t TILES_WIDE = get_named_compile_time_arg_val("tiles_wide");
constexpr uint32_t HEIGHT = get_named_compile_time_arg_val("height");
constexpr uint32_t FIRST_TAIL = TILES_WIDE - 2, FACE = 16;
void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0), w = get_arg_val<uint32_t>(1);
    const uint32_t lo = get_arg_val<uint32_t>(2), hi = get_arg_val<uint32_t>(3);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, addr);
    Noc noc;
    DataflowBuffer result(1), band(4);
    band.reserve_back(1);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(band.get_write_ptr());
    // Padding rows inside the written faces are zero. Rows past 16 of a short tile are not written at all.
    const uint32_t last = HEIGHT <= FACE ? FACE : 32;
    for (uint32_t t = hi; hi == HEIGHT && t < last; ++t) {
        const uint32_t left = (t >> 4) * 512 + (t & 15) * FACE;
        for (uint32_t c = 0; c < FACE; ++c) {
            out[left + c] = 0;
            out[left + 256 + c] = 0;
        }
    }
    const uint32_t page = (w >> 1) * TILES_WIDE + FIRST_TAIL + (w & 1);
    result.wait_front(1);
    auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result.get_read_ptr());
    for (uint32_t t = lo; t < hi; ++t) {
        const uint32_t left = (t >> 4) * 512 + (t & 15) * FACE;
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t at = left + side * 256;
            for (uint32_t c = 0; c < FACE; ++c) {
                const uint32_t bits = src[at + c];
                out[at + c] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
            }
        }
    }
    // The last stripe also owns padding rows, exactly as the baseline
    // writer zeros them. Other workers never touch these byte ranges.
    const uint32_t end = hi == HEIGHT ? last : hi;
    // The byte ownership is unchanged; merge adjacent rows of the same face.
    for (uint32_t row = lo; row < end;) {
        const uint32_t boundary = ((row >> 4) + 1) * FACE;
        const uint32_t stop = end < boundary ? end : boundary;
        const uint32_t left = (row >> 4) * 512 + (row & 15) * FACE;
        const uint32_t bytes = (stop - row) * 32;
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t offset = (left + side * 256) * 2;
            noc_async_write(band.get_write_ptr() + offset, output.get_noc_addr(page) + offset, bytes);
        }
        row = stop;
    }
    noc.async_write_barrier();
    result.pop_front(1);
}
