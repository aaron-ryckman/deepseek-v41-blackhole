// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t CB_STAGE = 0, CB_WORK = 1;
constexpr uint32_t feature_index(uint32_t f, uint32_t t) {
    return (f >> 3) * 256 + (4 * ((f & 7) >> 1) + (t & 3)) * 16 + 2 * (t >> 2) + (f & 1);
}
constexpr uint32_t tile_index(uint32_t r, uint32_t c) {
    return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15);
}
// Rows from 16 on sit in the tile's lower two faces.
constexpr uint32_t fp32_row_offset(uint32_t row) { return (row >> 4) * 2048 + (row & 15) * 64; }
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr auto sargs = TensorAccessorArgs<0, 0>();
    constexpr auto pargs =
        TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    Noc noc;
    DataflowBuffer stage(CB_STAGE), work(CB_WORK);
    stage.reserve_back(1);
    const uint32_t sp = stage.get_write_ptr();
    const auto coeff = TensorAccessor(pargs, get_arg_val<uint32_t>(2));
    const auto stream = TensorAccessor(sargs, get_arg_val<uint32_t>(3));
    for (uint32_t j = 0; j < ROWS; ++j) {
        noc.async_read(
            coeff,
            CoreLocalMem<uint32_t>(sp + 2048 + j * 64),
            16,
            {.page_id = 0, .offset_bytes = fp32_row_offset(j)},
            {});
    }
    noc.async_read_barrier();
    auto r = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        for (uint32_t j = 0; j < ROWS; ++j) {
            noc.async_read(stream, CoreLocalMem<uint32_t>(sp), 2048, {.page_id = j * WIDTH + tile}, {});
            noc.async_read_barrier();
            work.reserve_back(1);
            auto w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work.get_write_ptr());
            // R work pages recycle in row order, so constants written on the first tile stay.
            if (tile == first) {
                auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp + 2048 + j * 64);
                for (uint32_t i = 0; i < 1024; ++i) {
                    w[i] = 0;
                }
                for (uint32_t t = 0; t < 32; ++t) {
                    for (uint32_t k = 0; k < 4; ++k) {
                        w[feature_index(4 + k, t)] = p[tile_index(0, k)];
                    }
                }
            }
            for (uint32_t t = 0; t < 32; ++t) {
                for (uint32_t k = 0; k < 4; ++k) {
                    w[feature_index(k, t)] = uint32_t(r[tile_index(k, t)]) << 16;
                }
            }
            work.push_back(1);
        }
    }
}
