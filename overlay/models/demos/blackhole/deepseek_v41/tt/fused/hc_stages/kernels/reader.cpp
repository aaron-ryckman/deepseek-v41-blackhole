// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t CB_STAGE = 0, CB_WORK = 1;
constexpr bool POST = get_named_compile_time_arg_val("post") != 0;
constexpr uint32_t feature_index(uint32_t f, uint32_t t) {
    return (f >> 3) * 256 + (4 * ((f & 7) >> 1) + (t & 3)) * 16 + 2 * (t >> 2) + (f & 1);
}
constexpr uint32_t tile_index(uint32_t r, uint32_t c) {
    return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15);
}
void kernel_main() {
    const uint32_t ra = get_arg_val<uint32_t>(0), pa = get_arg_val<uint32_t>(1), ca = get_arg_val<uint32_t>(2),
                   xa = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4), count = get_arg_val<uint32_t>(5), x_row = get_arg_val<uint32_t>(6);
    constexpr auto rargs = TensorAccessorArgs<0, 0>();
    constexpr auto pargs =
        TensorAccessorArgs<rargs.next_compile_time_args_offset(), rargs.next_common_runtime_args_offset()>();
    constexpr auto cargs =
        TensorAccessorArgs<pargs.next_compile_time_args_offset(), pargs.next_common_runtime_args_offset()>();
    constexpr auto xargs =
        TensorAccessorArgs<cargs.next_compile_time_args_offset(), cargs.next_common_runtime_args_offset()>();
    const auto residual = TensorAccessor(rargs, ra);
    const auto coeff = TensorAccessor(pargs, pa);
    const auto comb = TensorAccessor(cargs, ca);
    const auto x = TensorAccessor(xargs, xa);
    Noc noc;
    DataflowBuffer stage(CB_STAGE), work(CB_WORK);
    stage.reserve_back(1);
    const uint32_t sp = stage.get_write_ptr();
    // Only four live coefficients are needed; avoid rereading padding on every core.
    noc.async_read(coeff, CoreLocalMem<uint32_t>(sp + 4096), 16, {.page_id = 0}, {});
    if constexpr (POST) {
        for (uint32_t k = 0; k < 4; ++k) {
            noc.async_read(
                comb, CoreLocalMem<uint32_t>(sp + 8192 + k * 64), 16, {.page_id = 0, .offset_bytes = k * 64}, {});
        }
    }
    noc.async_read_barrier();
    auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp + 4096);
    auto c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp + 8192);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        noc.async_read(residual, CoreLocalMem<uint32_t>(sp), 2048, {.page_id = tile}, {});
        if constexpr (POST) {
            noc.async_read(x, CoreLocalMem<uint32_t>(sp + 2048), 2048, {.page_id = tile}, {});
        }
        noc.async_read_barrier();
        auto r = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
        auto a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp + 2048);
        work.reserve_back(1);
        auto w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work.get_write_ptr());
        // CB_WORK is one page and compute only reads it. Retain constants
        // after the consumer releases the page between hidden tiles.
        if (tile == first) {
            for (uint32_t i = 0; i < 1024; ++i) {
                w[i] = 0;
            }
            for (uint32_t t = 0; t < 32; ++t) {
                if constexpr (POST) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        w[feature_index(5 + j, t)] = p[tile_index(0, j)];
                        for (uint32_t k = 0; k < 4; ++k) {
                            w[feature_index(9 + k * 4 + j, t)] = c[tile_index(k, j)];
                        }
                    }
                } else {
                    for (uint32_t k = 0; k < 4; ++k) {
                        w[feature_index(4 + k, t)] = p[tile_index(0, k)];
                    }
                }
            }
        }
        for (uint32_t t = 0; t < 32; ++t) {
            for (uint32_t k = 0; k < 4; ++k) {
                w[feature_index(k, t)] = uint32_t(r[tile_index(k, t)]) << 16;
            }
            if constexpr (POST) {
                w[feature_index(4, t)] = uint32_t(a[tile_index(x_row, t)]) << 16;
            }
        }
        work.push_back(1);
    }
}
