// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
constexpr uint32_t INNER = get_named_compile_time_arg_val("inner");
constexpr uint32_t GROUP = get_named_compile_time_arg_val("group");
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t TILES_WIDE = get_named_compile_time_arg_val("tiles_wide");
constexpr bool INVERSE = get_named_compile_time_arg_val("inverse") != 0;
constexpr uint32_t FACE_BYTES = 512, SPAN = 64;
constexpr uint32_t row_offset(uint32_t row) { return (row >> 4) * 1024 + (row & 15) * 32; }
void kernel_main() {
    const uint32_t value_addr = get_arg_val<uint32_t>(0), phase_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_addr = get_arg_val<uint32_t>(2), second_addr = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4), count = get_arg_val<uint32_t>(5);
    constexpr auto vargs = TensorAccessorArgs<0, 0>();
    constexpr auto pargs =
        TensorAccessorArgs<vargs.next_compile_time_args_offset(), vargs.next_common_runtime_args_offset()>();
    constexpr auto oargs =
        TensorAccessorArgs<pargs.next_compile_time_args_offset(), pargs.next_common_runtime_args_offset()>();
    const auto value = TensorAccessor(vargs, value_addr);
    const auto phases = TensorAccessor(pargs, phase_addr);
    const auto output_a = TensorAccessor(oargs, first_addr);
    const auto output_b = TensorAccessor(oargs, second_addr);
    Noc noc;
    DataflowBuffer work(0), band(2), phase_stage(3), gather_stage(5);
    phase_stage.reserve_back(1);
    const uint32_t phase_base = phase_stage.get_write_ptr();
    bool has_tail = false;
    for (uint32_t w = first; w < first + count; ++w) {
        has_tail |= w % TILES_WIDE >= TILES_WIDE - 2;
    }
    if (has_tail) {
        for (uint32_t row = 0; row < ROWS; ++row) {
            noc.async_read(phases, CoreLocalMem<uint32_t>(phase_base + row * 256), 256, {.page_id = row}, {});
        }
        noc.async_read_barrier();
    }
    band.reserve_back(1);
    gather_stage.reserve_back(1);
    const uint32_t base = gather_stage.get_write_ptr(), out = band.get_write_ptr();
    auto zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    for (uint32_t i = 0; i < 2048 / 4; ++i) {
        zero[i] = 0;
    }
    for (uint32_t w = first; w < first + count; ++w) {
        const uint32_t outer = w / TILES_WIDE, tile = w % TILES_WIDE;
        const uint32_t from = row_offset(outer), span = from & ~(SPAN - 1), pick = from & (SPAN - 1);
        // Each half-face read is aligned to a pair of BF16 rows. Only the
        // selected row is copied; tile padding remains deterministic zero.
        for (uint32_t i = 0; i < INNER; ++i) {
            const uint32_t page = i * TILES_WIDE + tile, at = base + i * 2 * SPAN;
            noc.async_read(value, CoreLocalMem<uint32_t>(at), SPAN, {.page_id = page, .offset_bytes = span}, {});
            noc.async_read(value, CoreLocalMem<uint32_t>(at + SPAN), SPAN,
                           {.page_id = page, .offset_bytes = span + FACE_BYTES}, {});
        }
        noc.async_read_barrier();
        for (uint32_t i = 0; i < INNER; ++i) {
            for (uint32_t side = 0; side < 2; ++side) {
                auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 2 * SPAN + pick + side * SPAN);
                auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + row_offset(i) + side * FACE_BYTES);
                for (uint32_t k = 0; k < 8; ++k) {
                    dst[k] = src[k];
                }
            }
        }
        if (tile < TILES_WIDE - 2) {
            const uint32_t page = (outer % GROUP) * TILES_WIDE + tile;
            if (outer / GROUP == 0) {
                noc.async_write(band, output_a, 2048, {.offset_bytes = 0}, {.page_id = page});
            } else {
                noc.async_write(band, output_b, 2048, {.offset_bytes = 0}, {.page_id = page});
            }
            noc.async_write_barrier();
            continue;
        }
        const uint32_t which = tile - (TILES_WIDE - 2);
        work.reserve_back(2);
        auto v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work.get_write_ptr());
        auto p = v + 1024;
        for (uint32_t i = 0; i < 2048; ++i) {
            v[i] = 0;
        }
        auto src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out);
        for (uint32_t i = 0; i < INNER; ++i) {
            const uint32_t phase_row = INVERSE ? i : outer;
            const auto phase = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(phase_base + phase_row * 256);
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t at = row_offset(i) / 2 + side * 256;
                for (uint32_t c = 0; c < 16; ++c) {
                    v[at + c] = uint32_t(src[at + c]) << 16;
                }
                const uint32_t pair = which * 16 + side * 8;
                for (uint32_t k = 0; k < 8; ++k) {
                    p[at + 2 * k] = phase[pair + k];
                    p[at + 2 * k + 1] = phase[32 + pair + k];
                }
            }
        }
        work.push_back(2);
    }
}
