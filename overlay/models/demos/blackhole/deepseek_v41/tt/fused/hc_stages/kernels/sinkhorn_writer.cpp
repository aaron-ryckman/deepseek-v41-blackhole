// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Custom dest TILE (feature f in dest-vector f, 32 token lanes) -> three standard
// fp32 TILEs: pre/post row0 columns0-3, comb rows0-3 columns0-3.
// Decode only: one live token; public shapes [1,1,1,4] and [1,1,4,4].
// Runtime: 0 pre, 1 post, 2 comb, 3 first tile, 4 tile count, 5 logical rows.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CB_OUT = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t CB_WRITE = get_named_compile_time_arg_val("cb_write");
constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t FACE = 256;

FORCE_INLINE float feat_token(volatile tt_l1_ptr float* tile, uint32_t feat, uint32_t token) {
    const uint32_t face = feat >> 3;
    const uint32_t vec = feat & 7;
    const uint32_t pair = vec >> 1;
    const uint32_t half = vec & 1;
    const uint32_t r = 4 * pair + (token & 3);
    const uint32_t c = 2 * (token >> 2) + half;
    return tile[face * FACE + r * 16 + c];
}

FORCE_INLINE void std_set(volatile tt_l1_ptr float* tile, uint32_t token, uint32_t col, float val) {
    const uint32_t face = ((token >> 4) << 1) + (col >> 4);
    const uint32_t r = token & 15;
    const uint32_t c = col & 15;
    tile[face * FACE + r * 16 + c] = val;
}

FORCE_INLINE void zero_tile(volatile tt_l1_ptr float* tile) {
    for (uint32_t i = 0; i < FACE * 4; i++) {
        tile[i] = 0.0f;
    }
}

void kernel_main() {
    const uint32_t pre_addr = get_arg_val<uint32_t>(0);
    const uint32_t post_addr = get_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t tiles = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);

    constexpr auto pre_args = TensorAccessorArgs<0, 0>();
    constexpr auto post_args =
        TensorAccessorArgs<pre_args.next_compile_time_args_offset(), pre_args.next_common_runtime_args_offset()>();
    constexpr auto comb_args =
        TensorAccessorArgs<post_args.next_compile_time_args_offset(), post_args.next_common_runtime_args_offset()>();
    const auto pre = TensorAccessor(pre_args, pre_addr);
    const auto post = TensorAccessor(post_args, post_addr);
    const auto comb = TensorAccessor(comb_args, comb_addr);

    Noc noc;
    DataflowBuffer result(CB_OUT);
    DataflowBuffer scratch(CB_WRITE);
    scratch.reserve_back(1);
    volatile tt_l1_ptr float* out = reinterpret_cast<volatile tt_l1_ptr float*>(scratch.get_write_ptr());

    for (uint32_t t = 0; t < tiles; t++) {
        const uint32_t tile = first + t;
        const uint32_t row0 = tile * 32;
        const uint32_t live = rows > row0 ? (rows - row0 < 32 ? rows - row0 : 32) : 0;
        result.wait_front(1);
        volatile tt_l1_ptr float* src = reinterpret_cast<volatile tt_l1_ptr float*>(result.get_read_ptr());

        zero_tile(out);
        for (uint32_t r = 0; r < live; r++) {
            for (uint32_t j = 0; j < 4; j++) {
                std_set(out, r, j, feat_token(src, j, r));
            }
        }
        noc.async_write(scratch, pre, TILE_BYTES, {.offset_bytes = 0}, {.page_id = tile});
        noc.async_write_barrier();

        zero_tile(out);
        for (uint32_t r = 0; r < live; r++) {
            for (uint32_t j = 0; j < 4; j++) {
                std_set(out, r, j, feat_token(src, j + 4, r));
            }
        }
        noc.async_write(scratch, post, TILE_BYTES, {.offset_bytes = 0}, {.page_id = tile});
        noc.async_write_barrier();

        zero_tile(out);
        for (uint32_t r = 0; r < live; r++) {
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) {
                    std_set(out, j, k, feat_token(src, 8 + j * 4 + k, r));
                }
            }
        }
        noc.async_write(scratch, comb, TILE_BYTES, {.offset_bytes = 0}, {.page_id = tile});
        noc.async_write_barrier();
        result.pop_front(1);
    }
}
