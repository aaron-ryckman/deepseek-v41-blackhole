// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Read one or more fp32 TILE pages of mixes [rows, 32] (24 live columns) plus the
// scale[3] and base[24] rows, apply the affine mix*scale+base, and emit a custom
// TILE whose dest-vector f holds the 32 tokens of mix feature f (one SFPU lane
// per token). Face f/8, vector f%8 spans four rows and eight interleaved
// columns: even columns for even vectors, odd columns for odd vectors.
// Runtime: 0 mixes, 1 scale, 2 base, 3 first tile, 4 tile count, 5 logical rows.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CB_MIXES = get_named_compile_time_arg_val("cb_mixes");
constexpr uint32_t CB_WORK = get_named_compile_time_arg_val("cb_work");
constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t FACE = 256;  // 16*16 fp32
constexpr uint32_t CONST_BYTES = 128;

FORCE_INLINE float mix_at(volatile tt_l1_ptr float* tile, uint32_t token, uint32_t col) {
    const uint32_t face = ((token >> 4) << 1) + (col >> 4);
    const uint32_t r = token & 15;
    const uint32_t c = col & 15;
    return tile[face * FACE + r * 16 + c];
}

FORCE_INLINE void work_set(volatile tt_l1_ptr float* tile, uint32_t feat, uint32_t token, float val) {
    const uint32_t face = feat >> 3;
    const uint32_t vec = feat & 7;
    const uint32_t pair = vec >> 1;
    const uint32_t half = vec & 1;
    const uint32_t r = 4 * pair + (token & 3);
    const uint32_t c = 2 * (token >> 2) + half;
    tile[face * FACE + r * 16 + c] = val;
}

void kernel_main() {
    const uint32_t mixes_addr = get_arg_val<uint32_t>(0);
    const uint32_t scale_addr = get_arg_val<uint32_t>(1);
    const uint32_t base_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t tiles = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);

    constexpr auto mixes_args = TensorAccessorArgs<0, 0>();
    constexpr auto scale_args =
        TensorAccessorArgs<mixes_args.next_compile_time_args_offset(), mixes_args.next_common_runtime_args_offset()>();
    constexpr auto base_args =
        TensorAccessorArgs<scale_args.next_compile_time_args_offset(), scale_args.next_common_runtime_args_offset()>();
    const auto mixes = TensorAccessor(mixes_args, mixes_addr);
    const auto scale = TensorAccessor(scale_args, scale_addr);
    const auto base = TensorAccessor(base_args, base_addr);

    Noc noc;
    DataflowBuffer stage(CB_MIXES);
    DataflowBuffer work(CB_WORK);

    stage.reserve_back(1);
    const uint32_t stage_ptr = stage.get_write_ptr();
    noc.async_read(scale, stage, CONST_BYTES, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(base, stage, CONST_BYTES, {.page_id = 0}, {.offset_bytes = CONST_BYTES});
    noc.async_read_barrier();
    volatile tt_l1_ptr float* consts = reinterpret_cast<volatile tt_l1_ptr float*>(stage_ptr);
    const float scale0 = consts[0];
    const float scale1 = consts[1];
    const float scale2 = consts[2];
    float hc_base[24];
    for (uint32_t i = 0; i < 24; i++) {
        hc_base[i] = consts[32 + i];
    }

    for (uint32_t t = 0; t < tiles; t++) {
        const uint32_t tile = first + t;
        const uint32_t row0 = tile * 32;
        const uint32_t live = rows > row0 ? (rows - row0 < 32 ? rows - row0 : 32) : 0;
        noc.async_read(mixes, stage, TILE_BYTES, {.page_id = tile}, {.offset_bytes = 0});
        noc.async_read_barrier();
        volatile tt_l1_ptr float* src = reinterpret_cast<volatile tt_l1_ptr float*>(stage_ptr);

        work.reserve_back(1);
        volatile tt_l1_ptr float* dst = reinterpret_cast<volatile tt_l1_ptr float*>(work.get_write_ptr());
        for (uint32_t i = 0; i < FACE * 4; i++) {
            dst[i] = 0.0f;
        }
        for (uint32_t r = 0; r < live; r++) {
            for (uint32_t f = 0; f < 24; f++) {
                const float s = f < 4 ? scale0 : (f < 8 ? scale1 : scale2);
                work_set(dst, f, r, mix_at(src, r, f) * s + hc_base[f]);
            }
        }
        work.push_back(1);
    }
}
