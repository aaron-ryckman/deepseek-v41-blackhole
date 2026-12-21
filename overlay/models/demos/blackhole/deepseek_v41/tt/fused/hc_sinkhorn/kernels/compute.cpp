// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One 32x32 dest tile: dest-vector f (dst_reg[f]) is the 32 tokens of mix feature f,
// one SFPU lane per row.  Features 0-3 pre logits, 4-7 post logits, 8-23 the 4x4 comb
// (row-major).  SFPI sigmoid / accurate exp / 2-NR reciprocal, fp32 dest.
// Dest 24/25 are scratch: SFPU has 8 LRegs and cannot spill, and accurate-exp
// occupies almost all of them, so at most one vFloat may be live across exp /
// sigmoid / reciprocal.  Runtime arg 0: number of tiles.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid.h"
#include "llk_math_eltwise_sfpu_common.h"
#endif

using namespace ckernel;

constexpr uint32_t CB_WORK = get_named_compile_time_arg_val("cb_work");
constexpr uint32_t CB_OUT = get_named_compile_time_arg_val("cb_out");

#ifdef TRISC_MATH
// llk_math_common_api.h defines EPS as fp32 machine epsilon; keep our 1e-6 out of that name.
constexpr float HC_EPS = 1e-6f;
constexpr int SCRATCH = 24;
constexpr int TMP = 25;

template <int IDX>
FORCE_INLINE void exp_minus_scratch_max() {
    using namespace sfpi;
    {
        vFloat t = dst_reg[IDX];
        vFloat m = dst_reg[SCRATCH];
        dst_reg[TMP] = t - m;
    }
    {
        vFloat t = dst_reg[TMP];
        dst_reg[IDX] = sfpu::_sfpu_exp_accurate_<true>(t);
    }
}

template <int IDX, bool ADD_EPS>
FORCE_INLINE void scale_from_scratch() {
    using namespace sfpi;
    vFloat x = dst_reg[IDX];
    vFloat scale = dst_reg[SCRATCH];
    if constexpr (ADD_EPS) {
        dst_reg[IDX] = x * scale + HC_EPS;
    } else {
        dst_reg[IDX] = x * scale;
    }
}

template <int A, int B, int C, int D>
FORCE_INLINE void sum4_to_scratch() {
    using namespace sfpi;
    vFloat s = dst_reg[A];
    vFloat t = dst_reg[B];
    s = s + t;
    t = dst_reg[C];
    s = s + t;
    t = dst_reg[D];
    s = s + t;
    dst_reg[SCRATCH] = s;
}

template <int BASE>
FORCE_INLINE void softmax_four() {
    using namespace sfpi;
    {
        vFloat m = dst_reg[BASE];
        vFloat t = dst_reg[BASE + 1];
        v_if(t > m) { m = t; }
        v_endif;
        t = dst_reg[BASE + 2];
        v_if(t > m) { m = t; }
        v_endif;
        t = dst_reg[BASE + 3];
        v_if(t > m) { m = t; }
        v_endif;
        dst_reg[SCRATCH] = m;
    }
    exp_minus_scratch_max<BASE>();
    exp_minus_scratch_max<BASE + 1>();
    exp_minus_scratch_max<BASE + 2>();
    exp_minus_scratch_max<BASE + 3>();
    sum4_to_scratch<BASE, BASE + 1, BASE + 2, BASE + 3>();
    {
        vFloat s = dst_reg[SCRATCH];
        dst_reg[SCRATCH] = sfpu::sfpu_reciprocal_iter<2>(s);
    }
    scale_from_scratch<BASE, true>();
    scale_from_scratch<BASE + 1, true>();
    scale_from_scratch<BASE + 2, true>();
    scale_from_scratch<BASE + 3, true>();
}

template <int ROW>
FORCE_INLINE void row_normalize() {
    using namespace sfpi;
    constexpr int BASE = 8 + ROW * 4;
    sum4_to_scratch<BASE, BASE + 1, BASE + 2, BASE + 3>();
    {
        vFloat s = dst_reg[SCRATCH];
        s = s + HC_EPS;
        dst_reg[SCRATCH] = sfpu::sfpu_reciprocal_iter<2>(s);
    }
    scale_from_scratch<BASE, false>();
    scale_from_scratch<BASE + 1, false>();
    scale_from_scratch<BASE + 2, false>();
    scale_from_scratch<BASE + 3, false>();
}

template <int COL>
FORCE_INLINE void col_normalize() {
    using namespace sfpi;
    sum4_to_scratch<8 + COL, 12 + COL, 16 + COL, 20 + COL>();
    {
        vFloat s = dst_reg[SCRATCH];
        s = s + HC_EPS;
        dst_reg[SCRATCH] = sfpu::sfpu_reciprocal_iter<2>(s);
    }
    scale_from_scratch<8 + COL, false>();
    scale_from_scratch<12 + COL, false>();
    scale_from_scratch<16 + COL, false>();
    scale_from_scratch<20 + COL, false>();
}

template <int J>
FORCE_INLINE void sigmoid_pre_post() {
    using namespace sfpi;
    {
        vFloat pre = dst_reg[J];
        dst_reg[TMP] = sfpu::_sfpu_sigmoid_<true>(pre);
    }
    {
        vFloat s = dst_reg[TMP];
        dst_reg[J] = s + HC_EPS;
    }
    {
        vFloat post = dst_reg[J + 4];
        dst_reg[TMP] = sfpu::_sfpu_sigmoid_<true>(post);
    }
    {
        vFloat s = dst_reg[TMP];
        dst_reg[J + 4] = 2.0f * s;
    }
}

// Keep one reusable pass rather than unrolling 19 copies into the kernel.
__attribute__((noinline)) void sinkhorn_rowcol() {
    row_normalize<0>();
    row_normalize<1>();
    row_normalize<2>();
    row_normalize<3>();
    col_normalize<0>();
    col_normalize<1>();
    col_normalize<2>();
    col_normalize<3>();
}

#ifdef HC_SINKHORN_AFFINE
// mix * scale + base, feature by feature. ``consts`` holds three scales, then the 24 bases from word 32.
__attribute__((noinline)) void hc_affine(const volatile uint32_t* consts) {
    using namespace sfpi;
    invalidate_l1_cache();
    for (uint32_t f = 0; f < 24; ++f) {
        const uint32_t s = consts[f < 4 ? 0 : (f < 8 ? 1 : 2)], b = consts[32 + f];
        TT_SFPLOAD(p_sfpu::LREG0, 3, ADDR_MOD_7, 2 * f);
        TT_SFPLOADI(p_sfpu::LREG1, SFPLOADI_MOD0_UPPER, s >> 16);
        TT_SFPLOADI(p_sfpu::LREG1, SFPLOADI_MOD0_LOWER, s & 0xffff);
        TT_SFPLOADI(p_sfpu::LREG2, SFPLOADI_MOD0_UPPER, b >> 16);
        TT_SFPLOADI(p_sfpu::LREG2, SFPLOADI_MOD0_LOWER, b & 0xffff);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TT_SFPSTORE(p_sfpu::LREG0, 3, ADDR_MOD_7, 2 * f);
    }
}
#endif

__attribute__((noinline)) void hc_sinkhorn_begin(uint32_t consts) {
    // Direct SFPI helpers bypass the public per-op initializer.
    _llk_math_eltwise_unary_sfpu_init_once_();
    _llk_math_eltwise_sfpu_start_(0);
#ifdef HC_SINKHORN_AFFINE
    hc_affine(reinterpret_cast<const volatile uint32_t*>(consts));
#endif
    sfpu::sfpu_reciprocal_init<false>();
    sigmoid_pre_post<0>();
    sigmoid_pre_post<1>();
    sigmoid_pre_post<2>();
    sigmoid_pre_post<3>();
    softmax_four<8>();
    softmax_four<12>();
    softmax_four<16>();
    softmax_four<20>();
    col_normalize<0>();
    col_normalize<1>();
    col_normalize<2>();
    col_normalize<3>();
#pragma GCC unroll 0
    for (uint32_t iteration = 1; iteration < 20; ++iteration) {
        sinkhorn_rowcol();
    }
    _llk_math_eltwise_sfpu_done_();
}

#endif

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_WORK, CB_OUT);
    copy_init(CB_WORK);
    uint32_t consts = 0;
#ifdef HC_SINKHORN_AFFINE
    cb_wait_front(4, 1);
    consts = get_tile_address(4, 0);
#endif
    for (uint32_t t = 0; t < tiles; t++) {
        cb_wait_front(CB_WORK, 1);
        cb_reserve_back(CB_OUT, 1);
        tile_regs_acquire();
        copy_tile(CB_WORK, 0, 0);
        MATH((hc_sinkhorn_begin(consts)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_pop_front(CB_WORK, 1);
        cb_push_back(CB_OUT, 1);
    }
}
