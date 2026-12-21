// SPDX-License-Identifier: Apache-2.0
// One row's HC projection in dest. Rows of a stream page and rows of a weight tile line up lane by lane after SFPTRANSP,
// both with K values across the lanes, so each weight row multiplies and accumulates as a vector. A row then folds its
// 32 lanes to one value per output. Lane 0 sums the lanes and normalizes in the SFPU: floats on a data core are soft.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#endif
using namespace ckernel;
#if defined(HC_PROJECT_ZONES)
#include "tools/profiler/kernel_profiler.hpp"
#define HC_ZONE(name) DeviceZoneScopedN(name)
#else
#define HC_ZONE(name)
#endif
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t NORM_EPS_BITS = get_named_compile_time_arg_val("eps");
constexpr uint32_t CB_X = 0, CB_W = 1, CB_DOT = 4, CB_MAIL = 8, CB_SUM = 9;
constexpr uint32_t HIDDEN = 5, STREAMS = 4, OUTPUTS = 25;
#ifdef TRISC_MATH
constexpr uint32_t FP32 = 3, DEST_TILE = 64, W = DEST_TILE, ACC = 2 * DEST_TILE, X = 3 * DEST_TILE;
FORCE_INLINE void load_rows(uint32_t base) {
    TT_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, base);
    TT_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, base + 2);
    TT_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, base + 16);
    TT_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, base + 18);
    TTI_SFPTRANSP(0, 0, 0, 0);
}
// Dest rows of a weight tile: rows 0-15 in the top faces, rows 16-23 in the bottom ones.
constexpr uint32_t window(uint32_t w) { return w < 4 ? w * 4 : 32 + (w - 4) * 4; }
void sfpu_begin() {
    _llk_math_eltwise_unary_sfpu_init_once_();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 20}}.set(ADDR_MOD_5);
}
void clear_row() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t a = ACC; a < 4 * DEST_TILE; a += 2) {
        TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a);
    }
    _llk_math_eltwise_sfpu_done_();
}
// Tile 0 holds a stream page: keep its four rows as vectors in tile 3.
void stash(uint32_t t) {
    _llk_math_eltwise_sfpu_start_(0);
    load_rows(0);
    const uint32_t a = X + 2 * (t * STREAMS);
    TT_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, a);
    TT_SFPSTORE(p_sfpu::LREG1, FP32, ADDR_MOD_7, a + 2);
    TT_SFPSTORE(p_sfpu::LREG2, FP32, ADDR_MOD_7, a + 4);
    TT_SFPSTORE(p_sfpu::LREG3, FP32, ADDR_MOD_7, a + 6);
    _llk_math_eltwise_sfpu_done_();
}
// Tile 1 holds the weights of vector ``n``. Outputs 0-23 are its rows, output 24 the vector's own energy. An accumulator
// sits where its weight row sits, one tile later, so the dest counter walks both and everything but x has a fixed
// address: a constant instruction costs the RISC-V one cycle, a computed one three.
// Preserve the ordered MADs and dest counter, but issue each source address as an immediate.
template <uint32_t N, uint32_t WINDOW>
FORCE_INLINE void accumulate_window() {
        TTI_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, W);
        TTI_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, W + 2);
        TTI_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, W + 16);
        TTI_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, W + 18);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, X + 2 * N - window(WINDOW));
        TTI_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC);
        TTI_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC + 2);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC + 2);
        TTI_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC + 16);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC + 16);
        TTI_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC + 18);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        if constexpr (WINDOW == 3) {
            TTI_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_5, ACC + 18);
        } else {
            TTI_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_6, ACC + 18);
        }
}
template <uint32_t N>
FORCE_INLINE void accumulate_static() {
    _llk_math_eltwise_sfpu_start_(0);
    accumulate_window<N, 0>();
    accumulate_window<N, 1>();
    accumulate_window<N, 2>();
    accumulate_window<N, 3>();
    accumulate_window<N, 4>();
    accumulate_window<N, 5>();
    TTI_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, X + 2 * N - window(6));
    TTI_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC);
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_7, ACC);
    _llk_math_eltwise_sfpu_done_();
}
FORCE_INLINE void rotate_lane(uint32_t reg) { TT_SFPSHFT2(0, reg, reg, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1); }
// L0-3 hold four vectors. Leaves each vector's sum in every lane of its row of L0.
void fold_four() {
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPNOP;
    for (uint32_t shift = 4; shift > 0; shift >>= 1) {
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        for (uint32_t i = 0; i < shift; ++i) {
            rotate_lane(p_sfpu::LREG1);
        }
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
    }
}
// Output c lands in row c of tile 3, every column of the first face in that row.
void collapse() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t w = 0; w < 7; ++w) {
        const uint32_t a = ACC + window(w);
        TT_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, a);
        TT_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, a + 2);
        TT_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, a + 16);
        TT_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, a + 18);
        fold_four();
        TT_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, X + window(w));
        TT_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, X + window(w) + 2);
    }
    _llk_math_eltwise_sfpu_done_();
}
// 1/sqrt(mean energy), with the same five Newton steps the host expects. Takes and leaves the value in dest.
void inverse_rms(uint32_t a) {
    using namespace sfpi;
    constexpr float PER_VALUE = 1.0f / 20480.0f;
    const uint32_t reg = a / 2;
    vFloat mean = dst_reg[reg] * PER_VALUE + __builtin_bit_cast(float, NORM_EPS_BITS);
    vFloat half = mean * 0.5f;
    vFloat y = as<vFloat>(vInt(0x5f375a86) - as<vInt>(as<vUInt>(mean) >> 1));
    for (uint32_t i = 0; i < 5; ++i) {
        y = y * (1.5f - half * y * y);
    }
    dst_reg[reg] = y;
}
// Tile 0 holds lane rows with 25 columns, tile 1 each lane's energy across its row. Row 0 of tile 0 gets the normalized
// column sums.
void fold_lanes() {
    constexpr uint32_t Y = DEST_TILE;
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    for (uint32_t face = 0; face < 2; ++face) {
        for (uint32_t row = 0; row < 16; row += 4) {
            TT_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, DEST_TILE + face * 32 + row);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        }
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    // Row 0 of L0 holds the total. Copies of it transpose into every row.
    TTI_SFPNOP;
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TT_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, Y);
    inverse_rms(Y);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    for (uint32_t face = 0; face < 2; ++face) {
        for (uint32_t row = 0; row < 16; row += 4) {
            const uint32_t a = face * 32 + row;
            TT_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, a);
            TT_SFPLOAD(p_sfpu::LREG5, FP32, ADDR_MOD_7, a + 2);
            TT_SFPLOAD(p_sfpu::LREG6, FP32, ADDR_MOD_7, a + 16);
            TT_SFPLOAD(p_sfpu::LREG7, FP32, ADDR_MOD_7, a + 18);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG1, 0);
            TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
            TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
        }
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TT_SFPLOAD(p_sfpu::LREG4, FP32, ADDR_MOD_7, Y);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TT_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, 0);
    TT_SFPSTORE(p_sfpu::LREG1, FP32, ADDR_MOD_7, 2);
    TT_SFPSTORE(p_sfpu::LREG2, FP32, ADDR_MOD_7, 16);
    TT_SFPSTORE(p_sfpu::LREG3, FP32, ADDR_MOD_7, 18);
    _llk_math_eltwise_sfpu_done_();
}
#endif
void kernel_main() {
    const uint32_t lane = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_W, CB_DOT);
    MATH((sfpu_begin()));
    cb_wait_front(CB_W, HIDDEN * STREAMS);
    for (uint32_t j = 0; j < ROWS; ++j) {
        cb_wait_front(CB_X, HIDDEN);
        cb_reserve_back(CB_DOT, 1);
        tile_regs_acquire();
        {
        HC_ZONE("HC_DOT");
        MATH((clear_row()));
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t t = 0; t < HIDDEN; ++t) {
            copy_tile(CB_X, t, 0);
            MATH((stash(t)));
        }
        reconfig_data_format_srca(CB_W);
        copy_init(CB_W);
        copy_tile(CB_W, 0, 1);
        MATH((accumulate_static<0>()));
        copy_tile(CB_W, 1, 1);
        MATH((accumulate_static<1>()));
        copy_tile(CB_W, 2, 1);
        MATH((accumulate_static<2>()));
        copy_tile(CB_W, 3, 1);
        MATH((accumulate_static<3>()));
        copy_tile(CB_W, 4, 1);
        MATH((accumulate_static<4>()));
        copy_tile(CB_W, 5, 1);
        MATH((accumulate_static<5>()));
        copy_tile(CB_W, 6, 1);
        MATH((accumulate_static<6>()));
        copy_tile(CB_W, 7, 1);
        MATH((accumulate_static<7>()));
        copy_tile(CB_W, 8, 1);
        MATH((accumulate_static<8>()));
        copy_tile(CB_W, 9, 1);
        MATH((accumulate_static<9>()));
        copy_tile(CB_W, 10, 1);
        MATH((accumulate_static<10>()));
        copy_tile(CB_W, 11, 1);
        MATH((accumulate_static<11>()));
        copy_tile(CB_W, 12, 1);
        MATH((accumulate_static<12>()));
        copy_tile(CB_W, 13, 1);
        MATH((accumulate_static<13>()));
        copy_tile(CB_W, 14, 1);
        MATH((accumulate_static<14>()));
        copy_tile(CB_W, 15, 1);
        MATH((accumulate_static<15>()));
        copy_tile(CB_W, 16, 1);
        MATH((accumulate_static<16>()));
        copy_tile(CB_W, 17, 1);
        MATH((accumulate_static<17>()));
        copy_tile(CB_W, 18, 1);
        MATH((accumulate_static<18>()));
        copy_tile(CB_W, 19, 1);
        MATH((accumulate_static<19>()));
        }
        { HC_ZONE("HC_COLLAPSE"); MATH((collapse())); }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(3, CB_DOT);
        tile_regs_release();
        cb_pop_front(CB_X, HIDDEN);
        cb_push_back(CB_DOT, 1);
        if (lane == 0) {
            { HC_ZONE("HC_MASTER_WAIT"); cb_wait_front(CB_MAIL, 2); }
            {
            HC_ZONE("HC_MASTER_FOLD");
            cb_reserve_back(CB_SUM, 1);
            tile_regs_acquire();
            copy_init(CB_MAIL);
            copy_tile(CB_MAIL, 0, 0);
            copy_tile(CB_MAIL, 1, 1);
            MATH((fold_lanes()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_SUM);
            tile_regs_release();
            cb_pop_front(CB_MAIL, 2);
            cb_push_back(CB_SUM, 1);
            }
        }
    }
    cb_pop_front(CB_W, HIDDEN * STREAMS);
}
