// SPDX-License-Identifier: Apache-2.0
// HC pre and post over R rows with no RISC-V data loops. A stream page goes to dest as it is: rows 0-3 of the tile's top
// two faces. SFPTRANSP turns the four LRegs loaded from them into one LReg per stream, 32 columns wide, and turns results
// back into dest rows. Coefficients are SFPLOADI constants read from L1 by this thread, so no page ever holds them.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#endif
using namespace ckernel;
constexpr uint32_t CB_STREAM = 0, CB_COEFF = 1, CB_OUT = 2, CB_X = 3;
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr bool POST = get_named_compile_time_arg_val("post") != 0;
constexpr bool PAD = get_named_compile_time_arg_val("pad") != 0;
// Round to nearest with ties to even, as hc_rows's writer does, instead of SFPSTOCHRND's ties away from zero.
constexpr bool RNE = get_named_compile_time_arg_val("rne") != 0;
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base"), EXTRA = get_named_compile_time_arg_val("extra");
// With RTA, per-core args as hc_rows passes them: start and count, then the addresses.
constexpr bool RTA = get_named_compile_time_arg_val("rta") != 0;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t fp32_row_offset(uint32_t row) { return (row >> 4) * 2048 + (row & 15) * 64; }
#ifdef TRISC_MATH
constexpr uint32_t FP32 = 3, DEST_TILE = 64;
FORCE_INLINE void constant(uint32_t reg, uint32_t bits) {
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xffff);
}
// L0-3 from the window at ``base``, then transposed: Lk is row k of the window across both faces. Lanes in groups of 8
// hold even columns, odd columns, then the same in the next face.
FORCE_INLINE void load_rows(uint32_t base) {
    TT_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, base);
    TT_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, base + 2);
    TT_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, base + 16);
    TT_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, base + 18);
    TTI_SFPTRANSP(0, 0, 0, 0);
}
// The inverse for all four rows of a window, from L0-3.
FORCE_INLINE void store_rows(uint32_t base) {
    TTI_SFPTRANSP(0, 0, 0, 0);
    TT_SFPSTORE(p_sfpu::LREG0, FP32, ADDR_MOD_7, base);
    TT_SFPSTORE(p_sfpu::LREG1, FP32, ADDR_MOD_7, base + 2);
    TT_SFPSTORE(p_sfpu::LREG2, FP32, ADDR_MOD_7, base + 16);
    TT_SFPSTORE(p_sfpu::LREG3, FP32, ADDR_MOD_7, base + 18);
}
FORCE_INLINE uint32_t window(uint32_t row) { return DEST_TILE + (row >> 4) * 32 + (row & 12); }
// The FP32 at dest vector ``reg`` rounded to BF16 bits, ties to even, kept as FP32.
FORCE_INLINE void round_even(uint32_t reg) {
    using namespace sfpi;
    vUInt bits = reinterpret<vUInt>(vFloat(dst_reg[reg]));
    bits = bits + vUInt(0x7fff) + ((bits >> 16) & vUInt(1));
    dst_reg[reg] = reinterpret<vFloat>(bits & vUInt(0xffff0000u));
}
void sfpu_begin() {
    _llk_math_eltwise_unary_sfpu_init_once_();
    invalidate_l1_cache();
}
// Output rows start at zero, and every dest row they land in is whole before a masked store touches it.
void clear_output() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t a = DEST_TILE; a < 2 * DEST_TILE; a += 2) {
        TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a);
    }
    _llk_math_eltwise_sfpu_done_();
}
// Row j of tile 1 is the sum over streams of stream times coefficient.
void pre_row(const volatile uint32_t* c, uint32_t j) {
    _llk_math_eltwise_sfpu_start_(0);
    load_rows(0);
    constant(p_sfpu::LREG4, c[0]);
    constant(p_sfpu::LREG5, c[1]);
    constant(p_sfpu::LREG6, c[2]);
    constant(p_sfpu::LREG7, c[3]);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG6, p_sfpu::LREG5, p_sfpu::LREG6, 0);
    // After the next transpose, row m of L4-7 is the whole of L(4+m), so the result goes in the register naming its row.
    const uint32_t out = p_sfpu::LREG4 + (j & 3);
    TT_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG6, out, 0);
    if constexpr (RNE) {
        constexpr uint32_t SCRATCH = 4;  // stream rows 4-7 of tile 0: written by the copy, never packed
        TT_SFPSTORE(out, FP32, ADDR_MOD_7, SCRATCH);
        round_even(SCRATCH / 2);
        TT_SFPLOAD(out, FP32, ADDR_MOD_7, SCRATCH);
    } else {
        TT_SFP_STOCH_RND(0, 0, 9, out, out, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    const uint32_t a = window(j);
    TT_SFPCONFIG((0xfu & ~(1u << (j & 3))) << 12, 0xF, 1);
    TTI_SFPNOP;
    TT_SFPSTORE(p_sfpu::LREG4, FP32, ADDR_MOD_7, a);
    TT_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_7, a + 2);
    TT_SFPSTORE(p_sfpu::LREG6, FP32, ADDR_MOD_7, a + 16);
    TT_SFPSTORE(p_sfpu::LREG7, FP32, ADDR_MOD_7, a + 18);
    TTI_SFPCONFIG(0, 0xF, 1);
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}
// Tile 0 holds the residual row, tile 1 the x tile, which is free scratch once x is read.
void post_row(const volatile uint32_t* p, const volatile uint32_t* c, uint32_t j) {
    constexpr uint32_t X = DEST_TILE, OUT = DEST_TILE + 2;
    _llk_math_eltwise_sfpu_start_(0);
    load_rows(window(j));
    TT_SFPSTORE(j & 3, FP32, ADDR_MOD_7, X);
    load_rows(0);
    TT_SFPLOAD(p_sfpu::LREG6, FP32, ADDR_MOD_7, X);
    for (uint32_t k = 0; k < 4; ++k) {
        constant(p_sfpu::LREG4, c[k]);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        constant(p_sfpu::LREG4, c[4 + k]);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        constant(p_sfpu::LREG4, c[8 + k]);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        constant(p_sfpu::LREG4, c[12 + k]);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        constant(p_sfpu::LREG4, p[k]);
        TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        if constexpr (!RNE) {
            TTI_SFP_STOCH_RND(0, 0, 9, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        }
        TT_SFPSTORE(p_sfpu::LREG5, FP32, ADDR_MOD_7, OUT + 2 * k);
    }
    if constexpr (RNE) {
        for (uint32_t k = 0; k < 4; ++k) {
            round_even((OUT + 2 * k) / 2);
        }
    }
    TT_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, OUT);
    TT_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, OUT + 2);
    TT_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, OUT + 4);
    TT_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, OUT + 6);
    store_rows(0);
    if constexpr (PAD) {
        for (uint32_t a = 4; a < 16; a += 4) {
            TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a);
            TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a + 2);
            TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a + 16);
            TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a + 18);
        }
        for (uint32_t a = 32; a < 64; a += 2) {
            TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
void kernel_main() {
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = RTA ? get_arg_val<uint32_t>(0) : BASE + (core < EXTRA ? 1 : 0);
    compute_kernel_hw_startup(CB_STREAM, CB_OUT);
    copy_init(CB_STREAM);
    cb_wait_front(CB_COEFF, 1);
    const uint32_t coefficients = get_tile_address(CB_COEFF, 0);
    MATH((sfpu_begin()));
    for (uint32_t t = 0; t < count; ++t) {
        if constexpr (POST) {
            cb_wait_front(CB_X, 1);
            for (uint32_t j = 0; j < ROWS; ++j) {
                cb_wait_front(CB_STREAM, 1);
                cb_reserve_back(CB_OUT, 1);
                tile_regs_acquire();
                copy_tile(CB_STREAM, 0, 0);
                copy_tile(CB_X, 0, 1);
                MATH((post_row(
                    reinterpret_cast<const volatile uint32_t*>(coefficients + fp32_row_offset(j)),
                    reinterpret_cast<const volatile uint32_t*>(coefficients + FP32_TILE + fp32_row_offset(j)),
                    j)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_OUT);
                tile_regs_release();
                cb_pop_front(CB_STREAM, 1);
                cb_push_back(CB_OUT, 1);
            }
            cb_pop_front(CB_X, 1);
        } else {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            MATH((clear_output()));
            for (uint32_t j = 0; j < ROWS; ++j) {
                cb_wait_front(CB_STREAM, 1);
                copy_tile(CB_STREAM, 0, 0);
                MATH((pre_row(reinterpret_cast<const volatile uint32_t*>(coefficients + fp32_row_offset(j)), j)));
                cb_pop_front(CB_STREAM, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
    }
    cb_pop_front(CB_COEFF, 1);
}
