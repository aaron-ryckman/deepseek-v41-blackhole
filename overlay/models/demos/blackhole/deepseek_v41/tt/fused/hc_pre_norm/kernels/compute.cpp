// SPDX-License-Identifier: Apache-2.0
// HC pre only. RMSNorm runs on the packed BF16 tiles in the writer, so this file keeps the
// existing pre arithmetic: hc_fast pre when DENSE_PRE is unset, hc_bands pre when it is set.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"

constexpr uint32_t CB_STREAM = 0, CB_COEFF = 1, CB_OUT = 2;

#ifdef DENSE_PRE
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_STREAM, CB_COEFF, CB_OUT);
    cb_wait_front(CB_COEFF, 4);
    for (uint32_t tile = 0; tile < count; ++tile) {
        cb_wait_front(CB_STREAM, 4);
        cb_reserve_back(CB_OUT, 1);
        tile_regs_acquire();
        mul_bcast_cols_init(CB_STREAM, CB_COEFF);
        for (uint32_t input = 0; input < 4; ++input) {
            mul_tiles_bcast_cols(CB_STREAM, CB_COEFF, input, input, input);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
        cb_pop_front(CB_STREAM, 4);
    }
    cb_pop_front(CB_COEFF, 4);
}
#else
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#endif
using namespace ckernel;

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr bool RNE = get_named_compile_time_arg_val("rne") != 0;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t fp32_row_offset(uint32_t row) { return (row >> 4) * 2048 + (row & 15) * 64; }

#ifdef TRISC_MATH
constexpr uint32_t FP32 = 3, DEST_TILE = 64;
FORCE_INLINE void constant(uint32_t reg, uint32_t bits) {
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xffff);
}
FORCE_INLINE void load_rows(uint32_t base) {
    TT_SFPLOAD(p_sfpu::LREG0, FP32, ADDR_MOD_7, base);
    TT_SFPLOAD(p_sfpu::LREG1, FP32, ADDR_MOD_7, base + 2);
    TT_SFPLOAD(p_sfpu::LREG2, FP32, ADDR_MOD_7, base + 16);
    TT_SFPLOAD(p_sfpu::LREG3, FP32, ADDR_MOD_7, base + 18);
    TTI_SFPTRANSP(0, 0, 0, 0);
}
FORCE_INLINE uint32_t window(uint32_t row) { return DEST_TILE + (row >> 4) * 32 + (row & 12); }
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
void clear_output() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t a = DEST_TILE; a < 2 * DEST_TILE; a += 2) {
        TT_SFPSTORE(p_sfpu::LCONST_0, FP32, ADDR_MOD_7, a);
    }
    _llk_math_eltwise_sfpu_done_();
}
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
    const uint32_t out = p_sfpu::LREG4 + (j & 3);
    TT_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG6, out, 0);
    if constexpr (RNE) {
        constexpr uint32_t SCRATCH = 4;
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
#endif

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_STREAM, CB_OUT);
    copy_init(CB_STREAM);
    cb_wait_front(CB_COEFF, 1);
    const uint32_t coefficients = get_tile_address(CB_COEFF, 0);
    MATH((sfpu_begin()));
    for (uint32_t t = 0; t < count; ++t) {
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
    cb_pop_front(CB_COEFF, 1);
}
#endif
