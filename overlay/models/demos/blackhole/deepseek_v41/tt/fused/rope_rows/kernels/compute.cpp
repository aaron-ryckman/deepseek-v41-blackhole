// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#endif
using namespace ckernel;
constexpr uint32_t CB_WORK = 0, CB_OUT = 1;
constexpr bool INVERSE = get_named_compile_time_arg_val("inverse") != 0;
#ifdef TRISC_MATH
template <int P>
FORCE_INLINE void pair() {
    using namespace sfpi;
    vFloat a = dst_reg[2 * P];
    vFloat b = dst_reg[2 * P + 1];
    vFloat c = dst_reg[32 + 2 * P];
    vFloat s = dst_reg[33 + 2 * P];
    if constexpr (INVERSE) {
        s = -s;
    }
    dst_reg[2 * P] = a * c - b * s;
    dst_reg[2 * P + 1] = a * s + b * c;
}
template <int P>
FORCE_INLINE void pairs() {
    pair<P>();
    if constexpr (P + 1 < 16) {
        pairs<P + 1>();
    }
}
void rotate() {
    _llk_math_eltwise_unary_sfpu_init_once_();
    _llk_math_eltwise_sfpu_start_(0);
    pairs<0>();
    _llk_math_eltwise_sfpu_done_();
}
#endif
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_WORK, CB_OUT);
    copy_init(CB_WORK);
    for (uint32_t w = 0; w < count; ++w) {
        cb_wait_front(CB_WORK, 2);
        cb_reserve_back(CB_OUT, 1);
        tile_regs_acquire();
        copy_tile(CB_WORK, 0, 0);
        copy_tile(CB_WORK, 1, 1);
        MATH((rotate()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_pop_front(CB_WORK, 2);
        cb_push_back(CB_OUT, 1);
    }
}
