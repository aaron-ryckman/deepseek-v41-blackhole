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
constexpr uint32_t CB_WORK = 1, CB_OUT = 2;
constexpr bool POST = get_named_compile_time_arg_val("post") != 0;
#ifdef TRISC_MATH
template <int J>
FORCE_INLINE void post_column() {
    using namespace sfpi;
    vFloat r = dst_reg[0];
    vFloat c = dst_reg[9 + J];
    vFloat s = r * c;
    r = dst_reg[1];
    c = dst_reg[13 + J];
    s = s + r * c;
    r = dst_reg[2];
    c = dst_reg[17 + J];
    s = s + r * c;
    r = dst_reg[3];
    c = dst_reg[21 + J];
    s = s + r * c;
    r = dst_reg[4];
    c = dst_reg[5 + J];
    dst_reg[26 + J] = s + r * c;
}
void mix() {
    using namespace sfpi;
    _llk_math_eltwise_unary_sfpu_init_once_();
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (POST) {
        post_column<0>();
        post_column<1>();
        post_column<2>();
        post_column<3>();
    } else {
        vFloat r = dst_reg[0];
        vFloat c = dst_reg[4];
        vFloat s = r * c;
        r = dst_reg[1];
        c = dst_reg[5];
        s = s + r * c;
        r = dst_reg[2];
        c = dst_reg[6];
        s = s + r * c;
        r = dst_reg[3];
        c = dst_reg[7];
        dst_reg[26] = s + r * c;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_WORK, CB_OUT);
    copy_init(CB_WORK);
    for (uint32_t t = 0; t < count; ++t) {
        cb_wait_front(CB_WORK, 1);
        cb_reserve_back(CB_OUT, 1);
        tile_regs_acquire();
        copy_tile(CB_WORK, 0, 0);
        MATH((mix()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_pop_front(CB_WORK, 1);
        cb_push_back(CB_OUT, 1);
    }
}
