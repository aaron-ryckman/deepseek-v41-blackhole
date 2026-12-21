// SPDX-License-Identifier: Apache-2.0
// FP32 throughout: fold width tiles, reduce within a tile, include the sink in
// max and denominator, and emit unnormalized exponents for the existing PV path.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/sfpu_binary_bcast.h"
using namespace ckernel;
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t SHARDS = get_named_compile_time_arg_val("shards");
constexpr uint32_t SCORE = 0, SINK = 1, MAXIMUM = 2, EXPONENT = 3, DENOM = 5;

// Fold corresponding columns across tiles before the SFPU's horizontal tree.
// This uses the same FP32 copy/fold primitives as the accurate native reduction.
template <uint32_t CB, PoolType OP>
void fold_width(uint32_t count, bool horizontal = true) {
    copy_init(CB);
    if constexpr (OP == PoolType::MAX) {
        binary_max_tile_init();
    } else {
        add_binary_tile_init();
    }
    copy_tile(CB, 0, 0);
    for (uint32_t t = 1; t < count; ++t) {
        copy_tile(CB, t, 1);
        if constexpr (OP == PoolType::MAX) {
            binary_max_tile(0, 1, 0);
        } else {
            add_binary_tile(0, 1, 0);
        }
    }
    if (horizontal) {
        sfpu_reduce_init<OP, DataFormat::Float32>();
        sfpu_reduce<OP, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    }
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0), shard = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(SCORE, MAXIMUM);
    cb_wait_front(SCORE, count);
    cb_reserve_back(4, 1);
    tile_regs_acquire();
    // Keep columns separate until the leader's single horizontal max reduction.
    fold_width<SCORE, PoolType::MAX>(count, false);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 4);
    tile_regs_release();
    cb_push_back(4, 1);
    if (shard == 0) {
        cb_wait_front(6, SHARDS);
        cb_wait_front(SINK, 1);
        cb_reserve_back(7, 1);
        tile_regs_acquire();
        fold_width<6, PoolType::MAX>(SHARDS);
        copy_init(SINK);
        copy_tile(SINK, 0, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 7);
        tile_regs_release();
        cb_push_back(7, 1);
        cb_pop_front(6, SHARDS);
    }
    cb_wait_front(MAXIMUM, 1);
    cb_reserve_back(EXPONENT, count);
    for (uint32_t t = 0; t < count; ++t) {
        tile_regs_acquire();
        copy_init(SCORE);
        copy_tile(SCORE, t, 0);
        copy_init(MAXIMUM);
        copy_tile(MAXIMUM, 0, 1);
        sfpu_sub_bcast_col_init();
        sfpu_sub_bcast_col(0, 1);
        exp_tile_init<false>();
        exp_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, EXPONENT);
        tile_regs_release();
    }
    cb_push_back(EXPONENT, count);
    cb_pop_front(SCORE, count);
    if (shard == 0) {
        cb_wait_front(8, WIDTH);
        cb_reserve_back(DENOM, 1);
        tile_regs_acquire();
        // All tiles, in baseline order: no partial-sum reassociation.
        fold_width<8, PoolType::SUM>(WIDTH);
        copy_init(SINK);
        copy_tile(SINK, 0, 1);
        copy_init(MAXIMUM);
        copy_tile(MAXIMUM, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        exp_tile_init<false>();
        exp_tile<false>(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, DENOM);
        tile_regs_release();
        cb_push_back(DENOM, 1);
        cb_pop_front(8, WIDTH);
        cb_pop_front(SINK, 1);
    }
    cb_pop_front(MAXIMUM, 1);
}
