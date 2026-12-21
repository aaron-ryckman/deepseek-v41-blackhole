// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/matmul.h"

using namespace ckernel;
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width_tiles");
constexpr uint32_t FIRST = get_named_compile_time_arg_val("first_tiles");
constexpr uint32_t SCALE = get_named_compile_time_arg_val("scale_bits");
constexpr bool SPLIT = get_named_compile_time_arg_val("split") != 0;
constexpr bool BF16 = get_named_compile_time_arg_val("probability_bf16") != 0;
constexpr uint32_t RAW = 0, SINK = 1, MAXIMUM = 2, EXPONENT = 3, SCORE = 4, DENOM = 5;
constexpr uint32_t MASK = 6, PROB = 7, VALUE = 8, NUM0 = 9, NUM1 = 10, OUT = 16;

// copy_init changes the operation, but not source formats. Mixed BF16 mask /
// FP32 statistics and transitions back from matmul require explicit reconfig.
template <uint32_t CB>
void load(uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(CB);
    copy_init(CB);
    copy_tile(CB, tile, dst);
}

template <uint32_t CB>
void publish(uint32_t dst) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB);
    pack_tile(dst, CB);
    tile_regs_release();
}

// Same FP32 fold and SFPU row tree as attention_softmax's stable statistics.
template <uint32_t CB, PoolType OP>
void fold_width() {
    load<CB>(0, 0);
    for (uint32_t t = 1; t < WIDTH; ++t) {
        load<CB>(t, 1);
        if constexpr (OP == PoolType::MAX) {
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        } else {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    sfpu_reduce_init<OP, DataFormat::Float32>();
    sfpu_reduce<OP, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
}

// Keep ring and slab FP32 accumulation/pack boundaries independent.
template <uint32_t START, uint32_t TILES, uint32_t RESULT>
void numerator() {
    cb_reserve_back(RESULT, 1);
    reconfig_data_format(VALUE, PROB);  // Matmul maps in1 to SrcA, in0 to SrcB.
    matmul_init(PROB, VALUE);
    tile_regs_acquire();
    for (uint32_t t = 0; t < TILES; ++t) {
        cb_wait_front(VALUE, 1);
        matmul_tiles(PROB, VALUE, START + t, 0, 0);
        cb_pop_front(VALUE, 1);
    }
    publish<RESULT>(0);
    cb_push_back(RESULT, 1);
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(RAW, SCORE);
    for (uint32_t unit = 0; unit < count; ++unit) {
        // Separate FP32 scalar multiply and add, with no FMA. Unlike the
        // native mixed-format FPU add, the scaled operand is not TF32-truncated.
        for (uint32_t t = 0; t < WIDTH; ++t) {
            cb_wait_front(RAW, 1);
            cb_wait_front(MASK, 1);
            cb_reserve_back(SCORE, 1);
            tile_regs_acquire();
            load<RAW>(0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, SCALE);
            load<MASK>(0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            publish<SCORE>(0);
            cb_push_back(SCORE, 1);
            cb_pop_front(RAW, 1);
            cb_pop_front(MASK, 1);
        }
        cb_wait_front(SCORE, WIDTH);
        cb_wait_front(SINK, 1);
        cb_reserve_back(MAXIMUM, 1);
        tile_regs_acquire();
        fold_width<SCORE, PoolType::MAX>();
        load<SINK>(0, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0);
        publish<MAXIMUM>(0);
        cb_push_back(MAXIMUM, 1);

        cb_wait_front(MAXIMUM, 1);
        cb_reserve_back(EXPONENT, WIDTH);
        for (uint32_t t = 0; t < WIDTH; ++t) {
            tile_regs_acquire();
            load<SCORE>(t, 0);
            load<MAXIMUM>(0, 1);
            sfpu_sub_bcast_col_init();
            sfpu_sub_bcast_col(0, 1);
            exp_tile_init<false>();
            exp_tile<false>(0);
            publish<EXPONENT>(0);
        }
        cb_push_back(EXPONENT, WIDTH);
        cb_pop_front(SCORE, WIDTH);

        cb_wait_front(EXPONENT, WIDTH);
        cb_reserve_back(DENOM, 1);
        tile_regs_acquire();
        fold_width<EXPONENT, PoolType::SUM>();
        load<SINK>(0, 1);
        load<MAXIMUM>(0, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        exp_tile_init<false>();
        exp_tile<false>(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        publish<DENOM>(0);
        cb_push_back(DENOM, 1);
        cb_pop_front(MAXIMUM, 1);
        cb_pop_front(SINK, 1);

        // The sum above reads full FP32 exponents. The native nearest-even
        // typecast runs only after it; a bare BF16 pack would truncate instead.
        // Even FP32 PV needs a distinct CB: statistics use direct-to-DEST
        // unpack, whereas matmul's probability operand uses the FPU SrcB path.
        cb_reserve_back(PROB, WIDTH);
        for (uint32_t t = 0; t < WIDTH; ++t) {
            tile_regs_acquire();
            load<EXPONENT>(t, 0);
            if constexpr (BF16) {
                typecast_tile_init<
                    static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
                typecast_tile<
                    static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
            }
            publish<PROB>(0);
        }
        cb_push_back(PROB, WIDTH);
        cb_pop_front(EXPONENT, WIDTH);
        cb_wait_front(PROB, WIDTH);
        numerator<0, FIRST, NUM0>();
        if constexpr (SPLIT) {
            numerator<FIRST, WIDTH - FIRST, NUM1>();
        }
        cb_pop_front(PROB, WIDTH);

        cb_wait_front(NUM0, 1);
        cb_wait_front(DENOM, 1);
        if constexpr (SPLIT) {
            cb_wait_front(NUM1, 1);
        }
        cb_reserve_back(OUT, 1);
        tile_regs_acquire();
        load<NUM0>(0, 0);
        if constexpr (SPLIT) {
            load<NUM1>(0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        load<DENOM>(0, 1);
        fill_tile_init();
        fill_tile(2, 1.0f);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(2, 1);  // Expand only the meaningful statistic column.
        div_binary_tile_init();
        div_binary_tile(0, 2, 0);
        publish<OUT>(0);
        cb_push_back(OUT, 1);
        cb_pop_front(NUM0, 1);
        if constexpr (SPLIT) {
            cb_pop_front(NUM1, 1);
        }
        cb_pop_front(DENOM, 1);
    }
}
