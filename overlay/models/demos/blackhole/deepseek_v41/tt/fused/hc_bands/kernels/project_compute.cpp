// SPDX-License-Identifier: Apache-2.0
// Per band: one FPU product per K tile accumulates in dest, X [tokens x 32] times W [32 x outputs]. Then the same tiles
// squared and summed across each row give this lane's share of every token's energy, at full fp32 through the SFPU.
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t CB_X = 0, CB_W = 1, CB_MIX = 2, CB_SQUARE = 3, CB_ENERGY = 4, CB_SCALER = 6;
constexpr uint32_t TILES = 20;

void kernel_main() {
    // Matmul maps in0 to SrcB and in1 to SrcA, so W sits in SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_MIX);
    cb_wait_front(CB_W, TILES);
    for (uint32_t band = 0; band < BANDS; ++band) {
        cb_wait_front(CB_X, TILES);
        cb_reserve_back(CB_MIX, 1);
        reconfig_data_format(CB_W, CB_X);
        matmul_init(CB_X, CB_W);
        tile_regs_acquire();
        for (uint32_t t = 0; t < TILES; ++t) {
            matmul_tiles(CB_X, CB_W, t, t, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_MIX);
        tile_regs_release();
        cb_push_back(CB_MIX, 1);

        cb_reserve_back(CB_SQUARE, TILES);
        reconfig_data_format(CB_X, CB_X);
        mul_init(CB_X, CB_X);
        for (uint32_t t = 0; t < TILES; ++t) {
            tile_regs_acquire();
            mul_tiles(CB_X, CB_X, t, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_SQUARE);
            tile_regs_release();
        }
        cb_push_back(CB_SQUARE, TILES);
        cb_pop_front(CB_X, TILES);
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            CB_SQUARE,
            CB_SCALER,
            CB_ENERGY,
            compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
            ReduceFp32Mode::Accurate>(
            compute_kernel_lib::ReduceInputBlockShape::of(1, TILES, 1),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            compute_kernel_lib::NoOp{});
    }
    cb_pop_front(CB_W, TILES);
    cb_pop_front(CB_SCALER, 1);
}
