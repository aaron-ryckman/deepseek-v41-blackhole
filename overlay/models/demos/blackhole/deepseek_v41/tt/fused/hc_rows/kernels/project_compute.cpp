// SPDX-License-Identifier: Apache-2.0
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");

void kernel_main() {
    const uint32_t lane = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 1, 2);
    for (uint32_t j = 0; j < ROWS; ++j) {
        cb_wait_front(0, 20);
        cb_wait_front(1, 20);
        cb_reserve_back(2, 20);
        for (uint32_t t = 0; t < 20; ++t) {
            tile_regs_acquire();
            reconfig_data_format_srca(0);
            unary_bcast_init<BroadcastType::COL>(0);
            unary_bcast<BroadcastType::COL>(0, t, 0);
            reconfig_data_format_srca(1);
            copy_init(1);
            copy_tile(1, t, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(2);
            pack_tile(0, 2);
            tile_regs_release();
        }
        cb_push_back(2, 20);
        cb_pop_front(0, 20);
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_COL,
            2,
            6,
            4,
            compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
            ReduceFp32Mode::Accurate>(
            compute_kernel_lib::ReduceInputBlockShape::of(20, 1, 1),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            compute_kernel_lib::NoOp{});
        if (lane == 0) {
            compute_kernel_lib::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_COL,
                8,
                6,
                9,
                compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
                compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
                ReduceFp32Mode::Accurate>(
                compute_kernel_lib::ReduceInputBlockShape::of(1, 1, 1),
                compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
                compute_kernel_lib::NoAccumulation{},
                compute_kernel_lib::NoOp{});
        }
    }
    cb_pop_front(1, 20);
    cb_pop_front(6, 1);
}
