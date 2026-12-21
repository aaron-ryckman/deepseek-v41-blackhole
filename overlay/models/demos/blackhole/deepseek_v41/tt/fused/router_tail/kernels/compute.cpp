// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    DataflowBuffer input(cb_in);
    DataflowBuffer scores(cb_scores);
    compute_kernel_hw_startup(cb_in, cb_scores);
    input.wait_front(1);
    scores.reserve_back(1);
    copy_init(cb_in);
    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3f800000, 0x3f800000, 0x41a00000);
    sqrt_tile_init();
    sqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_scores);
    tile_regs_release();
    scores.push_back(1);
    input.pop_front(1);
}
