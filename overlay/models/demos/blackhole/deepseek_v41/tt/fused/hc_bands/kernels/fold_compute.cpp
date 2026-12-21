// SPDX-License-Identifier: Apache-2.0
// Sums every lane's partial tile in dest, at full fp32.
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t LANES = get_named_compile_time_arg_val("lanes");

void kernel_main() {
    compute_kernel_hw_startup(0, 0, 1);
    cb_reserve_back(1, 1);
    tile_regs_acquire();
    for (uint32_t lane = 0; lane < LANES; ++lane) {
        cb_wait_front(0, 1);
        copy_init(0);
        copy_tile(0, 0, lane ? 1 : 0);
        if (lane) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        cb_pop_front(0, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 1);
    tile_regs_release();
    cb_push_back(1, 1);
}
