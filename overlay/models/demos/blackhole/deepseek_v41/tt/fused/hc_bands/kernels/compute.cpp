// SPDX-License-Identifier: Apache-2.0
// For each hidden tile and output: the sum over inputs of input x coefficient, where a coefficient tile's first column
// holds one value per token. FPU products into dest, SFPU sums, so FP32 accumulates over BF16 tiles.
#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"

constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t OUTPUTS = get_named_compile_time_arg_val("outputs");
constexpr uint32_t INPUTS = get_named_compile_time_arg_val("inputs");
constexpr uint32_t CB_IN = 0, CB_COEFFICIENT = 1, CB_OUT = 2;

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_IN, CB_COEFFICIENT, CB_OUT);
    for (uint32_t band = 0; band < BANDS; ++band) {
        cb_wait_front(CB_COEFFICIENT, OUTPUTS * INPUTS);
        for (uint32_t tile = 0; tile < count; ++tile) {
            cb_wait_front(CB_IN, INPUTS);
            cb_reserve_back(CB_OUT, OUTPUTS);
            for (uint32_t output = 0; output < OUTPUTS; ++output) {
                const uint32_t first = output * INPUTS;
                tile_regs_acquire();
                mul_bcast_cols_init(CB_IN, CB_COEFFICIENT);
                for (uint32_t input = 0; input < 4; ++input) {
                    mul_tiles_bcast_cols(CB_IN, CB_COEFFICIENT, input, first + input, input);
                }
                // The fifth product has to land before any SFPU op. Writing it into dest 1 afterwards
                // leaves the add with that register's old product. Dest 4 needs the full dest bank.
                if constexpr (INPUTS == 5) {
                    mul_tiles_bcast_cols(CB_IN, CB_COEFFICIENT, 4, first + 4, 4);
                }
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                add_binary_tile(2, 3, 2);
                add_binary_tile(0, 2, 0);
                if constexpr (INPUTS == 5) {
                    add_binary_tile(0, 4, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_OUT);
                tile_regs_release();
            }
            cb_push_back(CB_OUT, OUTPUTS);
            cb_pop_front(CB_IN, INPUTS);
        }
        cb_pop_front(CB_COEFFICIENT, OUTPUTS * INPUTS);
    }
}
