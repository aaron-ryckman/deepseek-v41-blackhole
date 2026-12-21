// SPDX-License-Identifier: Apache-2.0
// Batch independent dot tiles within one destination-register handshake.
// One band of keys against every query. Each query reduces only its own head tiles into its own score tile.
// ReLU products for every query land first, so the key tile can leave before the head weights run. The loop
// count is capacity-sized by default, or comes from the reader's live-band control CB when enabled.
// The writer still cuts each query at its own length and clears all unreachable scores.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t CB_Q = 0, CB_WEIGHT = 1, CB_KEY = 2, CB_DOTS = 3, CB_OUT = 16;
constexpr uint32_t q_rows = get_named_compile_time_arg_val("q_rows");
constexpr uint32_t dim_tiles = get_named_compile_time_arg_val("dim_tiles");
constexpr uint32_t n_queries = get_named_compile_time_arg_val("n_queries");

void kernel_main() {
    uint32_t count = get_arg_val<uint32_t>(0);
    DataflowBuffer query(CB_Q), head(CB_WEIGHT), key(CB_KEY), dots(CB_DOTS), out(CB_OUT);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_KEY, CB_DOTS);
    if constexpr (get_named_compile_time_arg_val("live_bands") != 0) {
        DataflowBuffer control(6);
        control.wait_front(1);
        count = ckernel::read_tile_value(6, 0, 0);
        control.pop_front(1);
    }
    query.wait_front(n_queries * q_rows * dim_tiles);
    head.wait_front(n_queries * q_rows);
    for (uint32_t band = 0; band < count; ++band) {
        key.wait_front(dim_tiles);
        matmul_block_init(CB_Q, CB_KEY, 1 /*transpose keys*/, 1, 1, dim_tiles);
        pack_relu_config(ReluConfig::zero());
        dots.reserve_back(n_queries * q_rows);
        // FP32 half destination holds four tiles. Each tile keeps the baseline
        // dimension accumulation and pack order; only the register handshake is shared.
        constexpr uint32_t total_dots = n_queries * q_rows;
        for (uint32_t first = 0; first < total_dots; first += 4) {
            const uint32_t batch = (total_dots - first < 4) ? total_dots - first : 4;
            tile_regs_acquire();
            for (uint32_t tile = 0; tile < batch; ++tile) {
                for (uint32_t d = 0; d < dim_tiles; ++d) {
                    matmul_block(CB_Q, CB_KEY, (first + tile) * dim_tiles + d,
                                 d, tile, 1, 1, 1, dim_tiles);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t tile = 0; tile < batch; ++tile) {
                pack_tile(tile, CB_DOTS);
            }
            tile_regs_release();
        }
        dots.push_back(n_queries * q_rows);
        key.pop_front(dim_tiles);

        matmul_block_init(CB_WEIGHT, CB_DOTS, 0, 1, 1, q_rows);
        pack_relu_config(ReluConfig::none());
        dots.wait_front(n_queries * q_rows);
        for (uint32_t query_row = 0; query_row < n_queries; ++query_row) {
            out.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t r = 0; r < q_rows; ++r) {
                matmul_block(
                    CB_WEIGHT, CB_DOTS, query_row * q_rows + r, query_row * q_rows + r, 0, 0, 1, 1, q_rows);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            out.push_back(1);
        }
        dots.pop_front(n_queries * q_rows);
    }
}
