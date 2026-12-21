// SPDX-License-Identifier: Apache-2.0
// For one band of 32 keys: relu(q . keys^T) with heads in rows, relu in the packer, then the head weights' row vector
// times that, whose row zero is each key's score. A tile holds 32 heads, so a query costs a few products a band.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t CB_Q = 0, CB_WEIGHT = 1, CB_KEY = 2, CB_DOTS = 3, CB_OUT = 16;
constexpr uint32_t q_rows = get_named_compile_time_arg_val("q_rows");
constexpr uint32_t dim_tiles = get_named_compile_time_arg_val("dim_tiles");

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    DataflowBuffer query(CB_Q), head(CB_WEIGHT), key(CB_KEY), dots(CB_DOTS), out(CB_OUT);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_KEY, CB_DOTS);
    query.wait_front(q_rows * dim_tiles);
    head.wait_front(q_rows);
    for (uint32_t band = 0; band < count; ++band) {
        key.wait_front(dim_tiles);
        matmul_block_init(CB_Q, CB_KEY, 1 /*transpose keys*/, 1, 1, dim_tiles);
        pack_relu_config(ReluConfig::zero());
        dots.reserve_back(q_rows);
        for (uint32_t r = 0; r < q_rows; ++r) {
            tile_regs_acquire();
            for (uint32_t d = 0; d < dim_tiles; ++d) {
                matmul_block(CB_Q, CB_KEY, r * dim_tiles + d, d, 0, 1, 1, 1, dim_tiles);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_DOTS);
            tile_regs_release();
        }
        dots.push_back(q_rows);
        key.pop_front(dim_tiles);

        matmul_block_init(CB_WEIGHT, CB_DOTS, 0, 1, 1, q_rows);
        pack_relu_config(ReluConfig::none());
        dots.wait_front(q_rows);
        out.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t r = 0; r < q_rows; ++r) {
            matmul_block(CB_WEIGHT, CB_DOTS, r, r, 0, 0, 1, 1, q_rows);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        out.push_back(1);
        dots.pop_front(q_rows);
    }
}
