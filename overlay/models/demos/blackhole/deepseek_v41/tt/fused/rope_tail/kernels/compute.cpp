// SPDX-License-Identifier: Apache-2.0
// tail x rotation for one tile row: out[c] = tail[0] * R[0][c] + tail[1] * R[1][c], accumulated in an FP32 dest.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    DataflowBuffer tail(0);
    DataflowBuffer matrix(1);
    DataflowBuffer out(16);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    tail.wait_front(2);
    matrix.wait_front(4);
    out.reserve_back(2);
    for (uint32_t c = 0; c < 2; ++c) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 2; ++j) {
            matmul_tiles(0, 1, j, j * 2 + c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
    }
    out.push_back(2);
    matrix.pop_front(4);
    tail.pop_front(2);
}
