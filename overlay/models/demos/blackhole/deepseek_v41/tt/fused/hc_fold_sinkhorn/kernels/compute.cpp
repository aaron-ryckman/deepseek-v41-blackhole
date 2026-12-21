// SPDX-License-Identifier: Apache-2.0
// Compose the unchanged fold and Sinkhorn compute stages on the same lane.
// CB1 is the packed fold; the data core publishes normalized feature vectors in CB2.
#define kernel_main hc_fold_stage
#include "../../hc_bands/kernels/fold_compute.cpp"
#undef kernel_main

#define kernel_main hc_sinkhorn_stage
#include "../../hc_sinkhorn/kernels/compute.cpp"
#undef kernel_main
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    hc_fold_stage();
    // Startup belongs only to the fold stage. Reconfigure for the second stage;
    // calling the standalone Sinkhorn entry would initialize hardware twice.
    reconfig_data_format(CB_WORK, CB_WORK);
    pack_reconfig_data_format(CB_OUT);
    copy_init(CB_WORK);
    uint32_t consts = 0;
#ifdef HC_SINKHORN_AFFINE
    cb_wait_front(4, 1);
    consts = get_tile_address(4, 0);
#endif
    cb_wait_front(CB_WORK, 1);
    cb_reserve_back(CB_OUT, 1);
    tile_regs_acquire();
    copy_tile(CB_WORK, 0, 0);
    MATH((hc_sinkhorn_begin(consts)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_OUT);
    tile_regs_release();
    cb_pop_front(CB_WORK, 1);
    cb_push_back(CB_OUT, 1);
}
