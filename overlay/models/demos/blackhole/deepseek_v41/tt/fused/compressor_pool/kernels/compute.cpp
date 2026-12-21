// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsub.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

// Products go through ordinary FPU unpack (including FP32 source narrowing),
// then an FP32 pack. Never direct-to-DEST unpack a matmul operand.
void product(uint32_t selector, uint32_t value) {
    reconfig_data_format(value, selector);
    matmul_init(selector, value);
    tile_regs_acquire();
    matmul_tiles(selector, value, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(8);
    pack_tile(0, 8);
    tile_regs_release();
}

void load(uint32_t cb, uint32_t tile, uint32_t dest) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dest);
}

void save_current(uint32_t input, uint32_t output) {
    cb_reserve_back(output, 1);
    tile_regs_acquire();
    load(input, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(output);
    pack_tile(0, output);
    tile_regs_release();
    cb_push_back(output, 1);
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 2, 8);
    cb_wait_front(0, 1);
    cb_wait_front(1, 1);
    for (uint32_t tile = 0; tile < count; ++tile) {
        for (uint32_t cb = 2; cb <= 7; ++cb) {
            cb_wait_front(cb, 1);
        }
        cb_reserve_back(8, 4);
        product(0, 2);
        product(1, 4);
        product(0, 3);
        product(1, 5);
        cb_push_back(8, 4);
        cb_wait_front(8, 4);
        cb_reserve_back(9, 2);
        for (uint32_t pair = 0; pair < 2; ++pair) {
            tile_regs_acquire();
            load(8, 2 * pair, 0);
            load(8, 2 * pair + 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(9);
            pack_tile(0, 9);
            tile_regs_release();
        }
        cb_push_back(9, 2);
        cb_pop_front(8, 4);
        cb_wait_front(9, 2);
        cb_reserve_back(12, 1);
        tile_regs_acquire();
        load(9, 1, 0);
        load(7, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 1);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(1);
        load(6, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        load(9, 0, 2);
        rsub_tile_init();
        rsub_tile(1, 0x3f800000);
        mul_binary_tile_init();
        mul_binary_tile(2, 1, 2);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(12);
        pack_tile(0, 12);
        tile_regs_release();
        cb_push_back(12, 1);
        save_current(6, 10);
        save_current(7, 11);
        cb_pop_front(9, 2);
        for (uint32_t cb = 2; cb <= 7; ++cb) {
            cb_pop_front(cb, 1);
        }
    }
    cb_pop_front(0, 1);
    cb_pop_front(1, 1);
}
