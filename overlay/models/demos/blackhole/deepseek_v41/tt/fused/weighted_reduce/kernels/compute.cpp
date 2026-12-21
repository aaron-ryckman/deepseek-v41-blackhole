// SPDX-License-Identifier: Apache-2.0
// Adapted from the Qwen fused MoE combine kernels.


#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

#define FUSED_ZONE(name)

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    if (unit_count == 0) {
        return;
    }

    constexpr uint32_t cb_rm = get_named_compile_time_arg_val("cb_rm");
    constexpr uint32_t cb_tiled = get_named_compile_time_arg_val("cb_tiled");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t groups = get_named_compile_time_arg_val("groups");

    DataflowBuffer tiled(cb_tiled);
    DataflowBuffer scores(cb_scores);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_tiled, cb_scores, cb_out);

    uint32_t last_r = 0xffffffffu;
    bool have_scores = false;
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t r = u / groups;
        if (r != last_r) {
            if (have_scores) {
                scores.pop_front(top_k);
            }
            scores.wait_front(top_k);
            have_scores = true;
            last_r = r;
        }
        {
            FUSED_ZONE("fz_mc_c_tilize");
            compute_kernel_lib::tilize<
                cols,
                cb_rm,
                cb_tiled,
                compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
                compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
                compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
                compute_kernel_lib::tilize_config::Fp32Mode::Fast>(top_k);
        }
        {
            FUSED_ZONE("fz_mc_c_mac");
            bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_tiled, cb_scores);
            MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MATH_FIDELITY>(
                cb_tiled, cb_scores, 1 /*acc_to_dest*/)));
            reconfig_data_format(cb_tiled, cb_scores);
            pack_reconfig_data_format(cb_out);
            tiled.wait_front(top_k * cols);
            for (uint32_t c = 0; c < cols; ++c) {
                out.reserve_back(1);
                tile_regs_acquire();
                for (uint32_t e = 0; e < top_k; ++e) {
                    mul_tiles_bcast_cols(cb_tiled, cb_scores, e * cols + c, e, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
            }
            tiled.pop_front(top_k * cols);
        }
    }
    if (have_scores) {
        scores.pop_front(top_k);
    }
}
