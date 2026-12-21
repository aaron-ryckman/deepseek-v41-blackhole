// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
#include "api/dataflow/noc_semaphore.h"

// IEEE monotonic key permits integer comparisons after the single FP32 bias add.
FORCE_INLINE uint32_t ordered(float value) {
    union { float f; uint32_t u; } bits;
    bits.f = value;
    return (bits.u & 0x80000000u) ? ~bits.u : (bits.u ^ 0x80000000u);
}
FORCE_INLINE uint16_t bf16(float value) {
    union { float f; uint32_t u; } bits;
    bits.f = value;
    return static_cast<uint16_t>((bits.u + 0x7fffu + ((bits.u >> 16) & 1u)) >> 16);
}

void kernel_main() {
    constexpr auto weights_args = TensorAccessorArgs<0, 0>();
    constexpr auto picks_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset(),
                                                   weights_args.next_common_runtime_args_offset()>();
    constexpr auto topk_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset(),
                                                  picks_args.next_common_runtime_args_offset()>();
    const auto topk = TensorAccessor(topk_args, get_arg_val<uint32_t>(6));
#ifdef DEBUG_SCORES
    constexpr auto score_output_args = TensorAccessorArgs<topk_args.next_compile_time_args_offset(),
                                                         topk_args.next_common_runtime_args_offset()>();
    const auto score_output = TensorAccessor(score_output_args, get_arg_val<uint32_t>(7));
#endif
#ifdef ROUTING_OUTPUTS
#ifdef DEBUG_SCORES
    constexpr auto routing_weights_args = TensorAccessorArgs<score_output_args.next_compile_time_args_offset(),
                                                            score_output_args.next_common_runtime_args_offset()>();
    constexpr uint32_t routing_rta = 8;
#else
    constexpr auto routing_weights_args = TensorAccessorArgs<topk_args.next_compile_time_args_offset(),
                                                            topk_args.next_common_runtime_args_offset()>();
    constexpr uint32_t routing_rta = 7;
#endif
    constexpr auto routing_picks_args = TensorAccessorArgs<routing_weights_args.next_compile_time_args_offset(),
                                                          routing_weights_args.next_common_runtime_args_offset()>();
    const auto routing_weights = TensorAccessor(routing_weights_args, get_arg_val<uint32_t>(routing_rta));
    const auto routing_picks = TensorAccessor(routing_picks_args, get_arg_val<uint32_t>(routing_rta + 1));
#endif
    const auto weights = TensorAccessor(weights_args, get_arg_val<uint32_t>(0));
    const auto picks = TensorAccessor(picks_args, get_arg_val<uint32_t>(1));
    const uint32_t row = get_arg_val<uint32_t>(2);
    const uint32_t lane = get_arg_val<uint32_t>(3);
    const uint32_t master_x = get_arg_val<uint32_t>(4);
    const uint32_t master_y = get_arg_val<uint32_t>(5);
    constexpr uint32_t experts = get_named_compile_time_arg_val("experts_per_lane");
    constexpr uint32_t lanes = get_named_compile_time_arg_val("lanes");
    DataflowBuffer scores(get_named_compile_time_arg_val("cb_scores"));
    DataflowBuffer biases(get_named_compile_time_arg_val("cb_bias"));
    DataflowBuffer stage(get_named_compile_time_arg_val("cb_stage"));
    scores.wait_front(1);
    biases.wait_front(1);
    volatile tt_l1_ptr float* s = reinterpret_cast<volatile tt_l1_ptr float*>(scores.get_read_ptr());
    volatile tt_l1_ptr float* b = reinterpret_cast<volatile tt_l1_ptr float*>(biases.get_read_ptr());
#ifdef DEBUG_SCORES
    // Diagnostic-only: each lane exports its own disjoint FP32 segment before
    // candidate merging. Production compilation has no allocation or write.
    noc_async_write(scores.get_read_ptr(), score_output.get_noc_addr(row) + lane * experts * 4, experts * 4);
    noc_async_write_barrier();
#endif
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    uint32_t keys[top_k] = {};
    uint16_t ids[top_k] = {};
    float values[top_k] = {};
    for (uint32_t expert = 0; expert < experts; ++expert) {
        const float score = s[expert];
        const uint32_t key = ordered(score + b[expert]);
        // Ascending expert traversal and strict comparison implement lower-id ties.
        if (key <= keys[top_k - 1]) { continue; }
        uint32_t pos = top_k - 1;
        while (pos > 0 && key > keys[pos - 1]) {
            keys[pos] = keys[pos - 1];
            ids[pos] = ids[pos - 1];
            values[pos] = values[pos - 1];
            --pos;
        }
        keys[pos] = key;
        ids[pos] = lane * experts + expert;
        values[pos] = score;
    }
    stage.reserve_back(1);
    const uint32_t out = stage.get_write_ptr();
    if constexpr (lanes > 1) {
        // All participating cores have identical CB allocations, so this address
        // names the master's corresponding candidate mailbox as well.
        volatile tt_l1_ptr uint32_t* mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + 256);
        for (uint32_t k = 0; k < top_k; ++k) {
            mail[k] = keys[k];
            mail[16 + k] = ids[k];
            reinterpret_cast<volatile tt_l1_ptr float*>(mail)[32 + k] = values[k];
        }
        if (lane != 0) {
            noc_async_write(out + 256, get_noc_addr(master_x, master_y, out + 256 + lane * 192), 192);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(master_x, master_y, get_semaphore(0)), 1);
            scores.pop_front(1);
            biases.pop_front(1);
            return;
        }
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(ready, lanes - 1);
        noc_semaphore_set(ready, 0);
        for (uint32_t peer = 1; peer < lanes; ++peer) {
            volatile tt_l1_ptr uint32_t* candidate = mail + peer * 48;
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t key = candidate[k];
                const uint16_t id = candidate[16 + k];
                if (key < keys[top_k - 1] || (key == keys[top_k - 1] && id >= ids[top_k - 1])) { continue; }
                uint32_t pos = top_k - 1;
                while (pos > 0 && (key > keys[pos - 1] || (key == keys[pos - 1] && id < ids[pos - 1]))) {
                    keys[pos] = keys[pos - 1];
                    ids[pos] = ids[pos - 1];
                    values[pos] = values[pos - 1];
                    --pos;
                }
                keys[pos] = key;
                ids[pos] = id;
                values[pos] = reinterpret_cast<volatile tt_l1_ptr float*>(candidate)[32 + k];
            }
        }
    }
    float sum = 0.0f;
    for (uint32_t k = 0; k < 6; ++k) { sum += values[k]; }
    volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out);
    for (uint32_t k = 0; k < top_k; ++k) {
        if (k < 6) { dst[k] = bf16(values[k] / sum * 1.5f); }
        dst[32 + k] = ids[k];
    }
    noc_async_write(out, weights.get_noc_addr(row), 12);
    noc_async_write(out + 64, picks.get_noc_addr(row), 12);
    if constexpr (top_k > 6) { noc_async_write(out + 64, topk.get_noc_addr(row), top_k * 2); }
#ifdef ROUTING_OUTPUTS
    // Publish the exact staged bits to the expert drain without a separate reshard program.
    noc_async_write(out, routing_weights.get_noc_addr(row), 12);
    noc_async_write(out + 64, routing_picks.get_noc_addr(row), 12);
#endif
    noc_async_write_barrier();
    scores.pop_front(1);
    biases.pop_front(1);
}
