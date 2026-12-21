// SPDX-License-Identifier: Apache-2.0
// Merge one row's stripe top-k lists. A higher BF16 score wins. An equal score keeps the lower absolute index.
// 0xFFFFFFFF is the stock kernel's invalid mark and is skipped. A stripe-local index is relative to chunk_begin.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t K = get_named_compile_time_arg_val("k");
constexpr uint32_t STRIPES = get_named_compile_time_arg_val("stripes");
constexpr uint32_t INVALID = 0xffffffffu;

FORCE_INLINE float bf16_to_float(uint16_t bits) {
    union {
        uint32_t u;
        float f;
    } value;
    value.u = static_cast<uint32_t>(bits) << 16;
    return value.f;
}

FORCE_INLINE bool better(float score, uint32_t index, float other_score, uint32_t other_index) {
    return score > other_score || (score == other_score && index < other_index);
}

void kernel_main() {
    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t width = get_arg_val<uint32_t>(1);
    const uint32_t score_addr = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    const uint32_t index_addr = get_arg_val<uint32_t>(4);
    constexpr auto score_args = TensorAccessorArgs<0, 0>();
    constexpr auto out_args =
        TensorAccessorArgs<score_args.next_compile_time_args_offset(), score_args.next_common_runtime_args_offset()>();
    constexpr auto index_args =
        TensorAccessorArgs<out_args.next_compile_time_args_offset(), out_args.next_common_runtime_args_offset()>();
    const auto scores = TensorAccessor(score_args, score_addr, width * 2);
    const auto output = TensorAccessor(out_args, out_addr, K * 4);
    const auto indices = TensorAccessor(index_args, index_addr, K * 4);

    // Scratch only. The sorted lists stay on the stack; NOC destinations are these buffers.
    DataflowBuffer index_cb(0), window_cb(1), packed_cb(2);
    index_cb.reserve_back(1);
    window_cb.reserve_back(1);
    packed_cb.reserve_back(1);
    const uint32_t index_l1 = index_cb.get_write_ptr();
    const uint32_t window_l1 = window_cb.get_write_ptr();
    const uint32_t packed_l1 = packed_cb.get_write_ptr();

    uint32_t best_index[K];
    float best_score[K];
    uint32_t held = 0;

    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint32_t page = get_arg_val<uint32_t>(5 + stripe * 2);
        const uint32_t chunk_begin = get_arg_val<uint32_t>(6 + stripe * 2);
        noc_async_read(indices.get_noc_addr(page), index_l1, K * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_l1);
        for (uint32_t n = 0; n < K; ++n) {
            if (local[n] == INVALID) {
                continue;
            }
            const uint32_t index = local[n] + chunk_begin * K;
            if (index >= width) {
                continue;
            }
            const uint32_t byte = index * 2;
            const uint32_t aligned = byte & ~31u;
            noc_async_read(scores.get_noc_addr(row) + aligned, window_l1, 32);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint16_t bits =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(window_l1)[(byte - aligned) / 2];
            const float score = bf16_to_float(bits);
            if (score != score) {
                continue;
            }
            if (held < K) {
                uint32_t slot = held;
                while (slot > 0 && better(score, index, best_score[slot - 1], best_index[slot - 1])) {
                    best_score[slot] = best_score[slot - 1];
                    best_index[slot] = best_index[slot - 1];
                    slot -= 1;
                }
                best_score[slot] = score;
                best_index[slot] = index;
                held += 1;
                continue;
            }
            if (!better(score, index, best_score[K - 1], best_index[K - 1])) {
                continue;
            }
            uint32_t slot = K - 1;
            while (slot > 0 && better(score, index, best_score[slot - 1], best_index[slot - 1])) {
                best_score[slot] = best_score[slot - 1];
                best_index[slot] = best_index[slot - 1];
                slot -= 1;
            }
            best_score[slot] = score;
            best_index[slot] = index;
        }
    }
    auto packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packed_l1);
    for (uint32_t n = 0; n < K; ++n) {
        packed[n] = n < held ? best_index[n] : INVALID;
    }
    noc_async_write(packed_l1, output.get_noc_addr(0), K * 4);
    noc_async_write_barrier();
}
