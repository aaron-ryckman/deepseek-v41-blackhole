// SPDX-License-Identifier: Apache-2.0
// One score tile a query, in query order, into that row's page of the row-major score slab. Each row is cut at its
// own length word, including the partial band, and bands past that row are -inf. The tail is rewritten every pass,
// so a shorter sequence after a longer one does not keep the previous scores.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto slot_args = TensorAccessorArgs<0, 0>();
    constexpr auto score_args =
        TensorAccessorArgs<slot_args.next_compile_time_args_offset(), slot_args.next_common_runtime_args_offset()>();
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t n_queries = get_named_compile_time_arg_val("n_queries");
    constexpr bool live_bands = get_named_compile_time_arg_val("live_bands") != 0;
    constexpr uint32_t FACE_BYTES = 512, FACE_ROW_WORDS = 8, ROW_BYTES = 64, MAX_QUERIES = 32;
    constexpr uint16_t NEGATIVE_INFINITY = 0xFF80;

    const uint32_t index = get_arg_val<uint32_t>(1);
    const auto scores = TensorAccessor(score_args, get_arg_val<uint32_t>(0));
    uint32_t lengths[MAX_QUERIES];

    DataflowBuffer stage(4), result(16);
    stage.reserve_back(1);
    const uint32_t base = (stage.get_write_ptr() + 63) & ~static_cast<uint32_t>(63);
    for (uint32_t query = 0; query < n_queries; ++query) {
        const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(2 + query));
        noc_async_read(slot.get_noc_addr(0), base, 64);
        noc_async_read_barrier();
        lengths[query] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    }
    uint32_t max_length = 0;
    for (uint32_t query = 0; query < n_queries; ++query) {
        max_length = lengths[query] > max_length ? lengths[query] : max_length;
    }
    const uint32_t live_limit = (max_length + 31) / 32;
    const uint32_t row = base + 64, empty = base + 128;
    auto* blank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(empty);
    for (uint32_t w = 0; w < 2 * FACE_ROW_WORDS; ++w) {
        blank[w] = (uint32_t(NEGATIVE_INFINITY) << 16) | NEGATIVE_INFINITY;
    }
    for (uint32_t band = index; band < bands; band += cores) {
        for (uint32_t query = 0; query < n_queries; ++query) {
            const bool has_result = !live_bands || band < live_limit;
            if (has_result) { result.wait_front(1); }
            const uint32_t length = lengths[query];
            const uint32_t limit = (length + 31) / 32;
            if (band < limit) {
                const uint32_t tile = result.get_read_ptr();
                auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
                auto* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
                auto* second = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + FACE_BYTES);
                for (uint32_t w = 0; w < FACE_ROW_WORDS; ++w) {
                    out[w] = first[w];
                    out[FACE_ROW_WORDS + w] = second[w];
                }
                if (band + 1 == limit) {
                    auto* values = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row);
                    for (uint32_t c = length - band * 32; c < 32; ++c) {
                        values[c] = NEGATIVE_INFINITY;
                    }
                }
                noc_async_write(row, scores.get_noc_addr(query, band * ROW_BYTES), ROW_BYTES);
            } else {
                noc_async_write(empty, scores.get_noc_addr(query, band * ROW_BYTES), ROW_BYTES);
            }
            noc_async_write_barrier();
            if (has_result) { result.pop_front(1); }
        }
    }
}
