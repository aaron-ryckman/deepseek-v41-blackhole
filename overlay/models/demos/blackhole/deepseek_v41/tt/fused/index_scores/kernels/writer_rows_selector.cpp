// SPDX-License-Identifier: Apache-2.0
// Independent workers drain their own live bands; multicast workers drain the
// global live count. Both mask their own row and clear every capacity tail.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

template <uint32_t stride, typename Scores>
void write_bands(const Scores& scores, uint32_t index, uint32_t row_offset,
    uint32_t length, uint32_t stream_length, uint32_t base) {
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t rows = get_named_compile_time_arg_val("total_queries");
    constexpr uint32_t FACE_BYTES = 512, FACE_ROW_WORDS = 8, ROW_BYTES = 64;
    constexpr uint16_t NEGATIVE_INFINITY = 0xFF80;
    const uint32_t live_limit = (stream_length + 31) / 32;
    const uint32_t row = base + rows * 64, empty = row + 64;
    auto* blank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(empty);
    for (uint32_t w = 0; w < 2 * FACE_ROW_WORDS; ++w) {
        blank[w] = (uint32_t(NEGATIVE_INFINITY) << 16) | NEGATIVE_INFINITY;
    }
    DataflowBuffer result(16);
    for (uint32_t band = index; band < bands; band += stride) {
        const bool has_result = band < live_limit;
        if (has_result) { result.wait_front(1); }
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
            noc_async_write(row, scores.get_noc_addr(row_offset, band * ROW_BYTES), ROW_BYTES);
        } else {
            noc_async_write(empty, scores.get_noc_addr(row_offset, band * ROW_BYTES), ROW_BYTES);
        }
        noc_async_write_barrier();
        if (has_result) { result.pop_front(1); }
    }
}

void kernel_main() {
    constexpr auto slot_args = TensorAccessorArgs<0, 0>();
    constexpr auto score_args =
        TensorAccessorArgs<slot_args.next_compile_time_args_offset(), slot_args.next_common_runtime_args_offset()>();
    constexpr uint32_t rows = get_named_compile_time_arg_val("total_queries");
    constexpr uint32_t qgroup_cores = get_named_compile_time_arg_val("qgroup_cores");
    constexpr uint32_t multicast_cores = get_named_compile_time_arg_val("multicast_cores");
    constexpr uint32_t INACTIVE_ROW = 0xFFFFFFFF;
    const auto scores = TensorAccessor(score_args, get_arg_val<uint32_t>(0));
    uint32_t lengths[32];
    DataflowBuffer stage(4);
    stage.reserve_back(1);
    const uint32_t base = (stage.get_write_ptr() + 63) & ~uint32_t(63);
    for (uint32_t row = 0; row < rows; ++row) {
        const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(5 + row));
        noc_async_read(slot.get_noc_addr(0), base + row * 64, 64);
    }
    noc_async_read_barrier();
    uint32_t max_length = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        lengths[row] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + row * 64);
        max_length = lengths[row] > max_length ? lengths[row] : max_length;
    }
    const bool multicast = max_length > get_named_compile_time_arg_val("cutoff");
    const uint32_t index = get_arg_val<uint32_t>(multicast ? 3 : 1);
    const uint32_t row = get_arg_val<uint32_t>(multicast ? 4 : 2);
    if (row == INACTIVE_ROW) { return; }
    if (multicast) { write_bands<multicast_cores>(scores, index, row, lengths[row], max_length, base); }
    else { write_bands<qgroup_cores>(scores, index, row, lengths[row], lengths[row], base); }
}
