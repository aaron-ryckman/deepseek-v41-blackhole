// SPDX-License-Identifier: Apache-2.0
// Row zero of each score tile into the row-major score row. Bands past the length get a row of -inf, so the row needs
// no state from an earlier pass and a shorter sequence after a longer one reads right. The band holding the end is cut.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto slot_args = TensorAccessorArgs<0, 0>();
    constexpr auto score_args =
        TensorAccessorArgs<slot_args.next_compile_time_args_offset(), slot_args.next_common_runtime_args_offset()>();
    const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(0));
    const auto scores = TensorAccessor(score_args, get_arg_val<uint32_t>(1));
    const uint32_t index = get_arg_val<uint32_t>(2);
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t FACE_BYTES = 512, FACE_ROW_WORDS = 8, ROW_BYTES = 64;
    constexpr uint16_t NEGATIVE_INFINITY = 0xFF80;

    DataflowBuffer stage(4), result(16);
    stage.reserve_back(1);
    const uint32_t base = (stage.get_write_ptr() + 63) & ~static_cast<uint32_t>(63);
    noc_async_read(slot.get_noc_addr(0), base, 64);
    noc_async_read_barrier();
    const uint32_t length = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const uint32_t limit = (length + 31) / 32;
    const uint32_t row = base + 64, empty = base + 128;
    auto* blank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(empty);
    for (uint32_t w = 0; w < 2 * FACE_ROW_WORDS; ++w) {
        blank[w] = (uint32_t(NEGATIVE_INFINITY) << 16) | NEGATIVE_INFINITY;
    }
    for (uint32_t band = index; band < bands; band += cores) {
        result.wait_front(1);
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
            noc_async_write(row, scores.get_noc_addr(0, band * ROW_BYTES), ROW_BYTES);
        } else {
            noc_async_write(empty, scores.get_noc_addr(0, band * ROW_BYTES), ROW_BYTES);
        }
        noc_async_write_barrier();
        result.pop_front(1);
    }
}
