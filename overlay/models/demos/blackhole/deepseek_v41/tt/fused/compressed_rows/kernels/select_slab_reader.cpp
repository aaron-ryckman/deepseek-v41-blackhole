// SPDX-License-Identifier: Apache-2.0
// Reads this core's bands of an R x 512 selection from the row-major KV cache.
// Band b belongs to verify row b / 16, and that row's id page is one of the address args.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto ids_args = TensorAccessorArgs<0, 0>();
    constexpr auto kv_args =
        TensorAccessorArgs<ids_args.next_compile_time_args_offset(), ids_args.next_common_runtime_args_offset()>();
    const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    constexpr uint32_t capacity = get_named_compile_time_arg_val("capacity");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t segment_bands = get_named_compile_time_arg_val("segment_bands");
    constexpr uint32_t row_bytes = cols * 64;
    constexpr uint32_t id_bytes = segment_bands * 128;

    DataflowBuffer scratch(1);
    DataflowBuffer rows(0);
    scratch.reserve_back(1);
    const uint32_t id_l1 = scratch.get_write_ptr();
    auto* picked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_l1);
    uint32_t loaded = 0xffffffff;

    for (uint32_t band = first; band < first + count; ++band) {
        const uint32_t row = band / segment_bands;
        const uint32_t local = band - row * segment_bands;
        if (row != loaded) {
            const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(3 + row));
            noc_async_read(ids.get_noc_addr(0), id_l1, id_bytes);
            noc_async_read_barrier();
            loaded = row;
        }
        rows.reserve_back(cols);
        const uint32_t block = rows.get_write_ptr();
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t id = picked[local * 32 + j];
            const uint32_t target = block + j * row_bytes;
            if (id < capacity) {
                noc_async_read(kv.get_noc_addr(id), target, row_bytes);
            } else {
                auto* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(target);
                for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                    zero[w] = 0;
                }
            }
        }
        noc_async_read_barrier();
        rows.push_back(cols);
    }
}
