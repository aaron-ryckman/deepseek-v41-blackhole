// SPDX-License-Identifier: Apache-2.0
// Queries and head weights once, then this core's bands of keys. Bands past the sequence's length move no data: the
// program is captured at the stores' full size, and the length word is what lets one trace serve every length.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto slot_args = TensorAccessorArgs<0, 0>();
    constexpr auto q_args =
        TensorAccessorArgs<slot_args.next_compile_time_args_offset(), slot_args.next_common_runtime_args_offset()>();
    constexpr auto weight_args =
        TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto key_args =
        TensorAccessorArgs<weight_args.next_compile_time_args_offset(), weight_args.next_common_runtime_args_offset()>();
    const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(0));
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(1));
    const auto weight = TensorAccessor(weight_args, get_arg_val<uint32_t>(2));
    const auto keys = TensorAccessor(key_args, get_arg_val<uint32_t>(3));
    const uint32_t index = get_arg_val<uint32_t>(4);
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t q_rows = get_named_compile_time_arg_val("q_rows");
    constexpr uint32_t dim_tiles = get_named_compile_time_arg_val("dim_tiles");
    constexpr uint32_t TILE_BYTES = 2048;

    DataflowBuffer word(5), query(0), head(1), key(2);
    word.reserve_back(1);
    const uint32_t stage = (word.get_write_ptr() + 63) & ~static_cast<uint32_t>(63);
    noc_async_read(slot.get_noc_addr(0), stage, 64);
    noc_async_read_barrier();
    const uint32_t length = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    const uint32_t limit = (length + 31) / 32;

    query.reserve_back(q_rows * dim_tiles);
    for (uint32_t t = 0; t < q_rows * dim_tiles; ++t) {
        noc_async_read(q.get_noc_addr(t), query.get_write_ptr() + t * TILE_BYTES, TILE_BYTES);
    }
    head.reserve_back(q_rows);
    for (uint32_t t = 0; t < q_rows; ++t) {
        noc_async_read(weight.get_noc_addr(t), head.get_write_ptr() + t * TILE_BYTES, TILE_BYTES);
    }
    noc_async_read_barrier();
    query.push_back(q_rows * dim_tiles);
    head.push_back(q_rows);

    for (uint32_t band = index; band < bands; band += cores) {
        key.reserve_back(dim_tiles);
        if (band < limit) {
            for (uint32_t d = 0; d < dim_tiles; ++d) {
                noc_async_read(keys.get_noc_addr(band * dim_tiles + d), key.get_write_ptr() + d * TILE_BYTES, TILE_BYTES);
            }
            noc_async_read_barrier();
        }
        key.push_back(dim_tiles);
    }
}
