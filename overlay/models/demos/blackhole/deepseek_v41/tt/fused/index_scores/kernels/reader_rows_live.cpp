// SPDX-License-Identifier: Apache-2.0
// Every query and its head weights once, then this core's key bands once. The key read stops at the longest row.
// A shorter row is cut by the writer: those keys may still be live for another row. Bands past the longest length
// move no key data. With live_bands enabled, no empty bands are pushed and a control CB tells compute
// its dynamic count. Otherwise the original capacity-sized protocol is retained.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto length_args = TensorAccessorArgs<0, 0>();
    constexpr auto q_args =
        TensorAccessorArgs<length_args.next_compile_time_args_offset(), length_args.next_common_runtime_args_offset()>();
    constexpr auto weight_args =
        TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto key_args =
        TensorAccessorArgs<weight_args.next_compile_time_args_offset(), weight_args.next_common_runtime_args_offset()>();
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t q_rows = get_named_compile_time_arg_val("q_rows");
    constexpr uint32_t dim_tiles = get_named_compile_time_arg_val("dim_tiles");
    constexpr uint32_t n_queries = get_named_compile_time_arg_val("n_queries");
    constexpr bool live_bands = get_named_compile_time_arg_val("live_bands") != 0;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t MAX_QUERIES = 32;

    const uint32_t index = get_arg_val<uint32_t>(1);
    const auto keys = TensorAccessor(key_args, get_arg_val<uint32_t>(0));
    uint32_t q_addr[MAX_QUERIES];
    uint32_t weight_addr[MAX_QUERIES];
    uint32_t length_addr[MAX_QUERIES];
    for (uint32_t query = 0; query < n_queries; ++query) {
        q_addr[query] = get_arg_val<uint32_t>(2 + query * 3);
        weight_addr[query] = get_arg_val<uint32_t>(3 + query * 3);
        length_addr[query] = get_arg_val<uint32_t>(4 + query * 3);
    }

    DataflowBuffer word(5), query_cb(0), head(1), key(2);
    word.reserve_back(1);
    const uint32_t stage = (word.get_write_ptr() + 63) & ~static_cast<uint32_t>(63);
    uint32_t max_length = 0;
    for (uint32_t query = 0; query < n_queries; ++query) {
        const auto slot = TensorAccessor(length_args, length_addr[query]);
        noc_async_read(slot.get_noc_addr(0), stage, 64);
        noc_async_read_barrier();
        const uint32_t length = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
        max_length = length > max_length ? length : max_length;
    }
    const uint32_t live_limit = (max_length + 31) / 32;
    const uint32_t limit = live_limit < bands ? live_limit : bands;
    if constexpr (live_bands) {
        DataflowBuffer control(6);
        control.reserve_back(1);
        const uint32_t count = limit > index ? (limit - index + cores - 1) / cores : 0;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control.get_write_ptr()) = count;
        control.push_back(1);
    }

    const uint32_t q_tiles = n_queries * q_rows * dim_tiles;
    query_cb.reserve_back(q_tiles);
    for (uint32_t query = 0; query < n_queries; ++query) {
        const auto q = TensorAccessor(q_args, q_addr[query]);
        const uint32_t base = query * q_rows * dim_tiles;
        for (uint32_t t = 0; t < q_rows * dim_tiles; ++t) {
            noc_async_read(q.get_noc_addr(t), query_cb.get_write_ptr() + (base + t) * TILE_BYTES, TILE_BYTES);
        }
    }
    head.reserve_back(n_queries * q_rows);
    for (uint32_t query = 0; query < n_queries; ++query) {
        const auto weight = TensorAccessor(weight_args, weight_addr[query]);
        for (uint32_t t = 0; t < q_rows; ++t) {
            noc_async_read(
                weight.get_noc_addr(t), head.get_write_ptr() + (query * q_rows + t) * TILE_BYTES, TILE_BYTES);
        }
    }
    noc_async_read_barrier();
    query_cb.push_back(q_tiles);
    head.push_back(n_queries * q_rows);

    const uint32_t loop_limit = live_bands ? limit : bands;
    for (uint32_t band = index; band < loop_limit; band += cores) {
        key.reserve_back(dim_tiles);
        if (band < limit) {
            for (uint32_t d = 0; d < dim_tiles; ++d) {
                noc_async_read(
                    keys.get_noc_addr(band * dim_tiles + d), key.get_write_ptr() + d * TILE_BYTES, TILE_BYTES);
            }
            noc_async_read_barrier();
        }
        key.push_back(dim_tiles);
    }
}
