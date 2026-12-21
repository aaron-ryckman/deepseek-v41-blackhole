// SPDX-License-Identifier: Apache-2.0
// One program selects independent or multicast key reads from live device lengths.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

template <uint32_t stride, bool multicast, typename Keys>
void stream_keys(const Keys& keys, uint32_t index, uint32_t limit) {
    constexpr uint32_t dim_tiles = get_named_compile_time_arg_val("dim_tiles");
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t receivers = get_named_compile_time_arg_val("total_queries") - 1;
    DataflowBuffer key(2);
    const bool sender = get_arg_val<uint32_t>(11) != 0;
    const uint32_t ready_addr = get_semaphore(0), valid_addr = get_semaphore(1);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    auto* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    uint32_t sequence = 0;
    for (uint32_t band = index; band < limit; band += stride) {
        ++sequence;
        key.reserve_back(dim_tiles);
        const uint32_t target = key.get_write_ptr();
        if constexpr (!multicast) {
            for (uint32_t d = 0; d < dim_tiles; ++d) {
                noc_async_read(keys.get_noc_addr(band * dim_tiles + d), target + d * TILE_BYTES, TILE_BYTES);
            }
            noc_async_read_barrier();
        } else {
            if (sender) {
                for (uint32_t d = 0; d < dim_tiles; ++d) {
                    noc_async_read(keys.get_noc_addr(band * dim_tiles + d), target + d * TILE_BYTES, TILE_BYTES);
                }
                noc_async_read_barrier();
                // A receiver credits this sequence only after reserving its slot,
                // and cannot credit the next sequence before seeing this VALID.
                noc_semaphore_wait_min(ready, sequence * receivers);
                const uint32_t x0 = get_arg_val<uint32_t>(7), y0 = get_arg_val<uint32_t>(8);
                const uint32_t x1 = get_arg_val<uint32_t>(9), y1 = get_arg_val<uint32_t>(10);
                noc_async_write_multicast(target, get_noc_multicast_addr(x0, y0, x1, y1, target),
                    dim_tiles * TILE_BYTES, receivers);
                // Send data before issuing VALID on the same NoC/VC. Flush also
                // protects the previous VALID source word before its reuse.
                noc_async_writes_flushed();
                *valid = sequence;
                noc_semaphore_set_multicast(valid_addr,
                    get_noc_multicast_addr(x0, y0, x1, y1, valid_addr), receivers);
            } else {
                const uint32_t sx = get_arg_val<uint32_t>(5), sy = get_arg_val<uint32_t>(6);
                noc_semaphore_inc(get_noc_addr(sx, sy, ready_addr), 1);
                noc_semaphore_wait_min(valid, sequence);
            }
        }
        key.push_back(dim_tiles);
    }
    if constexpr (multicast) {
        // All final credits have arrived and no following sequence is possible.
        // A final barrier protects the VALID source before replay cleanup.
        if (sender) {
            noc_async_write_barrier();
            noc_semaphore_set(ready, 0);
        }
        noc_semaphore_set(valid, 0);
    }
}

void kernel_main() {
    constexpr auto length_args = TensorAccessorArgs<0, 0>();
    constexpr auto q_args =
        TensorAccessorArgs<length_args.next_compile_time_args_offset(), length_args.next_common_runtime_args_offset()>();
    constexpr auto weight_args =
        TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto key_args =
        TensorAccessorArgs<weight_args.next_compile_time_args_offset(), weight_args.next_common_runtime_args_offset()>();
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t q_rows = get_named_compile_time_arg_val("q_rows");
    constexpr uint32_t dim_tiles = get_named_compile_time_arg_val("dim_tiles");
    constexpr uint32_t rows = get_named_compile_time_arg_val("total_queries");
    constexpr uint32_t qgroup_cores = get_named_compile_time_arg_val("qgroup_cores");
    constexpr uint32_t multicast_cores = get_named_compile_time_arg_val("multicast_cores");
    constexpr uint32_t TILE_BYTES = 2048, INACTIVE_ROW = 0xFFFFFFFF;
    const auto keys = TensorAccessor(key_args, get_arg_val<uint32_t>(0));
    DataflowBuffer word(5), query(0), head(1), control(6);
    word.reserve_back(1);
    const uint32_t stage = (word.get_write_ptr() + 63) & ~uint32_t(63);
    for (uint32_t row = 0; row < rows; ++row) {
        const auto length = TensorAccessor(length_args, get_arg_val<uint32_t>(14 + row * 3));
        noc_async_read(length.get_noc_addr(0), stage + row * 64, 64);
    }
    noc_async_read_barrier();
    uint32_t lengths[32], max_length = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        lengths[row] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + row * 64);
        max_length = lengths[row] > max_length ? lengths[row] : max_length;
    }
    const bool multicast = max_length > get_named_compile_time_arg_val("cutoff");
    const uint32_t index = get_arg_val<uint32_t>(multicast ? 3 : 1);
    const uint32_t row = get_arg_val<uint32_t>(multicast ? 4 : 2);
    const bool active = row != INACTIVE_ROW;
    const uint32_t length = active ? (multicast ? max_length : lengths[row]) : 0;
    const uint32_t live_limit = (length + 31) / 32;
    const uint32_t limit = live_limit < bands ? live_limit : bands;
    const uint32_t stride = multicast ? multicast_cores : qgroup_cores;
    control.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control.get_write_ptr()) =
        active && limit > index ? (limit - index + stride - 1) / stride : 0;
    control.push_back(1);
    query.reserve_back(q_rows * dim_tiles);
    head.reserve_back(q_rows);
    if (active) {
        const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(12 + row * 3));
        const auto weight = TensorAccessor(weight_args, get_arg_val<uint32_t>(13 + row * 3));
        for (uint32_t tile = 0; tile < q_rows * dim_tiles; ++tile) {
            noc_async_read(q.get_noc_addr(tile), query.get_write_ptr() + tile * TILE_BYTES, TILE_BYTES);
        }
        for (uint32_t tile = 0; tile < q_rows; ++tile) {
            noc_async_read(weight.get_noc_addr(tile), head.get_write_ptr() + tile * TILE_BYTES, TILE_BYTES);
        }
        noc_async_read_barrier();
    }
    // Zero-count compute still waits for Q/head. Inactive workers never use their
    // contents, so reserve/push completes that protocol without dummy DRAM reads.
    query.push_back(q_rows * dim_tiles);
    head.push_back(q_rows);
    if (!active) { return; }
    if (multicast) { stream_keys<multicast_cores, true>(keys, index, limit); }
    else { stream_keys<qgroup_cores, false>(keys, index, limit); }
}
