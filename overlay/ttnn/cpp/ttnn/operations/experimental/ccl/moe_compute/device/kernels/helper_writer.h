// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "moe_ring_common.h"

// Local pair transport only. The parent owns ring traffic, final rows, zero fill and feed credits.
inline void run_helper_writer() {
    constexpr uint32_t Ht = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t Nt = get_named_compile_time_arg_val("intermediate_tiles");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t chunk_halves = get_named_compile_time_arg_val("chunk_halves");
    constexpr uint32_t tokens_per_chunk = get_named_compile_time_arg_val("tokens_per_chunk");
    constexpr uint32_t tail = 12 + get_named_compile_time_arg_val("num_banks") + 2;
    using Cfg = moe_ring::MoeRingConfig<Ht, Nt, num_cores, false>;
    static_assert(Ht == 160 && Nt == 72 && num_cores == 8 && chunk_halves == 3);
    static_assert(get_named_compile_time_arg_val("helper_protocol_abi") == moe_ring::helper::ABI);
    ASSERT(get_arg_val<uint32_t>(tail + moe_ring::helper::revision) == moe_ring::helper::ABI);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    const uint32_t parent_x = get_arg_val<uint32_t>(tail + moe_ring::helper::peer_x);
    const uint32_t parent_y = get_arg_val<uint32_t>(tail + moe_ring::helper::peer_y);
    const uint32_t parent_in2 = get_arg_val<uint32_t>(tail + moe_ring::helper::peer_in2_base);
    const uint32_t parent_output = get_arg_val<uint32_t>(tail + moe_ring::helper::peer_output_base);
    const uint32_t w01_sem = get_arg_val<uint32_t>(tail + moe_ring::helper::w01_done_sem);
    const uint32_t ready_sem = get_arg_val<uint32_t>(tail + moe_ring::helper::shard_ready_sem);
    const uint32_t output_sem = get_arg_val<uint32_t>(tail + moe_ring::helper::output_done_sem);
    const uint32_t free_sem = get_arg_val<uint32_t>(tail + moe_ring::helper::pair_slot_free_sem);
    constexpr uint32_t metadata_sem = get_named_compile_time_arg_val("metadata_ready_semaphore_id");
    constexpr uint32_t chunk_sem = get_named_compile_time_arg_val("matmul_chunk_ready_semaphore_id");
    CircularBuffer counts(get_named_compile_time_arg_val("per_expert_total_tokens_cb_id"));
    CircularBuffer metadata(tt::CBIndex::c_7);
    CircularBuffer w01_ready(tt::CBIndex::c_4);
    CircularBuffer in2(tt::CBIndex::c_6);
    CircularBuffer output(tt::CBIndex::c_1);
    CircularBuffer in2_ready(get_named_compile_time_arg_val("helper_in2_ready_cb_id"));
    Semaphore<> metadata_ready(metadata_sem), shard_ready(ready_sem), pair_free(free_sem);
    Noc noc1(1);
    metadata_ready.wait_min(1);
    const uint32_t counts_addr = counts.get_read_ptr();
    metadata.reserve_back(3);
    auto* md = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(metadata.get_write_ptr());
    md[0] = counts_addr;
    md[1] = get_semaphore(chunk_sem);
    md[2] = get_semaphore(free_sem);
    metadata.push_back(3);
    auto* num_tokens = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_addr);
    constexpr uint32_t tile_bytes = get_tile_size(tt::CBIndex::c_6);
    constexpr uint32_t output_tile_bytes = get_tile_size(tt::CBIndex::c_1);
    constexpr uint32_t shard_bytes = Cfg::in2_tiles_per_step * tile_bytes;
    constexpr uint32_t parity_bytes = num_cores * shard_bytes;
    constexpr uint32_t row_stride = Cfg::w2_tiles_per_expert_w * 32 * 2;
    const uint32_t in2_base = in2.get_write_ptr();
    struct Pending {
        bool valid = false;
        uint32_t ordinal = 0;
        uint32_t rows = 0;
    } pending;
    auto parent_addr = [&](uint32_t address) { return get_noc_addr(parent_x, parent_y, address, 1); };
    auto finish = [&](const Pending& p) {
        output.wait_front(Ht);
        const uint32_t src = output.get_read_ptr();
        const uint32_t dst = parent_output + (p.ordinal % chunk_halves) * Ht * output_tile_bytes;
        // Pack-untilize retains the original full 20-tile row; only columns 12..19 belong to us.
        for (uint32_t row = 0; row < p.rows; ++row) {
            noc_async_write(src + row * row_stride + 12 * 64,
                            parent_addr(dst + row * row_stride + 12 * 64), 8 * 64, 1);
        }
        noc1.async_write_barrier();  // destination ACKs precede parent completion
        output.pop_front(Ht);
        MOE_STUDY_DELAY(H_BEFORE_OUTPUT_SIGNAL);
        noc_semaphore_inc</*posted=*/false>(parent_addr(get_semaphore(output_sem)), 1, 1, vc);
    };
    uint32_t ordinal = 0;
    for (uint32_t expert = 0; expert < num_experts; ++expert) {
        const uint32_t tokens = num_tokens[expert];
        for (uint32_t start = 0; start < tokens; start += tokens_per_chunk, ++ordinal) {
            if (ordinal >= 2) pair_free.wait_min(ordinal - 1);
            w01_ready.wait_front(1);
            const uint32_t parity = (ordinal & 1u) * parity_bytes;
            // Exactly five tiles, at the original local column offsets; no clearing of the other member's columns.
            noc_async_write(in2_base + parity + 4 * tile_bytes,
                            parent_addr(parent_in2 + parity + 4 * tile_bytes), 5 * tile_bytes, 1);
            noc1.async_write_barrier();
            w01_ready.pop_front(1);
            MOE_STUDY_DELAY(H_BEFORE_W01_SIGNAL);
            noc_semaphore_inc</*posted=*/false>(parent_addr(get_semaphore(w01_sem)), 1, 1, vc);
            for (uint32_t step = 0; step < num_cores; ++step) {
                shard_ready.wait_min(num_cores * ordinal + step + 1);
                MOE_STUDY_DELAY(H_DURING_PULL);
                // Pull into the same parent-relative ring walk: parent, parent-1, ... parent-7.
                noc_async_read(parent_addr(parent_in2 + parity + step * shard_bytes),
                               in2_base + parity + step * shard_bytes, shard_bytes, 1);
                noc_async_read_barrier(1);
            }
            in2_ready.reserve_back(1);
            in2_ready.push_back(1);
            // One-chunk lookahead: publish W01(c+1) and its pulls BEFORE waiting for W2(c).
            if (pending.valid) finish(pending);
            pending = Pending{true, ordinal, std::min(tokens_per_chunk, tokens - start)};
        }
    }
    if (pending.valid) finish(pending);
    // No writes, reads or atomic ACK can escape this launch into newly initialised counters.
    noc1.async_full_barrier();
}
