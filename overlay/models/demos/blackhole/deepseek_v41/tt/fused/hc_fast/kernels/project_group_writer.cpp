// SPDX-License-Identifier: Apache-2.0
// Each lane sends a row's 24 outputs and its energy to lane 0's two mailbox pages. Lane 0 sums and normalizes in compute,
// then builds one output tile with a row per input row.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"

#if defined(HC_PROJECT_ZONES)
#include "tools/profiler/kernel_profiler.hpp"
#define HC_ZONE(name) DeviceZoneScopedN(name)
#else
#define HC_ZONE(name)
#endif
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t GLOBAL_ROWS = get_named_compile_time_arg_val("global_rows");
static_assert(GLOBAL_ROWS <= 16, "Grouped output spans require all live rows in the top faces");
constexpr uint32_t row_word(uint32_t row, uint32_t column) {
    return (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15);
}

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0, 0>();
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1);
    const uint32_t mx = get_arg_val<uint32_t>(2), my = get_arg_val<uint32_t>(3);
    const uint32_t row_count = get_arg_val<uint32_t>(4);
    const uint32_t first_row = get_arg_val<uint32_t>(5);
    DataflowBuffer dot(4), mailbox(8), global(9), send_page(10), out_page(11);
    mailbox.reserve_back(2 * ROWS);
    send_page.reserve_back(1);
    out_page.reserve_back(1);
    const uint32_t mp = mailbox.get_write_ptr();
    volatile tt_l1_ptr float* send = reinterpret_cast<volatile tt_l1_ptr float*>(send_page.get_write_ptr());
    volatile tt_l1_ptr float* output = reinterpret_cast<volatile tt_l1_ptr float*>(out_page.get_write_ptr());
    if (lane == 0) {
        for (uint32_t i = 0; i < 1024; ++i) {
            output[i] = 0.0f;
        }
    }
    constexpr uint32_t ENERGY_ROW = 2048 + 8 * 64;
    const uint32_t row_offset = ((lane / 16) * 512 + (lane % 16) * 16) * 4;
    for (uint32_t row = 0; row < row_count; ++row) {
        { HC_ZONE("HC_DOT_WAIT"); dot.wait_front(1); }
        const uint32_t dp = dot.get_read_ptr();
        volatile tt_l1_ptr float* d = reinterpret_cast<volatile tt_l1_ptr float*>(dp);
        for (uint32_t c = 0; c < 24; ++c) {
            send[c] = d[row_word(c, 0)];
        }
        const uint32_t page = mp + row * 8192;
        if (lane != 0) {
            // A lane may send row r only after lane 0 has folded row r-1. Without this a fast lane's increment for
            // row r+1 can count toward row r while a slow lane's row r data is still missing, and lane 0 folds stale
            // mailbox rows.
            if (row > 0) {
                HC_ZONE("HC_ACK_WAIT");
                const uint64_t consumed = get_noc_addr(mx, my, get_semaphore(1));
                volatile tt_l1_ptr uint32_t* seen = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_page.get_write_ptr() + 112);
                do {
                    noc_async_read(consumed, send_page.get_write_ptr() + 112, 4);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                } while (*seen < row);
            }
            const uint32_t from = send_page.get_write_ptr();
            noc_async_write(from, get_noc_addr(mx, my, page + row_offset), 64);
            noc_async_write(from + 64, get_noc_addr(mx, my, page + row_offset + 1024), 32);
            noc_async_write(dp + ENERGY_ROW, get_noc_addr(mx, my, page + 4096 + row_offset), 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(0)), 1);
        } else {
            volatile tt_l1_ptr float* recv = reinterpret_cast<volatile tt_l1_ptr float*>(page);
            for (uint32_t c = 0; c < 24; ++c) {
                recv[(c / 16) * 256 + c % 16] = send[c];
            }
            noc_async_write(dp + ENERGY_ROW, get_noc_addr(my_x[noc_index], my_y[noc_index], page + 4096), 64);
            noc_async_write_barrier();
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
            { HC_ZONE("HC_READY_WAIT"); noc_semaphore_wait_min(ready, 31 * (row + 1)); }
            mailbox.push_back(2);
            global.wait_front(1);
            volatile tt_l1_ptr float* sums = reinterpret_cast<volatile tt_l1_ptr float*>(global.get_read_ptr());
            for (uint32_t c = 0; c < 24; ++c) {
                output[row_word(first_row + row, c)] = sums[(c / 16) * 256 + c % 16];
            }
            global.pop_front(1);
            // Row ``row`` is folded: lanes may send the next one.
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)) = row + 1;
        }
        dot.pop_front(1);
    }
    if (lane == 0) {
        // Each group owns disjoint whole face rows. No group writes another group's live rows.
        const uint32_t from = out_page.get_write_ptr();
        const uint64_t to = out.get_noc_addr(0);
        const uint32_t offset = first_row * 64;
        noc_async_write(from + offset, to + offset, row_count * 64);
        noc_async_write(from + 1024 + offset, to + 1024 + offset, row_count * 64);
        if (first_row == 0) {
            // Preserve all physical padding too, with no overlap with any live row's owner.
            constexpr uint32_t padding_offset = GLOBAL_ROWS * 64;
            constexpr uint32_t padding_bytes = (16 - GLOBAL_ROWS) * 64;
            if constexpr (padding_bytes > 0) {
                noc_async_write(from + padding_offset, to + padding_offset, padding_bytes);
                noc_async_write(from + 1024 + padding_offset, to + 1024 + padding_offset, padding_bytes);
            }
            noc_async_write(from + 2048, to + 2048, 2048);
        }
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_set(ready, 0);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)) = 0;
    }
}
