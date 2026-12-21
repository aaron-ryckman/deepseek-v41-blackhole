// SPDX-License-Identifier: Apache-2.0
// Each lane sends its partial row to lane 0's mailbox page for this row. Lane 0 folds the 32 lanes through compute,
// normalizes, and builds one output tile with a row per input row.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0, 0>();
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1);
    const uint32_t mx = get_arg_val<uint32_t>(2), my = get_arg_val<uint32_t>(3);
    union {
        uint32_t u;
        float f;
    } eps{get_arg_val<uint32_t>(4)};
    DataflowBuffer dot(4), mailbox(8), global(9), send_page(10), out_page(11);
    mailbox.reserve_back(ROWS);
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
    for (uint32_t row = 0; row < ROWS; ++row) {
        dot.wait_front(1);
        volatile tt_l1_ptr float* d = reinterpret_cast<volatile tt_l1_ptr float*>(dot.get_read_ptr());
        for (uint32_t c = 0; c < 24; ++c) {
            send[c] = d[(c / 16) * 256 + c % 16];
        }
        send[24] = d[256 + 8];
        const uint32_t page = mp + row * 4096;
        if (lane != 0) {
            const uint32_t row_offset = ((lane / 16) * 512 + (lane % 16) * 16) * 4;
            const uint32_t from = send_page.get_write_ptr();
            noc_async_write(from, get_noc_addr(mx, my, page + row_offset), 64);
            noc_async_write(from + 64, get_noc_addr(mx, my, page + row_offset + 1024), 36);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(0)), 1);
        } else {
            volatile tt_l1_ptr float* recv = reinterpret_cast<volatile tt_l1_ptr float*>(page);
            for (uint32_t c = 0; c < 25; ++c) {
                recv[(c / 16) * 256 + c % 16] = send[c];
            }
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
            noc_semaphore_wait_min(ready, 31 * (row + 1));
            mailbox.push_back(1);
            global.wait_front(1);
            volatile tt_l1_ptr float* sums = reinterpret_cast<volatile tt_l1_ptr float*>(global.get_read_ptr());
            const float mean = sums[256 + 8] / 20480.0f + eps.f;
            union {
                float f;
                uint32_t u;
            } inv{mean};
            inv.u = 0x5f375a86u - (inv.u >> 1);
            for (uint32_t i = 0; i < 5; ++i) {
                inv.f *= 1.5f - 0.5f * mean * inv.f * inv.f;
            }
            for (uint32_t c = 0; c < 24; ++c) {
                output[(row / 16) * 512 + (c / 16) * 256 + (row % 16) * 16 + c % 16] =
                    sums[(c / 16) * 256 + c % 16] * inv.f;
            }
            global.pop_front(1);
        }
        dot.pop_front(1);
    }
    if (lane == 0) {
        noc_async_write(out_page.get_write_ptr(), out.get_noc_addr(0), 4096);
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_set(ready, 0);
    }
}
