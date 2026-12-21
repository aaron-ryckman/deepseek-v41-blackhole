// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0, 0>();
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1);
    const uint32_t mx = get_arg_val<uint32_t>(2), my = get_arg_val<uint32_t>(3);
    union {
        uint32_t u;
        float f;
    } eps{get_arg_val<uint32_t>(4)};
    DataflowBuffer dot(4), mailbox(8);
    dot.wait_front(1);
    mailbox.reserve_back(2);
    const uint32_t mp = mailbox.get_write_ptr();
    volatile tt_l1_ptr float* d = reinterpret_cast<volatile tt_l1_ptr float*>(dot.get_read_ptr());
    volatile tt_l1_ptr float* send = reinterpret_cast<volatile tt_l1_ptr float*>(mp + 4096);
    for (uint32_t c = 0; c < 24; ++c) {
        send[c] = d[(c / 16) * 256 + c % 16];
    }
    send[24] = d[256 + 8];
    if (lane != 0) {
        const uint32_t row_offset = ((lane / 16) * 512 + (lane % 16) * 16) * 4;
        noc_async_write(mp + 4096, get_noc_addr(mx, my, mp + row_offset), 64);
        noc_async_write(mp + 4096 + 64, get_noc_addr(mx, my, mp + row_offset + 1024), 36);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(0)), 1);
    } else {
        volatile tt_l1_ptr float* recv = reinterpret_cast<volatile tt_l1_ptr float*>(mp);
        for (uint32_t c = 0; c < 25; ++c) {
            recv[(c / 16) * 256 + c % 16] = send[c];
        }
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(ready, 31);
        noc_semaphore_set(ready, 0);
        mailbox.push_back(1);
        DataflowBuffer global(9);
        global.wait_front(1);
        volatile tt_l1_ptr float* sums = reinterpret_cast<volatile tt_l1_ptr float*>(global.get_read_ptr());
        const float square = sums[256 + 8];
        const float mean = square / 20480.0f + eps.f;
        union {
            float f;
            uint32_t u;
        } inv{mean};
        inv.u = 0x5f375a86u - (inv.u >> 1);
        for (uint32_t i = 0; i < 5; ++i) {
            inv.f *= 1.5f - 0.5f * mean * inv.f * inv.f;
        }
        // Reuse the mailbox after every peer has completed its write.
        for (uint32_t i = 0; i < 1024; ++i) {
            recv[i] = 0.0f;
        }
        for (uint32_t c = 0; c < 24; ++c) {
            recv[(c / 16) * 256 + c % 16] = sums[(c / 16) * 256 + c % 16] * inv.f;
        }
        noc_async_write(mp, out.get_noc_addr(0), 4096);
        noc_async_write_barrier();
        global.pop_front(1);
    }
    dot.pop_front(1);
}
