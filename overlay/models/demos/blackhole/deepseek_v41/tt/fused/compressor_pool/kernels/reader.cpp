// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr auto ka = TensorAccessorArgs<0, 0>();
    constexpr auto ga = TensorAccessorArgs<ka.next_compile_time_args_offset(), ka.next_common_runtime_args_offset()>();
    constexpr auto lka = TensorAccessorArgs<ga.next_compile_time_args_offset(), ga.next_common_runtime_args_offset()>();
    constexpr auto lga = TensorAccessorArgs<lka.next_compile_time_args_offset(), lka.next_common_runtime_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<lga.next_compile_time_args_offset(), lga.next_common_runtime_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset(), ca.next_common_runtime_args_offset()>();
    const auto kv = TensorAccessor(ka, get_arg_val<uint32_t>(0));
    const auto gate = TensorAccessor(ga, get_arg_val<uint32_t>(1));
    const auto last_kv = TensorAccessor(lka, get_arg_val<uint32_t>(2));
    const auto last_gate = TensorAccessor(lga, get_arg_val<uint32_t>(3));
    const auto carry = TensorAccessor(ca, get_arg_val<uint32_t>(4));
    const auto shift = TensorAccessor(sa, get_arg_val<uint32_t>(5));
    const uint32_t first = get_arg_val<uint32_t>(6), count = get_arg_val<uint32_t>(7);
    Noc noc;
    DataflowBuffer c(0), s(1), lk(2), lg(3), kf(4), gf(5), k(6), g(7);
    c.reserve_back(1);
    s.reserve_back(1);
    noc.async_read(carry, CoreLocalMem<uint32_t>(c.get_write_ptr()), 4096, {.page_id = 0}, {});
    noc.async_read(shift, CoreLocalMem<uint32_t>(s.get_write_ptr()), 4096, {.page_id = 0}, {});
    noc.async_read_barrier();
    c.push_back(1);
    s.push_back(1);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        lk.reserve_back(1);
        lg.reserve_back(1);
        kf.reserve_back(1);
        gf.reserve_back(1);
        k.reserve_back(1);
        g.reserve_back(1);
        // Each column tile has one owner. Both old-state reads complete before
        // compute can publish any output that allows the writer to update it.
        noc.async_read(last_kv, CoreLocalMem<uint32_t>(lk.get_write_ptr()), 4096, {.page_id = tile}, {});
        noc.async_read(last_gate, CoreLocalMem<uint32_t>(lg.get_write_ptr()), 4096, {.page_id = tile}, {});
        noc.async_read(kv, CoreLocalMem<uint32_t>(k.get_write_ptr()), 4096, {.page_id = tile}, {});
        noc.async_read(gate, CoreLocalMem<uint32_t>(g.get_write_ptr()), 4096, {.page_id = tile}, {});
        noc.async_read_barrier();
        auto src_k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(k.get_write_ptr());
        auto src_g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g.get_write_ptr());
        auto dst_k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kf.get_write_ptr());
        auto dst_g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gf.get_write_ptr());
        for (uint32_t i = 0; i < 1024; ++i) {
            dst_k[i] = src_k[i];
            dst_g[i] = src_g[i];
        }
        lk.push_back(1);
        lg.push_back(1);
        kf.push_back(1);
        gf.push_back(1);
        k.push_back(1);
        g.push_back(1);
    }
}
