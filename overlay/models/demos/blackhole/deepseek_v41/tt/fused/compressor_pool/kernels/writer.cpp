// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0, 0>();
    constexpr auto ka = TensorAccessorArgs<oa.next_compile_time_args_offset(), oa.next_common_runtime_args_offset()>();
    constexpr auto ga = TensorAccessorArgs<ka.next_compile_time_args_offset(), ka.next_common_runtime_args_offset()>();
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(0));
    const auto last_kv = TensorAccessor(ka, get_arg_val<uint32_t>(1));
    const auto last_gate = TensorAccessor(ga, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3), count = get_arg_val<uint32_t>(4);
    Noc noc;
    DataflowBuffer k(10), g(11), pooled(12);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        k.wait_front(1);
        g.wait_front(1);
        pooled.wait_front(1);
        // Preserve every valid row, including speculative rows rejected later.
        noc.async_write(k, last_kv, 4096, {}, {.page_id = tile});
        noc.async_write(g, last_gate, 4096, {}, {.page_id = tile});
        noc.async_write(pooled, output, 4096, {}, {.page_id = tile});
        noc.async_write_barrier();
        k.pop_front(1);
        g.pop_front(1);
        pooled.pop_front(1);
    }
}
