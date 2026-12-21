// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto logits_args = TensorAccessorArgs<0, 0>();
    constexpr auto bias_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset(),
                                                  logits_args.next_common_runtime_args_offset()>();
    const auto logits = TensorAccessor(logits_args, get_arg_val<uint32_t>(0));
    const auto bias = TensorAccessor(bias_args, get_arg_val<uint32_t>(1));
    const uint32_t row = get_arg_val<uint32_t>(2);
    const uint32_t lane = get_arg_val<uint32_t>(3);
    constexpr uint32_t experts = get_named_compile_time_arg_val("experts_per_lane");
    DataflowBuffer input(get_named_compile_time_arg_val("cb_in"));
    DataflowBuffer biases(get_named_compile_time_arg_val("cb_bias"));
    input.reserve_back(1);
    biases.reserve_back(1);
    const uint32_t ip = input.get_write_ptr();
    const uint32_t bp = biases.get_write_ptr();
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ip);
    for (uint32_t i = experts; i < 1024; ++i) {
        in[i] = 0;
    }
    // A tile's 32-column row is two aligned 64-byte face rows.
    const uint32_t row_offset = ((row / 16) * 512 + (row % 16) * 16) * 4;
    for (uint32_t w = 0; w < experts / 32; ++w) {
        const uint64_t src = logits.get_noc_addr(lane * (experts / 32) + w);
        const uint64_t bs = bias.get_noc_addr(lane * (experts / 32) + w);
        noc_async_read(src + row_offset, ip + w * 128, 64);
        noc_async_read(src + row_offset + 1024, ip + w * 128 + 64, 64);
        noc_async_read(bs, bp + w * 128, 64);
        noc_async_read(bs + 1024, bp + w * 128 + 64, 64);
    }
    noc_async_read_barrier();
    biases.push_back(1);
    input.push_back(1);
}
