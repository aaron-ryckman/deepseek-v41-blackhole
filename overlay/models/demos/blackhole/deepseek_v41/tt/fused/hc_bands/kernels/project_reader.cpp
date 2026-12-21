// SPDX-License-Identifier: Apache-2.0
// Lane L owns K tiles L*20 onward. Its weight tiles load once. Each band then brings the stream tiles that hold those
// K values: K tile 160*S+T is hidden tile T of stream S, so a band's tile already has one token per row.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");

void kernel_main() {
    constexpr auto streams_args = TensorAccessorArgs<0, 0>();
    constexpr auto weight_args = TensorAccessorArgs<
        streams_args.next_compile_time_args_offset(),
        streams_args.next_common_runtime_args_offset()>();
    const auto streams = TensorAccessor(streams_args, get_arg_val<uint32_t>(0));
    const auto weights = TensorAccessor(weight_args, get_arg_val<uint32_t>(1));
    const uint32_t lane = get_arg_val<uint32_t>(2);
    DataflowBuffer stage(0), weight(1);
    weight.reserve_back(20);
    const uint32_t weight_l1 = weight.get_write_ptr();
    for (uint32_t t = 0; t < 20; ++t) {
        noc_async_read(weights.get_noc_addr(lane * 20 + t), weight_l1 + t * 4096, 4096);
    }
    noc_async_read_barrier();
    weight.push_back(20);
    dataflow_kernel_lib::prepare_reduce_scaler<6, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    for (uint32_t band = 0; band < BANDS; ++band) {
        stage.reserve_back(20);
        const uint32_t ptr = stage.get_write_ptr();
        for (uint32_t t = 0; t < 20; ++t) {
            const uint32_t kt = lane * 20 + t;
            const uint32_t stream = kt / WIDTH, tile = kt % WIDTH;
            noc_async_read(streams.get_noc_addr((stream * BANDS + band) * WIDTH + tile), ptr + t * 2048, 2048);
        }
        noc_async_read_barrier();
        stage.push_back(20);
    }
}
