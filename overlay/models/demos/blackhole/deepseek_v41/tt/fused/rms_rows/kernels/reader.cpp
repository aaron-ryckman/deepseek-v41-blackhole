// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("Wt");
constexpr uint32_t OFFSET = get_named_compile_time_arg_val("column_tile");
void kernel_main() {
    const uint32_t address = get_arg_val<uint32_t>(0), gamma_address = get_arg_val<uint32_t>(1);
    constexpr auto input_args = TensorAccessorArgs<0, 0>();
    constexpr auto gamma_args = TensorAccessorArgs<input_args.next_compile_time_args_offset(), input_args.next_common_runtime_args_offset()>();
    const auto input = TensorAccessor(input_args, address);
    const auto weight = TensorAccessor(gamma_args, gamma_address);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<2, ckernel::PoolType::SUM,
        ckernel::ReduceDim::REDUCE_ROW, dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    DataflowBuffer eps(3);
    generate_bcast_col_scalar(eps, get_arg_val<uint32_t>(2));
    DataflowBuffer source(0), gamma(8);
    // Native input and gamma are staged in full blocks of four tiles.
    for (uint32_t tile = 0; tile < WIDTH; tile += 4) {
        source.reserve_back(4);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_read(input.get_noc_addr(OFFSET + tile + i), source.get_write_ptr() + i * 2048, 2048);
        }
        noc_async_read_barrier();
        source.push_back(4);
    }
    for (uint32_t tile = 0; tile < WIDTH; tile += 4) {
        gamma.reserve_back(4);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_read(weight.get_noc_addr(tile + i), gamma.get_write_ptr() + i * 2048, 2048);
        }
        noc_async_read_barrier();
        gamma.push_back(4);
    }
}
