// SPDX-License-Identifier: Apache-2.0
// Feeds the two tail tiles of one tile row and the 2x2 tiles of the rotation matrix to compute.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<0, 0>();
    constexpr auto rotation_args =
        TensorAccessorArgs<input_args.next_compile_time_args_offset(), input_args.next_common_runtime_args_offset()>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto rotation = TensorAccessor(rotation_args, get_arg_val<uint32_t>(1));
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr uint32_t TILE_BYTES = 2048;
    DataflowBuffer tail(0);
    DataflowBuffer matrix(1);
    tail.reserve_back(2);
    matrix.reserve_back(4);
    const uint32_t tail_l1 = tail.get_write_ptr();
    const uint32_t matrix_l1 = matrix.get_write_ptr();
    noc_async_read(input.get_noc_addr(width - 2), tail_l1, TILE_BYTES);
    noc_async_read(input.get_noc_addr(width - 1), tail_l1 + TILE_BYTES, TILE_BYTES);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read(rotation.get_noc_addr(t), matrix_l1 + t * TILE_BYTES, TILE_BYTES);
    }
    noc_async_read_barrier();
    matrix.push_back(4);
    tail.push_back(2);
}
