// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("Wt");
void kernel_main() {
    const uint32_t address = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), last = get_arg_val<uint32_t>(2);
    constexpr auto output_args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(output_args, address);
    DataflowBuffer result(1);
    for (uint32_t tile = 0; tile < WIDTH; tile += 4) {
        result.wait_front(4);
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t source = result.get_read_ptr() + i * 2048;
            if (first == 0 && last == 32) {
                noc_async_write(source, output.get_noc_addr(tile + i), 2048);
            } else {
                // Each BF16 face row is 32 bytes; no read/modify/write and no overlapping writers.
                for (uint32_t row = first; row < last; ++row) {
                    const uint32_t left = (row / 16) * 1024 + (row % 16) * 32;
                    for (uint32_t side = 0; side < 2; ++side) {
                        const uint32_t offset = left + side * 512;
                        noc_async_write(source + offset, output.get_noc_addr(tile + i, offset), 32);
                    }
                }
            }
        }
        noc_async_write_barrier();
        result.pop_front(4);
    }
}
