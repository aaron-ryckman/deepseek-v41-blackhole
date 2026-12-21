// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto output_args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(0));
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    constexpr uint32_t BYTES = 2048;
    DataflowBuffer out(2);
    for (uint32_t t = start; t < start + count; ++t) {
        out.wait_front(1);
        noc_async_write(out.get_read_ptr(), output.get_noc_addr(t), BYTES);
        noc_async_write_barrier();
        out.pop_front(1);
    }
}
