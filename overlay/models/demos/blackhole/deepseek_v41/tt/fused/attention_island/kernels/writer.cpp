// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto output = TensorAccessor(a0, get_arg_val<uint32_t>(2));
    DataflowBuffer result(16);
    for (uint32_t unit = start; unit < start + count; ++unit) {
        result.wait_front(1);
        noc_async_write(result.get_read_ptr(), output.get_noc_addr(unit), 4096);
        noc_async_write_barrier();
        result.pop_front(1);
    }
}
