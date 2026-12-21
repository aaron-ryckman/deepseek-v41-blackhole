// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0, 0>();
    const uint32_t row = get_arg_val<uint32_t>(0), shard = get_arg_val<uint32_t>(1);
    const auto output = TensorAccessor(a0, get_arg_val<uint32_t>(2));
    DataflowBuffer result(4);
    result.wait_front(4);
    const uint32_t source = result.get_read_ptr();
    for (uint32_t n = 0; n < 4; ++n) {
        noc_async_write(source + n * 4096, output.get_noc_addr(row * 16 + shard * 4 + n), 4096);
    }
    noc_async_write_barrier();
    result.pop_front(4);
}
