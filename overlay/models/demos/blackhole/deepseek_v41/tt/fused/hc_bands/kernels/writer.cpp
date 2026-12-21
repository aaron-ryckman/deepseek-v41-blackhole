// SPDX-License-Identifier: Apache-2.0
// Writes each output tile of each hidden tile. Output O of band B is the page block (O * BANDS + B) * WIDTH.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t OUTPUTS = get_named_compile_time_arg_val("outputs");

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(2));
    DataflowBuffer result(2);
    for (uint32_t band = 0; band < BANDS; ++band) {
        for (uint32_t tile = first; tile < first + count; ++tile) {
            result.wait_front(OUTPUTS);
            const uint32_t ptr = result.get_read_ptr();
            for (uint32_t index = 0; index < OUTPUTS; ++index) {
                noc_async_write(ptr + index * 2048, output.get_noc_addr((index * BANDS + band) * WIDTH + tile), 2048);
            }
            noc_async_write_barrier();
            result.pop_front(OUTPUTS);
        }
    }
}
