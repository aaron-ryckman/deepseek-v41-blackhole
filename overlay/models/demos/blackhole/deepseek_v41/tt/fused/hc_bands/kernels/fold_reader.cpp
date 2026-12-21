// SPDX-License-Identifier: Apache-2.0
// One band's partial tile from every lane, one at a time.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t LANES = get_named_compile_time_arg_val("lanes");

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto partial = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t band = get_arg_val<uint32_t>(1);
    DataflowBuffer stage(0);
    for (uint32_t lane = 0; lane < LANES; ++lane) {
        stage.reserve_back(1);
        noc_async_read(partial.get_noc_addr(lane * BANDS + band), stage.get_write_ptr(), 4096);
        noc_async_read_barrier();
        stage.push_back(1);
    }
}
