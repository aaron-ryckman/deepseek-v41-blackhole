// SPDX-License-Identifier: Apache-2.0
// Constants remain resident in CB4. CB0 streams one partial per split-K lane.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t BANDS = get_named_compile_time_arg_val("bands");
constexpr uint32_t LANES = get_named_compile_time_arg_val("lanes");

void kernel_main() {
    constexpr auto pargs = TensorAccessorArgs<0, 0>();
    constexpr auto sargs =
        TensorAccessorArgs<pargs.next_compile_time_args_offset(), pargs.next_common_runtime_args_offset()>();
    constexpr auto bargs =
        TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    const auto partial = TensorAccessor(pargs, get_arg_val<uint32_t>(0));
    const auto scale = TensorAccessor(sargs, get_arg_val<uint32_t>(1));
    const auto base = TensorAccessor(bargs, get_arg_val<uint32_t>(2));
    const uint32_t band = get_arg_val<uint32_t>(3);
    DataflowBuffer stage(0), consts(4);
    consts.reserve_back(1);
    const uint32_t cp = consts.get_write_ptr();
    noc_async_read(scale.get_noc_addr(0), cp, 128);
    noc_async_read(base.get_noc_addr(0), cp + 128, 128);
    noc_async_read_barrier();
    consts.push_back(1);
    for (uint32_t lane = 0; lane < LANES; ++lane) {
        stage.reserve_back(1);
        noc_async_read(partial.get_noc_addr(lane * BANDS + band), stage.get_write_ptr(), 4096);
        noc_async_read_barrier();
        stage.push_back(1);
    }
}
