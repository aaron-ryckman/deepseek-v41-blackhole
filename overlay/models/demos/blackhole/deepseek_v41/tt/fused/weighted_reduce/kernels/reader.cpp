// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    const uint32_t input_addr=get_arg_val<uint32_t>(0), weights_addr=get_arg_val<uint32_t>(1);
    const uint32_t start=get_arg_val<uint32_t>(2), count=get_arg_val<uint32_t>(3), rows=get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_rm=get_named_compile_time_arg_val("cb_rm"), cb_scores=get_named_compile_time_arg_val("cb_scores"), cb_route=get_named_compile_time_arg_val("cb_route");
    constexpr uint32_t cols=get_named_compile_time_arg_val("cols"), frag=cols*64;
    constexpr auto ia=TensorAccessorArgs<0,0>();
    constexpr auto wa=TensorAccessorArgs<ia.next_compile_time_args_offset(),ia.next_common_runtime_args_offset()>();
    const auto input=TensorAccessor(ia,input_addr);
    const auto weights=TensorAccessor(wa,weights_addr);
    Noc noc;
    DataflowBuffer rm(cb_rm), scores(cb_scores), route(cb_route);
    route.reserve_back(1);
    const uint32_t rb=route.get_write_ptr();
    for(uint32_t j=0;j<rows;++j) noc.async_read(weights,CoreLocalMem<uint32_t>(rb+j*64),12,{.page_id=j},{});
    noc.async_read_barrier();
    scores.reserve_back(6);
    auto sc=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scores.get_write_ptr());
    auto rw=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rb);
    for(uint32_t k=0;k<6;++k) for(uint32_t j=0;j<32;++j) {
        const uint32_t col0=j<16?j*16:512+(j-16)*16;
        sc[k*1024+col0]=j<rows?rw[j*32+k]:0;
    }
    scores.push_back(6);
    for(uint32_t u=start;u<start+count;++u) for(uint32_t k=0;k<6;++k) {
        rm.reserve_back(cols);
        const uint32_t base=rm.get_write_ptr();
        for(uint32_t j=0;j<32;++j) {
            if(j<rows) noc.async_read(input,CoreLocalMem<uint32_t>(base+j*frag),frag,{.page_id=k*rows+j,.offset_bytes=u*frag},{});
            else noc.async_write_zeros(CoreLocalMem<uint32_t>(base+j*frag),frag,{});
        }
        noc.async_read_barrier();
        if(rows<32) noc.write_zeros_l1_barrier();
        rm.push_back(cols);
    }
}
