// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0, 0>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset(), xa.next_common_runtime_args_offset()>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0));
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(1));
    const uint32_t lane = get_arg_val<uint32_t>(2);
    DataflowBuffer xb(0), wb(1), scratch(7);
    scratch.reserve_back(1);
    const uint32_t sp = scratch.get_write_ptr();
    xb.reserve_back(20);
    wb.reserve_back(20);
    const uint32_t xp = xb.get_write_ptr(), wp = wb.get_write_ptr();
    // DRAM reads require 64-byte alignment. Stage two adjacent copy rows
    // per face, then select the requested 32-byte BF16 row locally.
    for (uint32_t t = 0; t < 20; ++t) {
        const uint32_t kt = lane * 20 + t;
        const uint32_t copy = kt / 160, tile = kt % 160;
        noc_async_read(x.get_noc_addr(tile) + (copy / 2) * 64, sp + t * 128, 64);
        noc_async_read(x.get_noc_addr(tile) + (copy / 2) * 64 + 512, sp + t * 128 + 64, 64);
        noc_async_read(w.get_noc_addr(kt), wp + t * 4096, 4096);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < 20; ++t) {
        const uint32_t copy = (lane * 20 + t) / 160;
        volatile tt_l1_ptr uint16_t* src =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp + t * 128 + (copy & 1) * 32);
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xp + t * 4096);
        volatile tt_l1_ptr uint32_t* weights = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp + t * 4096);
        // TILE x has four live rows. The transposed matrix's K features are rows, so
        // column zero holds each BF16 value and compute broadcasts it across the tile.
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t bits = static_cast<uint32_t>(src[r + (r >= 16 ? 16 : 0)]) << 16;
            const uint32_t row = (r / 16) * 512 + (r % 16) * 16;
            // The public matrix has only 24 columns. Its first padded
            // column carries x, so that the same product/reduce computes x².
            weights[row + 256 + 8] = bits;
            dst[row] = bits;
        }
    }
    xb.push_back(20);
    wb.push_back(20);
    dataflow_kernel_lib::prepare_reduce_scaler<6, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_COL>(1.0f);
}
