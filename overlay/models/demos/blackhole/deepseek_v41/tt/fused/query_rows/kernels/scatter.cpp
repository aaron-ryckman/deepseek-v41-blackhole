// SPDX-License-Identifier: Apache-2.0
// Each band of a [1,R,H,D] BF16 tile tensor is one contiguous run of tiles. Copy that run into
// the row's own [1,1,H,D] page. A batch slice is whole tiles, so this is the bytes ttnn.copy moves.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0, 0>();
    constexpr auto out_args =
        TensorAccessorArgs<in_args.next_compile_time_args_offset(), in_args.next_common_runtime_args_offset()>();
    const uint32_t source_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    const uint32_t tiles_per_row = get_arg_val<uint32_t>(2);
    const auto source = TensorAccessor(in_args, source_addr);
    Noc noc;
    DataflowBuffer band(0);
    band.reserve_back(1);
    const uint32_t out = band.get_write_ptr();
    for (uint32_t row = 0; row < n_rows; ++row) {
        const auto dest = TensorAccessor(out_args, get_arg_val<uint32_t>(3 + row));
        for (uint32_t tile = 0; tile < tiles_per_row; ++tile) {
            noc.async_read(
                source, CoreLocalMem<uint32_t>(out), TILE_BYTES, {.page_id = row * tiles_per_row + tile}, {});
            noc.async_read_barrier();
            noc.async_write(band, dest, TILE_BYTES, {.offset_bytes = 0}, {.page_id = tile});
            noc.async_write_barrier();
        }
    }
}
