// SPDX-License-Identifier: Apache-2.0
// Group zero reads each ordered weight shard once and publishes it to the same
// lane in two row groups. Compute and the consumed-ACK protocol are unchanged.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"
#if defined(HC_PROJECT_ZONES)
#include "tools/profiler/kernel_profiler.hpp"
#define HC_ZONE(name) DeviceZoneScopedN(name)
#else
#define HC_ZONE(name)
#endif
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t HIDDEN = 5, STREAMS = 4, PAGE = 2048, FP32_TILE = 4096;
static_assert(noc_index == 0, "Weight peers use physical NoC-zero coordinates");
void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0, 0>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset(), xa.next_common_runtime_args_offset()>();
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    const uint32_t row_count = get_arg_val<uint32_t>(3);
    const uint32_t first_row = get_arg_val<uint32_t>(4);
    const uint32_t group = get_arg_val<uint32_t>(5);
    DataflowBuffer xb(0), wb(1);
    wb.reserve_back(HIDDEN * STREAMS);
    const uint32_t wp = wb.get_write_ptr();
    if (group == 0) {
        {
            HC_ZONE("HC_WEIGHT_READ");
            for (uint32_t t = 0; t < HIDDEN; ++t) {
                for (uint32_t s = 0; s < STREAMS; ++s) {
                    noc_async_read(w.get_noc_addr(s * WIDTH + lane * HIDDEN + t),
                                   wp + (t * STREAMS + s) * FP32_TILE, FP32_TILE);
                }
            }
            noc_async_read_barrier();
        }
        {
            HC_ZONE("HC_WEIGHT_PUBLISH");
            // CB1 has identical backing addresses and capacities on all cores.
            // Followers own this region exclusively and publish it only after
            // semaphore two says the complete payload is locally available.
            for (uint32_t peer = 0; peer < 2; ++peer) {
                const uint32_t px = get_arg_val<uint32_t>(6 + 2 * peer);
                const uint32_t py = get_arg_val<uint32_t>(7 + 2 * peer);
                noc_async_write(wp, get_noc_addr(px, py, wp), HIDDEN * STREAMS * FP32_TILE);
            }
            noc_async_write_barrier();
            for (uint32_t peer = 0; peer < 2; ++peer) {
                const uint32_t px = get_arg_val<uint32_t>(6 + 2 * peer);
                const uint32_t py = get_arg_val<uint32_t>(7 + 2 * peer);
                noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(2)), 1);
            }
            noc_async_atomic_barrier();
        }
    } else {
        HC_ZONE("HC_WEIGHT_READY_WAIT");
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        noc_semaphore_wait_min(ready, 1);
        // Each follower clears its only weight-ready notification before this
        // invocation can complete. There is no cross-invocation residency.
        noc_semaphore_set(ready, 0);
    }
    wb.push_back(HIDDEN * STREAMS);
    for (uint32_t j = 0; j < row_count; ++j) {
        HC_ZONE("HC_INPUT_READ");
        { HC_ZONE("HC_INPUT_RESERVE"); xb.reserve_back(HIDDEN); }
        {
            HC_ZONE("HC_INPUT_TRANSFER");
            const uint32_t xp = xb.get_write_ptr();
            for (uint32_t t = 0; t < HIDDEN; ++t) {
                noc_async_read(x.get_noc_addr((first_row + j) * WIDTH + lane * HIDDEN + t), xp + t * PAGE, PAGE);
            }
            noc_async_read_barrier();
            xb.push_back(HIDDEN);
        }
    }
}
