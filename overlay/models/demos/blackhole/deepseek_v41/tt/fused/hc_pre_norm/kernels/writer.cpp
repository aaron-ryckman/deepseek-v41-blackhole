// SPDX-License-Identifier: Apache-2.0
// RMSNorm of the packed HC-pre tiles. Each core sums squares of its own columns per row.
// Lane 0 adds those partials, broadcasts rsqrt(sum / hidden + eps), and every core writes
// BF16 DRAM tiles: round-to-nearest-even(x * scale[row] * gamma[col]).
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t HIDDEN = get_named_compile_time_arg_val("hidden");
constexpr uint32_t EPS_BITS = get_named_compile_time_arg_val("eps");
constexpr uint32_t TILE = 2048;
constexpr uint32_t SLOT = 128;
constexpr uint32_t SCALE_AT = 14336;

FORCE_INLINE float bits_to_float(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } value;
    value.u = bits;
    return value.f;
}

FORCE_INLINE float bf16_to_float(uint16_t bits) { return bits_to_float(static_cast<uint32_t>(bits) << 16); }

FORCE_INLINE uint16_t float_to_bf16(float value) {
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = value;
    return static_cast<uint16_t>((bits.u + 0x7fffu + ((bits.u >> 16) & 1u)) >> 16);
}

FORCE_INLINE uint16_t tile_at(const volatile tt_l1_ptr uint16_t* tile, uint32_t row, uint32_t col) {
    const uint32_t face = ((row >> 4) << 1) + (col >> 4);
    return tile[face * 256u + (row & 15u) * 16u + (col & 15u)];
}

FORCE_INLINE void tile_put(volatile tt_l1_ptr uint16_t* tile, uint32_t row, uint32_t col, uint16_t value) {
    const uint32_t face = ((row >> 4) << 1) + (col >> 4);
    tile[face * 256u + (row & 15u) * 16u + (col & 15u)] = value;
}

FORCE_INLINE float rsqrt_f(float x) {
    if (!(x > 0.f)) {
        return 0.f;
    }
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = x;
    bits.u = 0x5f375a86u - (bits.u >> 1);
    float y = bits.f;
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t lane = get_arg_val<uint32_t>(3);
    const uint32_t master_x = get_arg_val<uint32_t>(4);
    const uint32_t master_y = get_arg_val<uint32_t>(5);
    const uint32_t ncores = get_arg_val<uint32_t>(6);
    constexpr auto args = TensorAccessorArgs<0, 0>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(2));
    const float eps = bits_to_float(EPS_BITS);
    DataflowBuffer tiles(2), gamma(3), mailbox(4);
    tiles.wait_front(count);
    gamma.wait_front(count);
    mailbox.reserve_back(1);
    const uint32_t mail = mailbox.get_write_ptr();
    const uint32_t tile_addr = tiles.get_read_ptr();
    const uint32_t gamma_addr = gamma.get_read_ptr();
    auto* tile_base = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_addr);
    auto* gamma_base = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gamma_addr);
    float partial[32] = {};
    for (uint32_t tile = 0; tile < count; ++tile) {
        const volatile tt_l1_ptr uint16_t* page = tile_base + tile * (TILE / 2);
        for (uint32_t row = 0; row < ROWS; ++row) {
            float sum = partial[row];
            for (uint32_t col = 0; col < 32; ++col) {
                const float value = bf16_to_float(tile_at(page, row, col));
                sum += value * value;
            }
            partial[row] = sum;
        }
    }
    auto* local = reinterpret_cast<volatile tt_l1_ptr float*>(mail);
    for (uint32_t row = 0; row < 32; ++row) {
        local[row] = partial[row];
    }
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    // master_x, master_y, and the peer list at args 7.. are NoC coordinates, not logical cores.
    // noc_semaphore_wait compares for equality, so a logical coordinate never arrives.
    float scale_local[32] = {};
    if (lane != 0) {
        noc_async_write(mail, get_noc_addr(master_x, master_y, mail + lane * SLOT), SLOT);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(master_x, master_y, get_semaphore(0)), 1);
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
        invalidate_l1_cache();
        const auto* scale = reinterpret_cast<volatile tt_l1_ptr float*>(mail + SCALE_AT);
        for (uint32_t row = 0; row < ROWS; ++row) {
            scale_local[row] = scale[row];
        }
    } else {
        if (ncores > 1) {
            noc_semaphore_wait(ready, ncores - 1);
            noc_semaphore_set(ready, 0);
        }
        float total[32] = {};
        for (uint32_t row = 0; row < ROWS; ++row) {
            total[row] = partial[row];
        }
        invalidate_l1_cache();
        for (uint32_t peer = 1; peer < ncores; ++peer) {
            const auto* slot = reinterpret_cast<volatile tt_l1_ptr float*>(mail + peer * SLOT);
            for (uint32_t row = 0; row < ROWS; ++row) {
                total[row] += slot[row];
            }
        }
        auto* published = reinterpret_cast<volatile tt_l1_ptr float*>(mail + SCALE_AT);
        for (uint32_t row = 0; row < ROWS; ++row) {
            scale_local[row] = rsqrt_f(total[row] / static_cast<float>(HIDDEN) + eps);
            published[row] = scale_local[row];
        }
        for (uint32_t row = ROWS; row < 32; ++row) {
            published[row] = 0.f;
        }
        if (ncores > 1) {
            for (uint32_t peer = 1; peer < ncores; ++peer) {
                const uint32_t px = get_arg_val<uint32_t>(7 + peer * 2);
                const uint32_t py = get_arg_val<uint32_t>(8 + peer * 2);
                noc_async_write(mail + SCALE_AT, get_noc_addr(px, py, mail + SCALE_AT), SLOT);
            }
            noc_async_write_barrier();
            for (uint32_t peer = 1; peer < ncores; ++peer) {
                const uint32_t px = get_arg_val<uint32_t>(7 + peer * 2);
                const uint32_t py = get_arg_val<uint32_t>(8 + peer * 2);
                noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(0)), 1);
            }
        }
    }
    for (uint32_t tile = 0; tile < count; ++tile) {
        volatile tt_l1_ptr uint16_t* page = tile_base + tile * (TILE / 2);
        const volatile tt_l1_ptr uint16_t* grow = gamma_base + tile * 32;
        for (uint32_t row = 0; row < ROWS; ++row) {
            const float scale = scale_local[row];
            for (uint32_t col = 0; col < 32; ++col) {
                const float value = bf16_to_float(tile_at(page, row, col));
                const float weight = bf16_to_float(grow[col]);
                tile_put(page, row, col, float_to_bf16(value * scale * weight));
            }
        }
        noc_async_write(tile_addr + tile * TILE, output.get_noc_addr(first + tile), TILE);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
    tiles.pop_front(count);
    gamma.pop_front(count);
    mailbox.push_back(1);
    mailbox.wait_front(1);
    mailbox.pop_front(1);
}
