// SPDX-License-Identifier: Apache-2.0
// Engram norm, dot, sign-sqrt, sigmoid and residual add for one non-dense row group.
// Streams and key are BF16 tiles [1,R,4,D]. Rows 0-3 inside each tile are the four copies.
// Value is [1,R,1,D] (row 0 of the tile). Gate weight is [1,1,4,D], so its page is the tile, not the row.
// The matmul that produced key and value stays outside this kernel.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t TILES = get_named_compile_time_arg_val("tiles");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t BASE = get_named_compile_time_arg_val("base");
constexpr uint32_t EXTRA = get_named_compile_time_arg_val("extra");
constexpr uint32_t EPS_BITS = get_named_compile_time_arg_val("eps");
constexpr uint32_t INV_SQRT_BITS = get_named_compile_time_arg_val("inv_sqrt");
constexpr uint32_t FLOOR_BITS = get_named_compile_time_arg_val("floor");
constexpr uint32_t PAGE = 2048;
constexpr uint32_t COPIES = 4;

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

FORCE_INLINE float sqrt_f(float x) {
    if (!(x > 0.f)) {
        return 0.f;
    }
    return x * rsqrt_f(x);
}

// Cody-Waite exp, clamped. The sigmoid argument stays in a modest range.
FORCE_INLINE float exp_f(float x) {
    if (x > 80.f) {
        return bits_to_float(0x7f7fffffu);
    }
    if (x < -80.f) {
        return 0.f;
    }
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    const float z = x * inv_ln2;
    int n = static_cast<int>(z >= 0.f ? z + 0.5f : z - 0.5f);
    const float f = x - static_cast<float>(n) * ln2;
    float p = 1.f / 720.f;
    p = p * f + 1.f / 120.f;
    p = p * f + 1.f / 24.f;
    p = p * f + 1.f / 6.f;
    p = p * f + 0.5f;
    p = p * f + 1.f;
    p = p * f + 1.f;
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = p;
    const int exponent = static_cast<int>((bits.u >> 23) & 0xff) + n;
    if (exponent >= 255) {
        return bits_to_float(0x7f7fffffu);
    }
    if (exponent <= 0) {
        return 0.f;
    }
    bits.u = (bits.u & 0x807fffffu) | (static_cast<uint32_t>(exponent) << 23);
    return bits.f;
}

FORCE_INLINE float sigmoid_f(float x) { return 1.f / (1.f + exp_f(-x)); }

void kernel_main() {
    const uint32_t core = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t count = BASE + (core < EXTRA ? 1u : 0u);
    const uint32_t first = core * BASE + (core < EXTRA ? core : EXTRA);
    constexpr auto stream_args = TensorAccessorArgs<0, 0>();
    constexpr auto key_args =
        TensorAccessorArgs<stream_args.next_compile_time_args_offset(), stream_args.next_common_runtime_args_offset()>();
    constexpr auto value_args =
        TensorAccessorArgs<key_args.next_compile_time_args_offset(), key_args.next_common_runtime_args_offset()>();
    constexpr auto gate_args =
        TensorAccessorArgs<value_args.next_compile_time_args_offset(), value_args.next_common_runtime_args_offset()>();
    constexpr auto out_args =
        TensorAccessorArgs<gate_args.next_compile_time_args_offset(), gate_args.next_common_runtime_args_offset()>();
    const auto streams = TensorAccessor(stream_args, get_common_arg_val<uint32_t>(0));
    const auto keys = TensorAccessor(key_args, get_common_arg_val<uint32_t>(1));
    const auto values = TensorAccessor(value_args, get_common_arg_val<uint32_t>(2));
    const auto gates = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(3));
    const auto output = TensorAccessor(out_args, get_common_arg_val<uint32_t>(4));
    const float eps = bits_to_float(EPS_BITS);
    const float inv_sqrt_dim = bits_to_float(INV_SQRT_BITS);
    const float floor_v = bits_to_float(FLOOR_BITS);

    DataflowBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t l1 = scratch.get_write_ptr();
    auto tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
    const float dim = static_cast<float>(TILES * 32u);

    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t row = first + n;
        float sumsq_h[COPIES] = {};
        float sumsq_k[COPIES] = {};
        float dot[COPIES] = {};
        for (uint32_t tile_id = 0; tile_id < TILES; ++tile_id) {
            const uint32_t page = row * TILES + tile_id;
            float h_hold[COPIES][32];
            float k_hold[COPIES][32];
            float g_hold[COPIES][32];
            noc_async_read(streams.get_noc_addr(page), l1, PAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t copy = 0; copy < COPIES; ++copy) {
                for (uint32_t col = 0; col < 32; ++col) {
                    h_hold[copy][col] = bf16_to_float(tile_at(tile, copy, col));
                }
            }
            noc_async_read(keys.get_noc_addr(page), l1, PAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t copy = 0; copy < COPIES; ++copy) {
                for (uint32_t col = 0; col < 32; ++col) {
                    k_hold[copy][col] = bf16_to_float(tile_at(tile, copy, col));
                }
            }
            noc_async_read(gates.get_noc_addr(tile_id), l1, PAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t copy = 0; copy < COPIES; ++copy) {
                for (uint32_t col = 0; col < 32; ++col) {
                    g_hold[copy][col] = bf16_to_float(tile_at(tile, copy, col));
                }
            }
            for (uint32_t copy = 0; copy < COPIES; ++copy) {
                for (uint32_t col = 0; col < 32; ++col) {
                    const float h = h_hold[copy][col];
                    const float key = k_hold[copy][col];
                    sumsq_h[copy] += h * h;
                    sumsq_k[copy] += key * key;
                    dot[copy] += h * g_hold[copy][col] * key;
                }
            }
        }
        float scale[COPIES];
        for (uint32_t copy = 0; copy < COPIES; ++copy) {
            const float rstd = rsqrt_f(sumsq_h[copy] / dim + eps) * rsqrt_f(sumsq_k[copy] / dim + eps);
            const float reduced = dot[copy] * rstd * inv_sqrt_dim;
            const float abs_dot = reduced < 0.f ? -reduced : reduced;
            const float used = sqrt_f(abs_dot < floor_v ? floor_v : abs_dot);
            const float signed_mag = reduced >= 0.f ? used : -used;
            scale[copy] = sigmoid_f(signed_mag);
        }
        for (uint32_t tile_id = 0; tile_id < TILES; ++tile_id) {
            const uint32_t page = row * TILES + tile_id;
            float h_hold[COPIES][32];
            float v_hold[32];
            noc_async_read(streams.get_noc_addr(page), l1, PAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t copy = 0; copy < COPIES; ++copy) {
                for (uint32_t col = 0; col < 32; ++col) {
                    h_hold[copy][col] = bf16_to_float(tile_at(tile, copy, col));
                }
            }
            noc_async_read(values.get_noc_addr(page), l1, PAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t col = 0; col < 32; ++col) {
                v_hold[col] = bf16_to_float(tile_at(tile, 0, col));
            }
            for (uint32_t i = 0; i < PAGE / 2; ++i) {
                tile[i] = 0;
            }
            for (uint32_t copy = 0; copy < COPIES; ++copy) {
                for (uint32_t col = 0; col < 32; ++col) {
                    tile_put(tile, copy, col, float_to_bf16(h_hold[copy][col] + scale[copy] * v_hold[col]));
                }
            }
            noc_async_write(l1, output.get_noc_addr(page), PAGE);
            noc_async_write_barrier();
        }
    }
}
