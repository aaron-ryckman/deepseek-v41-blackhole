// SPDX-License-Identifier: Apache-2.0
// Normalize the packed fold in place, transpose to feature vectors, and publish
// through CB2. After Sinkhorn, CB3 is unpacked into three standard output tiles.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t tile_word(uint32_t row, uint32_t column) {
    return (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15);
}
constexpr uint32_t feature_word(uint32_t feature, uint32_t token) {
    return (feature >> 3) * 256 + (4 * ((feature & 7) >> 1) + (token & 3)) * 16 +
           2 * (token >> 2) + (feature & 1);
}
union Bits {
    uint32_t u;
    float f;
};

void kernel_main() {
    constexpr auto pargs = TensorAccessorArgs<0, 0>();
    constexpr auto qargs =
        TensorAccessorArgs<pargs.next_compile_time_args_offset(), pargs.next_common_runtime_args_offset()>();
    constexpr auto cargs =
        TensorAccessorArgs<qargs.next_compile_time_args_offset(), qargs.next_common_runtime_args_offset()>();
    const auto pre = TensorAccessor(pargs, get_arg_val<uint32_t>(0));
    const auto post = TensorAccessor(qargs, get_arg_val<uint32_t>(1));
    const auto comb = TensorAccessor(cargs, get_arg_val<uint32_t>(2));
    const uint32_t band = get_arg_val<uint32_t>(3);
    const Bits per_value{get_arg_val<uint32_t>(4)}, eps{get_arg_val<uint32_t>(5)};
    const uint32_t row0 = band * 32;
    const uint32_t live = ROWS - row0 < 32 ? ROWS - row0 : 32;
    DataflowBuffer sum(1), work(2), result(3), consts(4), scratch(5);
    consts.wait_front(1);
    auto* constants = reinterpret_cast<volatile tt_l1_ptr float*>(consts.get_read_ptr());
    sum.wait_front(1);
    auto* words = reinterpret_cast<volatile tt_l1_ptr float*>(sum.get_read_ptr());
    // Keep both the legacy FP32 pack and the normalized FP32 store boundaries.
    for (uint32_t row = 0; row < live; ++row) {
        const float mean = words[tile_word(row, 24)] * per_value.f + eps.f;
        Bits inverse{.f = mean};
        inverse.u = 0x5f375a86u - (inverse.u >> 1);
        for (uint32_t i = 0; i < 5; ++i) {
            inverse.f *= 1.5f - 0.5f * mean * inverse.f * inverse.f;
        }
        for (uint32_t column = 0; column < 24; ++column) {
            words[tile_word(row, column)] *= inverse.f;
        }
        words[tile_word(row, 24)] = 0.0f;
    }
    work.reserve_back(1);
    auto* features = reinterpret_cast<volatile tt_l1_ptr float*>(work.get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        features[i] = 0.0f;
    }
    for (uint32_t row = 0; row < live; ++row) {
        for (uint32_t f = 0; f < 24; ++f) {
            const float normalized = words[tile_word(row, f)];
#ifdef HC_SINKHORN_AFFINE
            features[feature_word(f, row)] = normalized;
#else
            const float scale = constants[f < 4 ? 0 : (f < 8 ? 1 : 2)];
            features[feature_word(f, row)] = normalized * scale + constants[32 + f];
#endif
        }
    }
    sum.pop_front(1);
    work.push_back(1);

    scratch.reserve_back(1);
    const uint32_t sp = scratch.get_write_ptr();
    auto* out = reinterpret_cast<volatile tt_l1_ptr float*>(sp);
    result.wait_front(1);
    auto* src = reinterpret_cast<volatile tt_l1_ptr float*>(result.get_read_ptr());
    for (uint32_t output = 0; output < 3; ++output) {
        for (uint32_t i = 0; i < 1024; ++i) {
            out[i] = 0.0f;
        }
        const uint32_t count = output == 2 ? 16 : 4;
        const uint32_t first = output == 2 ? 8 : output * 4;
        for (uint32_t row = 0; row < live; ++row) {
            for (uint32_t f = 0; f < count; ++f) {
                out[tile_word(row, f)] = src[feature_word(first + f, row)];
            }
        }
        const uint64_t address = output == 0 ? pre.get_noc_addr(band) :
                                 (output == 1 ? post.get_noc_addr(band) : comb.get_noc_addr(band));
        noc_async_write(sp, address, 4096);
        noc_async_write_barrier();
    }
    result.pop_front(1);
}
