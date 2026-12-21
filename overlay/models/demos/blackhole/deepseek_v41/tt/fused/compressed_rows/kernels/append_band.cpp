// SPDX-License-Identifier: Apache-2.0
// One core, data movement only. Writes each row of a joint latent and key into the KV and key caches at that row's
// slot. A negative slot skips the row. Rows are read in order, so a key band touched twice keeps both writes.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

namespace {
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_ROW_BYTES = 32;
constexpr uint32_t FACE_BYTES = 512;

inline void copy_bytes(uint32_t from, uint32_t to, uint32_t bytes) {
    auto* source = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
    auto* target = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        target[i] = source[i];
    }
}

inline uint32_t row_offset(uint32_t y) { return (y / 16) * (2 * FACE_BYTES) + (y % 16) * FACE_ROW_BYTES; }
}  // namespace

void kernel_main() {
    constexpr auto slot_args = TensorAccessorArgs<0, 0>();
    constexpr auto latent_args =
        TensorAccessorArgs<slot_args.next_compile_time_args_offset(), slot_args.next_common_runtime_args_offset()>();
    constexpr auto key_args = TensorAccessorArgs<
        latent_args.next_compile_time_args_offset(),
        latent_args.next_common_runtime_args_offset()>();
    constexpr auto kv_args =
        TensorAccessorArgs<key_args.next_compile_time_args_offset(), key_args.next_common_runtime_args_offset()>();
    constexpr auto keys_args =
        TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
    const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(0));
    const auto latent = TensorAccessor(latent_args, get_arg_val<uint32_t>(1));
    const auto key = TensorAccessor(key_args, get_arg_val<uint32_t>(2));
    const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(3));
    const auto keys = TensorAccessor(keys_args, get_arg_val<uint32_t>(4));
    constexpr uint32_t slot_index = get_named_compile_time_arg_val("slot_index");
    constexpr uint32_t kv_tiles = get_named_compile_time_arg_val("kv_tiles");
    constexpr uint32_t key_tiles = get_named_compile_time_arg_val("key_tiles");
    constexpr uint32_t capacity = get_named_compile_time_arg_val("capacity");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");

    DataflowBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    for (uint32_t j = 0; j < rows; ++j) {
        noc_async_read(slot.get_noc_addr(j), base + j * 64, 64);
    }
    const uint32_t latent_l1 = base + rows * 64;
    const uint32_t key_l1 = latent_l1 + kv_tiles * TILE_BYTES;
    const uint32_t row_l1 = key_l1 + key_tiles * TILE_BYTES;
    const uint32_t band_l1 = row_l1 + kv_tiles * 2 * FACE_ROW_BYTES;
    for (uint32_t t = 0; t < kv_tiles; ++t) {
        noc_async_read(latent.get_noc_addr(t), latent_l1 + t * TILE_BYTES, TILE_BYTES);
    }
    for (uint32_t t = 0; t < key_tiles; ++t) {
        noc_async_read(key.get_noc_addr(t), key_l1 + t * TILE_BYTES, TILE_BYTES);
    }
    noc_async_read_barrier();

    for (uint32_t j = 0; j < rows; ++j) {
        const int32_t row = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base + j * 64)[slot_index];
        if (row < 0 || row >= static_cast<int32_t>(capacity)) {
            continue;
        }
        const uint32_t band = static_cast<uint32_t>(row) / 32;
        const uint32_t y = static_cast<uint32_t>(row) % 32;
        const uint32_t from = row_offset(j);
        for (uint32_t t = 0; t < kv_tiles; ++t) {
            const uint32_t tile = latent_l1 + t * TILE_BYTES;
            const uint32_t out = row_l1 + t * 2 * FACE_ROW_BYTES;
            copy_bytes(tile + from, out, FACE_ROW_BYTES);
            copy_bytes(tile + from + FACE_BYTES, out + FACE_ROW_BYTES, FACE_ROW_BYTES);
        }
        noc_async_write(row_l1, kv.get_noc_addr(row), kv_tiles * 2 * FACE_ROW_BYTES);
        noc_async_write_barrier();
        const uint32_t offset = row_offset(y);
        for (uint32_t t = 0; t < key_tiles; ++t) {
            noc_async_read(keys.get_noc_addr(band * key_tiles + t), band_l1 + t * TILE_BYTES, TILE_BYTES);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < key_tiles; ++t) {
            const uint32_t source = key_l1 + t * TILE_BYTES;
            const uint32_t tile = band_l1 + t * TILE_BYTES;
            copy_bytes(source + from, tile + offset, FACE_ROW_BYTES);
            copy_bytes(source + from + FACE_BYTES, tile + offset + FACE_BYTES, FACE_ROW_BYTES);
            noc_async_write(tile, keys.get_noc_addr(band * key_tiles + t), TILE_BYTES);
        }
        noc_async_write_barrier();
    }
}
