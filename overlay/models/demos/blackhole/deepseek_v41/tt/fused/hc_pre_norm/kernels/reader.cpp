// SPDX-License-Identifier: Apache-2.0
// HC pre inputs, plus the row-major RMSNorm weight rows this core's tiles use.
// Fast layout matches hc_fast/kernels/reader_pre.cpp. Dense layout matches hc_bands/kernels/pre_reader.cpp
// with one band (R <= 32). Gamma is tightly packed BF16, 64 bytes per hidden tile.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t WIDTH = get_named_compile_time_arg_val("width");
constexpr uint32_t PAGE = 2048;

template <typename Accessor>
void read_gamma(const Accessor& weight, DataflowBuffer& gamma, uint32_t tile) {
    // One weight row is 64 tightly packed BF16 bytes. A row-major page may be larger, and a
    // short page must not be read past its end: walk page by page until 64 bytes are in.
    gamma.reserve_back(1);
    const uint32_t dst = gamma.get_write_ptr();
    uint32_t page_bytes = weight.get_aligned_page_size();
    if (page_bytes == 0) {
        page_bytes = 64;
    }
    uint32_t byte = tile * 64;
    uint32_t page = byte / page_bytes;
    uint32_t offset = byte - page * page_bytes;
    uint32_t left = 64;
    uint32_t at = dst;
    while (left != 0) {
        const uint32_t room = page_bytes - offset;
        const uint32_t take = room < left ? room : left;
        noc_async_read(weight.get_noc_addr(page, offset), at, take);
        at += take;
        left -= take;
        page += 1;
        offset = 0;
    }
    noc_async_read_barrier();
    gamma.push_back(1);
}

#ifdef DENSE_PRE
constexpr uint32_t row_word(uint32_t row, uint32_t column) {
    return (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr auto streams_args = TensorAccessorArgs<0, 0>();
    constexpr auto previous_args = TensorAccessorArgs<
        streams_args.next_compile_time_args_offset(), streams_args.next_common_runtime_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<
        previous_args.next_compile_time_args_offset(), previous_args.next_common_runtime_args_offset()>();
    const auto streams = TensorAccessor(streams_args, get_arg_val<uint32_t>(2));
    const auto previous = TensorAccessor(previous_args, get_arg_val<uint32_t>(3));
    const auto weight = TensorAccessor(weight_args, get_arg_val<uint32_t>(4));
    DataflowBuffer stage(0), coefficients(1), gamma(3), scratch(5);
    scratch.reserve_back(1);
    const uint32_t source_l1 = scratch.get_write_ptr();
    auto* source = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source_l1);
    noc_async_read(previous.get_noc_addr(0), source_l1, 4096);
    noc_async_read_barrier();
    coefficients.reserve_back(4);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefficients.get_write_ptr());
    for (uint32_t stream = 0; stream < 4; ++stream) {
        for (uint32_t row = 0; row < 32; ++row) {
            out[stream * 1024 + row_word(row, 0)] = source[row_word(row, stream)];
        }
    }
    coefficients.push_back(4);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        read_gamma(weight, gamma, tile);
        stage.reserve_back(4);
        const uint32_t ptr = stage.get_write_ptr();
        for (uint32_t stream = 0; stream < 4; ++stream) {
            noc_async_read(streams.get_noc_addr(stream * WIDTH + tile), ptr + stream * PAGE, PAGE);
        }
        noc_async_read_barrier();
        stage.push_back(4);
    }
    scratch.push_back(1);
    scratch.wait_front(1);
    scratch.pop_front(1);
}
#else
constexpr uint32_t TOP = ROWS < 16 ? ROWS : 16, BOTTOM = ROWS - TOP;

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr auto sargs = TensorAccessorArgs<0, 0>();
    constexpr auto cargs =
        TensorAccessorArgs<sargs.next_compile_time_args_offset(), sargs.next_common_runtime_args_offset()>();
    constexpr auto wargs =
        TensorAccessorArgs<cargs.next_compile_time_args_offset(), cargs.next_common_runtime_args_offset()>();
    const auto stream = TensorAccessor(sargs, get_arg_val<uint32_t>(2));
    const auto coeff = TensorAccessor(cargs, get_arg_val<uint32_t>(3));
    const auto weight = TensorAccessor(wargs, get_arg_val<uint32_t>(4));
    DataflowBuffer pages(0), coefficients(1), gamma(3);
    coefficients.reserve_back(1);
    const uint32_t cp = coefficients.get_write_ptr();
    noc_async_read(coeff.get_noc_addr(0), cp, TOP * 64);
    if constexpr (BOTTOM > 0) {
        noc_async_read(coeff.get_noc_addr(0) + 2048, cp + 2048, BOTTOM * 64);
    }
    noc_async_read_barrier();
    coefficients.push_back(1);
    for (uint32_t tile = first; tile < first + count; ++tile) {
        read_gamma(weight, gamma, tile);
        pages.reserve_back(ROWS);
        const uint32_t to = pages.get_write_ptr();
        for (uint32_t j = 0; j < ROWS; ++j) {
            noc_async_read(stream.get_noc_addr(j * WIDTH + tile), to + j * PAGE, PAGE);
        }
        noc_async_read_barrier();
        pages.push_back(ROWS);
    }
}
#endif
