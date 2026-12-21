// SPDX-License-Identifier: Apache-2.0
// Adapt only the native named argument/buffer bindings. All compute stays in SDK source.
#include "api/compute/common.h"
#include "api/compile_time_args.h"
#include "experimental/kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
namespace args {
constexpr experimental::RtaArg<uint32_t> NCHt{0};
constexpr experimental::CtaVal<uint32_t> W{get_named_compile_time_arg_val("W")};
constexpr experimental::CtaVal<uint32_t> Wt{get_named_compile_time_arg_val("Wt")};
constexpr experimental::CtaVal<uint32_t> block_size{4};
constexpr experimental::CtaVal<uint32_t> do_gamma{1}, do_beta{0};
constexpr experimental::CtaVal<uint32_t> fp32_dest_acc_en{1}, float32_reduction{1};
constexpr experimental::CtaVal<uint32_t> legacy_rsqrt{0}, tile_width{32};
}
namespace dfb {
constexpr DFBBindingToken in{0}, out{1}, scaler{2}, eps{3}, ex2{4}, xmm2{5}, ex2pe{6}, fusion{7}, gamma{8};
}
#include "ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm.cpp"
