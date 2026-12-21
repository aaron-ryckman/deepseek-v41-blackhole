// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    compute_kernel_hw_startup(0, 16);
    compute_kernel_lib::tilize<cols, 0, 16>(count);
}
