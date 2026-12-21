// SPDX-License-Identifier: Apache-2.0
// Use the native binary SFPU pipeline, including FP32 activation CB pack/reloads.
// These are the unary emitter's FP32 MINIMUM(10), SILU, and CLAMP_TSS(-10,10) calls.
#define SFPU_OP_COMPUTE_KERNEL_API_INCLUDE 1
#define SFPU_OP_CLAMP_INCLUDE 1
#define SFPU_OP_TYPECAST_INCLUDE 1
#define PROCESS_LHS_ACTIVATIONS(i) \
    unary_min_tile_init();         \
    unary_min_tile(i, 0x41200000u); \
    silu_tile_init();              \
    silu_tile(i);
#define PROCESS_RHS_ACTIVATIONS(i) \
    clamp_tile_init();             \
    clamp_tile(i, 0xc1200000u, 0x41200000u);
#define PROCESS_POST_ACTIVATIONS(i) \
    typecast_tile_init<0u, 5u>();    \
    typecast_tile<0u, 5u>(i);
#define BINARY_SFPU_INIT mul_binary_tile_init();
#define BINARY_SFPU_OP mul_binary_tile
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu_no_bcast.cpp"
