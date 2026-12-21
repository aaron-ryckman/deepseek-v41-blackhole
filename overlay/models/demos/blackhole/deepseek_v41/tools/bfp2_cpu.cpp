// SPDX-License-Identifier: Apache-2.0
// Standalone CPU reference; build with -O3 -std=c++17 -fopenmp -shared -fPIC.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int bfp2_roundtrip(const float* input, float* output, int64_t n, int64_t k, int threads) {
    if (n < 0 || k < 0 || threads < 1) {
        return 1;
    }
    int invalid = 0;
#pragma omp parallel for num_threads(threads) reduction(| : invalid) schedule(static)
    for (int64_t block = 0; block < ((n + 15) / 16) * k; ++block) {
        const int64_t row = (block / k) * 16;
        const int64_t col = block % k;
        const int count = std::min<int64_t>(16, n - row);
        double values[16], maximum = 0, best_gain = 0;
        for (int i = 0; i < count; ++i) {
            values[i] = std::abs(static_cast<double>(input[(row + i) * k + col]));
            if (!std::isfinite(values[i])) {
                invalid = 1;
            }
            maximum = std::max(maximum, values[i]);
        }
        double best_amp = 0;
        const int base = maximum > 0 && std::isfinite(maximum) ? std::ilogb(maximum) : 0;
        for (int offset = -5; offset <= 1; ++offset) {
            const double amp = std::ldexp(1.0, std::clamp(base + offset, -126, 127));
            double gain = 0;
            for (int i = 0; i < count; ++i) {
                if (values[i] > amp / 2) {
                    gain += amp * (2 * values[i] - amp);
                }
            }
            if (gain > best_gain) {
                best_gain = gain;
                best_amp = amp;
            }
        }
        for (int i = 0; i < count; ++i) {
            const float original = input[(row + i) * k + col];
            output[(row + i) * k + col] = values[i] > best_amp / 2 && best_amp != 0
                                              ? std::copysign(static_cast<float>(best_amp), original)
                                              : 0.0f;
        }
    }
    return invalid ? 2 : 0;
}
