// Optional host-only acceleration for the ideal float32 BFP4 round trip.
// No runtime/device dependencies. Build explicitly; Python never compiles it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
template<bool Dither>
int convert(const float* input, float* output, std::int64_t n, std::int64_t k, int threads) {
    const std::int64_t blocks = (n + 15) / 16;
    const std::int64_t chunks = (k + 31) / 32;
    int invalid = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:invalid)
    for (std::int64_t task = 0; task < blocks * chunks; ++task) {
        const std::int64_t start_n = (task / chunks) * 16;
        const std::int64_t start_k = (task % chunks) * 32;
        const int count_n = static_cast<int>(std::min<std::int64_t>(16, n - start_n));
        const int count_k = static_cast<int>(std::min<std::int64_t>(32, k - start_k));
        std::uint32_t values[16][32];
        std::uint32_t maxima[32] = {};
        int exponents[32];
        double steps[32];
        int ties[32] = {};
        for (int row = 0; row < count_n; ++row) {
            std::memcpy(values[row], input + (start_n + row) * k + start_k, count_k * sizeof(float));
            for (int col = 0; col < count_k; ++col)
                maxima[col] = std::max(maxima[col], values[row][col] & 0x7fffffffU);
        }
        bool finite = true;
        for (int col = 0; col < count_k; ++col) {
            const std::uint32_t maximum = maxima[col];
            finite = finite && maximum < 0x7f800000U;
            const int field = static_cast<int>(maximum >> 23);
            // Integer bit ordering agrees with nonnegative finite float ordering.
            // Subnormal maxima have no hidden bit and need their actual exponent.
            exponents[col] = field ? field - 127 : maximum ? 31 - __builtin_clz(maximum) - 149 : 0;
            steps[col] = std::ldexp(1.0, exponents[col] - 2);

        }
        if (!finite) { invalid = 2; continue; }
        // Process contiguous strips of each N row. Each K column retains its own
        // dither counter, so traversal still scans the 16 N values in order.
        for (int row = 0; row < count_n; ++row) {
            for (int col = 0; col < count_k; ++col) {
                const std::uint32_t bits = values[row][col];
                const int field = static_cast<int>((bits >> 23) & 255);
                const std::uint32_t mantissa = (bits & 0x7fffffU) | (field ? 0x800000U : 0);
                const int shift = exponents[col] - (field ? field - 127 : -126) + 21;
                std::uint32_t q;
                if (shift > 24) {
                    q = 0;
                } else if (shift <= 0) {
                    q = mantissa << -shift;
                } else {
                    q = mantissa >> shift;
                    // Preserve every remainder bit. Preliminary mantissa
                    // alignment truncation would change just-above-half cases.
                    const auto remainder = mantissa & ((1U << shift) - 1);
                    const auto half = 1U << (shift - 1);
                    if constexpr (Dither) {
                        if (remainder == half && q < 7) {
                            q += ties[col]++ & 1;
                        } else {
                            q += remainder > half || (remainder == half && (q & 1));
                        }
                    } else {
                        q += remainder > half || (remainder == half && (q & 1));
                    }
                    q = std::min(q, 7U);
                }
                const double magnitude = q * steps[col];
                output[(start_n + row) * k + start_k + col] =
                    q == 0 ? 0.0f : static_cast<float>((bits >> 31) ? -magnitude : magnitude);
            }
        }
    }
    return invalid;
}
int diffuse(const float* input, float* output, std::int64_t n, std::int64_t k, int threads) {
    const std::int64_t blocks = (n + 15) / 16;
    const std::int64_t chunks = (k + 31) / 32;
    int invalid = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(| : invalid)
    for (std::int64_t block = 0; block < blocks; ++block) {
        const std::int64_t start_n = block * 16;
        double errors[16] = {};
        for (std::int64_t chunk = 0; chunk < chunks; ++chunk) {
            const std::int64_t start_k = chunk * 32;
            const int count_n = static_cast<int>(std::min<std::int64_t>(16, n - start_n));
            const int count_k = static_cast<int>(std::min<std::int64_t>(32, k - start_k));
            std::uint32_t values[16][32];
            std::uint32_t maxima[32] = {};
            int exponents[32];
            double steps[32];
            for (int row = 0; row < count_n; ++row) {
                std::memcpy(values[row], input + (start_n + row) * k + start_k, count_k * sizeof(float));
                for (int col = 0; col < count_k; ++col) {
                    maxima[col] = std::max(maxima[col], values[row][col] & 0x7fffffffU);
                }
            }
            bool finite = true;
            for (int col = 0; col < count_k; ++col) {
                const std::uint32_t maximum = maxima[col];
                finite = finite && maximum < 0x7f800000U;
                const int field = static_cast<int>(maximum >> 23);
                // Integer bit ordering agrees with nonnegative finite float ordering.
                // Subnormal maxima have no hidden bit and need their actual exponent.
                exponents[col] = field ? field - 127 : maximum ? 31 - __builtin_clz(maximum) - 149 : 0;
                steps[col] = std::ldexp(1.0, exponents[col] - 2);
            }
            if (!finite) {
                invalid = 2;
                continue;
            }
            // Process contiguous K strips while retaining signed errors per N
            // across every chunk of the full input dimension.
            for (int row = 0; row < count_n; ++row) {
                for (int col = 0; col < count_k; ++col) {
                    const std::uint32_t bits = values[row][col];
                    const int field = static_cast<int>((bits >> 23) & 255);
                    const std::uint32_t mantissa = (bits & 0x7fffffU) | (field ? 0x800000U : 0);
                    const int shift = exponents[col] - (field ? field - 127 : -126) + 21;
                    std::uint32_t q;
                    if (shift > 24) {
                        q = 0;
                    } else if (shift <= 0) {
                        q = mantissa << -shift;
                    } else {
                        q = mantissa >> shift;
                        // Preserve every remainder bit. Preliminary mantissa
                        // alignment truncation would change just-above-half cases.
                        const auto remainder = mantissa & ((1U << shift) - 1);
                        const auto half = 1U << (shift - 1);
                        if (remainder == half && q < 7 && errors[row] != 0) {
                            q += errors[row] * ((bits >> 31) ? -1.0 : 1.0) < 0;
                        } else {
                            q += remainder > half || (remainder == half && (q & 1));
                        }
                        q = std::min(q, 7U);
                    }
                    const double magnitude = q * steps[col];
                    float exact;
                    std::memcpy(&exact, &bits, sizeof(exact));
                    const double result = (bits >> 31) ? -magnitude : magnitude;
                    errors[row] += result - static_cast<double>(exact);
                    output[(start_n + row) * k + start_k + col] =
                        q == 0 ? 0.0f : static_cast<float>((bits >> 31) ? -magnitude : magnitude);
                }
            }
        }
    }
    return invalid;
}
}  // namespace

extern "C" int bfp4_roundtrip(
    const float* input, float* output, std::int64_t n, std::int64_t k, int variant, int threads) {
    if (n < 0 || k < 0 || (variant < 0 || variant > 2) || threads < 1) {
        return 1;
    }
    if (n == 0 || k == 0) return 0;
    if (input == nullptr || output == nullptr) return 1;
    if (variant == 2) {
        return diffuse(input, output, n, k, threads);
    }
    return variant == 0 ? convert<false>(input, output, n, k, threads) : convert<true>(input, output, n, k, threads);
}
