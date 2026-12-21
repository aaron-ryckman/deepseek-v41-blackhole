// Optional CPU-only fused FP4/E8M0 decoder. Build instructions are in README.md.
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstring>

extern "C" int reference_dequant_fp4_e8m0(
    const uint8_t* packed, const uint8_t* scales, float* output,
    int64_t rows, int64_t columns, int threads) {
    if (!packed || !scales || !output || columns % 32 || rows < 0 || columns < 0 || threads < 1) return 1;
    float lookup[256][16];
    constexpr float magnitude[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int exponent = 0; exponent < 256; ++exponent) {
        float scale = exponent == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(1.f, exponent - 127);
        for (int code = 0; code < 16; ++code) {
            float value = std::copysign(magnitude[code & 7], code & 8 ? -1.f : 1.f);
            lookup[exponent][code] = value * scale;
        }
    }
    const int64_t packed_columns = columns / 2;
    const int64_t groups = columns / 32;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t row = 0; row < rows; ++row) {
        const uint8_t* source = packed + row * packed_columns;
        const uint8_t* row_scales = scales + row * groups;
        float* destination = output + row * columns;
        for (int64_t column = 0; column < packed_columns; ++column) {
            const uint8_t code = source[column];
            const float* table = lookup[row_scales[column / 16]];
            destination[2 * column] = table[code & 15];
            destination[2 * column + 1] = table[code >> 4];
        }
    }
    return 0;
}

// Small-M float32 GEMM: parallelize output rows when BLAS chooses a serial GEMV.
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

__attribute__((target("avx2,fma")))
static float avx2_dot(const float* x, const float* w, int64_t k) {
    __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;
    int64_t j=0;
    for (;j+32<=k;j+=32) {
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(x+j),_mm256_loadu_ps(w+j),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(x+j+8),_mm256_loadu_ps(w+j+8),a1);
        a2=_mm256_fmadd_ps(_mm256_loadu_ps(x+j+16),_mm256_loadu_ps(w+j+16),a2);
        a3=_mm256_fmadd_ps(_mm256_loadu_ps(x+j+24),_mm256_loadu_ps(w+j+24),a3);
    }
    a0=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
    for(;j+8<=k;j+=8) a0=_mm256_fmadd_ps(_mm256_loadu_ps(x+j),_mm256_loadu_ps(w+j),a0);
    alignas(32) float tmp[8]; _mm256_store_ps(tmp,a0);
    float result=((tmp[0]+tmp[1])+(tmp[2]+tmp[3]))+((tmp[4]+tmp[5])+(tmp[6]+tmp[7]));
    for(;j<k;++j) result+=x[j]*w[j];
    return result;
}
#endif
static float portable_dot(const float* x,const float* w,int64_t k) {
    float result=0;for(int64_t j=0;j<k;++j)result+=x[j]*w[j];return result;
}
extern "C" int reference_smallm_f32(const float* x,const float* w,float* out,int64_t m,int64_t n,int64_t k,int threads) {
    if(!x||!w||!out||m<1||m>8||n<0||k<0||threads<1)return 1;
    #if defined(__x86_64__) || defined(__i386__)
    const bool avx=__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
    #endif
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int64_t row=0;row<n;++row) {
        for(int64_t token=0;token<m;++token) {
            #if defined(__x86_64__) || defined(__i386__)
            out[token*n+row]=avx?avx2_dot(x+token*k,w+row*k,k):portable_dot(x+token*k,w+row*k,k);
            #else
            out[token*n+row]=portable_dot(x+token*k,w+row*k,k);
            #endif
        }
    }
    return 0;
}

#if defined(__x86_64__) || defined(__i386__)
template<bool Dither>
__attribute__((target("avx2")))
static int fused_bfp4_tile_avx2(const uint8_t* packed, const uint8_t* scales, float* output,
                               int64_t n_start, int64_t k_start, int count, int64_t columns) {
    alignas(32) uint8_t codes[16][32];
    alignas(32) int16_t exponents[32];
    alignas(32) int ties[32] = {};
    uint8_t scale_codes[16];
    const __m128i mask15 = _mm_set1_epi8(15);
    const __m256i mask7 = _mm256_set1_epi8(7);
    const __m256i logs = _mm256_setr_epi8(0,0,1,1,2,2,3,3,0,0,0,0,0,0,0,0,
                                        0,0,1,1,2,2,3,3,0,0,0,0,0,0,0,0);
    __m256i maximum_lo = _mm256_set1_epi16(-1000), maximum_hi = maximum_lo;
    for (int row = 0; row < count; ++row) {
        const int scale = scales[(n_start + row) * (columns / 32) + k_start / 32];
        if (scale == 255) return 2;
        scale_codes[row] = uint8_t(scale);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + (n_start + row) * (columns / 2) + k_start / 2));
        const __m128i lo = _mm_and_si128(raw, mask15);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask15);
        __m256i code = _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi));
        code = _mm256_inserti128_si256(code, _mm_unpackhi_epi8(lo, hi), 1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(codes[row]), code);
        const __m256i magnitude = _mm256_and_si256(code, mask7);
        const __m256i logarithms = _mm256_shuffle_epi8(logs, magnitude);
        const __m256i base = _mm256_set1_epi16(short(scale - 128));
        __m256i e_lo = _mm256_add_epi16(base, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(logarithms)));
        __m256i e_hi = _mm256_add_epi16(base, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(logarithms, 1)));
        const __m256i zero_lo = _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(magnitude)), _mm256_setzero_si256());
        const __m256i zero_hi = _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(magnitude, 1)), _mm256_setzero_si256());
        e_lo = _mm256_blendv_epi8(e_lo, _mm256_set1_epi16(-1000), zero_lo);
        e_hi = _mm256_blendv_epi8(e_hi, _mm256_set1_epi16(-1000), zero_hi);
        maximum_lo = _mm256_max_epi16(maximum_lo, e_lo);
        maximum_hi = _mm256_max_epi16(maximum_hi, e_hi);
    }
    const __m256i overflow = _mm256_or_si256(_mm256_cmpgt_epi16(maximum_lo, _mm256_set1_epi16(127)),
                                             _mm256_cmpgt_epi16(maximum_hi, _mm256_set1_epi16(127)));
    if (_mm256_movemask_epi8(overflow)) return 2;
    maximum_lo = _mm256_blendv_epi8(maximum_lo, _mm256_setzero_si256(), _mm256_cmpeq_epi16(maximum_lo, _mm256_set1_epi16(-1000)));
    maximum_hi = _mm256_blendv_epi8(maximum_hi, _mm256_setzero_si256(), _mm256_cmpeq_epi16(maximum_hi, _mm256_set1_epi16(-1000)));
    const __m256i edge = _mm256_or_si256(_mm256_cmpgt_epi16(_mm256_set1_epi16(-124), maximum_lo),
                                         _mm256_cmpgt_epi16(_mm256_set1_epi16(-124), maximum_hi));
    if (_mm256_movemask_epi8(edge)) return 3;
    _mm256_store_si256(reinterpret_cast<__m256i*>(exponents), maximum_lo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(exponents + 16), maximum_hi);
    const __m128i units = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,0,0,0,0,0,0,0);
    for (int row = 0; row < count; ++row) {
        for (int col = 0; col < 32; col += 8) {
            const __m128i code_bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes[row] + col));
            const __m128i unit_bytes = _mm_shuffle_epi8(units, _mm_and_si128(code_bytes, _mm_set1_epi8(7)));
            const __m256 unit_values = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(unit_bytes));
            const __m256i exponent = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(exponents + col)));
            const __m256i shift = _mm256_sub_epi32(_mm256_set1_epi32(int(scale_codes[row]) - 126), exponent);
            const __m256i valid = _mm256_cmpgt_epi32(shift, _mm256_set1_epi32(-5));
            const __m256i clipped = _mm256_max_epi32(_mm256_set1_epi32(-4), _mm256_min_epi32(_mm256_set1_epi32(2), shift));
            const __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(clipped, _mm256_set1_epi32(127)), 23));
            const __m256 scaled = _mm256_mul_ps(unit_values, factor);
            __m256 q = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            if constexpr (Dither) {
                const __m256 lower = _mm256_round_ps(scaled, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
                __m256 halfway = _mm256_cmp_ps(_mm256_sub_ps(scaled, lower), _mm256_set1_ps(.5f), _CMP_EQ_OQ);
                halfway = _mm256_and_ps(halfway, _mm256_cmp_ps(lower, _mm256_set1_ps(7.f), _CMP_LT_OQ));
                halfway = _mm256_and_ps(halfway, _mm256_castsi256_ps(valid));
                __m256i ordinals = _mm256_load_si256(reinterpret_cast<const __m256i*>(ties + col));
                const __m256 alternate = _mm256_add_ps(lower, _mm256_cvtepi32_ps(_mm256_and_si256(ordinals, _mm256_set1_epi32(1))));
                q = _mm256_blendv_ps(q, alternate, halfway);
                ordinals = _mm256_add_epi32(ordinals, _mm256_and_si256(_mm256_castps_si256(halfway), _mm256_set1_epi32(1)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(ties + col), ordinals);
            }
            q = _mm256_and_ps(q, _mm256_castsi256_ps(valid));
            q = _mm256_min_ps(q, _mm256_set1_ps(7.f));
            const __m256 step = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(exponent, _mm256_set1_epi32(125)), 23));
            __m256i sign = _mm256_slli_epi32(_mm256_and_si256(_mm256_cvtepu8_epi32(code_bytes), _mm256_set1_epi32(8)), 28);
            sign = _mm256_and_si256(sign, _mm256_castps_si256(_mm256_cmp_ps(q, _mm256_setzero_ps(), _CMP_NEQ_OQ)));
            const __m256 value = _mm256_xor_ps(_mm256_mul_ps(q, step), _mm256_castsi256_ps(sign));
            _mm256_storeu_ps(output + (n_start + row) * columns + k_start + col, value);
        }
    }
    return 0;
}
#endif

// Fuse exact E2M1/E8M0 decoding with the ideal BFP4 round trip. Each face row
// spans sixteen N entries at a fixed K. Integer significands retain halfway
// ties exactly, including the smallest E8M0 scales and partial N groups.
extern "C" int reference_dequant_fp4_e8m0_bfp4(
    const uint8_t* packed, const uint8_t* scales, float* output,
    int64_t rows, int64_t columns, int dither, int threads) {
    if (!packed || !scales || !output || rows < 0 || columns < 0 || columns % 32 ||
        threads < 1 || (dither != 0 && dither != 1)) return 1;
    constexpr int units[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    constexpr int unit_exponents[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    int16_t binary_exponents[256][8];
    float reconstructed[256][8];
    for (int scale = 0; scale < 256; ++scale) {
        for (int magnitude = 0; magnitude < 8; ++magnitude) {
            int exponent = magnitude ? scale - 128 + unit_exponents[magnitude] : -1000;
            binary_exponents[scale][magnitude] = scale == 255 || exponent > 127 ? 128 : exponent;
        }
    }
    for (int exponent = -128; exponent <= 127; ++exponent)
        for (int q = 0; q < 8; ++q)
            reconstructed[exponent + 128][q] = std::ldexp(float(q), exponent - 2);
    struct Quantized { uint8_t rounded, lower, tie; } quantized[7][8];
    for (int shift = -4; shift <= 2; ++shift) {
        for (int code = 0; code < 8; ++code) {
            int q, lower, tie = 0;
            if (shift >= 0) {
                q = lower = units[code] << shift;
            } else {
                const int divisor = 1 << -shift;
                lower = units[code] >> -shift;
                const int twice_remainder = (units[code] & (divisor - 1)) * 2;
                tie = twice_remainder == divisor;
                q = lower + int(twice_remainder > divisor || (tie && (lower & 1)));
            }
            quantized[shift + 4][code] = {uint8_t(q > 7 ? 7 : q), uint8_t(lower), uint8_t(tie)};
        }
    }
    const int64_t packed_columns = columns / 2;
    const int64_t scale_columns = columns / 32;
    const int64_t n_groups = (rows + 15) / 16;
    #if defined(__x86_64__) || defined(__i386__)
    const bool avx2 = __builtin_cpu_supports("avx2");
    #endif
    int invalid = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:invalid)
    for (int64_t group = 0; group < n_groups * scale_columns; ++group) {
        const int64_t n_start = (group / scale_columns) * 16;
        const int64_t k_start = (group % scale_columns) * 32;
        const int count = int(rows - n_start < 16 ? rows - n_start : 16);
        #if defined(__x86_64__) || defined(__i386__)
        if (avx2) {
            const int status = dither ? fused_bfp4_tile_avx2<true>(packed, scales, output, n_start, k_start, count, columns)
                                      : fused_bfp4_tile_avx2<false>(packed, scales, output, n_start, k_start, count, columns);
            if (status == 0) continue;
            if (status == 2) { invalid = 1; continue; }
            // Subnormal face scales retain the general integer implementation.
        }
        #endif
        uint8_t scale_codes[16], bytes[16][16];
        int exponents[32], ties[32] = {};
        for (int col = 0; col < 32; ++col) exponents[col] = -1000;
        // Copy contiguous row strips. Writing by row below avoids cache-set
        // thrashing when sixteen N rows share the same L1 cache set.
        for (int row = 0; row < count; ++row) {
            scale_codes[row] = scales[(n_start + row) * scale_columns + k_start / 32];
            std::memcpy(bytes[row], packed + (n_start + row) * packed_columns + k_start / 2, 16);
            for (int col = 0; col < 16; ++col) {
                const uint8_t byte = bytes[row][col];
                const int lo = binary_exponents[scale_codes[row]][byte & 7];
                const int hi = binary_exponents[scale_codes[row]][(byte >> 4) & 7];
                if (lo > exponents[2 * col]) exponents[2 * col] = lo;
                if (hi > exponents[2 * col + 1]) exponents[2 * col + 1] = hi;
            }
        }
        bool nonfinite = false;
        for (int col = 0; col < 32; ++col) {
            nonfinite |= exponents[col] == 128;
            if (exponents[col] == -1000) exponents[col] = 0;
        }
        if (nonfinite) { invalid = 1; continue; }
        for (int row = 0; row < count; ++row) {
            for (int col = 0; col < 32; ++col) {
                const uint8_t byte = bytes[row][col / 2];
                const uint8_t code = (col & 1) ? byte >> 4 : byte & 15;
                const int shift = int(scale_codes[row]) - exponents[col] - 126;
                int q = 0;
                if ((code & 7) && shift >= -4) {
                    const Quantized& entry = quantized[shift + 4][code & 7];
                    q = entry.rounded;
                    if (dither && entry.tie && entry.lower < 7)
                        q = entry.lower + (ties[col]++ & 1);
                }
                const float value = reconstructed[exponents[col] + 128][q];
                output[(n_start + row) * columns + k_start + col] = q && (code & 8) ? -value : value;
            }
        }
    }
    return invalid ? 2 : 0;
}
