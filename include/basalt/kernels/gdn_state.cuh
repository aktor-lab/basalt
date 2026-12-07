#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::gdn_dev {

constexpr int kGdnS = 128;
constexpr int kGdnRG = 4;
constexpr int kGdnRPG = kGdnS / kGdnRG;

template<bool FP16S>
__host__ __device__ __forceinline__ size_t state_data_words(int heads) {
    if constexpr (FP16S) {
        const size_t mat_words = (size_t) kGdnS * heads * kGdnS / 2;
        const size_t sc_words = (size_t) kGdnRG * heads * kGdnS / 4;
        return mat_words + sc_words;
    } else {
        return (size_t) kGdnS * heads * kGdnS;
    }
}

__device__ __forceinline__ const uint8_t* scale_ptr(const float* state, int heads) {
    return reinterpret_cast<const uint8_t*>(state + (size_t) kGdnS * heads * kGdnS / 2);
}

__device__ __forceinline__ uint8_t* scale_ptr(float* state, int heads) {
    return reinterpret_cast<uint8_t*>(state + (size_t) kGdnS * heads * kGdnS / 2);
}

// E8M0 exponent scale: se == 0 -> +0.0f; se in [1, 240] -> exact power-of-two 2^(se - 127).
__device__ __forceinline__ float e8m0_to_scale(uint8_t se) {
    return __uint_as_float((uint32_t) se << 23);
}

// Exact power-of-two E8M0 scale so amax * inv_scale lies in [2^14, 2^15) = [16384, 32768) for normal amax.
// Zero divisions, zero double-rounding, full 10-bit FP16 mantissa across ~8.7 decades below amax.
__device__ __forceinline__ void e8m0_from_amax(float amax, uint8_t& se, float& inv_sc) {
    const uint32_t bits = __float_as_uint(amax);
    if (bits == 0u) {
        se = 0;
        inv_sc = 0.0f;
        return;
    }
    const int e = (int) ((bits >> 23) & 0xFFu);
    int s_exp = e - 14;
    if (s_exp < 1) s_exp = 1;
    if (s_exp > 240) s_exp = 240;
    se = (uint8_t) s_exp;
    inv_sc = __uint_as_float((uint32_t) (254 - s_exp) << 23);
}

__device__ __forceinline__ void state_load_fp16s(const float* state, int heads, int rg, int head, int col,
                                                 float (&s)[kGdnRPG]) {
    const uint8_t se = scale_ptr(state, heads)[((size_t) rg * heads + head) * kGdnS + col];
    const float sc = e8m0_to_scale(se);
    const __half* hbase =
        reinterpret_cast<const __half*>(state) + ((size_t) (rg * kGdnRPG) * heads + head) * kGdnS + col;
    const size_t row_stride = (size_t) heads * kGdnS;
#pragma unroll
    for (int r = 0; r < kGdnRPG; ++r) s[r] = __half2float(hbase[r * row_stride]) * sc;
}

__device__ __forceinline__ void state_store_fp16s(float* state, int heads, int rg, int head, int col,
                                                  const float (&s)[kGdnRPG]) {
    float amax = 0.0f;
#pragma unroll
    for (int r = 0; r < kGdnRPG; ++r) amax = fmaxf(amax, fabsf(s[r]));
    uint8_t se;
    float inv_sc;
    e8m0_from_amax(amax, se, inv_sc);
    scale_ptr(state, heads)[((size_t) rg * heads + head) * kGdnS + col] = se;
    __half* hbase =
        reinterpret_cast<__half*>(state) + ((size_t) (rg * kGdnRPG) * heads + head) * kGdnS + col;
    const size_t row_stride = (size_t) heads * kGdnS;
#pragma unroll
    for (int r = 0; r < kGdnRPG; ++r) hbase[r * row_stride] = __float2half_rn(s[r] * inv_sc);
}

}  // namespace basalt::kernels::gdn_dev
