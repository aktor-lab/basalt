// src/kernels/cuda/dequant_bf16.cu - see include/basalt/kernels/dequant_bf16.hpp.
//
// Arithmetic transcribed from ggml/src/ggml-quants.c at the pinned llama.cpp (MIT License, Copyright (c) 2023-2026
// The ggml authors): dequantize_row_q2_0/q4_0/q5_0/q8_0/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include "basalt/kernels/packed_byte.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    // a NaN (a NaN scale in the block) stays a quiet NaN, as in ggml_compute_fp32_to_bf16 and `bf16_from_f32`:
    // the rounding add below would carry it into -0 or inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);          // round to nearest even
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ void put(uint16_t* o, int i, float v) { o[i] = f2bf(v); }
struct H16 { uint16_t v; };
__device__ __forceinline__ void put(H16* o, int i, float v) { o[i].v = __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ void put(float* o, int i, float v) { o[i] = v; }

__constant__ int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// One 32-element group `g` (row-major over the whole slice); `out` points at that group's 32 outputs.
template <int TYPE, typename T>
__device__ __forceinline__ void group32(const uint8_t* row_blocks, int gi_in_row, T* out) {
    if constexpr (TYPE == 42) {                                   // Q2_0: 64 per block of 18 B
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 2) * 18;
        const float d = h2f(b);
        const int e0 = (gi_in_row % 2) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + e / 4] >> ((e % 4) * 2)) & 3;
            put(out, j, (float) (q - 1) * d);
        }
    } else if constexpr (TYPE == 2) {                              // Q4_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, (float) ((b[2 + j] & 0x0F) - 8) * d);
            put(out, j + 16, (float) ((b[2 + j] >> 4) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {                              // Q5_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 22;
        const float d = h2f(b);
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) << 4) & 0x10;
            const int xh1 = (qh >> (j + 12)) & 0x10;
            put(out, j, (float) (((b[6 + j] & 0x0F) | xh0) - 16) * d);
            put(out, j + 16, (float) (((b[6 + j] >> 4) | xh1) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {                              // Q5_1
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 24;
        const float d = h2f(b), m = h2f(b + 2);
        const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) |
                            ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) & 1) << 4;
            const int xh1 = ((qh >> (j + 16)) & 1) << 4;
            put(out, j, (float) ((b[8 + j] & 15) | xh0) * d + m);
            put(out, j + 16, (float) ((b[8 + j] >> 4) | xh1) * d + m);
        }
    } else if constexpr (TYPE == 8) {                              // Q8_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 34;
        const float d = h2f(b);
        for (int j = 0; j < 32; ++j) put(out, j, (float) (int8_t) b[2 + j] * d);
    } else if constexpr (TYPE == 20) {                             // IQ4_NL
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, d * (float) kv_iq4nl[b[2 + j] & 0xf]);
            put(out, j + 16, d * (float) kv_iq4nl[b[2 + j] >> 4]);
        }
    } else if constexpr (TYPE == 11) {                             // Q3_K: hmask[32] qs[64] scales[12] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 110;
        const int gi = gi_in_row % 8, n = gi / 4, jj = gi % 4;
        const uint8_t* hm = b;
        const uint8_t* q = b + 32 + n * 32;
        const uint8_t* sc = b + 96;
        const float d_all = h2f(b + 108);
        uint32_t aux[4];
        memcpy(aux, sc, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int shift = 2 * jj;
        const uint8_t m = (uint8_t) (1u << (n * 4 + jj));
        for (int t = 0; t < 32; ++t) {
            const int is = n * 8 + jj * 2 + (t >= 16 ? 1 : 0);
            const float dl = d_all * (float) (packed_s8(aux[is >> 2], is & 3) - 32);
            put(out, t, dl * (float) ((int) ((q[t] >> shift) & 3) - ((hm[t] & m) ? 0 : 4)));
        }
    } else if constexpr (TYPE == 12) {                             // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64;
        for (int l = 0; l < 32; ++l) put(out, l, d1 * (float) (hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
    } else if constexpr (TYPE == 13) {                             // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
        for (int l = 0; l < 32; ++l) {
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            put(out, l, d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {                             // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put(out, l, d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    } else if constexpr (TYPE == 23) {                             // IQ4_XS: d scales_h scales_l[4] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            put(out, j, dl * (float) kv_iq4nl[qs[j] & 0xf]);
            put(out, j + 16, dl * (float) kv_iq4nl[qs[j] >> 4]);
        }
    }
}

__device__ __forceinline__ uint32_t load_u32_even_smem(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

template <typename T>
__device__ __forceinline__ uint16_t cvt_q6k_16(float v);

template <>
__device__ __forceinline__ uint16_t cvt_q6k_16<uint16_t>(float v) { return f2bf(v); }

template <>
__device__ __forceinline__ uint16_t cvt_q6k_16<H16>(float v) { return __half_as_ushort(__float2half_rn(v)); }

template <typename T>
__device__ __forceinline__ void store_8_q6k(uint32_t ql0, uint32_t ql1, uint32_t qh0, uint32_t qh1,
                                            int ql_shift, int qh_shift, float dl, T* out_lane) {
    const uint32_t q4_0 = ((ql0 >> ql_shift) & 0x0F0F0F0Fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
    const uint32_t q4_1 = ((ql1 >> ql_shift) & 0x0F0F0F0Fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
    if constexpr (sizeof(T) == 2) {
        auto pack2 = [&](uint32_t q4, int s0, int s1) -> uint32_t {
            const float v0 = dl * (float) ((int) ((q4 >> s0) & 0xFFu) - 32);
            const float v1 = dl * (float) ((int) ((q4 >> s1) & 0xFFu) - 32);
            return (uint32_t) cvt_q6k_16<T>(v0) | ((uint32_t) cvt_q6k_16<T>(v1) << 16);
        };
        uint4 packed;
        packed.x = pack2(q4_0, 0, 8);
        packed.y = pack2(q4_0, 16, 24);
        packed.z = pack2(q4_1, 0, 8);
        packed.w = pack2(q4_1, 16, 24);
        *reinterpret_cast<uint4*>(out_lane) = packed;
    } else {
        float4 f0, f1;
        f0.x = dl * (float) ((int) ((q4_0 >> 0) & 0xFFu) - 32);
        f0.y = dl * (float) ((int) ((q4_0 >> 8) & 0xFFu) - 32);
        f0.z = dl * (float) ((int) ((q4_0 >> 16) & 0xFFu) - 32);
        f0.w = dl * (float) ((int) ((q4_0 >> 24) & 0xFFu) - 32);
        f1.x = dl * (float) ((int) ((q4_1 >> 0) & 0xFFu) - 32);
        f1.y = dl * (float) ((int) ((q4_1 >> 8) & 0xFFu) - 32);
        f1.z = dl * (float) ((int) ((q4_1 >> 16) & 0xFFu) - 32);
        f1.w = dl * (float) ((int) ((q4_1 >> 24) & 0xFFu) - 32);
        float4* dst = reinterpret_cast<float4*>(out_lane);
        dst[0] = f0;
        dst[1] = f1;
    }
}

// Warp-cooperative Q6_K super-block dequantization: 8 warps (256 threads) per CTA cooperatively
// load 8 contiguous 210-byte super-blocks (1680 B = 105 uint4) via coalesced 128-bit LDG into
// 1.7 KiB SMEM, then each lane unpacks 8 contiguous elements and writes coalesced 128-bit STG.
template <typename T>
__global__ void dequant_q6k_cta_smem(const uint8_t* __restrict__ base_blocks, int64_t total_blocks,
                                     T* __restrict__ out) {
    __shared__ __align__(16) uint8_t smem[1696];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t sb0 = (int64_t) blockIdx.x << 3;
    const int64_t rem = total_blocks - sb0;
    if (rem <= 0) return;

    const uint8_t* tile_src = base_blocks + sb0 * 210;
    const int gi = lane >> 2;
    const int n = gi >> 2;
    const int qu = gi & 3;
    const int l0 = (lane & 3) * 8;
    const int is = (lane & 2) >> 1;
    const int ql_off = 64 * n + ((qu & 1) ? 32 : 0) + l0;
    const int qh_off = 128 + 32 * n + l0;
    const int sc_off = 192 + 8 * n + 2 * qu + is;
    const int ql_shift = (qu >> 1) * 4;
    const int qh_shift = qu * 2;

    if (rem >= 8) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(tile_src);
        const int mis = (int) (addr & 15u);
        if (mis == 0) {
            if (tid < 105) {
                reinterpret_cast<uint4*>(smem)[tid] = reinterpret_cast<const uint4*>(tile_src)[tid];
            }
        } else {
            const uint4* aligned_src = reinterpret_cast<const uint4*>(addr & ~uintptr_t(15));
            if (tid < 106) {
                reinterpret_cast<uint4*>(smem)[tid] = aligned_src[tid];
            }
        }
        __syncthreads();

        const uint8_t* sb_ptr = smem + mis + warp * 210;
        const uint32_t ql0 = load_u32_even_smem(sb_ptr + ql_off);
        const uint32_t ql1 = load_u32_even_smem(sb_ptr + ql_off + 4);
        const uint32_t qh0 = load_u32_even_smem(sb_ptr + qh_off);
        const uint32_t qh1 = load_u32_even_smem(sb_ptr + qh_off + 4);
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(sb_ptr + 208)));
        const float dl = d * (float) (*reinterpret_cast<const int8_t*>(sb_ptr + sc_off));
        store_8_q6k<T>(ql0, ql1, qh0, qh1, ql_shift, qh_shift, dl, out + (sb0 + warp) * 256 + lane * 8);
    } else {
        const int total_u16 = (int) (rem * 105);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(tile_src);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(smem);
        for (int i = tid; i < total_u16; i += 256) dst16[i] = src16[i];
        __syncthreads();

        if (warp < rem) {
            const uint8_t* sb_ptr = smem + warp * 210;
            const uint32_t ql0 = load_u32_even_smem(sb_ptr + ql_off);
            const uint32_t ql1 = load_u32_even_smem(sb_ptr + ql_off + 4);
            const uint32_t qh0 = load_u32_even_smem(sb_ptr + qh_off);
            const uint32_t qh1 = load_u32_even_smem(sb_ptr + qh_off + 4);
            const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(sb_ptr + 208)));
            const float dl = d * (float) (*reinterpret_cast<const int8_t*>(sb_ptr + sc_off));
            store_8_q6k<T>(ql0, ql1, qh0, qh1, ql_shift, qh_shift, dl, out + (sb0 + warp) * 256 + lane * 8);
        }
    }
}

// One thread per 32-value group.  VEC: the group's outputs are collected in registers and written as 16-byte stores
// (the destination is 16-byte aligned and a group is 32 values), instead of 32 scalar stores.
template <int TYPE, typename T, bool VEC>
__global__ void dequant_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                               int64_t groups_per_row, T* __restrict__ out) {
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * groups_per_row) return;
    const int64_t r = g / groups_per_row, gi = g % groups_per_row;
    const uint8_t* row = blocks + (row0 + r) * row_bytes;
    if constexpr (VEC) {
        T tmp[32];
        group32<TYPE>(row, (int) gi, tmp);
        constexpr int n16 = 32 * (int) sizeof(T) / 16;
        const uint4* src = reinterpret_cast<const uint4*>(tmp);
        uint4* dst = reinterpret_cast<uint4*>(out + g * 32);
#pragma unroll
        for (int i = 0; i < n16; ++i) dst[i] = src[i];
    } else {
        group32<TYPE>(row, (int) gi, out + g * 32);
    }
}

bool geometry(int type, int& block_elems, int& block_bytes) {
    switch (type) {
    case 2: block_elems = 32; block_bytes = 18; return true;
    case 6: block_elems = 32; block_bytes = 22; return true;
    case 7: block_elems = 32; block_bytes = 24; return true;
    case 8: block_elems = 32; block_bytes = 34; return true;
    case 20: block_elems = 32; block_bytes = 18; return true;
    case 11: block_elems = 256; block_bytes = 110; return true;
    case 12: block_elems = 256; block_bytes = 144; return true;
    case 13: block_elems = 256; block_bytes = 176; return true;
    case 14: block_elems = 256; block_bytes = 210; return true;
    case 23: block_elems = 256; block_bytes = 136; return true;
    case 42: block_elems = 64; block_bytes = 18; return true;
    default: return false;
    }
}

template <typename T>
void launch(int type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, T* out, void* stream) {
    int be = 0, bb = 0;
    if (!geometry(type, be, bb) || cols % be != 0 || rows <= 0) {
        basalt::log::error("basalt", "dequant: unsupported type %d or shape %lld x %lld", type, (long long) rows,
                     (long long) cols);
        std::exit(1);
    }
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32, total = rows * gpr;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    const uint8_t* p = (const uint8_t*) blocks;
    cudaStream_t st = (cudaStream_t) stream;
const bool vec = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
#define DEQUANT_CASE(TY) \
    if (vec) dequant_kernel<TY, T, true><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out); \
    else dequant_kernel<TY, T, false><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out); \
    break
    switch (type) {
    case 2: DEQUANT_CASE(2);
    case 6: DEQUANT_CASE(6);
    case 7: DEQUANT_CASE(7);
    case 8: DEQUANT_CASE(8);
    case 11: DEQUANT_CASE(11);
    case 12: DEQUANT_CASE(12);
    case 13: DEQUANT_CASE(13);
    case 14:
        if (vec) {
            const int64_t total_blocks = rows * (cols / 256);
            const unsigned q6k_grid = (unsigned) ((total_blocks + 7) >> 3);
            dequant_q6k_cta_smem<T><<<q6k_grid, 256, 0, st>>>(p + row0 * row_bytes, total_blocks, out);
        } else {
            dequant_kernel<14, T, false><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out);
        }
        break;
    case 20: DEQUANT_CASE(20);
    case 23: DEQUANT_CASE(23);
    case 42: DEQUANT_CASE(42);
    }
#undef DEQUANT_CASE
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dequant launch: %s", cudaGetErrorString(e)); std::exit(1); }
}

// Single-pass-read Q6_K -> per-row symmetric INT8 (codes + FP32 scale = amax / 127).
// Each warp decodes SB_PER_WARP 256-element Q6_K super-blocks into registers, reduces row amax,
// and writes coalesced 32-byte warp runs directly from registers (0 intermediate memory, 0 spills).
template <int NWARPS, int SB_PER_WARP>
__global__ void __launch_bounds__(NWARPS * 32) dequant_q6k_i8_kernel(
    const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t cols,
    int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = (int64_t) blockIdx.x;
    const uint8_t* row = blocks + (row0 + r) * row_bytes;
    int8_t* dst = codes + r * cols;
    const int warp = threadIdx.x >> 5, l = threadIdx.x & 31, is = l >> 4;
    float v[SB_PER_WARP][8];
    float a = 0.0f;
#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb = warp + s * NWARPS;
        const uint8_t* b = row + (size_t) sb * 210;
        const float d = h2f(b + 208);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = b + 64 * n;
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
            const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
            const int q0 = (ql0 & 0xF) | (((qhv >> 0) & 3) << 4);
            const int q1 = (ql1 & 0xF) | (((qhv >> 2) & 3) << 4);
            const int q2 = (ql0 >> 4) | (((qhv >> 4) & 3) << 4);
            const int q3 = (ql1 >> 4) | (((qhv >> 6) & 3) << 4);
            const float x0 = d * (float) sc[is + 0] * (float) (q0 - 32);
            const float x1 = d * (float) sc[is + 2] * (float) (q1 - 32);
            const float x2 = d * (float) sc[is + 4] * (float) (q2 - 32);
            const float x3 = d * (float) sc[is + 6] * (float) (q3 - 32);
            v[s][4 * n + 0] = x0;
            v[s][4 * n + 1] = x1;
            v[s][4 * n + 2] = x2;
            v[s][4 * n + 3] = x3;
            a = fmaxf(a, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
        }
    }
    __shared__ float red[NWARPS];
    const float amax = basalt::prefill::i8::block_amax<NWARPS * 32>(a, red);
    const float inv = basalt::prefill::i8::row_inv(amax);
#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb = warp + s * NWARPS;
        int8_t* base = dst + sb * 256 + l;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            base[n * 128 + 0] = basalt::prefill::i8::code(v[s][4 * n + 0], inv);
            base[n * 128 + 32] = basalt::prefill::i8::code(v[s][4 * n + 1], inv);
            base[n * 128 + 64] = basalt::prefill::i8::code(v[s][4 * n + 2], inv);
            base[n * 128 + 96] = basalt::prefill::i8::code(v[s][4 * n + 3], inv);
        }
    }
    if (threadIdx.x == 0) scales[r] = basalt::prefill::i8::row_scale(amax);
}

// General 2-pass Q6_K -> per-row symmetric INT8 for arbitrary cols % 256 == 0 (0 local arrays, 0 spills).
__global__ void __launch_bounds__(256) dequant_q6k_i8_gen_kernel(
    const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t cols,
    int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = (int64_t) blockIdx.x;
    const uint8_t* row = blocks + (row0 + r) * row_bytes;
    int8_t* dst = codes + r * cols;
    const int warp = threadIdx.x >> 5, l = threadIdx.x & 31, is = l >> 4;
    const int nsb = (int) (cols >> 8);
    float a = 0.0f;
    for (int sb = warp; sb < nsb; sb += 8) {
        const uint8_t* b = row + (size_t) sb * 210;
        const float d = h2f(b + 208);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = b + 64 * n;
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
            const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
            const float x0 = d * (float) sc[is + 0] * (float) (((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
            const float x1 = d * (float) sc[is + 2] * (float) (((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
            const float x2 = d * (float) sc[is + 4] * (float) (((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32);
            const float x3 = d * (float) sc[is + 6] * (float) (((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32);
            a = fmaxf(a, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
        }
    }
    __shared__ float red[8];
    const float amax = basalt::prefill::i8::block_amax<256>(a, red);
    const float inv = basalt::prefill::i8::row_inv(amax);
    for (int sb = warp; sb < nsb; sb += 8) {
        const uint8_t* b = row + (size_t) sb * 210;
        const float d = h2f(b + 208);
        int8_t* base = dst + sb * 256 + l;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = b + 64 * n;
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
            const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
            const float x0 = d * (float) sc[is + 0] * (float) (((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
            const float x1 = d * (float) sc[is + 2] * (float) (((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
            const float x2 = d * (float) sc[is + 4] * (float) (((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32);
            const float x3 = d * (float) sc[is + 6] * (float) (((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32);
            base[n * 128 + 0] = basalt::prefill::i8::code(x0, inv);
            base[n * 128 + 32] = basalt::prefill::i8::code(x1, inv);
            base[n * 128 + 64] = basalt::prefill::i8::code(x2, inv);
            base[n * 128 + 96] = basalt::prefill::i8::code(x3, inv);
        }
    }
    if (threadIdx.x == 0) scales[r] = basalt::prefill::i8::row_scale(amax);
}

// Q8_0 -> per-row symmetric INT8 (0 local arrays, 0 spills).
__global__ void __launch_bounds__(256) dequant_q80_i8_kernel(
    const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t cols,
    int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = (int64_t) blockIdx.x;
    const uint8_t* row = blocks + (row0 + r) * row_bytes;
    int8_t* dst = codes + r * cols;
    const int warp = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int nb = (int) (cols >> 5);
    float a = 0.0f;
    for (int bi = warp; bi < nb; bi += 8) {
        const uint8_t* b = row + (size_t) bi * 34;
        const float v = (float) (int8_t) b[2 + l] * h2f(b);
        a = fmaxf(a, fabsf(v));
    }
    __shared__ float red[8];
    const float amax = basalt::prefill::i8::block_amax<256>(a, red);
    const float inv = basalt::prefill::i8::row_inv(amax);
    for (int bi = warp; bi < nb; bi += 8) {
        const uint8_t* b = row + (size_t) bi * 34;
        const float v = (float) (int8_t) b[2 + l] * h2f(b);
        dst[bi * 32 + l] = basalt::prefill::i8::code(v, inv);
    }
    if (threadIdx.x == 0) scales[r] = basalt::prefill::i8::row_scale(amax);
}

}  // namespace

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return geometry(ggml_type, a, b);
}

namespace {
// the i-quant formats (llama.cpp's dequantizers, iq_kernels.cu)
bool iq_only(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29; }
}  // namespace

void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    launch<uint16_t>(ggml_type, blocks, row0, rows, cols, out, stream);
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f32(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<float>(ggml_type, blocks, row0, rows, cols, out, stream);
}

bool dequant_i8_supported(int ggml_type) noexcept {
    return ggml_type == 14 || ggml_type == 8;
}

void dequant_i8(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes,
                float* scales, void* stream) {
    int be = 0, bb = 0;
    if (!dequant_i8_supported(ggml_type) || !geometry(ggml_type, be, bb) || cols % be != 0 || rows <= 0) {
        basalt::log::error("basalt", "dequant_i8: unsupported type %d or shape %lld x %lld", ggml_type,
                           (long long) rows, (long long) cols);
        std::exit(1);
    }
    const int64_t row_bytes = (cols / be) * bb;
    const uint8_t* p = (const uint8_t*) blocks;
    cudaStream_t st = (cudaStream_t) stream;
    if (ggml_type == 14) {
        if (cols == 2048) {
            dequant_q6k_i8_kernel<8, 1><<<(unsigned) rows, 256, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
        } else if (cols == 4096) {
            dequant_q6k_i8_kernel<8, 2><<<(unsigned) rows, 256, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
        } else if (cols == 512) {
            dequant_q6k_i8_kernel<2, 1><<<(unsigned) rows, 64, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
        } else if (cols == 1024) {
            dequant_q6k_i8_kernel<4, 1><<<(unsigned) rows, 128, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
        } else if (cols == 2560) {
            dequant_q6k_i8_kernel<10, 1><<<(unsigned) rows, 320, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
        } else {
            dequant_q6k_i8_gen_kernel<<<(unsigned) rows, 256, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
        }
    } else {
        dequant_q80_i8_kernel<<<(unsigned) rows, 256, 0, st>>>(p, row_bytes, row0, cols, codes, scales);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dequant_i8 launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
