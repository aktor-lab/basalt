// src/models/nemochonk/kernels/exl3_linear.cu - High-BW dense EXL3 linear GEMM (8-warp 1-band/warp layout,
// single-kernel DRAM-overlapped fused input FWHT_128 + suh prep for K2=8 T=1..32 with Blackwell PDL overlap,
// zero-barrier warp-paired FWHT_128 + svh + Clamped-ReLU^2 epilogue, K2=8 256-bit v8.u32 warp-shuffle path,
// K2=12 software-pipelined warp-sync SMEM path with L2::evict_first + PDL, SM-aware divisor-balanced deterministic
// ticketed Split-K with cacheline-padded tickets) and FP16x2 SIMD BF16 prefill dequantizer.
//
// Trellis layout and mul1 codebook follow ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp; see THIRD_PARTY_LICENSES).
#include "models/nemochonk/kernels/exl3_linear.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "models/nemochonk/overlay.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::models::nemochonk {
namespace {

constexpr int kHad = kernels::cpu::kExl3Had;  // 128
constexpr uint32_t kMul1 = kernels::cpu::kExl3Mul1;
constexpr int kMaxTicketSlots = 4096;

struct u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_v8_u32_ef(const void* ptr) {
    u32x8 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
          "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
        : "l"(ptr));
#else
    const uint4* p4 = static_cast<const uint4*>(ptr);
    const uint4 lo = __ldcs(p4);
    const uint4 hi = __ldcs(p4 + 1);
    out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
    out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
#endif
    return out;
}

__device__ __forceinline__ uint4 ld_v4_u32_ef(const void* ptr) {
    return __ldcs(static_cast<const uint4*>(ptr));
}

__host__ __device__ constexpr int step_end(int k2, int t) {
    return (k2 % 2 == 0) ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + ((t % 2 == 0) ? (k2 / 2) : 0);
}

__device__ __forceinline__ float mul1_f32(uint32_t state) {
    const uint32_t s = __dp4a(state * kMul1, 0x01010101u, 0x6400u);
    return __half2float(__hfma(__ushort_as_half(static_cast<unsigned short>(s)),
                               __ushort_as_half(static_cast<unsigned short>(0x1eee)),
                               __ushort_as_half(static_cast<unsigned short>(0xc931))));
}

__device__ __forceinline__ __half2 mul1_h2(uint32_t st0, uint32_t st1) {
    const uint32_t s0 = __dp4a(st0 * kMul1, 0x01010101u, 0x6400u);
    const uint32_t s1 = __dp4a(st1 * kMul1, 0x01010101u, 0x6400u);
    const uint32_t p = __byte_perm(s0, s1, 0x5410);
    const __half2 k_inv = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
    const __half2 k_bias = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
    return __hfma2(*reinterpret_cast<const __half2*>(&p), k_inv, k_bias);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * kMul1, 0x01010101u, 0x6400u);
    const __half2 k_inv = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
    const __half2 k_bias = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
    constexpr int kStep[4] = {0, 4, 2, 6};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
        const __half2 w = __hfma2(*reinterpret_cast<const __half2*>(&p), k_inv, k_bias);
        a[r] = *reinterpret_cast<const uint32_t*>(&w);
    }
}

__device__ __forceinline__ void states8_k2_8_from_pair(uint32_t w_cur, uint32_t w_prev, uint32_t (&st)[8]) {
    const uint32_t v0 = __funnelshift_r(w_cur, w_prev, 16);
    st[0] = (v0 >> 12) & 0xffffu;
    st[1] = (v0 >> 8) & 0xffffu;
    st[2] = (v0 >> 4) & 0xffffu;
    st[3] = v0 & 0xffffu;
    st[4] = (w_cur >> 12) & 0xffffu;
    st[5] = (w_cur >> 8) & 0xffffu;
    st[6] = (w_cur >> 4) & 0xffffu;
    st[7] = w_cur & 0xffffu;
}

template <int K2>
__device__ __forceinline__ uint64_t window64_ptr(const uint32_t* tile, int e) {
    constexpr int W = 4 * K2;
    const int hi = (e - 1) >> 5;
    const int s = ((hi + 1) << 5) - e;
    const int m1 = (hi == 0) ? (W - 1) : (hi - 1);
    const int m2 = (m1 == 0) ? (W - 1) : (m1 - 1);
    const uint64_t w = (static_cast<uint64_t>(tile[m1]) << 32) | tile[hi];
    return (w >> s) | ((static_cast<uint64_t>(tile[m2]) << 32) << (32 - s));
}

template <int K2>
__device__ __forceinline__ uint32_t window32_ptr(const uint32_t* tile, int e) {
    constexpr int W = 4 * K2;
    const int hi = (e - 1) >> 5;
    const int s = ((hi + 1) << 5) - e;
    const int m1 = (hi == 0) ? (W - 1) : (hi - 1);
    return __funnelshift_r(tile[hi], tile[m1], s);
}

template <int K2>
__device__ __forceinline__ void states8_generic(const uint32_t* tile, int lane, uint32_t (&st)[8]) {
    const int e0 = 4 * lane * K2;
    constexpr int kEnd[8] = {
        step_end(K2, 0), step_end(K2, 1), step_end(K2, 2), step_end(K2, 3),
        step_end(K2, 4), step_end(K2, 5), step_end(K2, 6), step_end(K2, 7),
    };
    if constexpr (kEnd[7] - kEnd[0] + 16 <= 32) {
        const uint32_t v = window32_ptr<K2>(tile, e0 + kEnd[7]);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = (v >> (kEnd[7] - kEnd[i])) & 0xffffu;
    } else if constexpr (kEnd[3] - kEnd[0] + 16 <= 32 && kEnd[7] - kEnd[4] + 16 <= 32) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t v = window32_ptr<K2>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint64_t v = window64_ptr<K2>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                st[4 * g + i] = static_cast<uint32_t>(v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
            }
        }
    }
}

// Double-buffered 128-lane Hadamard stage: five intra-warp shuffle stages plus two cross-warp
// SMEM stages with 2 CTA barriers (requires 256 scratch floats).
__device__ __forceinline__ float fwht128_stage(float v, float* sm256, int tx) {
    constexpr float kScale = 0.08838834764831845f;
    const int lane = tx & 31;
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (lane & len) ? (o - v) : (v + o);
    }
    sm256[tx] = v;
    __syncthreads();
    const float o32 = sm256[tx ^ 32];
    v = (tx & 32) ? (o32 - v) : (v + o32);
    sm256[kHad + tx] = v;
    __syncthreads();
    const float o64 = sm256[kHad + (tx ^ 64)];
    v = (tx & 64) ? (o64 - v) : (v + o64);
    return v * kScale;
}

// Single-warp (32-lane) paired-element bit-exact FWHT_128.
// Lane l holds elements [2*l, 2*l+1, 2*l+64, 2*l+65] for vectorized 32-bit loads/stores and zero CTA barriers.
__device__ __forceinline__ void fwht128_warp_pair(float (&v)[4], int lane) {
    constexpr float kScale = 0.08838834764831845f;
    {
        const float a0 = v[0], b0 = v[1];
        v[0] = a0 + b0;
        v[1] = a0 - b0;
        const float a1 = v[2], b1 = v[3];
        v[2] = a1 + b1;
        v[3] = a1 - b1;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = neg ? (o - v[k]) : (v[k] + o);
        }
    }
    {
        const float a0 = v[0], b0 = v[2];
        v[0] = a0 + b0;
        v[2] = a0 - b0;
        const float a1 = v[1], b1 = v[3];
        v[1] = a1 + b1;
        v[3] = a1 - b1;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= kScale;
}

__device__ __forceinline__ float apply_clamped_relu2(float v, float s) {
    if (v <= 0.0f) return 0.0f;
    const float c = s * tanhf(v / s);
    return c * c;
}

struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;
};

__device__ __forceinline__ int frag_pos(int i) {
    const int r = i & 15;
    const int t = (r & 7) >> 1;
    const int j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

__device__ __forceinline__ void exl3_dense_prep_stage(
    unsigned bx, unsigned by, unsigned tx, float* sm256, float* smax,
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh,
    ActRef a, int K) {
    kernels::pdl_launch_dependents();
    const int b = static_cast<int>(bx);
    const int row = static_cast<int>(by);
    const int i = b * kHad + static_cast<int>(tx);
    const float v0 = __bfloat162float(x[static_cast<size_t>(row) * K + i]) * __half2float(suh[i]);
    const float v = fwht128_stage(v0, sm256, static_cast<int>(tx));

    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu) - 126 : 0;
    const float s = live ? __uint_as_float(static_cast<uint32_t>(127 + 14 - ex) << 23) : 0.0f;
    const float scaled = v * s;
    const __half h = __float2half_rn(scaled);
    const size_t p = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(b) * kHad + frag_pos(static_cast<int>(tx));
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(scaled - __half2float(h));
    if (tx == 0) {
        a.inv[static_cast<size_t>(row) * static_cast<size_t>(K / kHad) + b] =
            live ? __uint_as_float(static_cast<uint32_t>(127 + ex - 14) << 23) : 0.0f;
    }
}

__global__ void __launch_bounds__(kHad) exl3_dense_prep_kernel(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh, ActRef a, int K) {
    __shared__ float sm[2 * kHad];
    __shared__ float smax[4];
    exl3_dense_prep_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, suh, a, K);
}

// Repack K2=8 trellis [N/16, K/128, 8 tiles, 32 lanes] -> [N/16, K/128, 32 lanes, 8 tiles] for single v8.u32 load.
__device__ __forceinline__ void exl3_k2_8_repack_stage(
    unsigned bx, unsigned tx, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    const size_t base = static_cast<size_t>(bx) * 256u;
    const int tile_i = static_cast<int>(tx) >> 5;  // 0..7
    const int lane = static_cast<int>(tx) & 31;    // 0..31
    dst[base + lane * 8 + tile_i] = src[base + tile_i * 32 + lane];
}

__global__ void __launch_bounds__(256) exl3_k2_8_repack_kernel(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    exl3_k2_8_repack_stage(blockIdx.x, threadIdx.x, src, dst);
}

struct DenseGemmArgs {
    const uint32_t* trellis;
    const __half* suh;
    const __half* svh;
    const __nv_bfloat16* x_raw;
    ActRef x;
    void* y;
    float* splitk;
    int32_t* tickets;
    int T;
    int N;
    int K;
    int ld_y;
    int k_splits;
    int ticket_stride;
    float clamp_relu2_scale;
};

// Deterministic ticketed Split-K store and canonical-order reduction using contiguous [z_off][ob][split][c][128]
// scratch and cacheline-padded ticket counters. Returns true on the final CTA that runs the output epilogue.
template <int BLOCK_T>
__device__ __forceinline__ bool splitk_reduce_stage(
    const DenseGemmArgs& a, int ob, int split_idx, int bz, int t0, int nc, int tx, float* out_sm, int* last_sm) {
    if (a.k_splits <= 1) return true;
    const int n_ob = a.N / kHad;
    const int ticket_idx = bz * n_ob + ob;
    const size_t z_off = static_cast<size_t>(t0) * static_cast<size_t>(a.k_splits) * static_cast<size_t>(a.N);
    float* ob_base = a.splitk + z_off + static_cast<size_t>(ob) * static_cast<size_t>(a.k_splits) * static_cast<size_t>(nc) * kHad;
    float* dst_split = ob_base + static_cast<size_t>(split_idx) * static_cast<size_t>(nc) * kHad;

    if (nc == 1) {
        if (tx < kHad) dst_split[tx] = out_sm[tx];
    } else {
        const int n_f4 = nc * (kHad / 4);
        for (int idx = tx; idx < n_f4; idx += BLOCK_T) {
            reinterpret_cast<float4*>(dst_split)[idx] = reinterpret_cast<const float4*>(out_sm)[idx];
        }
    }
    asm volatile("fence.release.gpu;" ::: "memory");
    __syncthreads();
    if (tx == 0) {
        int prev = 0;
        int32_t* tk_ptr = a.tickets + ticket_idx * a.ticket_stride;
        asm volatile("atom.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk_ptr) : "memory");
        const bool is_last = (prev + 1 == a.k_splits);
        if (is_last) *tk_ptr = 0;
        *last_sm = is_last ? 1 : 0;
    }
    __syncthreads();
    if (*last_sm == 0) return false;
    asm volatile("fence.acquire.gpu;" ::: "memory");

    if (nc == 1) {
        if (tx < kHad) {
            float acc = 0.0f;
            const float* src = ob_base + tx;
#pragma unroll 4
            for (int s = 0; s < a.k_splits; ++s) acc += src[static_cast<size_t>(s) * kHad];
            out_sm[tx] = acc;
        }
    } else {
        const int n_f4 = nc * (kHad / 4);
        for (int idx = tx; idx < n_f4; idx += BLOCK_T) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4* src_f4 = reinterpret_cast<const float4*>(ob_base) + idx;
#pragma unroll 4
            for (int s = 0; s < a.k_splits; ++s) {
                const float4 v = src_f4[static_cast<size_t>(s) * n_f4];
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            reinterpret_cast<float4*>(out_sm)[idx] = acc;
        }
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ void prep_block_warp_pair_with_su(
    const __nv_bfloat16* __restrict__ x_row_blk,
    float2 su0, float2 su1,
    __half* __restrict__ hi_dst,
    __half* __restrict__ lo_dst,
    float* __restrict__ inv_dst,
    int lane) {
    float2 x0, x1;
    if ((reinterpret_cast<uintptr_t>(x_row_blk) & 3u) == 0u) {
        const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(x_row_blk);
        x0 = __bfloat1622float2(__ldg(x2 + lane));
        x1 = __bfloat1622float2(__ldg(x2 + 32 + lane));
    } else {
        x0 = make_float2(__bfloat162float(__ldg(x_row_blk + 2 * lane)),
                         __bfloat162float(__ldg(x_row_blk + 2 * lane + 1)));
        x1 = make_float2(__bfloat162float(__ldg(x_row_blk + 64 + 2 * lane)),
                         __bfloat162float(__ldg(x_row_blk + 64 + 2 * lane + 1)));
    }
    float v[4] = {x0.x * su0.x, x0.y * su0.y, x1.x * su1.x, x1.y * su1.y};
    fwht128_warp_pair(v, lane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const bool live = m >= 0x1p-100f;
    const int ex = live ? static_cast<int>((__float_as_uint(m) >> 23) & 0xffu) - 126 : 0;
    const float s = live ? __uint_as_float(static_cast<uint32_t>(127 + 14 - ex) << 23) : 0.0f;

    const float sc0 = v[0] * s;
    const float sc1 = v[1] * s;
    const float sc2 = v[2] * s;
    const float sc3 = v[3] * s;
    const __half h0 = __float2half_rn(sc0);
    const __half h1 = __float2half_rn(sc1);
    const __half h2 = __float2half_rn(sc2);
    const __half h3 = __float2half_rn(sc3);
    const __half l0 = __float2half_rn(sc0 - __half2float(h0));
    const __half l1 = __float2half_rn(sc1 - __half2float(h1));
    const __half l2 = __float2half_rn(sc2 - __half2float(h2));
    const __half l3 = __float2half_rn(sc3 - __half2float(h3));

    const int fp_pair = frag_pos(2 * lane) >> 1;
    reinterpret_cast<__half2*>(hi_dst)[fp_pair] = __halves2half2(h0, h1);
    reinterpret_cast<__half2*>(hi_dst)[32 + fp_pair] = __halves2half2(h2, h3);
    reinterpret_cast<__half2*>(lo_dst)[fp_pair] = __halves2half2(l0, l1);
    reinterpret_cast<__half2*>(lo_dst)[32 + fp_pair] = __halves2half2(l2, l3);
    if (lane == 0) {
        *inv_dst = live ? __uint_as_float(static_cast<uint32_t>(127 + ex - 14) << 23) : 0.0f;
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void output_epilogue_warp_pair(
    const DenseGemmArgs& a, int ob, int t0, int nc, int warp, int lane, int n_warps, const float* out_sm) {
    const __half2* svh2 = reinterpret_cast<const __half2*>(a.svh + ob * kHad);
    const float2 sv0 = __half22float2(__ldg(svh2 + lane));
    const float2 sv1 = __half22float2(__ldg(svh2 + 32 + lane));
    const bool aligned_bf162 = ((a.ld_y & 1) == 0) && ((reinterpret_cast<uintptr_t>(a.y) & 3u) == 0u);
    for (int c = warp; c < nc; c += n_warps) {
        const float2* row_f2 = reinterpret_cast<const float2*>(out_sm + c * kHad);
        const float2 r0 = row_f2[lane];
        const float2 r1 = row_f2[32 + lane];
        float v[4] = {r0.x, r0.y, r1.x, r1.y};
        fwht128_warp_pair(v, lane);
        float y0 = v[0] * sv0.x;
        float y1 = v[1] * sv0.y;
        float y2 = v[2] * sv1.x;
        float y3 = v[3] * sv1.y;
        if constexpr (!OUT_F32) {
            if (a.clamp_relu2_scale > 0.0f) {
                y0 = apply_clamped_relu2(y0, a.clamp_relu2_scale);
                y1 = apply_clamped_relu2(y1, a.clamp_relu2_scale);
                y2 = apply_clamped_relu2(y2, a.clamp_relu2_scale);
                y3 = apply_clamped_relu2(y3, a.clamp_relu2_scale);
            }
            __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(a.y) + static_cast<size_t>(t0 + c) * a.ld_y + ob * kHad;
            if (aligned_bf162) {
                auto* dst2 = reinterpret_cast<__nv_bfloat162*>(dst);
                dst2[lane] = __floats2bfloat162_rn(y0, y1);
                dst2[32 + lane] = __floats2bfloat162_rn(y2, y3);
            } else {
                dst[2 * lane] = __float2bfloat16_rn(y0);
                dst[2 * lane + 1] = __float2bfloat16_rn(y1);
                dst[64 + 2 * lane] = __float2bfloat16_rn(y2);
                dst[64 + 2 * lane + 1] = __float2bfloat16_rn(y3);
            }
        } else {
            float* dst = static_cast<float*>(a.y) + static_cast<size_t>(t0 + c) * a.ld_y + ob * kHad;
            if (((a.ld_y & 1) == 0) && ((reinterpret_cast<uintptr_t>(a.y) & 7u) == 0u)) {
                auto* dst2 = reinterpret_cast<float2*>(dst);
                dst2[lane] = make_float2(y0, y1);
                dst2[32 + lane] = make_float2(y2, y3);
            } else {
                dst[2 * lane] = y0;
                dst[2 * lane + 1] = y1;
                dst[64 + 2 * lane] = y2;
                dst[64 + 2 * lane + 1] = y3;
            }
        }
    }
}

// Single-token fused K2=8 stage: prefetches initial trellis weights and suh before pdl_wait,
// preps up to 8 input blocks in parallel across warps (1 barrier), and software-pipelines v8.u32 loads.
__device__ void exl3_dense_gemm_fused_k8_t1_stage(
    const DenseGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
    __half* x_sm, float* inv_sm, float* out_sm, int* last_sm) {
    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int ob = static_cast<int>(bx);
    const int split_idx = static_cast<int>(by);
    const int nb = a.K / kHad;
    const int b0 = split_idx * nb / a.k_splits;
    const int b1 = (split_idx + 1) * nb / a.k_splits;
    const bool early_pdl = (b1 - b0 <= 1);
    if (early_pdl) kernels::pdl_launch_dependents();

    const int band = ob * 8 + warp;
    const size_t band_stride = static_cast<size_t>(a.K / 16) * 32u;
    const uint32_t* t_band = a.trellis + static_cast<size_t>(band) * band_stride;

    u32x8 w_cur{};
    if (b0 < b1) {
        w_cur = ld_v8_u32_ef(t_band + static_cast<size_t>(b0) * 256u + lane * 8);
    }
    float2 su0_pre = make_float2(0.0f, 0.0f);
    float2 su1_pre = make_float2(0.0f, 0.0f);
    if (b0 + warp < b1) {
        const __half2* suh2 = reinterpret_cast<const __half2*>(a.suh + (b0 + warp) * kHad);
        su0_pre = __half22float2(__ldg(suh2 + lane));
        su1_pre = __half22float2(__ldg(suh2 + 32 + lane));
    }
    kernels::pdl_wait();

    const int eb0 = (gid >= 4) ? 1 : 0;
    const int prev_lane = (lane - 1) & 31;
    float rh[4] = {0.f, 0.f, 0.f, 0.f};

    for (int b_base = b0; b_base < b1; b_base += 8) {
        const int n_blk = min(8, b1 - b_base);
        if (b_base > b0) {
            w_cur = ld_v8_u32_ef(t_band + static_cast<size_t>(b_base) * 256u + lane * 8);
        }
        if (warp < n_blk) {
            const int b_my = b_base + warp;
            float2 su0 = su0_pre;
            float2 su1 = su1_pre;
            if (b_base > b0) {
                const __half2* suh2 = reinterpret_cast<const __half2*>(a.suh + b_my * kHad);
                su0 = __half22float2(__ldg(suh2 + lane));
                su1 = __half22float2(__ldg(suh2 + 32 + lane));
            }
            prep_block_warp_pair_with_su(
                a.x_raw + b_my * kHad, su0, su1,
                x_sm + (warp * 2 + 0) * kHad,
                x_sm + (warp * 2 + 1) * kHad,
                inv_sm + warp, lane);
        }
        __syncthreads();

#pragma unroll 1
        for (int k = 0; k < n_blk; ++k) {
            u32x8 w_nxt;
            if (k + 1 < n_blk) {
                w_nxt = ld_v8_u32_ef(t_band + static_cast<size_t>(b_base + k + 1) * 256u + lane * 8);
            }
            const uint2* xp = reinterpret_cast<const uint2*>(x_sm + (k * 2 + eb0) * kHad) + tig;
            const float s = inv_sm[k];
            float dh[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t wp = __shfl_sync(0xffffffffu, w_cur.v[i], prev_lane);
                uint32_t st[8], af[4];
                states8_k2_8_from_pair(w_cur.v[i], wp, st);
                tile_frag(st, af);
                const uint2 h0 = xp[4 * i];
                mma16816(dh, af, h0.x, h0.y);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) rh[j] = fmaf(dh[j], s, rh[j]);
            w_cur = w_nxt;
        }
        if (b_base + 8 < b1) __syncthreads();
    }

    if (!early_pdl) kernels::pdl_launch_dependents();

    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) run[j] = rh[j] + __shfl_xor_sync(0xffffffffu, rh[j], 2);
    const int base_o = warp * 16;
    if (tig == 0) {
        out_sm[base_o + gid] = run[0];
        out_sm[base_o + gid + 8] = run[2];
    }
    __syncthreads();

    if (!splitk_reduce_stage<256>(a, ob, split_idx, 0, 0, 1, static_cast<int>(tx), out_sm, last_sm)) return;
    if (warp == 0) {
        output_epilogue_warp_pair<false>(a, ob, 0, 1, 0, lane, 1, out_sm);
    }
}

__global__ void __launch_bounds__(256, 4) exl3_dense_gemm_fused_k8_kernel(DenseGemmArgs a) {
    __shared__ __half x_sm[8 * 2 * kHad];
    __shared__ float inv_sm[8];
    __shared__ float out_sm[kHad];
    __shared__ int last_sm;
    exl3_dense_gemm_fused_k8_t1_stage(a, blockIdx.x, blockIdx.y, threadIdx.x, x_sm, inv_sm, out_sm, &last_sm);
}

// Multi-token fused K2=8 stage (TOK_MODE: 0 = T<=4, 1 = 5..8, 2 = 9..16 per bz chunk):
// double-buffers warp-prepped activations in SMEM (1 barrier/block), overlaps initial trellis loads with
// upstream PDL tail waves, and software-pipelines v8.u32 weight loads across K blocks.
template <int TOK_MODE>
__device__ void exl3_dense_gemm_fused_k8_multi_stage(
    const DenseGemmArgs& a, unsigned bx, unsigned by, unsigned bz, unsigned tx,
    __half* x_sm, float* inv_sm, float* out_sm, int* last_sm) {
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    constexpr int kRows = (TOK_MODE == 0) ? 4 : ((TOK_MODE == 1) ? 8 : 16);

    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int ob = static_cast<int>(bx);
    const int split_idx = static_cast<int>(by);
    const int t0 = static_cast<int>(bz) * 16;
    const int nc = min(16, a.T - t0);
    const int nb = a.K / kHad;
    const int b0 = split_idx * nb / a.k_splits;
    const int b1 = (split_idx + 1) * nb / a.k_splits;
    const bool early_pdl = (b1 - b0 <= 1);
    if (early_pdl) kernels::pdl_launch_dependents();

    const int band = ob * 8 + warp;
    const size_t band_stride = static_cast<size_t>(a.K / 16) * 32u;
    const uint32_t* t_band = a.trellis + static_cast<size_t>(band) * band_stride;

    u32x8 w_cur{};
    if (nc > 0 && b0 < b1) {
        w_cur = ld_v8_u32_ef(t_band + static_cast<size_t>(b0) * 256u + lane * 8);
    }
    kernels::pdl_wait();
    if (nc <= 0) return;

    const int nc0 = min(8, nc);
    const int nc1 = max(0, nc - 8);
    const int eb0_row = kNarrow ? min(gid & 3, nc0 - 1) : min(gid, nc0 - 1);
    const int eb0_slot = (kNarrow && gid >= 4) ? (kRows + eb0_row) : eb0_row;
    const int ec0_0 = kNarrow ? ((2 * tig) & 3) : (2 * tig);
    const int ec1_0 = ec0_0 + 1;
    const int ec0_safe = min(ec0_0, nc0 - 1);
    const int ec1_safe = min(ec1_0, nc0 - 1);
    const int nc1_safe = max(1, nc1);
    const int g1_b_row = 8 + min(gid, nc1_safe - 1);
    const int g1_c0_safe = 8 + min(2 * tig, nc1_safe - 1);
    const int g1_c1_safe = 8 + min(2 * tig + 1, nc1_safe - 1);
    const int prev_lane = (lane - 1) & 31;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rl0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f}, rl1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const int buf = (b - b0) & 1;
            __half* x_buf = x_sm + buf * (2 * kRows * kHad);
            float* inv_buf = inv_sm + buf * kRows;
            if (warp < nc) {
                const __half2* suh2 = reinterpret_cast<const __half2*>(a.suh + b * kHad);
                const float2 su0 = __half22float2(__ldg(suh2 + lane));
                const float2 su1 = __half22float2(__ldg(suh2 + 32 + lane));
                prep_block_warp_pair_with_su(
                    a.x_raw + static_cast<size_t>(t0 + warp) * a.K + b * kHad, su0, su1,
                    x_buf + warp * kHad,
                    x_buf + (kRows + warp) * kHad,
                    inv_buf + warp, lane);
                if constexpr (kTwoGrp) {
                    if (8 + warp < nc) {
                        prep_block_warp_pair_with_su(
                            a.x_raw + static_cast<size_t>(t0 + 8 + warp) * a.K + b * kHad, su0, su1,
                            x_buf + (8 + warp) * kHad,
                            x_buf + (kRows + 8 + warp) * kHad,
                            inv_buf + 8 + warp, lane);
                    }
                }
            }
            __syncthreads();

            u32x8 w_nxt;
            if (b + 1 < b1) {
                w_nxt = ld_v8_u32_ef(t_band + static_cast<size_t>(b + 1) * 256u + lane * 8);
            }

            const uint2* xh0 = reinterpret_cast<const uint2*>(x_buf + eb0_slot * kHad) + tig;
            const uint2* xl0 = reinterpret_cast<const uint2*>(x_buf + (kRows + eb0_row) * kHad) + tig;
            const float s0_0 = inv_buf[ec0_safe];
            const float s1_0 = inv_buf[ec1_safe];
            const uint2* xh1 = kTwoGrp ? (reinterpret_cast<const uint2*>(x_buf + g1_b_row * kHad) + tig) : nullptr;
            const uint2* xl1 = kTwoGrp ? (reinterpret_cast<const uint2*>(x_buf + (kRows + g1_b_row) * kHad) + tig) : nullptr;
            const float s0_1 = kTwoGrp ? inv_buf[g1_c0_safe] : 0.0f;
            const float s1_1 = kTwoGrp ? inv_buf[g1_c1_safe] : 0.0f;

            float dh0[4] = {0.f, 0.f, 0.f, 0.f}, dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f}, dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur.v[i], prev_lane);
                uint32_t st[8], af[4];
                states8_k2_8_from_pair(w_cur.v[i], w_prev, st);
                tile_frag(st, af);
                const uint2 h0 = xh0[4 * i];
                mma16816(dh0, af, h0.x, h0.y);
                if constexpr (!kNarrow) {
                    const uint2 l0 = xl0[4 * i];
                    mma16816(dl0, af, l0.x, l0.y);
                }
                if constexpr (kTwoGrp) {
                    const uint2 h1 = xh1[4 * i];
                    const uint2 l1 = xl1[4 * i];
                    mma16816(dh1, af, h1.x, h1.y);
                    mma16816(dl1, af, l1.x, l1.y);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], (j & 1) ? s1_0 : s0_0, rh0[j]);
                if constexpr (!kNarrow) rl0[j] = fmaf(dl0[j], (j & 1) ? s1_0 : s0_0, rl0[j]);
                if constexpr (kTwoGrp) {
                    rh1[j] = fmaf(dh1[j], (j & 1) ? s1_1 : s0_1, rh1[j]);
                    rl1[j] = fmaf(dl1[j], (j & 1) ? s1_1 : s0_1, rl1[j]);
                }
            }
            w_cur = w_nxt;
        }
    }

    if (!early_pdl) kernels::pdl_launch_dependents();

    auto finish_vec = [&](const float (&rh)[4], const float (&rl)[4], float (&run)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run[j] = rh[j] + (kNarrow ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        }
    };
    float run0[4], run1[4];
    finish_vec(rh0, rl0, run0);
    if constexpr (kTwoGrp) finish_vec(rh1, rl1, run1);

    __syncthreads();
    const int base_o = warp * 16;
    if (!(kNarrow && tig >= 2)) {
        if (ec0_0 < nc0) {
            out_sm[ec0_0 * kHad + base_o + gid] = run0[0];
            out_sm[ec0_0 * kHad + base_o + gid + 8] = run0[2];
        }
        if (ec1_0 < nc0) {
            out_sm[ec1_0 * kHad + base_o + gid] = run0[1];
            out_sm[ec1_0 * kHad + base_o + gid + 8] = run0[3];
        }
    }
    if constexpr (kTwoGrp) {
        const int g1_c0 = 8 + 2 * tig;
        const int g1_c1 = g1_c0 + 1;
        if (g1_c0 < nc) {
            out_sm[g1_c0 * kHad + base_o + gid] = run1[0];
            out_sm[g1_c0 * kHad + base_o + gid + 8] = run1[2];
        }
        if (g1_c1 < nc) {
            out_sm[g1_c1 * kHad + base_o + gid] = run1[1];
            out_sm[g1_c1 * kHad + base_o + gid + 8] = run1[3];
        }
    }
    __syncthreads();

    if (!splitk_reduce_stage<256>(a, ob, split_idx, static_cast<int>(bz), t0, nc, static_cast<int>(tx), out_sm, last_sm)) {
        return;
    }
    output_epilogue_warp_pair<false>(a, ob, t0, nc, warp, lane, 8, out_sm);
}

template <int TOK_MODE>
__global__ void __launch_bounds__(256, TOK_MODE == 2 ? 2 : 4) exl3_dense_gemm_fused_k8_multi_kernel(DenseGemmArgs a) {
    constexpr int kRows = (TOK_MODE == 0) ? 4 : ((TOK_MODE == 1) ? 8 : 16);
    __shared__ union {
        struct {
            __half x_sm[2 * 2 * kRows * kHad];
            float inv_sm[2 * kRows];
        } p;
        float out_sm[kRows * kHad];
    } sm;
    __shared__ int last_sm;
    exl3_dense_gemm_fused_k8_multi_stage<TOK_MODE>(
        a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, sm.p.x_sm, sm.p.inv_sm, sm.out_sm, &last_sm);
}

// Decode one 128-input block (8 tiles) for one band of a warp and issue MMA across 1 or 2 8-token groups.
template <int K2, int TOK_MODE>
__device__ __forceinline__ void run_block_k2(
    const uint32_t* __restrict__ band_base, int b, int lane,
    uint32_t* sm_warp_w,
    const uint2* __restrict__ xh0, const uint2* __restrict__ xl0,
    const uint2* __restrict__ xh1, const uint2* __restrict__ xl1,
    float s0_0, float s1_0, float s0_1, float s1_1,
    float (&rh0)[4], float (&rl0)[4], float (&rh1)[4], float (&rl1)[4]) {
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    float dh0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dh1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (K2 == 12) {
        const uint32_t* tb = band_base + static_cast<size_t>(b) * 384u;
        const u32x8 lo8 = ld_v8_u32_ef(tb + lane * 8);
        const uint4 hi4 = ld_v4_u32_ef(tb + 256 + lane * 4);
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_warp_w[lane * 8 + j] = lo8.v[j];
        sm_warp_w[256 + lane * 4 + 0] = hi4.x;
        sm_warp_w[256 + lane * 4 + 1] = hi4.y;
        sm_warp_w[256 + lane * 4 + 2] = hi4.z;
        sm_warp_w[256 + lane * 4 + 3] = hi4.w;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], a[4];
            states8_generic<12>(sm_warp_w + i * 48, lane, st);
            tile_frag(st, a);
            const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
            mma16816(dh0, a, h0.x, h0.y);
            if constexpr (!kNarrow) {
                const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                mma16816(dl0, a, l0.x, l0.y);
            }
            if constexpr (kTwoGrp) {
                const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                mma16816(dh1, a, h1.x, h1.y);
                mma16816(dl1, a, l1.x, l1.y);
            }
        }
        __syncwarp();
    } else {
        constexpr int W = 4 * K2;
        const uint32_t* tb = band_base + static_cast<size_t>(b) * (8u * W);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], a[4];
            states8_generic<K2>(tb + i * W, lane, st);
            tile_frag(st, a);
            const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
            mma16816(dh0, a, h0.x, h0.y);
            if constexpr (!kNarrow) {
                const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                mma16816(dl0, a, l0.x, l0.y);
            }
            if constexpr (kTwoGrp) {
                const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                mma16816(dh1, a, h1.x, h1.y);
                mma16816(dl1, a, l1.x, l1.y);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        rh0[j] = fmaf(dh0[j], (j & 1) ? s1_0 : s0_0, rh0[j]);
        if constexpr (!kNarrow) rl0[j] = fmaf(dl0[j], (j & 1) ? s1_0 : s0_0, rl0[j]);
        if constexpr (kTwoGrp) {
            rh1[j] = fmaf(dh1[j], (j & 1) ? s1_1 : s0_1, rh1[j]);
            rl1[j] = fmaf(dl1[j], (j & 1) ? s1_1 : s0_1, rl1[j]);
        }
    }
}

// Dense EXL3 stage: 256 threads (8 warps) own one 128-output Hadamard block `ob` (1 band of 16 outputs per warp).
// TOK_MODE: 0 = T_chunk <= 4 (NARROW), 1 = 5..8 (WIDE), 2 = 9..16 (TWO_WIDE reusing weights across 16 tokens).
template <int K2, bool OUT_F32, int TOK_MODE>
__device__ void exl3_dense_gemm_stage(
    const DenseGemmArgs& a, unsigned bx, unsigned by, unsigned bz, unsigned tx,
    float* out_sm, uint32_t* w_sm, int* last_sm) {
    constexpr int W = 4 * K2;
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int ob = static_cast<int>(bx);
    const int split_idx = static_cast<int>(by);
    const int t0 = static_cast<int>(bz) * 16;
    const int nc = min(16, a.T - t0);
    const int nb = a.K / kHad;
    const int b0 = split_idx * nb / a.k_splits;
    const int b1 = (split_idx + 1) * nb / a.k_splits;

    const int band = ob * 8 + warp;
    const size_t band_stride = static_cast<size_t>(a.K / 16) * W;
    const uint32_t* t_band = a.trellis + static_cast<size_t>(band) * band_stride;

    u32x8 w_cur{};
    if constexpr (K2 == 8) {
        if (nc > 0 && b0 < b1) {
            w_cur = ld_v8_u32_ef(t_band + static_cast<size_t>(b0) * 256u + lane * 8);
        }
    }
    kernels::pdl_wait();
    if (nc <= 0) return;

    const int nc0 = min(8, nc);
    const int nc1 = max(0, nc - 8);

    const int eb0 = kNarrow ? (gid & 3) : gid;
    const int ec0_0 = kNarrow ? ((2 * tig) & 3) : (2 * tig);
    const int ec1_0 = ec0_0 + 1;
    const size_t xrow0 = static_cast<size_t>(t0 + min(eb0, nc0 - 1)) * static_cast<size_t>(a.K);
    const uint2* __restrict__ xh0 = reinterpret_cast<const uint2*>(((kNarrow && gid >= 4) ? a.x.lo : a.x.hi) + xrow0) + tig;
    const uint2* __restrict__ xl0 = reinterpret_cast<const uint2*>(a.x.lo + xrow0) + tig;
    const float* __restrict__ inv0_0 = a.x.inv + static_cast<size_t>(t0 + min(ec0_0, nc0 - 1)) * static_cast<size_t>(nb);
    const float* __restrict__ inv1_0 = a.x.inv + static_cast<size_t>(t0 + min(ec1_0, nc0 - 1)) * static_cast<size_t>(nb);

    const int nc1_safe = max(1, nc1);
    const uint2* __restrict__ xh1 = nullptr;
    const uint2* __restrict__ xl1 = nullptr;
    const float* __restrict__ inv0_1 = nullptr;
    const float* __restrict__ inv1_1 = nullptr;
    if constexpr (kTwoGrp) {
        const int row1_b = min(a.T - 1, t0 + 8 + min(gid, nc1_safe - 1));
        const int row1_c0 = min(a.T - 1, t0 + 8 + min(2 * tig, nc1_safe - 1));
        const int row1_c1 = min(a.T - 1, t0 + 8 + min(2 * tig + 1, nc1_safe - 1));
        const size_t xrow1 = static_cast<size_t>(row1_b) * static_cast<size_t>(a.K);
        xh1 = reinterpret_cast<const uint2*>(a.x.hi + xrow1) + tig;
        xl1 = reinterpret_cast<const uint2*>(a.x.lo + xrow1) + tig;
        inv0_1 = a.x.inv + static_cast<size_t>(row1_c0) * static_cast<size_t>(nb);
        inv1_1 = a.x.inv + static_cast<size_t>(row1_c1) * static_cast<size_t>(nb);
    }

    float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rl0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f}, rl1[4] = {0.f, 0.f, 0.f, 0.f};

    if constexpr (K2 == 8) {
        const int prev_lane = (lane - 1) & 31;
        if (b0 < b1) {
#pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                u32x8 w_nxt;
                if (b + 1 < b1) w_nxt = ld_v8_u32_ef(t_band + static_cast<size_t>(b + 1) * 256u + lane * 8);
                const float s0_0 = __ldg(inv0_0 + b);
                const float s1_0 = __ldg(inv1_0 + b);
                const float s0_1 = kTwoGrp ? __ldg(inv0_1 + b) : 0.0f;
                const float s1_1 = kTwoGrp ? __ldg(inv1_1 + b) : 0.0f;
                float dh0[4] = {0.f, 0.f, 0.f, 0.f};
                float dl0[4] = {0.f, 0.f, 0.f, 0.f};
                float dh1[4] = {0.f, 0.f, 0.f, 0.f};
                float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur.v[i], prev_lane);
                    uint32_t st[8], af[4];
                    states8_k2_8_from_pair(w_cur.v[i], w_prev, st);
                    tile_frag(st, af);
                    const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
                    mma16816(dh0, af, h0.x, h0.y);
                    if constexpr (!kNarrow) {
                        const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                        mma16816(dl0, af, l0.x, l0.y);
                    }
                    if constexpr (kTwoGrp) {
                        const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                        const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                        mma16816(dh1, af, h1.x, h1.y);
                        mma16816(dl1, af, l1.x, l1.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rh0[j] = fmaf(dh0[j], (j & 1) ? s1_0 : s0_0, rh0[j]);
                    if constexpr (!kNarrow) rl0[j] = fmaf(dl0[j], (j & 1) ? s1_0 : s0_0, rl0[j]);
                    if constexpr (kTwoGrp) {
                        rh1[j] = fmaf(dh1[j], (j & 1) ? s1_1 : s0_1, rh1[j]);
                        rl1[j] = fmaf(dl1[j], (j & 1) ? s1_1 : s0_1, rl1[j]);
                    }
                }
                w_cur = w_nxt;
            }
        }
    } else {
        uint32_t* sm_warp_w = (K2 == 12) ? (w_sm + warp * 384) : nullptr;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const float s0_0 = __ldg(inv0_0 + b);
            const float s1_0 = __ldg(inv1_0 + b);
            const float s0_1 = kTwoGrp ? __ldg(inv0_1 + b) : 0.0f;
            const float s1_1 = kTwoGrp ? __ldg(inv1_1 + b) : 0.0f;
            run_block_k2<K2, TOK_MODE>(
                t_band, b, lane, sm_warp_w, xh0, xl0, xh1, xl1,
                s0_0, s1_0, s0_1, s1_1, rh0, rl0, rh1, rl1);
        }
    }

    kernels::pdl_launch_dependents();

    auto finish_vec = [&](const float (&rh)[4], const float (&rl)[4], float (&run)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run[j] = rh[j] + (kNarrow ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        }
    };
    float run0[4], run1[4];
    finish_vec(rh0, rl0, run0);
    if constexpr (kTwoGrp) finish_vec(rh1, rl1, run1);

    if constexpr (K2 == 12) __syncthreads();

    const int base_o = warp * 16;
    if (!(kNarrow && tig >= 2)) {
        if (ec0_0 < nc0) {
            out_sm[ec0_0 * kHad + base_o + gid] = run0[0];
            out_sm[ec0_0 * kHad + base_o + gid + 8] = run0[2];
        }
        if (ec1_0 < nc0) {
            out_sm[ec1_0 * kHad + base_o + gid] = run0[1];
            out_sm[ec1_0 * kHad + base_o + gid + 8] = run0[3];
        }
    }
    if constexpr (kTwoGrp) {
        const int g1_c0 = 8 + 2 * tig;
        const int g1_c1 = g1_c0 + 1;
        if (g1_c0 < nc) {
            out_sm[g1_c0 * kHad + base_o + gid] = run1[0];
            out_sm[g1_c0 * kHad + base_o + gid + 8] = run1[2];
        }
        if (g1_c1 < nc) {
            out_sm[g1_c1 * kHad + base_o + gid] = run1[1];
            out_sm[g1_c1 * kHad + base_o + gid + 8] = run1[3];
        }
    }
    __syncthreads();

    if (!splitk_reduce_stage<256>(a, ob, split_idx, static_cast<int>(bz), t0, nc, static_cast<int>(tx), out_sm, last_sm)) {
        return;
    }
    output_epilogue_warp_pair<OUT_F32>(a, ob, t0, nc, warp, lane, 8, out_sm);
}

template <int K2, bool OUT_F32, int TOK_MODE>
__global__ void __launch_bounds__(256, TOK_MODE == 2 ? 2 : (TOK_MODE == 1 ? 3 : 4)) exl3_dense_gemm_kernel(DenseGemmArgs a) {
    constexpr int kOutRows = (TOK_MODE == 0) ? 4 : ((TOK_MODE == 1) ? 8 : 16);
    __shared__ union {
        float out_sm[kOutRows * kHad];
        uint32_t w_sm[K2 == 12 ? 8 * 384 : 1];
    } sm;
    __shared__ int last_sm;
    exl3_dense_gemm_stage<K2, OUT_F32, TOK_MODE>(
        a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, sm.out_sm, sm.w_sm, &last_sm);
}

// 4-warp (128-thread, 2 bands/warp) K2=12 dense GEMM with pre-pdl_wait weight prefetch, software-pipelined
// band loads, warp-private SMEM (__syncwarp), and zero-barrier paired-warp epilogue.
template <bool OUT_F32, int TOK_MODE>
__device__ void exl3_dense_gemm_k12_4w_stage(
    const DenseGemmArgs& a, unsigned bx, unsigned by, unsigned bz, unsigned tx,
    float* out_sm, uint32_t* w_sm, int* last_sm) {
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    kernels::pdl_launch_dependents();
    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int ob = static_cast<int>(bx);
    const int split_idx = static_cast<int>(by);
    const int t0 = static_cast<int>(bz) * 16;
    const int nc = min(16, a.T - t0);
    const int nb = a.K / kHad;
    const int b0 = split_idx * nb / a.k_splits;
    const int b1 = (split_idx + 1) * nb / a.k_splits;

    const int band0 = ob * 8 + warp * 2;
    const size_t band_stride = static_cast<size_t>(a.K / 16) * 48u;
    const uint32_t* t_band0 = a.trellis + static_cast<size_t>(band0) * band_stride;
    const uint32_t* t_band1 = t_band0 + band_stride;
    uint32_t* sm_warp_w = w_sm + warp * 384;

    auto store_w = [&](const u32x8& lo8, const uint4& hi4) {
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_warp_w[lane * 8 + j] = lo8.v[j];
        sm_warp_w[256 + lane * 4 + 0] = hi4.x;
        sm_warp_w[256 + lane * 4 + 1] = hi4.y;
        sm_warp_w[256 + lane * 4 + 2] = hi4.z;
        sm_warp_w[256 + lane * 4 + 3] = hi4.w;
        __syncwarp();
    };

    if (nc > 0 && b0 < b1) {
        const uint32_t* tb0 = t_band0 + static_cast<size_t>(b0) * 384u;
        const u32x8 lo8 = ld_v8_u32_ef(tb0 + lane * 8);
        const uint4 hi4 = ld_v4_u32_ef(tb0 + 256 + lane * 4);
        store_w(lo8, hi4);
    }
    kernels::pdl_wait();
    if (nc <= 0) return;

    const int nc0 = min(8, nc);
    const int nc1 = max(0, nc - 8);
    const int eb0 = kNarrow ? (gid & 3) : gid;
    const int ec0_0 = kNarrow ? ((2 * tig) & 3) : (2 * tig);
    const int ec1_0 = ec0_0 + 1;
    const size_t xrow0 = static_cast<size_t>(t0 + min(eb0, nc0 - 1)) * static_cast<size_t>(a.K);
    const uint2* __restrict__ xh0 = reinterpret_cast<const uint2*>(((kNarrow && gid >= 4) ? a.x.lo : a.x.hi) + xrow0) + tig;
    const uint2* __restrict__ xl0 = reinterpret_cast<const uint2*>(a.x.lo + xrow0) + tig;
    const float* __restrict__ inv0_0 = a.x.inv + static_cast<size_t>(t0 + min(ec0_0, nc0 - 1)) * static_cast<size_t>(nb);
    const float* __restrict__ inv1_0 = a.x.inv + static_cast<size_t>(t0 + min(ec1_0, nc0 - 1)) * static_cast<size_t>(nb);

    const uint2* __restrict__ xh1 = nullptr;
    const uint2* __restrict__ xl1 = nullptr;
    const float* __restrict__ inv0_1 = nullptr;
    const float* __restrict__ inv1_1 = nullptr;
    if constexpr (kTwoGrp) {
        const int nc1_safe = max(1, nc1);
        const int row1_b = min(a.T - 1, t0 + 8 + min(gid, nc1_safe - 1));
        const int row1_c0 = min(a.T - 1, t0 + 8 + min(2 * tig, nc1_safe - 1));
        const int row1_c1 = min(a.T - 1, t0 + 8 + min(2 * tig + 1, nc1_safe - 1));
        const size_t xrow1 = static_cast<size_t>(row1_b) * static_cast<size_t>(a.K);
        xh1 = reinterpret_cast<const uint2*>(a.x.hi + xrow1) + tig;
        xl1 = reinterpret_cast<const uint2*>(a.x.lo + xrow1) + tig;
        inv0_1 = a.x.inv + static_cast<size_t>(row1_c0) * static_cast<size_t>(nb);
        inv1_1 = a.x.inv + static_cast<size_t>(row1_c1) * static_cast<size_t>(nb);
    }

    float b0_rh0[4] = {0.f, 0.f, 0.f, 0.f}, b0_rl0[4] = {0.f, 0.f, 0.f, 0.f};
    float b0_rh1[4] = {0.f, 0.f, 0.f, 0.f}, b0_rl1[4] = {0.f, 0.f, 0.f, 0.f};
    float b1_rh0[4] = {0.f, 0.f, 0.f, 0.f}, b1_rl0[4] = {0.f, 0.f, 0.f, 0.f};
    float b1_rh1[4] = {0.f, 0.f, 0.f, 0.f}, b1_rl1[4] = {0.f, 0.f, 0.f, 0.f};

    auto mma_band = [&](int b, float s0_0, float s1_0, float s0_1, float s1_1,
                        float (&rh0)[4], float (&rl0)[4], float (&rh1)[4], float (&rl1)[4]) {
        float dh0[4] = {0.f, 0.f, 0.f, 0.f}, dl0[4] = {0.f, 0.f, 0.f, 0.f};
        float dh1[4] = {0.f, 0.f, 0.f, 0.f}, dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], af[4];
            states8_generic<12>(sm_warp_w + i * 48, lane, st);
            tile_frag(st, af);
            const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
            mma16816(dh0, af, h0.x, h0.y);
            if constexpr (!kNarrow) {
                const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                mma16816(dl0, af, l0.x, l0.y);
            }
            if constexpr (kTwoGrp) {
                const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                mma16816(dh1, af, h1.x, h1.y);
                mma16816(dl1, af, l1.x, l1.y);
            }
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh0[j] = fmaf(dh0[j], (j & 1) ? s1_0 : s0_0, rh0[j]);
            if constexpr (!kNarrow) rl0[j] = fmaf(dl0[j], (j & 1) ? s1_0 : s0_0, rl0[j]);
            if constexpr (kTwoGrp) {
                rh1[j] = fmaf(dh1[j], (j & 1) ? s1_1 : s0_1, rh1[j]);
                rl1[j] = fmaf(dl1[j], (j & 1) ? s1_1 : s0_1, rl1[j]);
            }
        }
    };

    if (b0 < b1) {
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const uint32_t* tb1 = t_band1 + static_cast<size_t>(b) * 384u;
            const u32x8 lo8_1 = ld_v8_u32_ef(tb1 + lane * 8);
            const uint4 hi4_1 = ld_v4_u32_ef(tb1 + 256 + lane * 4);
            const float s0_0 = __ldg(inv0_0 + b);
            const float s1_0 = __ldg(inv1_0 + b);
            const float s0_1 = kTwoGrp ? __ldg(inv0_1 + b) : 0.0f;
            const float s1_1 = kTwoGrp ? __ldg(inv1_1 + b) : 0.0f;
            mma_band(b, s0_0, s1_0, s0_1, s1_1, b0_rh0, b0_rl0, b0_rh1, b0_rl1);

            store_w(lo8_1, hi4_1);
            u32x8 lo8_n{};
            uint4 hi4_n{};
            if (b + 1 < b1) {
                const uint32_t* tb0n = t_band0 + static_cast<size_t>(b + 1) * 384u;
                lo8_n = ld_v8_u32_ef(tb0n + lane * 8);
                hi4_n = ld_v4_u32_ef(tb0n + 256 + lane * 4);
            }
            mma_band(b, s0_0, s1_0, s0_1, s1_1, b1_rh0, b1_rl0, b1_rh1, b1_rl1);
            if (b + 1 < b1) store_w(lo8_n, hi4_n);
        }
    }

    auto finish_vec = [&](const float (&rh)[4], const float (&rl)[4], float (&run)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run[j] = rh[j] + (kNarrow ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        }
    };
    float b0_run0[4], b1_run0[4], b0_run1[4], b1_run1[4];
    finish_vec(b0_rh0, b0_rl0, b0_run0);
    finish_vec(b1_rh0, b1_rl0, b1_run0);
    if constexpr (kTwoGrp) {
        finish_vec(b0_rh1, b0_rl1, b0_run1);
        finish_vec(b1_rh1, b1_rl1, b1_run1);
    }
    __syncthreads();

    const int base_o0 = warp * 32;
    const int base_o1 = base_o0 + 16;
    if (!(kNarrow && tig >= 2)) {
        if (ec0_0 < nc0) {
            out_sm[ec0_0 * kHad + base_o0 + gid] = b0_run0[0];
            out_sm[ec0_0 * kHad + base_o0 + gid + 8] = b0_run0[2];
            out_sm[ec0_0 * kHad + base_o1 + gid] = b1_run0[0];
            out_sm[ec0_0 * kHad + base_o1 + gid + 8] = b1_run0[2];
        }
        if (ec1_0 < nc0) {
            out_sm[ec1_0 * kHad + base_o0 + gid] = b0_run0[1];
            out_sm[ec1_0 * kHad + base_o0 + gid + 8] = b0_run0[3];
            out_sm[ec1_0 * kHad + base_o1 + gid] = b1_run0[1];
            out_sm[ec1_0 * kHad + base_o1 + gid + 8] = b1_run0[3];
        }
    }
    if constexpr (kTwoGrp) {
        const int g1_c0 = 8 + 2 * tig;
        const int g1_c1 = g1_c0 + 1;
        if (g1_c0 < nc) {
            out_sm[g1_c0 * kHad + base_o0 + gid] = b0_run1[0];
            out_sm[g1_c0 * kHad + base_o0 + gid + 8] = b0_run1[2];
            out_sm[g1_c0 * kHad + base_o1 + gid] = b1_run1[0];
            out_sm[g1_c0 * kHad + base_o1 + gid + 8] = b1_run1[2];
        }
        if (g1_c1 < nc) {
            out_sm[g1_c1 * kHad + base_o0 + gid] = b0_run1[1];
            out_sm[g1_c1 * kHad + base_o0 + gid + 8] = b0_run1[3];
            out_sm[g1_c1 * kHad + base_o1 + gid] = b1_run1[1];
            out_sm[g1_c1 * kHad + base_o1 + gid + 8] = b1_run1[3];
        }
    }
    __syncthreads();

    if (!splitk_reduce_stage<kHad>(a, ob, split_idx, static_cast<int>(bz), t0, nc, static_cast<int>(tx), out_sm, last_sm)) {
        return;
    }
    output_epilogue_warp_pair<OUT_F32>(a, ob, t0, nc, warp, lane, 4, out_sm);
}

template <bool OUT_F32, int TOK_MODE>
__global__ void __launch_bounds__(kHad) exl3_dense_gemm_k12_4w_kernel(DenseGemmArgs a) {
    constexpr int kOutRows = (TOK_MODE == 0) ? 4 : ((TOK_MODE == 1) ? 8 : 16);
    __shared__ union {
        float out_sm[kOutRows * kHad];
        uint32_t w_sm[4 * 384];
    } sm;
    __shared__ int last_sm;
    exl3_dense_gemm_k12_4w_stage<OUT_F32, TOK_MODE>(
        a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, sm.out_sm, sm.w_sm, &last_sm);
}

// Prefill BF16 dequantizer: 128 x 128 tile per CTA.
// K2 == 8 uses 256 threads (8/8 warps active), 33 KB FP16x2 SMEM (2 CTAs/SM), FP16x2 SIMD butterflies,
// and 4-byte vectorized BF16x2 global stores. Generic K2 uses 512 threads with FP32 SMEM.
constexpr int kDqRow = kHad + 1;
constexpr int kDqHalf = kHad / 2;
constexpr int kDqT = 512;
constexpr size_t kDqSmem = static_cast<size_t>(kHad) * kDqRow * sizeof(float);

constexpr int kDqRowH2 = kHad / 2 + 1;  // 65 half2 = 260 B/row (bank-conflict-free for half2 stride)
constexpr int kDqTK8 = 256;
constexpr size_t kDqSmemH2 = static_cast<size_t>(kHad) * kDqRowH2 * sizeof(__half2);

template <int N>
__device__ __forceinline__ void dq_bfly(float* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1) {
#pragma unroll
        for (int m = 0; m < N; ++m) {
            if (!(m & h)) {
                const float a = v[m * step];
                const float c = v[(m + h) * step];
                v[m * step] = a + c;
                v[(m + h) * step] = a - c;
            }
        }
    }
}

template <int N>
__device__ __forceinline__ void dq_bfly_h2(__half2* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1) {
#pragma unroll
        for (int m = 0; m < N; ++m) {
            if (!(m & h)) {
                const __half2 a = v[m * step];
                const __half2 c = v[(m + h) * step];
                v[m * step] = __hadd2(a, c);
                v[(m + h) * step] = __hsub2(a, c);
            }
        }
    }
}

__device__ void exl3_dequant_bf16_k8_stage(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst, int K, int kb, int local_nb, int global_nb) {
    extern __shared__ __half2 smh2[];
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int r0_h2 = lane & 3;
    const __half2 k_eighth = __float2half2_rn(0.125f);
    const __half2 k_sixteenth = __float2half2_rn(0.0625f);

    {
        const int n8 = warp;
        const size_t band_idx = static_cast<size_t>(8 * global_nb + n8);
        const uint32_t* blk_ptr = w + (band_idx * static_cast<size_t>(K / kHad) + static_cast<size_t>(kb)) * 256u + lane * 8;
        const u32x8 words = ld_v8_u32_ef(blk_ptr);
        const int prev_lane = (lane - 1) & 31;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t w_prev = __shfl_sync(0xffffffffu, words.v[kt], prev_lane);
            uint32_t st[8];
            states8_k2_8_from_pair(words.v[kt], w_prev, st);
            __half2* o = smh2 + (16 * n8 + (lane >> 2)) * kDqRowH2 + 8 * kt + r0_h2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 ac = mul1_h2(st[2 * i], st[2 * i + 1]);
                const __half a = __low2half(ac);
                const __half c = __high2half(ac);
                o[(i >> 1) * 8 * kDqRowH2 + (i & 1) * 4] = __hmul2(__halves2half2(__hadd(a, c), __hsub(a, c)), k_eighth);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i2 = t + kDqTK8 * u;
        const int row = i2 & 127;
        const int chunk = i2 >> 7;
        __half2* e = smh2 + row * kDqRowH2 + chunk * 16;
        __half2 v[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) v[m] = e[m];
        dq_bfly_h2<16>(v);
#pragma unroll
        for (int m = 0; m < 16; ++m) e[m] = v[m];
    }
    __syncthreads();
    {
        __half2* e = smh2 + (t >> 4) * 8 * kDqRowH2 + (t & 15);
        __half2 v[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRowH2 + (m >> 3) * 16];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly_h2<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly_h2<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRowH2 + (m >> 3) * 16] = __hmul2(v[m], k_sixteenth);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int i2 = t + kDqTK8 * i;
        const int k2 = i2 & 63;
        const int j = i2 >> 6;
        __half2 v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = smh2[(8 * m + j) * kDqRowH2 + k2];
            v[8 + m] = smh2[(kDqHalf + 8 * m + j) * kDqRowH2 + k2];
        }
        dq_bfly_h2<8>(v);
        dq_bfly_h2<8>(v + 8);
        const int c = kb * kHad + 2 * k2;
        const float2 scf = __half22float2(*reinterpret_cast<const __half2*>(suh + c));
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r_loc = local_nb * kHad + 8 * m + j;
            const int r_glb = global_nb * kHad + 8 * m + j;
            const float2 f0 = __half22float2(__hadd2(v[m], v[8 + m]));
            const float2 f1 = __half22float2(__hsub2(v[m], v[8 + m]));
            const float sv0 = __half2float(__ldg(svh + r_glb));
            const float sv1 = __half2float(__ldg(svh + r_glb + kDqHalf));
            *reinterpret_cast<__nv_bfloat162*>(dst + static_cast<size_t>(r_loc) * K + c) =
                __floats2bfloat162_rn(f0.x * scf.x * sv0, f0.y * scf.y * sv0);
            *reinterpret_cast<__nv_bfloat162*>(dst + static_cast<size_t>(r_loc + kDqHalf) * K + c) =
                __floats2bfloat162_rn(f1.x * scf.x * sv1, f1.y * scf.y * sv1);
        }
    }
}

__global__ void __launch_bounds__(kDqTK8, 2) exl3_dequant_bf16_k8_kernel(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst, int K, int nkb, int ob_offset) {
    const int idx = static_cast<int>(blockIdx.x);
    const int local_nb = idx / nkb;
    exl3_dequant_bf16_k8_stage(w, suh, svh, dst, K, idx % nkb, local_nb, ob_offset + local_nb);
}

__device__ __forceinline__ void exl3_ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
    const float scaled = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(scaled);
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    const uint32_t round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exponent + round_up;
    if (e8m0 > 254u) e8m0 = 254u;
    e8m0_out = static_cast<uint8_t>(e8m0);
    inv_scale_out = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
}

__device__ __forceinline__ uint32_t exl3_f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void __launch_bounds__(kDqTK8, 2) exl3_dequant_mxfp8_swizzled_k8_kernel(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    uint32_t* __restrict__ dst_fp8_u32, uint8_t* __restrict__ dst_ws_swz, int K, int nkb) {
    extern __shared__ __half2 smh2[];
    const int idx = static_cast<int>(blockIdx.x);
    const int local_nb = idx / nkb;
    const int kb = idx - local_nb * nkb;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int r0_h2 = lane & 3;
    const __half2 k_eighth = __float2half2_rn(0.125f);
    const __half2 k_sixteenth = __float2half2_rn(0.0625f);

    {
        const int n8 = warp;
        const size_t band_idx = static_cast<size_t>(8 * local_nb + n8);
        const uint32_t* blk_ptr = w + (band_idx * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * 256u + lane * 8;
        const u32x8 words = ld_v8_u32_ef(blk_ptr);
        const int prev_lane = (lane - 1) & 31;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t w_prev = __shfl_sync(0xffffffffu, words.v[kt], prev_lane);
            uint32_t st[8];
            states8_k2_8_from_pair(words.v[kt], w_prev, st);
            __half2* o = smh2 + (16 * n8 + (lane >> 2)) * kDqRowH2 + 8 * kt + r0_h2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 ac = mul1_h2(st[2 * i], st[2 * i + 1]);
                const __half a = __low2half(ac);
                const __half c = __high2half(ac);
                o[(i >> 1) * 8 * kDqRowH2 + (i & 1) * 4] = __hmul2(__halves2half2(__hadd(a, c), __hsub(a, c)), k_eighth);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i2 = t + kDqTK8 * u;
        const int row = i2 & 127;
        const int chunk = i2 >> 7;
        __half2* e = smh2 + row * kDqRowH2 + chunk * 16;
        __half2 v[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) v[m] = e[m];
        dq_bfly_h2<16>(v);
#pragma unroll
        for (int m = 0; m < 16; ++m) e[m] = v[m];
    }
    __syncthreads();
    {
        __half2* e = smh2 + (t >> 4) * 8 * kDqRowH2 + (t & 15);
        __half2 v[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRowH2 + (m >> 3) * 16];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly_h2<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly_h2<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRowH2 + (m >> 3) * 16] = __hmul2(v[m], k_sixteenth);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int i2 = t + kDqTK8 * i;
        const int k2 = i2 & 63;
        const int j = i2 >> 6;
        __half2 v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = smh2[(8 * m + j) * kDqRowH2 + k2];
            v[8 + m] = smh2[(kDqHalf + 8 * m + j) * kDqRowH2 + k2];
        }
        dq_bfly_h2<8>(v);
        dq_bfly_h2<8>(v + 8);
        const int c = kb * kHad + 2 * k2;
        const float2 scf = __half22float2(*reinterpret_cast<const __half2*>(suh + c));
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r_loc = 8 * m + j;
            const int r_glb = local_nb * kHad + r_loc;
            const float2 f0 = __half22float2(__hadd2(v[m], v[8 + m]));
            const float2 f1 = __half22float2(__hsub2(v[m], v[8 + m]));
            const float sv0 = __half2float(__ldg(svh + r_glb));
            const float sv1 = __half2float(__ldg(svh + r_glb + kDqHalf));
            __nv_bfloat162* smbf2 = reinterpret_cast<__nv_bfloat162*>(smh2);
            smbf2[r_loc * kDqRowH2 + k2] = __floats2bfloat162_rn(f0.x * scf.x * sv0, f0.y * scf.y * sv0);
            smbf2[(r_loc + kDqHalf) * kDqRowH2 + k2] = __floats2bfloat162_rn(f1.x * scf.x * sv1, f1.y * scf.y * sv1);
        }
    }
    __syncthreads();
    const __nv_bfloat162* smbf2 = reinterpret_cast<const __nv_bfloat162*>(smh2);
    const size_t k_u32 = static_cast<size_t>(K / 4);
    const size_t swz_tile_base = (static_cast<size_t>(local_nb) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * 512u;
#pragma unroll
    for (int r_sub = 0; r_sub < 16; ++r_sub) {
        const int row = warp * 16 + r_sub;
        const float2 f0 = __bfloat1622float2(smbf2[row * kDqRowH2 + lane * 2]);
        const float2 f1 = __bfloat1622float2(smbf2[row * kDqRowH2 + lane * 2 + 1]);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint8_t e8 = 0;
        float inv_s = 0.0f;
        exl3_ue8m0_from_amax(amax, e8, inv_s);
        const size_t r_glb = static_cast<size_t>(local_nb * kHad + row);
        dst_fp8_u32[r_glb * k_u32 + static_cast<size_t>(kb) * 32u + static_cast<size_t>(lane)] =
            exl3_f32x4_to_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 8);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 16);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 24);
        if (lane == 0) {
            const size_t swz_off = swz_tile_base + static_cast<size_t>(row & 31) * 16u + static_cast<size_t>(row >> 5) * 4u;
            *reinterpret_cast<uint32_t*>(dst_ws_swz + swz_off) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

template <int K2>
__device__ void exl3_dequant_bf16_stage(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst, int K, int kb, int local_nb, int global_nb) {
    constexpr int W = 4 * K2;
    extern __shared__ float sm[];
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int kt_n = K / 16;
    const int r0 = (lane & 3) * 2;

#pragma unroll 1
    for (int j = warp; j < 64; j += kDqT / 32) {
        const int kt = j & 7;
        const int n8 = j >> 3;
        uint32_t st[8];
        states8_generic<K2>(w + (static_cast<size_t>(8 * global_nb + n8) * kt_n + 8 * kb + kt) * W, lane, st);
        float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = mul1_f32(st[2 * i]);
            const float c = mul1_f32(st[2 * i + 1]);
            float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
            e[0] = a + c;
            e[1] = a - c;
        }
    }
    __syncthreads();
    {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = t + kDqT * u;
            const int g = idx >> 7;
            float* e = sm + (idx & 127) * kDqRow + (g & 1) + ((g >> 1) << 5);
            float v[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = e[2 * m];
            dq_bfly<16>(v);
#pragma unroll
            for (int m = 0; m < 16; ++m) e[2 * m] = v[m];
        }
    }
    __syncthreads();
    {
        float* e = sm + (t >> 5) * 8 * kDqRow + (t & 31);
        float v[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRow + (m >> 3) * 32];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRow + (m >> 3) * 32] = v[m];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + kDqT * i;
        const int k = idx & 127;
        const int j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[(8 * m + j) * kDqRow + k];
            v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const int c = kb * kHad + k;
        const float sc = __half2float(suh[c]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r_loc = local_nb * kHad + 8 * m + j;
            const int r_glb = global_nb * kHad + 8 * m + j;
            const float a = v[m];
            const float b = v[8 + m];
            const float v0 = (a + b) * 0.0078125f * sc * __half2float(svh[r_glb]);
            const float v1 = (a - b) * 0.0078125f * sc * __half2float(svh[r_glb + kDqHalf]);
            dst[static_cast<size_t>(r_loc) * K + c] = __float2bfloat16_rn(v0);
            dst[static_cast<size_t>(r_loc + kDqHalf) * K + c] = __float2bfloat16_rn(v1);
        }
    }
}

template <int K2>
__global__ void __launch_bounds__(kDqT) exl3_dequant_bf16_kernel(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst, int K, int nkb, int ob_offset) {
    const int idx = static_cast<int>(blockIdx.x);
    const int local_nb = idx / nkb;
    exl3_dequant_bf16_stage<K2>(w, suh, svh, dst, K, idx % nkb, local_nb, ob_offset + local_nb);
}

__device__ __forceinline__ void copy_strided_cols_stage(
    unsigned idx, const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int T, int cols, int ld_dst, int dst_col_off) {
    const int total = T * cols;
    if (static_cast<int>(idx) >= total) return;
    const int t = static_cast<int>(idx) / cols;
    const int c = static_cast<int>(idx) - t * cols;
    dst[static_cast<size_t>(t) * ld_dst + dst_col_off + c] = src[idx];
}

__global__ void __launch_bounds__(256) copy_strided_cols_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int T, int cols, int ld_dst, int dst_col_off) {
    copy_strided_cols_stage(blockIdx.x * blockDim.x + threadIdx.x, src, dst, T, cols, ld_dst, dst_col_off);
}

size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

int cached_sm_count() {
    static int sm_cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    if (sm_cache[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            sm_cache[dev] = sms;
        } else {
            sm_cache[dev] = 128;
        }
    }
    return sm_cache[dev];
}

// Deterministic SM-aware divisor-balanced k_splits (depends ONLY on N, K, sm_count, and scratch capacity, NEVER on T).
int choose_k_splits(int N, int K, bool has_splitk_buf) {
    if (!has_splitk_buf) return 1;
    const int n_ob = N / kHad;
    const int nb = K / kHad;
    const int sms = cached_sm_count();
    if (n_ob >= 2 * sms || nb <= 1) return 1;
    const int max_s_by_mem = (N > 12288) ? 4 : (N > 6144 ? 8 : (N <= 1024 ? 24 : 16));
    const int cap = std::min(nb, max_s_by_mem);
    const int target_ctas = (n_ob >= sms / 2) ? (3 * sms) : ((4 * sms) / 3);
    const int target_ks = (target_ctas + n_ob - 1) / n_ob;
    int best_div = 0;
    for (int d = 1; d <= cap; ++d) {
        if ((nb % d) == 0) {
            best_div = d;
            if (d >= target_ks) break;
        }
    }
    if (best_div > 0) return best_div;
    return std::max(1, std::min(target_ks, cap));
}

int choose_ticket_stride(int n_ob, int z_blocks) noexcept {
    const int total = n_ob * z_blocks;
    if (total <= 0) return 1;
    if (total * 32 <= kMaxTicketSlots) return 32;
    if (total * 16 <= kMaxTicketSlots) return 16;
    if (total * 8 <= kMaxTicketSlots) return 8;
    return 1;
}

template <typename KernelT, typename... Args>
inline void launch_pdl_fast(KernelT kernel, dim3 grid, dim3 block, cudaStream_t s, Args... args) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    static const bool ok = kernels::pdl_kernel_ok(reinterpret_cast<const void*>(kernel));
    if (ok) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = s;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, args...);
        return;
    }
#endif
    kernel<<<grid, block, 0, s>>>(args...);
}

template <int K2, bool OUT_F32>
void dispatch_dense_gemm_k2(const DenseGemmArgs& a, dim3 grid, cudaStream_t s) {
    const int tok_mode = (a.T <= 4) ? 0 : (a.T <= 8 ? 1 : 2);
    if constexpr (K2 == 12) {
        if (tok_mode == 0) {
            launch_pdl_fast(exl3_dense_gemm_k12_4w_kernel<OUT_F32, 0>, grid, dim3(kHad), s, a);
        } else if (tok_mode == 1) {
            launch_pdl_fast(exl3_dense_gemm_kernel<12, OUT_F32, 1>, grid, dim3(256), s, a);
        } else {
            launch_pdl_fast(exl3_dense_gemm_kernel<12, OUT_F32, 2>, grid, dim3(256), s, a);
        }
    } else {
        if (tok_mode == 0) {
            launch_pdl_fast(exl3_dense_gemm_kernel<K2, OUT_F32, 0>, grid, dim3(256), s, a);
        } else if (tok_mode == 1) {
            launch_pdl_fast(exl3_dense_gemm_kernel<K2, OUT_F32, 1>, grid, dim3(256), s, a);
        } else {
            launch_pdl_fast(exl3_dense_gemm_kernel<K2, OUT_F32, 2>, grid, dim3(256), s, a);
        }
    }
}

template <bool OUT_F32>
void launch_exl3_dense_impl(
    const __nv_bfloat16* x_bf16, const void* w_dev, void* y_out,
    int k2, int T, int N, int K, int ld_y, float clamp_relu2_scale,
    void* act_scratch, float* splitk_scratch, int32_t* tickets_scratch, cudaStream_t s) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const Exl3DevLayout L = exl3_dev_layout(k2, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
    const uint8_t* base = static_cast<const uint8_t*>(w_dev);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(base);
    const __half* suh = reinterpret_cast<const __half*>(base + L.suh_off);
    const __half* svh = reinterpret_cast<const __half*>(base + L.svh_off);

    uint8_t* p = static_cast<uint8_t*>(act_scratch);
    const size_t hl_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(__half));
    ActRef act;
    act.hi = reinterpret_cast<__half*>(p);
    p += hl_bytes;
    act.lo = reinterpret_cast<__half*>(p);
    p += hl_bytes;
    act.inv = reinterpret_cast<float*>(p);

    const int n_ob = N / kHad;
    const int nb = K / kHad;
    const int k_splits = choose_k_splits(N, K, splitk_scratch != nullptr && tickets_scratch != nullptr && !OUT_F32);
    const int z_blocks = (T + 15) / 16;
    const int ticket_stride = choose_ticket_stride(n_ob, z_blocks);

    DenseGemmArgs args{
        trellis, suh, svh, x_bf16, act, y_out, splitk_scratch, tickets_scratch,
        T, N, K, ld_y, k_splits, ticket_stride, clamp_relu2_scale,
    };

    // Single-kernel DRAM-overlapped fused prep + Blackwell PDL for K2=8 decode/verify (T<=16).
    // For T>16 (e.g. c=16 MTP-3 verify T=32), use single-weight-read 32-token kernel to eliminate gz=2 double reads.
    if constexpr (!OUT_F32) {
        if (k2 == 8 && T <= 16 && n_ob <= 256 && (T <= 8 || n_ob <= 64)) {
            if (T == 1) {
                const dim3 grid(static_cast<unsigned>(n_ob), static_cast<unsigned>(k_splits));
                launch_pdl_fast(exl3_dense_gemm_fused_k8_kernel, grid, dim3(256), s, args);
            } else {
                const dim3 grid(
                    static_cast<unsigned>(n_ob), static_cast<unsigned>(k_splits), static_cast<unsigned>(z_blocks));
                if (T <= 4) {
                    launch_pdl_fast(exl3_dense_gemm_fused_k8_multi_kernel<0>, grid, dim3(256), s, args);
                } else if (T <= 8) {
                    launch_pdl_fast(exl3_dense_gemm_fused_k8_multi_kernel<1>, grid, dim3(256), s, args);
                } else {
                    launch_pdl_fast(exl3_dense_gemm_fused_k8_multi_kernel<2>, grid, dim3(256), s, args);
                }
            }
            return;
        }
    }

    exl3_dense_prep_kernel<<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>(T)), kHad, 0, s>>>(
        x_bf16, suh, act, K);

    const dim3 grid(static_cast<unsigned>(n_ob), static_cast<unsigned>(k_splits), static_cast<unsigned>(z_blocks));
    switch (k2) {
        case 8: dispatch_dense_gemm_k2<8, OUT_F32>(args, grid, s); break;
        case 12: dispatch_dense_gemm_k2<12, OUT_F32>(args, grid, s); break;
        default:
            basalt::log::error("nemochonk", "exl3_dense_linear: unsupported bitrate k2=%d", k2);
            std::exit(1);
    }
}

void set_dq_k8_smem() {
    static bool done = false;
    if (done) return;
    (void) cudaFuncSetAttribute(
        reinterpret_cast<const void*>(exl3_dequant_bf16_k8_kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kDqSmemH2));
    (void) cudaFuncSetAttribute(
        reinterpret_cast<const void*>(exl3_dequant_mxfp8_swizzled_k8_kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kDqSmemH2));
    done = true;
}

template <int K2>
void set_dq_smem() {
    static bool done = false;
    if (done) return;
    (void) cudaFuncSetAttribute(
        reinterpret_cast<const void*>(exl3_dequant_bf16_kernel<K2>),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kDqSmem));
    done = true;
}

}  // namespace

size_t exl3_dense_act_scratch_bytes(int max_tokens, int max_K) noexcept {
    const size_t hl = align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(max_K) * sizeof(__half));
    const size_t inv = align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(max_K / kHad) * sizeof(float));
    return 2u * hl + inv;
}

void launch_exl3_k2_8_repack_v8(const uint32_t* src, uint32_t* dst, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const unsigned n_blocks = static_cast<unsigned>((N / 16) * (K / kHad));
    exl3_k2_8_repack_kernel<<<n_blocks, 256, 0, stream>>>(src, dst);
}

void launch_exl3_dense_linear_bf16(
    const __nv_bfloat16* x_bf16, const void* w_dev, __nv_bfloat16* y_bf16,
    int k2, int T, int N, int K, int ld_y, float clamp_relu2_scale,
    void* act_scratch, float* splitk_scratch, int32_t* tickets_scratch, cudaStream_t stream) {
    launch_exl3_dense_impl<false>(
        x_bf16, w_dev, y_bf16, k2, T, N, K, ld_y > 0 ? ld_y : N, clamp_relu2_scale,
        act_scratch, splitk_scratch, tickets_scratch, stream);
}

void launch_exl3_dense_linear_f32(
    const __nv_bfloat16* x_bf16, const void* w_dev, float* y_f32,
    int k2, int T, int N, int K,
    void* act_scratch, float* splitk_scratch, int32_t* tickets_scratch, cudaStream_t stream) {
    launch_exl3_dense_impl<true>(
        x_bf16, w_dev, y_f32, k2, T, N, K, N, 0.0f,
        act_scratch, splitk_scratch, tickets_scratch, stream);
}

void launch_exl3_dequant_blocks_to_bf16(
    const void* w_dev, __nv_bfloat16* w_bf16_chunk, int k2,
    int ob_offset, int n_ob_chunk, int N, int K, cudaStream_t stream) {
    if (n_ob_chunk <= 0 || N <= 0 || K <= 0) return;
    const Exl3DevLayout L = exl3_dev_layout(k2, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
    const uint8_t* base = static_cast<const uint8_t*>(w_dev);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(base);
    const __half* suh = reinterpret_cast<const __half*>(base + L.suh_off);
    const __half* svh = reinterpret_cast<const __half*>(base + L.svh_off);
    const int nkb = K / kHad;
    const int blocks = nkb * n_ob_chunk;
    switch (k2) {
        case 8:
            set_dq_k8_smem();
            exl3_dequant_bf16_k8_kernel<<<static_cast<unsigned>(blocks), kDqTK8, kDqSmemH2, stream>>>(
                trellis, suh, svh, w_bf16_chunk, K, nkb, ob_offset);
            break;
        case 12:
            set_dq_smem<12>();
            exl3_dequant_bf16_kernel<12><<<static_cast<unsigned>(blocks), kDqT, kDqSmem, stream>>>(
                trellis, suh, svh, w_bf16_chunk, K, nkb, ob_offset);
            break;
        default:
            basalt::log::error("nemochonk", "exl3_dequant_to_bf16: unsupported bitrate k2=%d", k2);
            std::exit(1);
    }
}

void launch_exl3_dequant_to_bf16(const void* w_dev, __nv_bfloat16* w_bf16, int k2, int N, int K, cudaStream_t stream) {
    launch_exl3_dequant_blocks_to_bf16(w_dev, w_bf16, k2, 0, N / kHad, N, K, stream);
}

void launch_exl3_dequant_to_mxfp8_swizzled(
    const void* w_dev, uint8_t* w_fp8, uint8_t* ws_swz, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    set_dq_k8_smem();
    const Exl3DevLayout L = exl3_dev_layout(8, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
    const uint8_t* base = static_cast<const uint8_t*>(w_dev);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(base);
    const __half* suh = reinterpret_cast<const __half*>(base + L.suh_off);
    const __half* svh = reinterpret_cast<const __half*>(base + L.svh_off);
    const int nkb = K / kHad;
    const int n_ob = N / kHad;
    const int blocks = n_ob * nkb;
    exl3_dequant_mxfp8_swizzled_k8_kernel<<<static_cast<unsigned>(blocks), kDqTK8, kDqSmemH2, stream>>>(
        trellis, suh, svh, reinterpret_cast<uint32_t*>(w_fp8), ws_swz, K, nkb);
}

void launch_copy_strided_cols_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst,
    int T, int cols, int ld_dst, int dst_col_off, cudaStream_t stream) {
    const int total = T * cols;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    copy_strided_cols_bf16_kernel<<<grid, 256, 0, stream>>>(src, dst, T, cols, ld_dst, dst_col_off);
}

}  // namespace basalt::models::nemochonk
