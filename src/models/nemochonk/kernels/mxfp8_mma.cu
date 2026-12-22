// src/models/nemochonk/kernels/mxfp8_mma.cu - Blackwell sm_120a/sm_121a native block-scaled MXFP8 Tensor Core
// linear kernel (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`)
// with PDL-overlapped 1x32 activation quantization, 1-warp 128-bit `uint4` 4-block weight streaming (2-stage
// `cp.async.cg` for small-N), ticketed Split-K (zero separate reduction launch), and optional Clamped-ReLU^2 epilogue.
#include "models/nemochonk/kernels/mxfp8_linear.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kMxfp8BlockU32 = 33;  // 132 B / 4
constexpr int kMmaRowsPerWarp = 16;
constexpr int kChunkBlocks = 4;     // 4 * 132 B = 528 B = 33 x uint4 (exact 16B alignment)
constexpr int kChunkU4 = 33;
constexpr int kChunkU32 = 132;

__device__ __forceinline__ float subwarp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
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

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ __nv_bfloat16 apply_epilogue_bf16(float v, float clamp_scale, float inv_clamp) {
    if (clamp_scale > 0.0f) {
        const float c = clamp_scale * tanhf(v * inv_clamp);
        const float r = fmaxf(0.0f, c);
        v = r * r;
    }
    return __float2bfloat16(v);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <int KS>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kBid = static_cast<unsigned short>(KS);
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// Fast 1-warp-per-128-element-block dynamic 1x32 MXFP8 quantizer that launches dependent MMA early via PDL.
__global__ void mxfp8_quant_act_u32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint32_t* __restrict__ xs_u32,
    int K) {
    basalt::kernels::pdl_launch_dependents();
    const int n_blocks = K / 128;
    const int blk = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int t = blk / n_blocks;
    const int b = blk % n_blocks;
    const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(t) * K + b * 128 + lane * 4);
    const float4 v = bf16x4_to_f4(raw);
    const float amax = subwarp8_reduce_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    uint8_t e8m0 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8m0, inv_s);
    x_u32[static_cast<size_t>(t) * (K / 4) + b * 32 + lane] =
        f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 24);
    if (lane == 0) {
        xs_u32[static_cast<size_t>(t) * n_blocks + b] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// 1-warp (32-thread) 128-bit `uint4` 4-block MXFP8 Tensor Core MMA with PDL early weight staging, optional 2-stage
// `cp.async.cg` pipelining, and ticketed Split-K (eliminating the separate Split-K reduction launch).
template <int NTILES, bool USE_CPASYNC, bool ALLOW_SPLITK>
__device__ void mxfp8_mma_w1_stage(
    int row_block,
    int tok_block,
    int k_split,
    int grid_x,
    int k_splits,
    int lane,
    const uint32_t* __restrict__ x_u32,
    const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf,
    int32_t* __restrict__ tickets,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    constexpr int kTileT = NTILES * 8;
    constexpr int kStages = USE_CPASYNC ? 2 : 1;
    __shared__ __align__(16) uint4 sw_u4[kStages][kMmaRowsPerWarp][kChunkU4];

    const int tok_base = tok_block * kTileT;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int r0 = row_block * kMmaRowsPerWarp;
    if (r0 >= N) {
        basalt::kernels::pdl_wait();
        return;
    }

    const int n_blocks = K / 128;
    const int n_chunks = n_blocks / kChunkBlocks;
    const int c_begin = (n_chunks * k_split) / k_splits;
    const int c_end = (n_chunks * (k_split + 1)) / k_splits;
    const int k_u32 = K / 4;

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const size_t row_stride_u4 = static_cast<size_t>(n_chunks) * kChunkU4;
    const uint4* w_warp_u4 = reinterpret_cast<const uint4*>(w_mxfp8) + static_cast<size_t>(r0) * row_stride_u4;

    auto issue_cpasync = [&](int s, int c) {
        const uint4* bp = w_warp_u4 + static_cast<size_t>(c) * kChunkU4;
#pragma unroll
        for (int rr = 0; rr < kMmaRowsPerWarp; ++rr) {
            cp_async16(&sw_u4[s][rr][lane], bp + static_cast<size_t>(rr) * row_stride_u4 + lane);
        }
        if (lane < kMmaRowsPerWarp) {
            cp_async16(&sw_u4[s][lane][32], bp + static_cast<size_t>(lane) * row_stride_u4 + 32);
        }
        cp_commit();
    };

    auto load_sync_u4 = [&](int c) {
        const uint4* bp = w_warp_u4 + static_cast<size_t>(c) * kChunkU4;
#pragma unroll 1
        for (int g4 = 0; g4 < kMmaRowsPerWarp; g4 += 4) {
            const uint4* rp = bp + static_cast<size_t>(g4) * row_stride_u4;
            const uint4 v0 = __ldcs(rp + 0 * row_stride_u4 + lane);
            const uint4 v1 = __ldcs(rp + 1 * row_stride_u4 + lane);
            const uint4 v2 = __ldcs(rp + 2 * row_stride_u4 + lane);
            const uint4 v3 = __ldcs(rp + 3 * row_stride_u4 + lane);
            sw_u4[0][g4 + 0][lane] = v0;
            sw_u4[0][g4 + 1][lane] = v1;
            sw_u4[0][g4 + 2][lane] = v2;
            sw_u4[0][g4 + 3][lane] = v3;
        }
        if (lane < kMmaRowsPerWarp) {
            sw_u4[0][lane][32] = __ldcs(bp + static_cast<size_t>(lane) * row_stride_u4 + 32);
        }
    };

    // Stage the first constant weight chunk BEFORE pdl_wait() so DRAM fetches overlap with quant_act!
    if (c_begin < c_end) {
        if constexpr (USE_CPASYNC) {
            issue_cpasync(0, c_begin);
        } else {
            load_sync_u4(c_begin);
        }
    }
    basalt::kernels::pdl_wait();

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int c = c_begin; c < c_end; ++c) {
        const int s = USE_CPASYNC ? ((c - c_begin) & 1) : 0;
        if constexpr (USE_CPASYNC) {
            if (c + 1 < c_end) issue_cpasync(s ^ 1, c + 1);
            if (c + 1 < c_end) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
        } else {
            if (c > c_begin) load_sync_u4(c);
            __syncthreads();
        }

        const uint32_t* sw_u32 = reinterpret_cast<const uint32_t*>(sw_u4[s]);
        const int b0 = c * kChunkBlocks;
        for (int bc = 0; bc < kChunkBlocks; ++bc) {
            const int boff = bc * kMxfp8BlockU32;
            const uint32_t raw_sfa = sw_u32[sfa_row * kChunkU32 + boff];
            const uint32_t sfa = raw_sfa & ~__vcmpeq4(raw_sfa, 0xFFFFFFFFu);

            uint32_t sfb[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tk = nt * 8 + group;
                sfb[nt] = (tk < valid_t) ? __ldg(&xs_u32[static_cast<size_t>(tok_base + tk) * n_blocks + (b0 + bc)]) : 0u;
            }

            const uint32_t* rl = sw_u32 + group * kChunkU32 + boff + 1;
            const uint32_t* rh = sw_u32 + (group + 8) * kChunkU32 + boff + 1;
            auto do_ks = [&]<int KS>() {
                uint32_t af[4];
                af[0] = rl[KS * 8 + tig];
                af[1] = rh[KS * 8 + tig];
                af[2] = rl[KS * 8 + 4 + tig];
                af[3] = rh[KS * 8 + 4 + tig];
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + group;
                    uint32_t b0v = 0u, b1v = 0u;
                    if (tk < valid_t) {
                        const uint32_t* xp = x_u32 + static_cast<size_t>(tok_base + tk) * k_u32 + (b0 + bc) * 32 + KS * 8;
                        b0v = __ldg(xp + tig);
                        b1v = __ldg(xp + 4 + tig);
                    }
                    mma_mxfp8_m16n8k32<KS>(acc[nt], af, b0v, b1v, sfa, sfb[nt]);
                }
            };
            do_ks.template operator()<0>();
            do_ks.template operator()<1>();
            do_ks.template operator()<2>();
            do_ks.template operator()<3>();
        }
        __syncthreads();
    }

    if constexpr (!ALLOW_SPLITK) {
        auto st = [&](int row, int tl, float v) {
            if (row < N && tl < valid_t) {
                y_bf16[static_cast<size_t>(tok_base + tl) * N + row] = apply_epilogue_bf16(v, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
            st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
            st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
            st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
        }
        return;
    }

    if (k_splits == 1) {
        auto st = [&](int row, int tl, float v) {
            if (row < N && tl < valid_t) {
                y_bf16[static_cast<size_t>(tok_base + tl) * N + row] = apply_epilogue_bf16(v, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
            st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
            st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
            st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
        }
        return;
    }

    // Ticketed Split-K epilogue with GPU-scope acquire-release semantics + L1-bypassing __ldcg reads.
    const size_t split_stride = static_cast<size_t>(num_tokens) * N;
    auto st_partial = [&](int row, int tl, float v) {
        if (row < N && tl < valid_t) {
            splitk_buf[static_cast<size_t>(k_split) * split_stride + static_cast<size_t>(tok_base + tl) * N + row] = v;
        }
    };
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        st_partial(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
        st_partial(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
        st_partial(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
        st_partial(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();

    int is_last = 0;
    const int ticket_idx = tok_block * grid_x + row_block;
    if (lane == 0) {
        int prev = 0;
        asm volatile("atom.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tickets + ticket_idx) : "memory");
        if (prev + 1 == k_splits) is_last = 1;
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (is_last) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        auto red = [&](int row, int tl) {
            if (row < N && tl < valid_t) {
                const size_t idx = static_cast<size_t>(tok_base + tl) * N + row;
                float sum = 0.0f;
                for (int k = 0; k < k_splits; ++k) sum += __ldcg(&splitk_buf[static_cast<size_t>(k) * split_stride + idx]);
                y_bf16[idx] = apply_epilogue_bf16(sum, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            red(r0 + group,     nt * 8 + tig * 2);
            red(r0 + group,     nt * 8 + tig * 2 + 1);
            red(r0 + group + 8, nt * 8 + tig * 2);
            red(r0 + group + 8, nt * 8 + tig * 2 + 1);
        }
        __syncthreads();
        if (lane == 0) {
            asm volatile("st.release.gpu.s32 [%0], 0;" :: "l"(tickets + ticket_idx) : "memory");
        }
    }
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_mma_w1_n8_sync_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<1, false, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 4) mxfp8_mma_w1_n8_cpa_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<1, true, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_mma_w1_n16_sync_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<2, false, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 4) mxfp8_mma_w1_n16_cpa_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<2, true, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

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

// 4-instruction 4x4 transpose across lanes tig = 0..3 inside each 4-lane group:
// lane tig holds a[0..3] from KS = tig and receives out[ks] = (lane ks's a[tig]).
__device__ __forceinline__ void transpose4x4_subwarp(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int tig, uint32_t (&out)[4]) {
    const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, (tig & 1) ? a0 : a1, 1);
    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, (tig & 1) ? a2 : a3, 1);
    const uint32_t b0 = (tig & 1) ? p0 : a0;
    const uint32_t b1 = (tig & 1) ? a1 : p0;
    const uint32_t b2 = (tig & 1) ? p1 : a2;
    const uint32_t b3 = (tig & 1) ? a3 : p1;
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, (tig & 2) ? b0 : b2, 2);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, (tig & 2) ? b1 : b3, 2);
    out[0] = (tig & 2) ? q0 : b0;
    out[1] = (tig & 2) ? q1 : b1;
    out[2] = (tig & 2) ? b2 : q0;
    out[3] = (tig & 2) ? b3 : q1;
}

// 1-warp (32-thread) 256-bit `v8.u32 L1::no_allocate.L2::evict_first` row-streaming planar MXFP8 Tensor Core MMA.
// Supports CHUNK_B = 8 (1024B/row contiguous 32-lane stream) and CHUNK_B = 4 (512B/row, 2 rows/iter) and CHUNK_B = 1 (128B/row),
// with PDL early weight fetch overlap and optional ticketed GPU-scope Split-K for small-N shapes.
template <int NTILES, int CHUNK_B, bool ALLOW_SPLITK>
__device__ void mxfp8_planar_mma_w1_stage(
    int row_block,
    int tok_block,
    int k_split,
    int grid_x,
    int k_splits,
    int lane,
    const uint32_t* __restrict__ x_u32,
    const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf,
    int32_t* __restrict__ tickets,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    constexpr int kTileT = NTILES * 8;
    constexpr int kChunkU32 = CHUNK_B * 32;
    constexpr int kSmemStride = kChunkU32 + 8;  // 32B-aligned stride with zero bank conflicts
    __shared__ __align__(32) uint32_t sw[kMmaRowsPerWarp][kSmemStride];

    const int tok_base = tok_block * kTileT;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int r0 = row_block * kMmaRowsPerWarp;
    if (r0 >= N) {
        basalt::kernels::pdl_wait();
        return;
    }

    const int n_blocks = K / 128;
    const int n_chunks = n_blocks / CHUNK_B;
    const int c_begin = ALLOW_SPLITK ? ((n_chunks * k_split) / k_splits) : 0;
    const int c_end = ALLOW_SPLITK ? ((n_chunks * (k_split + 1)) / k_splits) : n_chunks;
    const int k_u32 = K / 4;

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const uint32_t* w_base = reinterpret_cast<const uint32_t*>(w_codes) + static_cast<size_t>(r0) * k_u32;
    const uint32_t* ws_base = w_scales_u32 + static_cast<size_t>(r0) * n_blocks;
    const int valid_rows = min(kMmaRowsPerWarp, N - r0);

    auto load_chunk = [&](int c) {
        if constexpr (CHUNK_B == 8) {
            const size_t col_off = static_cast<size_t>(c) * 256u;
            if (valid_rows == kMmaRowsPerWarp) {
#pragma unroll 1
                for (int rr = 0; rr < kMmaRowsPerWarp; rr += 4) {
                    const u32x8 v0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + 0) * k_u32 + col_off) + lane);
                    const u32x8 v1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + 1) * k_u32 + col_off) + lane);
                    const u32x8 v2 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + 2) * k_u32 + col_off) + lane);
                    const u32x8 v3 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + 3) * k_u32 + col_off) + lane);
                    reinterpret_cast<u32x8*>(sw[rr + 0])[lane] = v0;
                    reinterpret_cast<u32x8*>(sw[rr + 1])[lane] = v1;
                    reinterpret_cast<u32x8*>(sw[rr + 2])[lane] = v2;
                    reinterpret_cast<u32x8*>(sw[rr + 3])[lane] = v3;
                }
            } else {
                for (int rr = 0; rr < valid_rows; ++rr) {
                    reinterpret_cast<u32x8*>(sw[rr])[lane] =
                        ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr) * k_u32 + col_off) + lane);
                }
            }
        } else if constexpr (CHUNK_B == 4) {
            const size_t col_off = static_cast<size_t>(c) * 128u;
            const int rsub = lane >> 4;
            const int lsub = lane & 15;
            if (valid_rows == kMmaRowsPerWarp) {
#pragma unroll 1
                for (int rr = 0; rr < kMmaRowsPerWarp; rr += 4) {
                    const u32x8 v0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + rsub) * k_u32 + col_off) + lsub);
                    const u32x8 v1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + 2 + rsub) * k_u32 + col_off) + lsub);
                    reinterpret_cast<u32x8*>(sw[rr + rsub])[lsub] = v0;
                    reinterpret_cast<u32x8*>(sw[rr + 2 + rsub])[lsub] = v1;
                }
            } else {
                for (int rr = 0; rr < kMmaRowsPerWarp; rr += 2) {
                    if (rr + rsub < valid_rows) {
                        reinterpret_cast<u32x8*>(sw[rr + rsub])[lsub] =
                            ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + rsub) * k_u32 + col_off) + lsub);
                    }
                }
            }
        } else {
            const size_t col_off = static_cast<size_t>(c) * 32u;
            const int rsub = lane >> 2;
            const int lsub = lane & 3;
            if (rsub < valid_rows) {
                reinterpret_cast<u32x8*>(sw[rsub])[lsub] =
                    ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rsub) * k_u32 + col_off) + lsub);
            }
            if (rsub + 8 < valid_rows) {
                reinterpret_cast<u32x8*>(sw[rsub + 8])[lsub] =
                    ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rsub + 8) * k_u32 + col_off) + lsub);
            }
        }
    };

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    if (c_begin >= c_end) {
        basalt::kernels::pdl_wait();
    }

    for (int c = c_begin; c < c_end; ++c) {
        load_chunk(c);
        if (c == c_begin) {
            // First constant weight fetch overlapped with quant_act via PDL!
            basalt::kernels::pdl_wait();
        }
        __syncthreads();

        const int b0 = c * CHUNK_B;
#pragma unroll 1
        for (int bc = 0; bc < CHUNK_B; ++bc) {
            const uint32_t raw_sfa = (sfa_row < valid_rows)
                ? __ldg(ws_base + static_cast<size_t>(sfa_row) * n_blocks + (b0 + bc))
                : 0u;
            const uint32_t sfa = raw_sfa & ~__vcmpeq4(raw_sfa, 0xFFFFFFFFu);

            uint32_t sfb[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tk = nt * 8 + group;
                sfb[nt] = (tk < valid_t) ? __ldg(&xs_u32[static_cast<size_t>(tok_base + tk) * n_blocks + (b0 + bc)]) : 0u;
            }

            const uint32_t* rl = sw[group] + bc * 32;
            const uint32_t* rh = sw[group + 8] + bc * 32;
            auto do_ks = [&]<int KS>() {
                uint32_t af[4] = {
                    rl[KS * 8 + tig], rh[KS * 8 + tig],
                    rl[KS * 8 + 4 + tig], rh[KS * 8 + 4 + tig]
                };
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + group;
                    uint32_t b0v = 0u, b1v = 0u;
                    if (tk < valid_t) {
                        const uint32_t* xp = x_u32 + static_cast<size_t>(tok_base + tk) * k_u32 + (b0 + bc) * 32 + KS * 8;
                        b0v = __ldg(xp + tig);
                        b1v = __ldg(xp + 4 + tig);
                    }
                    mma_mxfp8_m16n8k32<KS>(acc[nt], af, b0v, b1v, sfa, sfb[nt]);
                }
            };
            do_ks.template operator()<0>();
            do_ks.template operator()<1>();
            do_ks.template operator()<2>();
            do_ks.template operator()<3>();
        }
        __syncthreads();
    }

    if constexpr (!ALLOW_SPLITK) {
        auto st = [&](int row, int tl, float v) {
            if (row < N && tl < valid_t) {
                y_bf16[static_cast<size_t>(tok_base + tl) * N + row] = apply_epilogue_bf16(v, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
            st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
            st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
            st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
        }
        return;
    }

    if (k_splits == 1) {
        auto st = [&](int row, int tl, float v) {
            if (row < N && tl < valid_t) {
                y_bf16[static_cast<size_t>(tok_base + tl) * N + row] = apply_epilogue_bf16(v, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
            st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
            st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
            st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
        }
        return;
    }

    const size_t split_stride = static_cast<size_t>(num_tokens) * N;
    auto st_partial = [&](int row, int tl, float v) {
        if (row < N && tl < valid_t) {
            splitk_buf[static_cast<size_t>(k_split) * split_stride + static_cast<size_t>(tok_base + tl) * N + row] = v;
        }
    };
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        st_partial(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
        st_partial(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
        st_partial(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
        st_partial(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();

    int is_last = 0;
    const int ticket_idx = tok_block * grid_x + row_block;
    if (lane == 0) {
        int prev = 0;
        asm volatile("atom.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tickets + ticket_idx) : "memory");
        if (prev + 1 == k_splits) is_last = 1;
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (is_last) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        auto red = [&](int row, int tl) {
            if (row < N && tl < valid_t) {
                const size_t idx = static_cast<size_t>(tok_base + tl) * N + row;
                float sum = 0.0f;
                for (int k = 0; k < k_splits; ++k) sum += __ldcg(&splitk_buf[static_cast<size_t>(k) * split_stride + idx]);
                y_bf16[idx] = apply_epilogue_bf16(sum, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            red(r0 + group,     nt * 8 + tig * 2);
            red(r0 + group,     nt * 8 + tig * 2 + 1);
            red(r0 + group + 8, nt * 8 + tig * 2);
            red(r0 + group + 8, nt * 8 + tig * 2 + 1);
        }
        __syncthreads();
        if (lane == 0) {
            asm volatile("st.release.gpu.s32 [%0], 0;" :: "l"(tickets + ticket_idx) : "memory");
        }
    }
}

// 4-warp cooperative K-split CHUNK_B=8 kernel for T<=8, k_splits==1 (replaces 1-warp n8_c8):
// 4x higher SM warp occupancy (20 warps/SM vs 5 warps/SM) using the same 16.9 KiB SMEM, 0 global atomics.
template <int NTILES>
__device__ void mxfp8_planar_mma_4w_c8_ksplit_stage(
    int row_block,
    int tok_block,
    int tid,
    const uint32_t* __restrict__ x_u32,
    const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    constexpr int kTileT = NTILES * 8;
    constexpr int kChunkB = 8;
    constexpr int kSmemStride = kChunkB * 32 + 8;
    constexpr int kWBlocks = kChunkB / 4;  // 2 blocks/warp
    constexpr int kV8PerRow = 32;          // 1024 B / 32 B
    constexpr int kTotalV8 = 16 * kV8PerRow;
    __shared__ __align__(32) uint32_t sw[16][kSmemStride];

    const int tok_base = tok_block * kTileT;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int r0 = row_block * 16;
    if (r0 >= N) {
        basalt::kernels::pdl_wait();
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int valid_rows = min(16, N - r0);
    const int n_blocks = K / 128;
    const int n_chunks = n_blocks / kChunkB;
    const int k_u32 = K / 4;
    const uint32_t* w_base = reinterpret_cast<const uint32_t*>(w_codes) + static_cast<size_t>(r0) * k_u32;
    const uint32_t* ws_base = w_scales_u32 + static_cast<size_t>(r0) * n_blocks;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (n_chunks <= 0) basalt::kernels::pdl_wait();

    for (int c = 0; c < n_chunks; ++c) {
        const size_t col_off = static_cast<size_t>(c) * 256u;
        const int lim = (valid_rows == 16) ? kTotalV8 : (valid_rows * kV8PerRow);
        for (int idx = tid; idx < lim; idx += 128) {
            const int rr = idx >> 5;
            const int cc = idx & 31;
            reinterpret_cast<u32x8*>(sw[rr])[cc] =
                ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr) * k_u32 + col_off) + cc);
        }
        if (c == 0) basalt::kernels::pdl_wait();
        __syncthreads();

        const int bc_base = warp * kWBlocks;
        const int b0 = c * kChunkB + bc_base;
#pragma unroll
        for (int bc = 0; bc < kWBlocks; ++bc) {
            const uint32_t raw_sfa = (sfa_row < valid_rows)
                ? __ldg(ws_base + static_cast<size_t>(sfa_row) * n_blocks + (b0 + bc))
                : 0u;
            const uint32_t sfa = raw_sfa & ~__vcmpeq4(raw_sfa, 0xFFFFFFFFu);
            uint32_t sfb[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tk = nt * 8 + group;
                sfb[nt] = (tk < valid_t) ? __ldg(&xs_u32[static_cast<size_t>(tok_base + tk) * n_blocks + (b0 + bc)]) : 0u;
            }
            const uint32_t* rl = sw[group] + (bc_base + bc) * 32;
            const uint32_t* rh = sw[group + 8] + (bc_base + bc) * 32;
            auto do_ks = [&]<int KS>() {
                uint32_t af[4] = {
                    rl[KS * 8 + tig], rh[KS * 8 + tig],
                    rl[KS * 8 + 4 + tig], rh[KS * 8 + 4 + tig]
                };
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + group;
                    uint32_t b0v = 0u, b1v = 0u;
                    if (tk < valid_t) {
                        const uint32_t* xp = x_u32 + static_cast<size_t>(tok_base + tk) * k_u32 + (b0 + bc) * 32 + KS * 8;
                        b0v = __ldg(xp + tig);
                        b1v = __ldg(xp + 4 + tig);
                    }
                    mma_mxfp8_m16n8k32<KS>(acc[nt], af, b0v, b1v, sfa, sfb[nt]);
                }
            };
            do_ks.template operator()<0>();
            do_ks.template operator()<1>();
            do_ks.template operator()<2>();
            do_ks.template operator()<3>();
        }
        __syncthreads();
    }

    float (*s_red)[16][8] = reinterpret_cast<float (*)[16][8]>(sw);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        s_red[warp][group][tig * 2] = acc[nt][0];
        s_red[warp][group][tig * 2 + 1] = acc[nt][1];
        s_red[warp][group + 8][tig * 2] = acc[nt][2];
        s_red[warp][group + 8][tig * 2 + 1] = acc[nt][3];
        __syncthreads();
        if (tid < 16 * valid_t) {
            const int r = tid & 15;
            const int tl = tid >> 4;
            if (r0 + r < N) {
                const float sum = s_red[0][r][tl] + s_red[1][r][tl] + s_red[2][r][tl] + s_red[3][r][tl];
                y_bf16[static_cast<size_t>(tok_base + tl) * N + r0 + r] = apply_epilogue_bf16(sum, clamp_scale, inv_clamp);
            }
        }
        if (nt + 1 < NTILES) __syncthreads();
    }
}

// Zero-weight-SMEM multi-warp cooperative K-split planar MXFP8 Tensor Core MMA using
// 256-bit streaming loads + 4x4 subwarp shuffle transpose and PDL early weight preload.
// Supports any K % 128 == 0 with zero global atomics and deterministic fixed-order reduction.
template <int NTILES, int WARPS>
__device__ void mxfp8_planar_mma_nosmem_stage(
    int row_block,
    int tok_block,
    int tid,
    const uint32_t* __restrict__ x_u32,
    const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    constexpr int kTileT = NTILES * 8;
    __shared__ float s_red[WARPS][16][kTileT];

    const int tok_base = tok_block * kTileT;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int r0 = row_block * 16;
    if (r0 >= N) {
        basalt::kernels::pdl_wait();
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int valid_rows = min(16, N - r0);
    const int n_blocks = K / 128;
    const int k_u32 = K / 4;
    const uint8_t* w_base = w_codes + static_cast<size_t>(r0) * K;
    const uint32_t* ws_base = w_scales_u32 + static_cast<size_t>(r0) * n_blocks;
    const bool rlo_ok = (group < valid_rows);
    const bool rhi_ok = (group + 8 < valid_rows);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // Issue each warp's first constant weight block before pdl_wait() to overlap DRAM latency with quant_act.
    u32x8 rlo_first{}, rhi_first{};
    uint32_t sfa_first = 0u;
    if (warp < n_blocks) {
        const size_t col0 = static_cast<size_t>(warp) * 128u + static_cast<size_t>(tig) * 32u;
        if (rlo_ok) rlo_first = ld_v8_u32_ef(w_base + static_cast<size_t>(group) * K + col0);
        if (rhi_ok) rhi_first = ld_v8_u32_ef(w_base + static_cast<size_t>(group + 8) * K + col0);
        if (sfa_row < valid_rows) sfa_first = __ldg(ws_base + static_cast<size_t>(sfa_row) * n_blocks + warp);
    }
    basalt::kernels::pdl_wait();

    for (int b = warp; b < n_blocks; b += WARPS) {
        u32x8 rlo{}, rhi{};
        uint32_t raw_sfa = 0u;
        if (b == warp) {
            rlo = rlo_first;
            rhi = rhi_first;
            raw_sfa = sfa_first;
        } else {
            const size_t col_off = static_cast<size_t>(b) * 128u + static_cast<size_t>(tig) * 32u;
            if (rlo_ok) rlo = ld_v8_u32_ef(w_base + static_cast<size_t>(group) * K + col_off);
            if (rhi_ok) rhi = ld_v8_u32_ef(w_base + static_cast<size_t>(group + 8) * K + col_off);
            if (sfa_row < valid_rows) raw_sfa = __ldg(ws_base + static_cast<size_t>(sfa_row) * n_blocks + b);
        }
        const uint32_t sfa = raw_sfa & ~__vcmpeq4(raw_sfa, 0xFFFFFFFFu);

        uint32_t sfb[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tk = nt * 8 + group;
            sfb[nt] = (tk < valid_t) ? __ldg(&xs_u32[static_cast<size_t>(tok_base + tk) * n_blocks + b]) : 0u;
        }

        uint32_t a0[4], a2[4], a1[4], a3[4];
        transpose4x4_subwarp(rlo.v[0], rlo.v[1], rlo.v[2], rlo.v[3], tig, a0);
        transpose4x4_subwarp(rlo.v[4], rlo.v[5], rlo.v[6], rlo.v[7], tig, a2);
        transpose4x4_subwarp(rhi.v[0], rhi.v[1], rhi.v[2], rhi.v[3], tig, a1);
        transpose4x4_subwarp(rhi.v[4], rhi.v[5], rhi.v[6], rhi.v[7], tig, a3);

        auto do_ks = [&]<int KS>() {
            uint32_t af[4] = {a0[KS], a1[KS], a2[KS], a3[KS]};
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tk = nt * 8 + group;
                uint32_t b0v = 0u, b1v = 0u;
                if (tk < valid_t) {
                    const uint32_t* xp = x_u32 + static_cast<size_t>(tok_base + tk) * k_u32 + b * 32 + KS * 8;
                    b0v = __ldg(xp + tig);
                    b1v = __ldg(xp + 4 + tig);
                }
                mma_mxfp8_m16n8k32<KS>(acc[nt], af, b0v, b1v, sfa, sfb[nt]);
            }
        };
        do_ks.template operator()<0>();
        do_ks.template operator()<1>();
        do_ks.template operator()<2>();
        do_ks.template operator()<3>();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        s_red[warp][group][nt * 8 + tig * 2] = acc[nt][0];
        s_red[warp][group][nt * 8 + tig * 2 + 1] = acc[nt][1];
        s_red[warp][group + 8][nt * 8 + tig * 2] = acc[nt][2];
        s_red[warp][group + 8][nt * 8 + tig * 2 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * valid_t; idx += WARPS * 32) {
        const int r = idx & 15;
        const int tl = idx >> 4;
        if (r0 + r < N) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += s_red[w][r][tl];
            y_bf16[static_cast<size_t>(tok_base + tl) * N + r0 + r] = apply_epilogue_bf16(sum, clamp_scale, inv_clamp);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) mxfp8_planar_mma_n8_8w_nosmem_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_nosmem_stage<1, 8>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(256) mxfp8_planar_mma_n16_8w_nosmem_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_nosmem_stage<2, 8>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(128, 4) mxfp8_planar_mma_n8_4w_c8_ksplit_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_4w_c8_ksplit_stage<1>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 6) mxfp8_planar_mma_n8_c8_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<1, 8, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 6) mxfp8_planar_mma_n16_c8_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<2, 8, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 12) mxfp8_planar_mma_n8_c4_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<1, 4, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 12) mxfp8_planar_mma_n16_c4_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<2, 4, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_planar_mma_n8_c4_sk_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<1, 4, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_planar_mma_n16_c4_sk_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<2, 4, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_planar_mma_n8_c1_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<1, 1, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_planar_mma_n16_c1_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<2, 1, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_planar_mma_n32_c4_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<4, 4, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 6) mxfp8_planar_mma_n32_c4_sk_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<4, 4, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_planar_mma_n32_c1_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_codes, const uint32_t* __restrict__ w_scales_u32,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_planar_mma_w1_stage<4, 1, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_codes, w_scales_u32, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

}  // namespace

void launch_mxfp8_planar_mma_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    uint32_t* act_u32_scratch,
    uint32_t* act_scale_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return;

    const int n_blocks = K / 128;
    const uint32_t* w_scales_u32 = reinterpret_cast<const uint32_t*>(w_planar + static_cast<size_t>(N) * K);
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;

    basalt::kernels::PdlScope pdl_scope(/*on=*/true, /*first_plain=*/true);
    basalt::kernels::launch_pdl(
        mxfp8_quant_act_u32_kernel, dim3(static_cast<unsigned>(num_tokens * n_blocks)), dim3(32), 0, stream,
        x_bf16, act_u32_scratch, act_scale_scratch, K);

    static thread_local int cached_dev = -1;
    static thread_local int cached_sm_count = 48;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != cached_dev) {
        int sms = 48;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess && sms > 0) {
            cached_sm_count = sms;
        }
        cached_dev = cur_dev;
    }

    const int row_blocks = (N + kMmaRowsPerWarp - 1) / kMmaRowsPerWarp;
    const bool wide_sm = (cached_sm_count >= 120);
    if (wide_sm && num_tokens <= 16) {
        const dim3 grid(static_cast<unsigned>(row_blocks), 1u, 1u);
        if (num_tokens <= 8) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n8_8w_nosmem_kernel, grid, dim3(256), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16,
                num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n16_8w_nosmem_kernel, grid, dim3(256), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16,
                num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        }
        return;
    }

    const bool high_sm = (cached_sm_count >= 96);
    const bool has_splitk = (splitk_scratch != nullptr && tickets_scratch != nullptr);
    const int n_chunks_c4 = n_blocks / 4;

    bool use_c8 = false;
    bool use_c4_nosk = false;
    bool use_c4_sk = false;
    int k_splits = 1;

    if (high_sm) {
        if ((n_blocks & 3) == 0) {
            if (has_splitk && row_blocks < 2 * cached_sm_count && n_chunks_c4 >= 2) {
                use_c4_sk = true;
                k_splits = (n_chunks_c4 >= 4) ? 4 : 2;
            } else {
                use_c4_nosk = true;
            }
        }
    } else {
        // Compact GPUs (sm_count < 96): use CHUNK_B=4 no-splitk (2x occupancy) for medium N<=4096, K<=4096,
        // CHUNK_B=8 for wide N>4096 or deep K>4096, and Split-K for small N<1536.
        if ((n_blocks & 3) == 0 && row_blocks >= 96 && row_blocks <= 256 && K <= 4096) {
            use_c4_nosk = true;
        } else {
            use_c8 = ((n_blocks & 7) == 0) && (row_blocks >= 96);
            use_c4_sk = !use_c8 && ((n_blocks & 3) == 0);
            if (use_c4_sk && has_splitk) {
                if (row_blocks <= 32 && n_chunks_c4 >= 4) k_splits = 4;
                else if (row_blocks < 96 && n_chunks_c4 >= 2) k_splits = 2;
            }
        }
    }

    if (num_tokens <= 8) {
        const dim3 grid(static_cast<unsigned>(row_blocks), 1u, static_cast<unsigned>(k_splits));
        if (use_c8 && !high_sm && k_splits == 1) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n8_4w_c8_ksplit_kernel, grid, dim3(128), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16,
                num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        } else if (use_c8) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n8_c8_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        } else if (use_c4_nosk) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n8_c4_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        } else if (use_c4_sk) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n8_c4_sk_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n8_c1_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        }
    } else if (num_tokens <= 16) {
        const dim3 grid(static_cast<unsigned>(row_blocks), 1u, static_cast<unsigned>(k_splits));
        if (use_c8) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n16_c8_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        } else if (use_c4_nosk) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n16_c4_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        } else if (use_c4_sk) {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n16_c4_sk_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n16_c1_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        }
    } else {
        const int tok_blocks = (num_tokens + 31) / 32;
        const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(tok_blocks), static_cast<unsigned>(k_splits));
        if ((n_blocks & 3) == 0) {
            if (use_c4_sk && k_splits > 1) {
                basalt::kernels::launch_pdl(
                    mxfp8_planar_mma_n32_c4_sk_kernel, grid, dim3(32), 0, stream,
                    act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                    num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
            } else {
                basalt::kernels::launch_pdl(
                    mxfp8_planar_mma_n32_c4_kernel, grid, dim3(32), 0, stream,
                    act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                    num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
            }
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_planar_mma_n32_c1_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_planar, w_scales_u32, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, 1, clamp_relu2_scale, inv_clamp);
        }
    }
}

void launch_mxfp8_linear_mma_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    uint32_t* act_u32_scratch,
    uint32_t* act_scale_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return;

    const int n_blocks = K / 128;
    const bool fast_aligned =
        act_u32_scratch != nullptr && act_scale_scratch != nullptr &&
        (N % kMmaRowsPerWarp == 0) && ((n_blocks & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_mxfp8) & 15u) == 0u);
    if (!fast_aligned) {
        launch_mxfp8_linear_fused_bf16(x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_relu2_scale, stream);
        return;
    }

    const int n_chunks = n_blocks / kChunkBlocks;
    const bool use_cpa = (N < 8192);
    int k_splits = 1;
    if (use_cpa && splitk_scratch != nullptr && tickets_scratch != nullptr && n_chunks >= 2) {
        k_splits = (K >= 4096) ? 4 : 2;
        if (k_splits > n_chunks) k_splits = n_chunks;
    }

    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;

    // Overlap quant_act with MMA's first weight fetch using Blackwell Programmatic Dependent Launch (PDL).
    basalt::kernels::PdlScope pdl_scope(/*on=*/true, /*first_plain=*/true);
    basalt::kernels::launch_pdl(
        mxfp8_quant_act_u32_kernel, dim3(static_cast<unsigned>(num_tokens * n_blocks)), dim3(32), 0, stream,
        x_bf16, act_u32_scratch, act_scale_scratch, K);

    const int row_blocks = N / kMmaRowsPerWarp;
    if (num_tokens <= 8) {
        const dim3 grid(static_cast<unsigned>(row_blocks), 1u, static_cast<unsigned>(k_splits));
        if (use_cpa) {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n8_cpa_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n8_sync_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        }
    } else {
        const int tok_blocks = (num_tokens + 15) / 16;
        const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(tok_blocks), static_cast<unsigned>(k_splits));
        if (use_cpa) {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n16_cpa_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n16_sync_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        }
    }
}

}  // namespace basalt::models::nemochonk
