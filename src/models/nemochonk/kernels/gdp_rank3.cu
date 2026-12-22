// src/models/nemochonk/kernels/gdp_rank3.cu - Rank-3 Householder Gated Delta Product + conv1d(k=4) + Mamba-2 gated RMSNorm.
//
// Geometry: n_heads=24, qk_dim=128, v_dim=64, num_householder=3, conv_k=4.
// State S_h [64, 128] FP32 is tiled across 1 block per head (256 threads = 64 rows x 4 threads/row,
// 32 floats/thread in registers -> zero spills across all 3 Householder reflections and window tokens).
#include "models/nemochonk/kernels/gdp_rank3.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kQkDim = 128;
constexpr int kVDim = 64;
constexpr int kNumHH = 3;
constexpr int kThreadsPerRow = 4;
constexpr int kBlockThreads = kVDim * kThreadsPerRow;  // 256 threads
constexpr int kElemsPerThread = kQkDim / kThreadsPerRow;  // 32 floats/thread
constexpr int kConvThreads = 128;
constexpr int kWarpStepWarps = 8;  // 8 warps/CTA x 8 CTAs/head x 24 heads = 192 CTAs (2x less L2 traffic, 100% SMs!)

__device__ __forceinline__ float4 bf16x4_u2_to_f4(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float dot4_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float row4_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ float4 h2x2_to_f4(uint2 raw) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void warp_reduce_sum_x2(float& a, float& b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
        b += __shfl_xor_sync(0xFFFFFFFFu, b, off);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Causal depthwise conv1d (k=4) + SiLU stage: 1 thread per channel across d_conv=16896.
__device__ void gdp_conv1d_silu_stage(
    int ch,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    if (ch >= d_conv) return;
    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 3]);

    __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < num_tokens; ++t) {
        const float xt = __bfloat162float(x_in[static_cast<size_t>(t) * d_conv + ch]);
        const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
        y_out[static_cast<size_t>(t) * d_conv + ch] = __float2bfloat16(silu_f(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + ch) * 3;
            snap[0] = __float2bfloat16(s0);
            snap[1] = __float2bfloat16(s1);
            snap[2] = __float2bfloat16(s2);
        }
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// Rank-3 Householder GDP state update + Mamba-2 gated RMSNorm stage (1 block per head).
__device__ void gdp_rank3_step_stage(
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int n_heads,
    float norm_eps) {
    __shared__ float sk[kNumHH][kQkDim];
    __shared__ float sq[kQkDim];
    __shared__ float sv[kNumHH][kVDim];
    __shared__ float s_gated[kVDim];
    __shared__ float s_norm_reduce[4];
    __shared__ float s_decay;
    __shared__ float s_beta[kNumHH];

    const int v_row = tid / kThreadsPerRow;   // 0..63
    const int k_lane = tid % kThreadsPerRow;  // 0..3
    const int k_base = k_lane * kElemsPerThread;

    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int v_tot = n_heads * kNumHH * kVDim;
    const int d_conv = q_dim + k_dim + v_tot;

    // Load this thread's 32 floats of S_h[v_row, k_base..k_base+31] into registers.
    float* s_ptr = ssm_state + (static_cast<size_t>(head) * kVDim + v_row) * kQkDim + k_base;
    float s_reg[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        s_reg[i] = s_ptr[i];
    }

    const float neg_exp_a = -expf(a_log[head]);
    const float dt_b = dt_bias[head];
    const float q_scale = 0.08838834764831845f;  // 128^-0.5

    for (int t = 0; t < num_tokens; ++t) {
        const __nv_bfloat16* row_qkv = qkv_silu + static_cast<size_t>(t) * d_conv;

        // 1. Load q, k_0..2, and v_0..2 into shared memory, and compute decay/beta gates in FP32.
        if (tid < kQkDim) {
            sq[tid] = __bfloat162float(row_qkv[static_cast<size_t>(head) * kQkDim + tid]);
            const __nv_bfloat16* k_head = row_qkv + q_dim + static_cast<size_t>(head) * (kNumHH * kQkDim);
#pragma unroll
            for (int r = 0; r < kNumHH; ++r) {
                sk[r][tid] = __bfloat162float(k_head[r * kQkDim + tid]);
            }
        }
        if (tid < kNumHH * kVDim) {
            const int r = tid / kVDim;
            const int vi = tid % kVDim;
            const __nv_bfloat16* v_head = row_qkv + q_dim + k_dim + static_cast<size_t>(head) * (kNumHH * kVDim);
            sv[r][vi] = __bfloat162float(v_head[r * kVDim + vi]);
        }
        if (tid == 0) {
            const float d_val = __bfloat162float(decay_raw[static_cast<size_t>(t) * n_heads + head]);
            s_decay = expf(neg_exp_a * softplus_f(d_val + dt_b));
        }
        if (tid < kNumHH) {
            const float b_val = __bfloat162float(beta_raw[(static_cast<size_t>(t) * n_heads + head) * kNumHH + tid]);
            s_beta[tid] = sigmoid_f(b_val);
        }
        __syncthreads();

        // 2. L2-normalize q (with 128^-0.5 scale) and k_0..2 using first 4 warps (1 warp per 128-vec).
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < 4) {
            float* vec = (warp == 3) ? sq : sk[warp];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = vec[lane + j * 32];
                ss = fmaf(x, x, ss);
            }
            const float inv = rsqrtf(warp_reduce_sum(ss) + 1e-6f) * ((warp == 3) ? q_scale : 1.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                vec[lane + j * 32] *= inv;
            }
        }
        __syncthreads();

        // 3. Step 0: apply token decay ONCE.
        const float dec = s_decay;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            s_reg[i] *= dec;
        }

        // 4. Three sequential Householder rank-1 updates (zero decay on r=1, 2).
#pragma unroll
        for (int r = 0; r < kNumHH; ++r) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                dot = fmaf(s_reg[i], sk[r][k_base + i], dot);
            }
            const float sk_val = row4_reduce_sum(dot);
            const float delta = s_beta[r] * (sv[r][v_row] - sk_val);
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                s_reg[i] = fmaf(delta, sk[r][k_base + i], s_reg[i]);
            }
        }

        // 5. Readout ONCE after r=2, apply Mamba-2 SiLU gate BEFORE group RMSNorm (`norm_before_gate=False`).
        float o_dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            o_dot = fmaf(s_reg[i], sq[k_base + i], o_dot);
        }
        const float o_val = row4_reduce_sum(o_dot);
        if (k_lane == 0) {
            const float z_val = __bfloat162float(
                z_gate[(static_cast<size_t>(t) * n_heads + head) * kVDim + v_row]);
            s_gated[v_row] = o_val * silu_f(z_val);
        }
        __syncthreads();

        // Group RMSNorm over v_dim = 64 elements (2 warps)
        if (tid < kVDim) {
            const float gv = s_gated[tid];
            const float wsum = warp_reduce_sum(gv * gv);
            if (lane == 0) s_norm_reduce[warp] = wsum;
        }
        __syncthreads();

        if (tid < kVDim) {
            const float inv_rms = rsqrtf((s_norm_reduce[0] + s_norm_reduce[1]) * (1.0f / static_cast<float>(kVDim)) + norm_eps);
            const float w_o = o_norm_w[static_cast<size_t>(head) * kVDim + tid];
            out[(static_cast<size_t>(t) * n_heads + head) * kVDim + tid] =
                __float2bfloat16(s_gated[tid] * inv_rms * w_o);
        }

        // Optional 4-slot MTP rollback snapshot of S_h after token t
        if (ssm_snapshots != nullptr) {
            float* snap_ptr = ssm_snapshots +
                ((static_cast<size_t>(t) * n_heads + head) * kVDim + v_row) * kQkDim + k_base;
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                snap_ptr[i] = s_reg[i];
            }
        }
        __syncthreads();
    }

    // Write final FP32 SSM state back to global memory.
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        s_ptr[i] = s_reg[i];
    }
}

// Strided causal depthwise conv1d (k=4) + SiLU reading directly from fused gdp_in_buf [T, in_stride].
__device__ void gdp_conv1d_silu_strided_stage(
    int ch,
    const __nv_bfloat16* __restrict__ x_in,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    if (ch >= d_conv) return;
    const float4 w = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(ch) * 4));
    __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < num_tokens; ++t) {
        const float xt = __bfloat162float(x_in[static_cast<size_t>(t) * in_stride + ch]);
        const float acc = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xt * w.w)));
        y_out[static_cast<size_t>(t) * d_conv + ch] = __float2bfloat16(acc / (1.0f + __expf(-acc)));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + ch) * 3;
            snap[0] = __float2bfloat16(s0);
            snap[1] = __float2bfloat16(s1);
            snap[2] = __float2bfloat16(s2);
        }
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// Parallel per-(head, tok) L2-norm of q/k[0..2] + decay/beta gate prep + head-major [head, T, ...] staging.
template <bool OUT_FP16>
__device__ void gdp_l2norm_prep_stage(
    int head,
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ vz_hm,
    void* __restrict__ qk_norm_out,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    const int warp = tid >> 5;  // 0: q, 1: k0, 2: k1, 3: k2
    const int lane = tid & 31;
    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int z_dim = n_heads * kVDim;
    const __nv_bfloat16* row_qkv = qkv_silu + static_cast<size_t>(tok) * d_conv;

    const __nv_bfloat16* src = (warp == 0)
        ? (row_qkv + static_cast<size_t>(head) * kQkDim)
        : (row_qkv + q_dim + (static_cast<size_t>(head) * kNumHH + (warp - 1)) * kQkDim);
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const float4 v = bf16x4_u2_to_f4(raw);
    const float ss = warp_reduce_sum(dot4_f4(v, v));
    const float scale = (warp == 0) ? 0.08838834764831845f : 1.0f;
    const float inv = rsqrtf(ss + 1e-6f) * scale;

    const size_t ht = static_cast<size_t>(head) * num_tokens + tok;
    if constexpr (OUT_FP16) {
        __half* dst16 = reinterpret_cast<__half*>(qk_norm_out) + (ht * 4 + warp) * kQkDim + lane * 4;
        const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
        uint2 u2;
        u2.x = *reinterpret_cast<const uint32_t*>(&h0);
        u2.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst16) = u2;
    } else {
        float* dst = reinterpret_cast<float*>(qk_norm_out) + (ht * 4 + warp) * kQkDim + lane * 4;
        *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }

    const __nv_bfloat16* in_row = gdp_in_buf + static_cast<size_t>(tok) * in_stride;
    const __nv_bfloat16* vz_src = (warp < kNumHH)
        ? (row_qkv + q_dim + k_dim + (static_cast<size_t>(head) * kNumHH + warp) * kVDim)
        : (in_row + d_conv + static_cast<size_t>(head) * kVDim);
    __nv_bfloat16* vz_dst = vz_hm + (ht * 4 + warp) * kVDim;
    *reinterpret_cast<uint32_t*>(vz_dst + lane * 2) = *reinterpret_cast<const uint32_t*>(vz_src + lane * 2);

    if (tid == 0) {
        const float d_val = __bfloat162float(in_row[d_conv + z_dim + head]);
        const float dec = expf(-expf(a_log[head]) * softplus_f(d_val + dt_bias[head]));
        const __nv_bfloat16* b_ptr = in_row + d_conv + z_dim + n_heads + head * kNumHH;
        const float b0 = sigmoid_f(__bfloat162float(b_ptr[0]));
        const float b1 = sigmoid_f(__bfloat162float(b_ptr[1]));
        const float b2 = sigmoid_f(__bfloat162float(b_ptr[2]));
        *reinterpret_cast<float4*>(gates_f32 + ht * 4) = make_float4(dec, b0, b1, b2);
    }
}

// Single-launch fused decode/verify GDP megakernel (T <= 8, 1 CTA/head, 512 threads = 16 warps):
// fuses conv1d+SiLU (register-resident weights & rolling state across T), L2-norm, gate prep (optional
// separate db_buf), rank-3 Householder SSM update (4 v-rows/warp in regs), and Group RMSNorm into 1 launch!
__device__ void gdp_rank3_decode_mega_stage(
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ db_buf,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int n_heads,
    int d_conv,
    float norm_eps,
    const int32_t* d_active_slot = nullptr,
    int ssm_ring_stride = 0,
    int conv_ring_stride = 0,
    int ring_slots = 0) {
    __shared__ __align__(16) float sqk[4][kQkDim];
    __shared__ __align__(16) float sv[kNumHH][kVDim];
    __shared__ float s_gates[4];
    __shared__ float s_gated[kVDim];

    const int warp = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31
    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int z_dim = n_heads * kVDim;

    const bool use_ring = (d_active_slot != nullptr && ring_slots > 0 && ssm_ring_stride > 0 && conv_ring_stride > 0);
    const int in_slot = use_ring ? __ldcg(d_active_slot) : 0;
    const size_t ssm_in_off = use_ring ? static_cast<size_t>(in_slot) * ssm_ring_stride : 0u;
    const size_t conv_in_off = use_ring ? static_cast<size_t>(in_slot) * conv_ring_stride : 0u;

    // 1. Load this warp's 4 v-rows of SSM state S_h[v_row, 128] into registers ONCE.
    const int v_base = warp * 4;
    float4 s_reg[4];
#pragma unroll
    for (int iv = 0; iv < 4; ++iv) {
        const size_t eoff = (static_cast<size_t>(head) * kVDim + (v_base + iv)) * kQkDim + lane * 4;
        s_reg[iv] = __ldcs(reinterpret_cast<const float4*>(ssm_state + ssm_in_off + eoff));
    }

    // 2. Load conv1d weights + rolling 3-token state into registers ONCE across all num_tokens.
    const int qk_idx = tid >> 7;    // 0: q, 1..3: k0..k2
    const int qk_col = tid & 127;
    const int qk_ch = (qk_idx == 0)
        ? (head * kQkDim + qk_col)
        : (q_dim + head * (kNumHH * kQkDim) + (qk_idx - 1) * kQkDim + qk_col);
    const float4 qk_w = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(qk_ch) * 4));
    __nv_bfloat16* const qk_st0 = conv_state + conv_in_off + static_cast<size_t>(qk_ch) * 3;
    float qk_s0 = __bfloat162float(qk_st0[0]);
    float qk_s1 = __bfloat162float(qk_st0[1]);
    float qk_s2 = __bfloat162float(qk_st0[2]);

    const bool has_v = (tid < kNumHH * kVDim);
    const int v_ch = q_dim + k_dim + head * (kNumHH * kVDim) + tid;
    float4 v_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    if (has_v) {
        v_w = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_ch) * 4));
        __nv_bfloat16* const v_st0 = conv_state + conv_in_off + static_cast<size_t>(v_ch) * 3;
        v_s0 = __bfloat162float(v_st0[0]);
        v_s1 = __bfloat162float(v_st0[1]);
        v_s2 = __bfloat162float(v_st0[2]);
    }

    const float neg_exp_a = -expf(a_log[head]);
    const float dt_b = dt_bias[head];

    for (int t = 0; t < num_tokens; ++t) {
        const __nv_bfloat16* in_row = gdp_in_buf + static_cast<size_t>(t) * in_stride;
        const int out_slot = use_ring ? ((in_slot + 1 + t) % ring_slots) : 0;

        // Stage A: Causal depthwise conv1d + SiLU (exact BF16 rounding) -> SMEM.
        {
            const float xt = __bfloat162float(in_row[qk_ch]);
            const float acc = fmaf(qk_s0, qk_w.x, fmaf(qk_s1, qk_w.y, fmaf(qk_s2, qk_w.z, xt * qk_w.w)));
            sqk[qk_idx][qk_col] = __bfloat162float(__float2bfloat16(silu_f(acc)));
            qk_s0 = qk_s1;
            qk_s1 = qk_s2;
            qk_s2 = xt;
            if (use_ring) {
                __nv_bfloat16* dst = conv_state + static_cast<size_t>(out_slot) * conv_ring_stride + static_cast<size_t>(qk_ch) * 3;
                dst[0] = __float2bfloat16(qk_s0);
                dst[1] = __float2bfloat16(qk_s1);
                dst[2] = __float2bfloat16(qk_s2);
            } else if (conv_snapshots != nullptr) {
                __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + qk_ch) * 3;
                snap[0] = __float2bfloat16(qk_s0);
                snap[1] = __float2bfloat16(qk_s1);
                snap[2] = __float2bfloat16(qk_s2);
            }
        }
        if (has_v) {
            const float xt = __bfloat162float(in_row[v_ch]);
            const float acc = fmaf(v_s0, v_w.x, fmaf(v_s1, v_w.y, fmaf(v_s2, v_w.z, xt * v_w.w)));
            sv[tid >> 6][tid & 63] = __bfloat162float(__float2bfloat16(silu_f(acc)));
            v_s0 = v_s1;
            v_s1 = v_s2;
            v_s2 = xt;
            if (use_ring) {
                __nv_bfloat16* dst = conv_state + static_cast<size_t>(out_slot) * conv_ring_stride + static_cast<size_t>(v_ch) * 3;
                dst[0] = __float2bfloat16(v_s0);
                dst[1] = __float2bfloat16(v_s1);
                dst[2] = __float2bfloat16(v_s2);
            } else if (conv_snapshots != nullptr) {
                __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + v_ch) * 3;
                snap[0] = __float2bfloat16(v_s0);
                snap[1] = __float2bfloat16(v_s1);
                snap[2] = __float2bfloat16(v_s2);
            }
        }
        if (tid == 0) {
            const __nv_bfloat16* db_row = (db_buf != nullptr)
                ? (db_buf + static_cast<size_t>(t) * (n_heads * (1 + kNumHH)))
                : (in_row + d_conv + z_dim);
            const float d_val = __bfloat162float(db_row[head]);
            s_gates[0] = expf(neg_exp_a * softplus_f(d_val + dt_b));
            const __nv_bfloat16* b_ptr = db_row + n_heads + head * kNumHH;
            s_gates[1] = sigmoid_f(__bfloat162float(b_ptr[0]));
            s_gates[2] = sigmoid_f(__bfloat162float(b_ptr[1]));
            s_gates[3] = sigmoid_f(__bfloat162float(b_ptr[2]));
        }
        __syncthreads();

        // Stage B: L2-norm q (with 128^-0.5 scale) and k0..k2 in-place in SMEM (warps 0..3).
        if (warp < 4) {
            float4 v = *reinterpret_cast<const float4*>(&sqk[warp][lane * 4]);
            const float ss = warp_reduce_sum(dot4_f4(v, v));
            const float scale = (warp == 0) ? 0.08838834764831845f : 1.0f;
            const float inv = rsqrtf(ss + 1e-6f) * scale;
            *reinterpret_cast<float4*>(&sqk[warp][lane * 4]) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
        __syncthreads();

        // Stage C: Rank-3 Householder SSM update (all 16 warps x 4 v-rows/warp, zero global intermediates).
        const float dec = s_gates[0];
        const float b0 = s_gates[1];
        const float b1 = s_gates[2];
        const float b2 = s_gates[3];

#pragma unroll
        for (int iv = 0; iv < 4; ++iv) {
            s_reg[iv].x *= dec;
            s_reg[iv].y *= dec;
            s_reg[iv].z *= dec;
            s_reg[iv].w *= dec;
        }
        {
            const float4 k0 = *reinterpret_cast<const float4*>(&sqk[1][lane * 4]);
#pragma unroll
            for (int iv = 0; iv < 4; ++iv) {
                const float delta = b0 * (sv[0][v_base + iv] - warp_reduce_sum(dot4_f4(s_reg[iv], k0)));
                s_reg[iv].x = fmaf(delta, k0.x, s_reg[iv].x);
                s_reg[iv].y = fmaf(delta, k0.y, s_reg[iv].y);
                s_reg[iv].z = fmaf(delta, k0.z, s_reg[iv].z);
                s_reg[iv].w = fmaf(delta, k0.w, s_reg[iv].w);
            }
        }
        {
            const float4 k1 = *reinterpret_cast<const float4*>(&sqk[2][lane * 4]);
#pragma unroll
            for (int iv = 0; iv < 4; ++iv) {
                const float delta = b1 * (sv[1][v_base + iv] - warp_reduce_sum(dot4_f4(s_reg[iv], k1)));
                s_reg[iv].x = fmaf(delta, k1.x, s_reg[iv].x);
                s_reg[iv].y = fmaf(delta, k1.y, s_reg[iv].y);
                s_reg[iv].z = fmaf(delta, k1.z, s_reg[iv].z);
                s_reg[iv].w = fmaf(delta, k1.w, s_reg[iv].w);
            }
        }
        {
            const float4 k2 = *reinterpret_cast<const float4*>(&sqk[3][lane * 4]);
#pragma unroll
            for (int iv = 0; iv < 4; ++iv) {
                const float delta = b2 * (sv[2][v_base + iv] - warp_reduce_sum(dot4_f4(s_reg[iv], k2)));
                s_reg[iv].x = fmaf(delta, k2.x, s_reg[iv].x);
                s_reg[iv].y = fmaf(delta, k2.y, s_reg[iv].y);
                s_reg[iv].z = fmaf(delta, k2.z, s_reg[iv].z);
                s_reg[iv].w = fmaf(delta, k2.w, s_reg[iv].w);
            }
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(&sqk[0][lane * 4]);
            const __nv_bfloat16* z_head = in_row + d_conv + head * kVDim;
#pragma unroll
            for (int iv = 0; iv < 4; ++iv) {
                const int vr = v_base + iv;
                const float o_val = warp_reduce_sum(dot4_f4(s_reg[iv], qv));
                if (lane == 0) {
                    const float z_val = __bfloat162float(__ldg(z_head + vr));
                    s_gated[vr] = o_val * silu_f(z_val);
                }
                if (use_ring) {
                    const size_t eoff = (static_cast<size_t>(head) * kVDim + vr) * kQkDim + lane * 4;
                    *reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(out_slot) * ssm_ring_stride + eoff) = s_reg[iv];
                } else if (ssm_snapshots != nullptr) {
                    const size_t soff = ((static_cast<size_t>(t) * n_heads + head) * kVDim + vr) * kQkDim + lane * 4;
                    *reinterpret_cast<float4*>(ssm_snapshots + soff) = s_reg[iv];
                }
            }
        }
        __syncthreads();

        // Stage D: Single-warp Group RMSNorm over v_dim = 64 -> BF16 out (zero extra barrier!).
        if (warp == 0) {
            const float g0 = s_gated[lane];
            const float g1 = s_gated[32 + lane];
            const float ss = warp_reduce_sum(fmaf(g0, g0, g1 * g1));
            const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kVDim)) + norm_eps);
            const size_t obase = (static_cast<size_t>(t) * n_heads + head) * kVDim;
            const float* w_head = o_norm_w + static_cast<size_t>(head) * kVDim;
            out[obase + lane] = __float2bfloat16(g0 * inv_rms * __ldg(w_head + lane));
            out[obase + 32 + lane] = __float2bfloat16(g1 * inv_rms * __ldg(w_head + 32 + lane));
        }
        if (t + 1 < num_tokens) __syncthreads();
    }

    if (!use_ring) {
#pragma unroll
        for (int iv = 0; iv < 4; ++iv) {
            const size_t eoff = (static_cast<size_t>(head) * kVDim + (v_base + iv)) * kQkDim + lane * 4;
            *reinterpret_cast<float4*>(ssm_state + eoff) = s_reg[iv];
        }
        qk_st0[0] = __float2bfloat16(qk_s0);
        qk_st0[1] = __float2bfloat16(qk_s1);
        qk_st0[2] = __float2bfloat16(qk_s2);
        if (has_v) {
            __nv_bfloat16* const v_st0 = conv_state + static_cast<size_t>(v_ch) * 3;
            v_st0[0] = __float2bfloat16(v_s0);
            v_st0[1] = __float2bfloat16(v_s1);
            v_st0[2] = __float2bfloat16(v_s2);
        }
    }
}

// Fused conv1d + SiLU + L2-norm + decay/beta for small decode windows (T <= 4): 1 block/head, 256 threads!
__device__ void gdp_conv1d_l2norm_fused_stage(
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ qkv_silu,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv,
    const int32_t* d_active_slot = nullptr,
    int conv_ring_stride = 0,
    int ring_slots = 0) {
    __shared__ float sqk[4][kQkDim];  // [0]=q, [1..3]=k0..k2
    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int z_dim = n_heads * kVDim;

    const float neg_exp_a = -expf(a_log[head]);
    const float dt_b = dt_bias[head];
    const bool use_ring = (d_active_slot != nullptr && ring_slots > 0 && conv_ring_stride > 0);
    const int in_slot = use_ring ? __ldcg(d_active_slot) : 0;
    __nv_bfloat16* const conv_in = use_ring ? (conv_state + static_cast<size_t>(in_slot) * conv_ring_stride) : conv_state;

    auto step_conv_ch = [&](int ch, int t) -> float {
        const float4 w = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(ch) * 4));
        __nv_bfloat16* st = conv_in + static_cast<size_t>(ch) * 3;
        float s0 = __bfloat162float(st[0]);
        float s1 = __bfloat162float(st[1]);
        float s2 = __bfloat162float(st[2]);
        if (use_ring) {
            // In ring mode, step strictly forward across t=0..num_tokens-1 writing (in_slot + 1 + t) % ring_slots
            // without overwriting conv_in (caller runs t sequentially per channel below via conv_state alias).
            int tt_in_slot = in_slot;
            if (t > 0) {
                int prev_slot = (tt_in_slot + t) % ring_slots;
                __nv_bfloat16* pst = conv_state + static_cast<size_t>(prev_slot) * conv_ring_stride + static_cast<size_t>(ch) * 3;
                s0 = __bfloat162float(pst[0]);
                s1 = __bfloat162float(pst[1]);
                s2 = __bfloat162float(pst[2]);
            }
            const float xt = __bfloat162float(gdp_in_buf[static_cast<size_t>(t) * in_stride + ch]);
            const float out_v = __bfloat162float(__float2bfloat16(silu_f(fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xt * w.w))))));
            const int out_slot = (in_slot + 1 + t) % ring_slots;
            __nv_bfloat16* dst = conv_state + static_cast<size_t>(out_slot) * conv_ring_stride + static_cast<size_t>(ch) * 3;
            dst[0] = __float2bfloat16(s1);
            dst[1] = __float2bfloat16(s2);
            dst[2] = __float2bfloat16(xt);
            return out_v;
        }
        const float xt = __bfloat162float(gdp_in_buf[static_cast<size_t>(t) * in_stride + ch]);
        const float out_v = __bfloat162float(__float2bfloat16(silu_f(fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xt * w.w))))));
        st[0] = __float2bfloat16(s1);
        st[1] = __float2bfloat16(s2);
        st[2] = __float2bfloat16(xt);
        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + ch) * 3;
            snap[0] = __float2bfloat16(s1);
            snap[1] = __float2bfloat16(s2);
            snap[2] = __float2bfloat16(xt);
        }
        return out_v;
    };

    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < num_tokens; ++t) {
        if (tid < kQkDim) {
            sqk[0][tid] = step_conv_ch(head * kQkDim + tid, t);
            const int k_base = q_dim + head * (kNumHH * kQkDim);
#pragma unroll
            for (int r = 0; r < kNumHH; ++r) {
                sqk[1 + r][tid] = step_conv_ch(k_base + r * kQkDim + tid, t);
            }
        }
        if (tid < kNumHH * kVDim) {
            const int v_ch = q_dim + k_dim + head * (kNumHH * kVDim) + tid;
            const float vv = step_conv_ch(v_ch, t);
            qkv_silu[static_cast<size_t>(t) * d_conv + v_ch] = __float2bfloat16(vv);
        }
        if (tid == 0) {
            const __nv_bfloat16* in_row = gdp_in_buf + static_cast<size_t>(t) * in_stride;
            const float d_val = __bfloat162float(in_row[d_conv + z_dim + head]);
            const float dec = expf(neg_exp_a * softplus_f(d_val + dt_b));
            const __nv_bfloat16* b_ptr = in_row + d_conv + z_dim + n_heads + head * kNumHH;
            *reinterpret_cast<float4*>(gates_f32 + (static_cast<size_t>(t) * n_heads + head) * 4) =
                make_float4(dec, sigmoid_f(__bfloat162float(b_ptr[0])),
                            sigmoid_f(__bfloat162float(b_ptr[1])),
                            sigmoid_f(__bfloat162float(b_ptr[2])));
        }
        __syncthreads();

        if (warp < 4) {
            const float4 v = *reinterpret_cast<const float4*>(&sqk[warp][lane * 4]);
            const float ss = warp_reduce_sum(dot4_f4(v, v));
            const float scale = (warp == 0) ? 0.08838834764831845f : 1.0f;
            const float inv = rsqrtf(ss + 1e-6f) * scale;
            float* dst = qk_norm_f32 + ((static_cast<size_t>(t) * n_heads + head) * 4 + warp) * kQkDim + lane * 4;
            *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
        if (t + 1 < num_tokens) __syncthreads();
    }
}

// Zero-sync warp-per-vrow rank-3 Householder state update!
// Grid = (n_heads=24, 16) = 384 CTAs across all 188 SMs; 4 warps/CTA -> 1 warp per v_row, 32 lanes x float4 = 128 K!
__device__ void gdp_rank3_warp_step_stage(
    int head,
    int v_chunk,
    int tid,
    const float* __restrict__ qk_norm_f32,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ gates_f32,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads,
    int d_conv,
    const int32_t* d_active_slot = nullptr,
    int ssm_ring_stride = 0,
    int ring_slots = 0) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = v_chunk * kWarpStepWarps + warp;
    if (v_row >= kVDim) return;

    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int v_base_head = q_dim + k_dim + head * (kNumHH * kVDim);
    const int z_off = d_conv + head * kVDim + v_row;
    const size_t elem_off = (static_cast<size_t>(head) * kVDim + v_row) * kQkDim + lane * 4;
    const bool use_ring = (d_active_slot != nullptr && ring_slots > 0 && ssm_ring_stride > 0);
    const int in_slot = use_ring ? __ldcg(d_active_slot) : 0;

    float4* s_ptr = reinterpret_cast<float4*>(
        ssm_state + (use_ring ? static_cast<size_t>(in_slot) * ssm_ring_stride : 0u) + elem_off);
    float4 s = *s_ptr;

    for (int t = 0; t < num_tokens; ++t) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(gates_f32 + (static_cast<size_t>(t) * n_heads + head) * 4));
        const float dec = g.x;
        const float beta[3] = {g.y, g.z, g.w};

        s.x *= dec;
        s.y *= dec;
        s.z *= dec;
        s.w *= dec;

        const float* qk_t = qk_norm_f32 + (static_cast<size_t>(t) * n_heads + head) * (4 * kQkDim);
        const __nv_bfloat16* v_t = qkv_silu + static_cast<size_t>(t) * d_conv + v_base_head;

#pragma unroll
        for (int r = 0; r < kNumHH; ++r) {
            const float4 kr = __ldg(reinterpret_cast<const float4*>(qk_t + (1 + r) * kQkDim + lane * 4));
            const float sk_val = warp_reduce_sum(dot4_f4(s, kr));
            const float vr = __bfloat162float(__ldg(v_t + r * kVDim + v_row));
            const float delta = beta[r] * (vr - sk_val);
            s.x = fmaf(delta, kr.x, s.x);
            s.y = fmaf(delta, kr.y, s.y);
            s.z = fmaf(delta, kr.z, s.z);
            s.w = fmaf(delta, kr.w, s.w);
        }

        const float4 qv = __ldg(reinterpret_cast<const float4*>(qk_t + lane * 4));
        const float o_val = warp_reduce_sum(dot4_f4(s, qv));
        if (lane == 0) {
            const float z_val = __bfloat162float(__ldg(gdp_in_buf + static_cast<size_t>(t) * in_stride + z_off));
            gated_out_f32[(static_cast<size_t>(t) * n_heads + head) * kVDim + v_row] = o_val * silu_f(z_val);
        }

        if (use_ring) {
            const int out_slot = (in_slot + 1 + t) % ring_slots;
            float4* snap_ptr = reinterpret_cast<float4*>(
                ssm_state + static_cast<size_t>(out_slot) * ssm_ring_stride + elem_off);
            *snap_ptr = s;
        } else if (ssm_snapshots != nullptr) {
            float4* snap_ptr = reinterpret_cast<float4*>(
                ssm_snapshots + ((static_cast<size_t>(t) * n_heads + head) * kVDim + v_row) * kQkDim + lane * 4);
            *snap_ptr = s;
        }
    }

    if (!use_ring) {
        *s_ptr = s;
    }
}

// Head-major contiguous zero-sync warp-per-vrow rank-3 Householder state update for prefill (T > 4)!
__device__ void gdp_rank3_warp_step_hm_stage(
    int head,
    int v_chunk,
    int tid,
    const float* __restrict__ qk_norm_hm,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = v_chunk * kWarpStepWarps + warp;
    if (v_row >= kVDim) return;

    float4* s_ptr = reinterpret_cast<float4*>(
        ssm_state + (static_cast<size_t>(head) * kVDim + v_row) * kQkDim + lane * 4);
    float4 s = *s_ptr;

    const size_t h_base = static_cast<size_t>(head) * num_tokens;
    for (int t = 0; t < num_tokens; ++t) {
        const size_t ht = h_base + t;
        const float* qk_t = qk_norm_hm + ht * (4 * kQkDim);
        const __nv_bfloat16* vz_t = vz_hm + ht * (4 * kVDim);

        // Issue all 4 float4 Q/K loads + gates + V/Z loads upfront in one parallel wave (collapses 4 serial latencies!).
        const float4 g = __ldg(reinterpret_cast<const float4*>(gates_hm + ht * 4));
        const float4 qv = __ldg(reinterpret_cast<const float4*>(qk_t + 0 * kQkDim + lane * 4));
        const float4 k0 = __ldg(reinterpret_cast<const float4*>(qk_t + 1 * kQkDim + lane * 4));
        const float4 k1 = __ldg(reinterpret_cast<const float4*>(qk_t + 2 * kQkDim + lane * 4));
        const float4 k2 = __ldg(reinterpret_cast<const float4*>(qk_t + 3 * kQkDim + lane * 4));
        const float v0 = __bfloat162float(__ldg(vz_t + 0 * kVDim + v_row));
        const float v1 = __bfloat162float(__ldg(vz_t + 1 * kVDim + v_row));
        const float v2 = __bfloat162float(__ldg(vz_t + 2 * kVDim + v_row));

        s.x *= g.x;
        s.y *= g.x;
        s.z *= g.x;
        s.w *= g.x;

        {
            const float delta = g.y * (v0 - warp_reduce_sum(dot4_f4(s, k0)));
            s.x = fmaf(delta, k0.x, s.x);
            s.y = fmaf(delta, k0.y, s.y);
            s.z = fmaf(delta, k0.z, s.z);
            s.w = fmaf(delta, k0.w, s.w);
        }
        {
            const float delta = g.z * (v1 - warp_reduce_sum(dot4_f4(s, k1)));
            s.x = fmaf(delta, k1.x, s.x);
            s.y = fmaf(delta, k1.y, s.y);
            s.z = fmaf(delta, k1.z, s.z);
            s.w = fmaf(delta, k1.w, s.w);
        }
        {
            const float delta = g.w * (v2 - warp_reduce_sum(dot4_f4(s, k2)));
            s.x = fmaf(delta, k2.x, s.x);
            s.y = fmaf(delta, k2.y, s.y);
            s.z = fmaf(delta, k2.z, s.z);
            s.w = fmaf(delta, k2.w, s.w);
        }

        const float o_val = warp_reduce_sum(dot4_f4(s, qv));
        if (lane == 0) {
            const float z_val = __bfloat162float(__ldg(vz_t + 3 * kVDim + v_row));
            gated_out_f32[(static_cast<size_t>(t) * n_heads + head) * kVDim + v_row] =
                o_val * (z_val / (1.0f + __expf(-z_val)));
        }

        if (ssm_snapshots != nullptr) {
            float4* snap_ptr = reinterpret_cast<float4*>(
                ssm_snapshots + ((static_cast<size_t>(t) * n_heads + head) * kVDim + v_row) * kQkDim + lane * 4);
            *snap_ptr = s;
        }
    }

    *s_ptr = s;
}

// 2-row-ILP SMEM-tiled head-major Rank-3 Householder state update for prefill (FP16 Q/K, TOK_TILE=16, 4 CTAs/head).
template <int kTokTile>
__device__ void gdp_rank3_warp_step_hm_ilp_stage(
    int v_blk,
    int head,
    int tid,
    const __half* __restrict__ qk_norm_hm16,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    constexpr int kWarps = 8;
    constexpr int kVPerCta = 16;

    __shared__ __align__(16) uint2 s_qk[kTokTile][4][32];
    __shared__ float4 s_g[kTokTile];
    __shared__ __nv_bfloat16 s_vz[kTokTile][4][kVDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vr0 = v_blk * kVPerCta + warp;
    const int vr1 = vr0 + kWarps;

    float4* sp0 = reinterpret_cast<float4*>(ssm_state + (static_cast<size_t>(head) * kVDim + vr0) * kQkDim + lane * 4);
    float4* sp1 = reinterpret_cast<float4*>(ssm_state + (static_cast<size_t>(head) * kVDim + vr1) * kQkDim + lane * 4);
    float4 s0 = *sp0;
    float4 s1 = *sp1;

    const size_t h_base = static_cast<size_t>(head) * num_tokens;
    for (int t0 = 0; t0 < num_tokens; t0 += kTokTile) {
        const int tn = min(kTokTile, num_tokens - t0);
        const uint4* qk_src = reinterpret_cast<const uint4*>(qk_norm_hm16 + (h_base + t0) * (4 * kQkDim));
        uint4* qk_dst = reinterpret_cast<uint4*>(&s_qk[0][0][0]);
        for (int i = tid; i < tn * 64; i += 256) {
            qk_dst[i] = __ldg(qk_src + i);
        }
        if (tid < tn) {
            s_g[tid] = __ldg(reinterpret_cast<const float4*>(gates_hm + (h_base + t0 + tid) * 4));
        }
        const uint4* vz_src = reinterpret_cast<const uint4*>(vz_hm + (h_base + t0) * (4 * kVDim));
        uint4* vz_dst = reinterpret_cast<uint4*>(&s_vz[0][0][0]);
        for (int i = tid; i < tn * 32; i += 256) {
            vz_dst[i] = __ldg(vz_src + i);
        }
        __syncthreads();

        for (int dt = 0; dt < tn; ++dt) {
            const float4 g = s_g[dt];
            const float4 qv = h2x2_to_f4(s_qk[dt][0][lane]);
            const float4 k0 = h2x2_to_f4(s_qk[dt][1][lane]);
            const float4 k1 = h2x2_to_f4(s_qk[dt][2][lane]);
            const float4 k2 = h2x2_to_f4(s_qk[dt][3][lane]);

            s0.x *= g.x; s0.y *= g.x; s0.z *= g.x; s0.w *= g.x;
            s1.x *= g.x; s1.y *= g.x; s1.z *= g.x; s1.w *= g.x;

            auto hh = [&](const float4& kv, float beta, int r) {
                float d0 = dot4_f4(s0, kv);
                float d1 = dot4_f4(s1, kv);
                warp_reduce_sum_x2(d0, d1);
                const float w0 = beta * (__bfloat162float(s_vz[dt][r][vr0]) - d0);
                const float w1 = beta * (__bfloat162float(s_vz[dt][r][vr1]) - d1);
                s0.x = fmaf(w0, kv.x, s0.x); s0.y = fmaf(w0, kv.y, s0.y);
                s0.z = fmaf(w0, kv.z, s0.z); s0.w = fmaf(w0, kv.w, s0.w);
                s1.x = fmaf(w1, kv.x, s1.x); s1.y = fmaf(w1, kv.y, s1.y);
                s1.z = fmaf(w1, kv.z, s1.z); s1.w = fmaf(w1, kv.w, s1.w);
            };
            hh(k0, g.y, 0);
            hh(k1, g.z, 1);
            hh(k2, g.w, 2);

            float o0 = dot4_f4(s0, qv);
            float o1 = dot4_f4(s1, qv);
            warp_reduce_sum_x2(o0, o1);
            if (lane == 0) {
                const float z0 = __bfloat162float(s_vz[dt][3][vr0]);
                const float z1 = __bfloat162float(s_vz[dt][3][vr1]);
                const size_t out_base = (static_cast<size_t>(t0 + dt) * n_heads + head) * kVDim;
                gated_out_f32[out_base + vr0] = o0 * (z0 / (1.0f + __expf(-z0)));
                gated_out_f32[out_base + vr1] = o1 * (z1 / (1.0f + __expf(-z1)));
            }
        }
        __syncthreads();
    }

    *sp0 = s0;
    *sp1 = s1;
}

// Group RMSNorm over v_dim = 64 -> BF16 [T, n_heads * 64] (2 warps = 64 threads per (head, tok)).
__device__ void gdp_o_rmsnorm_stage(
    int head,
    int tok,
    int tid,
    const float* __restrict__ gated_out_f32,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    float norm_eps) {
    __shared__ float s_sum[2];
    const size_t idx = (static_cast<size_t>(tok) * n_heads + head) * kVDim + tid;
    const float gv = gated_out_f32[idx];
    const float wsum = warp_reduce_sum(gv * gv);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_sum[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((s_sum[0] + s_sum[1]) * (1.0f / static_cast<float>(kVDim)) + norm_eps);
    const float w_o = o_norm_w[static_cast<size_t>(head) * kVDim + tid];
    out[idx] = __float2bfloat16(gv * inv_rms * w_o);
}

__device__ __forceinline__ float gdp_subwarp16_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float gdp_subwarp8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ void gdp_ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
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

__device__ __forceinline__ uint32_t gdp_f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Fused Group RMSNorm (v_dim=64) + 1x32 MXFP8 quantization + 128x4 swizzled scale write (1 warp = 2 heads = 128 elems).
__device__ void gdp_o_rmsnorm_quant_swz_stage(
    int blk_idx,
    int lane,
    const float* __restrict__ gated_out_f32,
    const float* __restrict__ o_norm_w,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_swz,
    int t_base,
    int sub_M,
    int sub_M_pad,
    int n_heads,
    float norm_eps) {
    const int n_blocks = (n_heads * kVDim) / 128;
    const int t_rel = blk_idx / n_blocks;
    if (t_rel >= sub_M_pad) return;
    const int t = t_base + t_rel;
    const int b = blk_idx - t_rel * n_blocks;
    const size_t idx =
        (static_cast<size_t>(t / 128) * n_blocks + b) * 512u +
        static_cast<size_t>(t % 32) * 16u +
        static_cast<size_t>((t % 128) / 32) * 4u;
    if (t_rel >= sub_M) {
        if (lane == 0) *reinterpret_cast<uint32_t*>(xs_swz + idx) = 0u;
        return;
    }

    const int K = n_heads * kVDim;
    const int col0 = b * 128 + lane * 4;
    const float4 g = *reinterpret_cast<const float4*>(gated_out_f32 + static_cast<size_t>(t_rel) * K + col0);
    const float4 w = *reinterpret_cast<const float4*>(o_norm_w + col0);
    const float ss = gdp_subwarp16_sum(g.x * g.x + g.y * g.y + g.z * g.z + g.w * g.w);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kVDim)) + norm_eps);
    const float v0 = __bfloat162float(__float2bfloat16(g.x * inv_rms * w.x));
    const float v1 = __bfloat162float(__float2bfloat16(g.y * inv_rms * w.y));
    const float v2 = __bfloat162float(__float2bfloat16(g.z * inv_rms * w.z));
    const float v3 = __bfloat162float(__float2bfloat16(g.w * inv_rms * w.w));
    const float amax = gdp_subwarp8_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    gdp_ue8m0_from_amax(amax, e8, inv_s);
    x_u32[static_cast<size_t>(t) * (K / 4) + b * 32 + lane] =
        gdp_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(xs_swz + idx) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

constexpr int kWyChunkB = 16;
constexpr int kWyChunkM = 48;      // 3 * kWyChunkB
constexpr int kWySuperChunks = 8;  // 8 * 16 = 128 tokens (one 128x4 swizzle tile, L2-resident)
constexpr int kWyScFloats = 84;    // 21 float4s: expG[16], sc_end[16], sc_w[48], cdec + 3 pad

__device__ __forceinline__ float silu_fast(float x) {
    return x * __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_fast(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float sigmoid_fast(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 gdp_ldg_u4_cs(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ void gdp_mma_f16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdp_cp_async_ca_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem));
#else
    *reinterpret_cast<uint4*>(dst_smem) = __ldg(reinterpret_cast<const uint4*>(src_gmem));
#endif
}

__device__ __forceinline__ void gdp_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gdp_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// 48x48 unit lower-triangular inversion using register-resident 16x16 diagonal blocks
// and FP16 m16n8k16 off-diagonal Schur updates.
__device__ __forceinline__ void gdp_fast_tri_inv_48(
    __half (*s_L16)[56],
    __half (*s_T16)[56],
    __half (*s_M16)[56],
    int warp, int lane, int group, int tig) {
    if (warp < 3 && lane < 16) {
        const int off = warp * 16;
        float m[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) m[k] = (k == lane) ? 1.0f : 0.0f;
#pragma unroll
        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) {
                sum = fmaf(__half2float(s_L16[off + r][off + j]), m[j], sum);
            }
            if (lane < r) m[r] = -sum;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const __half hv = __float2half(m[r]);
            s_M16[off + r][off + lane] = hv;
            s_T16[off + lane][off + r] = hv;
        }
    } else if (warp == 3) {
        for (int i = lane; i < 256; i += 32) {
            const int r = i >> 4;
            const int col = i & 15;
            s_M16[r][16 + col] = __float2half(0.0f);
            s_M16[r][32 + col] = __float2half(0.0f);
            s_M16[16 + r][32 + col] = __float2half(0.0f);
        }
    }
    __syncthreads();

    if (warp < 6) {
        const int blk = warp >> 1;
        const int nj = warp & 1;
        const int a_r = (blk == 0) ? 16 : 32;
        const int a_c = (blk == 1) ? 16 : 0;
        const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group][a_c]);
        const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group + 8][a_c]);
        const uint32_t* bc = reinterpret_cast<const uint32_t*>(&s_T16[a_c + nj * 8 + group][a_c]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t af[4] = {ar0[tig], ar1[tig], ar0[4 + tig], ar1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, bc[tig], bc[4 + tig]);
        const int col = a_c + nj * 8 + tig * 2;
        if (blk == 2) {
            *reinterpret_cast<__half2*>(&s_M16[a_r + group][col]) = __floats2half2_rn(acc[0], acc[1]);
            *reinterpret_cast<__half2*>(&s_M16[a_r + group + 8][col]) = __floats2half2_rn(acc[2], acc[3]);
        } else {
            s_T16[col + 0][a_r + group] = __float2half(acc[0]);
            s_T16[col + 1][a_r + group] = __float2half(acc[1]);
            s_T16[col + 0][a_r + group + 8] = __float2half(acc[2]);
            s_T16[col + 1][a_r + group + 8] = __float2half(acc[3]);
        }
    }
    __syncthreads();

    if (warp < 4) {
        const int blk = warp >> 1;
        const int nj = warp & 1;
        const int r_off = blk ? 32 : 16;
        const int c_off = blk ? 16 : 0;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group][r_off]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group + 8][r_off]);
        const uint32_t* tc = reinterpret_cast<const uint32_t*>(&s_T16[c_off + nj * 8 + group][r_off]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, tc[tig], tc[4 + tig]);
        const int col = c_off + nj * 8 + tig * 2;
        *reinterpret_cast<__half2*>(&s_M16[r_off + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[r_off + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
        if (blk == 0) {
            s_T16[32 + col + 0][group] = __float2half(-acc[0]);
            s_T16[32 + col + 1][group] = __float2half(-acc[1]);
            s_T16[32 + col + 0][group + 8] = __float2half(-acc[2]);
            s_T16[32 + col + 1][group + 8] = __float2half(-acc[3]);
        }
    }
    __syncthreads();

    if (warp < 2) {
        const int nj = warp;
        const int col = nj * 8 + tig * 2;
        const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group][col]));
        const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group + 8][col]));
        float acc[4] = {t0.x, t0.y, t1.x, t1.y};
        const uint32_t* lr0 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group][16]);
        const uint32_t* lr1 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group + 8][16]);
        const uint32_t* mc = reinterpret_cast<const uint32_t*>(&s_T16[32 + nj * 8 + group][0]);
        const uint32_t af[4] = {lr0[tig], lr1[tig], lr0[4 + tig], lr1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, mc[tig], mc[4 + tig]);
        s_T16[col + 0][32 + group] = __float2half(acc[0]);
        s_T16[col + 1][32 + group] = __float2half(acc[1]);
        s_T16[col + 0][32 + group + 8] = __float2half(acc[2]);
        s_T16[col + 1][32 + group + 8] = __float2half(acc[3]);
    }
    __syncthreads();

    if (warp < 2) {
        const int nj = warp;
        const int col = nj * 8 + tig * 2;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group][32]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group + 8][32]);
        const uint32_t* sc = reinterpret_cast<const uint32_t*>(&s_T16[nj * 8 + group][32]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, sc[tig], sc[4 + tig]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
    }
    __syncthreads();
}

struct alignas(16) GdpFactWySmem {
    __half s_k[kWyChunkM][136];
    __half s_v[kWyChunkM][72];
    __half s_M16[kWyChunkM][56];
    float s_G[kWyChunkB];
    float s_beta[kWyChunkM];
    union {
        struct {
            __half s_q[kWyChunkB][136];
            __nv_bfloat16 raw[kWyChunkB + 3][384];
            __nv_bfloat16 cw[4][384];
        } p1;
        struct {
            __half s_q[kWyChunkB][136];
            __half s_L16[kWyChunkM][56];
            __half s_T16[kWyChunkM][56];
            __half s_P[kWyChunkB][56];
        } p2;
    } u;
};
static_assert(sizeof(GdpFactWySmem) <= 49152, "GdpFactWySmem must fit 2 CTAs/SM");

// Factored conv1d + WY stage: emits compact L2-resident (K, V, M16, Q, P, SC) without materializing W/U/KendT.
__device__ void gdp_fact_wy_stage(
    int chunk,
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    __half* __restrict__ M16_out,
    __half* __restrict__ Q_out,
    __half* __restrict__ P_out,
    float* __restrict__ SC_out,
    int t_base,
    int T_total,
    int n_chunks,
    int n_heads,
    int d_conv) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    const int t0 = t_base + chunk * kWyChunkB;
    const int B = min(kWyChunkB, T_total - t0);
    const int M = B * 3;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const size_t hc = static_cast<size_t>(head) * n_chunks + chunk;

    __shared__ GdpFactWySmem sm;

    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int z_dim = n_heads * kVDim;
    const int q_off = head * kQkDim;
    const int k_off = q_dim + head * (kNumHH * kQkDim);
    const int v_off = q_dim + k_dim + head * (kNumHH * kVDim);

    if (tid < B) {
        const __nv_bfloat16* row = gdp_in_buf + static_cast<size_t>(t0 + tid) * in_stride;
        const float d_val = __bfloat162float(__ldg(row + d_conv + z_dim + head));
        sm.s_G[tid] = -__expf(a_log[head]) * softplus_fast(d_val + dt_bias[head]);
        const __nv_bfloat16* bp = row + d_conv + z_dim + n_heads + head * kNumHH;
        sm.s_beta[tid * 3 + 0] = sigmoid_fast(__bfloat162float(__ldg(bp + 0)));
        sm.s_beta[tid * 3 + 1] = sigmoid_fast(__bfloat162float(__ldg(bp + 1)));
        sm.s_beta[tid * 3 + 2] = sigmoid_fast(__bfloat162float(__ldg(bp + 2)));
    }

    auto load_group = [&](int g_off, int n_ch) {
        const int u4_per_row = n_ch >> 3;
        for (int ch = tid; ch < n_ch; ch += kThreads) {
            const __nv_bfloat16* w = conv_w + static_cast<size_t>(g_off + ch) * 4;
            sm.u.p1.cw[0][ch] = w[0];
            sm.u.p1.cw[1][ch] = w[1];
            sm.u.p1.cw[2][ch] = w[2];
            sm.u.p1.cw[3][ch] = w[3];
        }
        if (t0 >= 3) {
            const int tot = (B + 3) * u4_per_row;
            for (int i = tid; i < tot; i += kThreads) {
                const int r = i / u4_per_row;
                const int u = i - r * u4_per_row;
                *reinterpret_cast<uint4*>(&sm.u.p1.raw[r][u * 8]) = gdp_ldg_u4_cs(
                    gdp_in_buf + static_cast<size_t>(t0 - 3 + r) * in_stride + g_off + u * 8);
            }
        } else {
            for (int r = 0; r < 3; ++r) {
                for (int ch = tid; ch < n_ch; ch += kThreads) {
                    sm.u.p1.raw[r][ch] = conv_state[static_cast<size_t>(g_off + ch) * 3 + r];
                }
            }
            const int tot = B * u4_per_row;
            for (int i = tid; i < tot; i += kThreads) {
                const int r = i / u4_per_row;
                const int u = i - r * u4_per_row;
                *reinterpret_cast<uint4*>(&sm.u.p1.raw[r + 3][u * 8]) = gdp_ldg_u4_cs(
                    gdp_in_buf + static_cast<size_t>(t0 + r) * in_stride + g_off + u * 8);
            }
        }
        __syncthreads();
    };
    auto conv4 = [&](int b, int ch0) -> float4 {
        const float4 x0 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 0][ch0]));
        const float4 x1 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 1][ch0]));
        const float4 x2 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 2][ch0]));
        const float4 x3 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 3][ch0]));
        const float4 w0 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.cw[0][ch0]));
        const float4 w1 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.cw[1][ch0]));
        const float4 w2 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.cw[2][ch0]));
        const float4 w3 = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.cw[3][ch0]));
        return make_float4(
            __bfloat162float(__float2bfloat16(silu_fast(fmaf(x0.x, w0.x, fmaf(x1.x, w1.x, fmaf(x2.x, w2.x, x3.x * w3.x)))))),
            __bfloat162float(__float2bfloat16(silu_fast(fmaf(x0.y, w0.y, fmaf(x1.y, w1.y, fmaf(x2.y, w2.y, x3.y * w3.y)))))),
            __bfloat162float(__float2bfloat16(silu_fast(fmaf(x0.z, w0.z, fmaf(x1.z, w1.z, fmaf(x2.z, w2.z, x3.z * w3.z)))))),
            __bfloat162float(__float2bfloat16(silu_fast(fmaf(x0.w, w0.w, fmaf(x1.w, w1.w, fmaf(x2.w, w2.w, x3.w * w3.w)))))));
    };

    load_group(q_off, 128);
    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) {
            acc += sm.s_G[b];
            sm.s_G[b] = acc;
        }
    }
    for (int b = warp; b < B; b += kWarps) {
        const float4 v = conv4(b, lane * 4);
        const float inv = rsqrtf(warp_reduce_sum(dot4_f4(v, v)) + 1e-6f) * 0.08838834764831845f;
        const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
        const uint2 u2 = {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
        *reinterpret_cast<uint2*>(&sm.u.p1.s_q[b][lane * 4]) = u2;
    }
    __syncthreads();

    load_group(k_off, 384);
    for (int b = warp; b < B; b += kWarps) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float4 v = conv4(b, r * 128 + lane * 4);
            const float inv = rsqrtf(warp_reduce_sum(dot4_f4(v, v)) + 1e-6f);
            const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
            const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
            const uint2 u2 = {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
            *reinterpret_cast<uint2*>(&sm.s_k[b * 3 + r][lane * 4]) = u2;
        }
    }
    __syncthreads();

    load_group(v_off, 192);
    for (int b = warp; b < B; b += kWarps) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int ch0 = r * 64 + lane * 2;
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.raw[b + 0][ch0]));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.raw[b + 1][ch0]));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.raw[b + 2][ch0]));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.raw[b + 3][ch0]));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.cw[0][ch0]));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.cw[1][ch0]));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.cw[2][ch0]));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u.p1.cw[3][ch0]));
            const float a0 = fmaf(x0.x, w0.x, fmaf(x1.x, w1.x, fmaf(x2.x, w2.x, x3.x * w3.x)));
            const float a1 = fmaf(x0.y, w0.y, fmaf(x1.y, w1.y, fmaf(x2.y, w2.y, x3.y * w3.y)));
            const float bv = sm.s_beta[b * 3 + r];
            *reinterpret_cast<__half2*>(&sm.s_v[b * 3 + r][lane * 2]) = __floats2half2_rn(
                __bfloat162float(__float2bfloat16(silu_fast(a0))) * bv,
                __bfloat162float(__float2bfloat16(silu_fast(a1))) * bv);
        }
    }
    if (B < kWyChunkB) {
        for (int i = M + warp; i < kWyChunkM; i += kWarps) {
            if (lane < 16) reinterpret_cast<uint4*>(sm.s_k[i])[lane] = make_uint4(0, 0, 0, 0);
            if (lane < 8) reinterpret_cast<uint4*>(sm.s_v[i])[lane] = make_uint4(0, 0, 0, 0);
        }
        for (int i = B + warp; i < kWyChunkB; i += kWarps) {
            if (lane < 16) reinterpret_cast<uint4*>(sm.u.p1.s_q[i])[lane] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    __half* Kd = K_out + hc * (kWyChunkM * kQkDim);
    for (int i = tid; i < 768; i += kThreads) {
        const int r = i >> 4;
        const int u = i & 15;
        *reinterpret_cast<uint4*>(Kd + r * kQkDim + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_k[r][u * 8]);
    }
    __half* Vd = V_out + hc * (kWyChunkM * kVDim);
    for (int i = tid; i < 384; i += kThreads) {
        const int r = i >> 3;
        const int u = i & 7;
        *reinterpret_cast<uint4*>(Vd + r * kVDim + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_v[r][u * 8]);
    }
    __half* Qd = Q_out + hc * (kWyChunkB * kQkDim);
    {
        const int r = tid >> 4;
        const int u = tid & 15;
        *reinterpret_cast<uint4*>(Qd + r * kQkDim + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.p2.s_q[r][u * 8]);
    }
    const float G_end = sm.s_G[B - 1];
    float* sc_dst = SC_out + hc * kWyScFloats;
    if (tid < 16) {
        sc_dst[tid] = (tid < B) ? __expf(sm.s_G[tid]) : 0.0f;
        sc_dst[16 + tid] = (tid < B) ? __expf(G_end - sm.s_G[tid]) : 0.0f;
    }
    if (tid < 48) {
        sc_dst[32 + tid] = (tid < M) ? (sm.s_beta[tid] * __expf(sm.s_G[tid / 3])) : 0.0f;
    }
    if (tid == 0) sc_dst[80] = __expf(G_end);

    for (int tile = warp; tile < 24; tile += kWarps) {
        if (tile < 18) {
            const int mi = tile / 6;
            const int nj = tile % 6;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = nj * 8 + tig * 2;
            if (mi * 16 + 15 <= nj * 8) {
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(0.0f, 0.0f);
            } else {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm.s_k[r0]);
                const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm.s_k[r1]);
                const uint32_t* kc = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                    gdp_mma_f16_m16n8k16(acc, af, kc[ks * 8 + tig], kc[ks * 8 + 4 + tig]);
                }
                auto eL = [&](int r, int col, float val) -> float {
                    return (r > col && r < M && col < M)
                        ? (sm.s_beta[r] * __expf(sm.s_G[r / 3] - sm.s_G[col / 3]) * val)
                        : ((r == col) ? 1.0f : 0.0f);
                };
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(eL(r0, c0, acc[0]), eL(r0, c0 + 1, acc[1]));
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(eL(r1, c0, acc[2]), eL(r1, c0 + 1, acc[3]));
            }
        } else {
            const int nj = tile - 18;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group + 8]);
            const uint32_t* kc = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, kc[ks * 8 + tig], kc[ks * 8 + 4 + tig]);
            }
            auto eP = [&](int b, int j, float val) -> float {
                return (b < B && j <= b * 3 + 2 && j < M) ? (val * __expf(sm.s_G[b] - sm.s_G[j / 3])) : 0.0f;
            };
            const int c0 = nj * 8 + tig * 2;
            *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group][c0]) = __floats2half2_rn(eP(group, c0, acc[0]), eP(group, c0 + 1, acc[1]));
            *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group + 8][c0]) = __floats2half2_rn(eP(group + 8, c0, acc[2]), eP(group + 8, c0 + 1, acc[3]));
        }
    }
    __syncthreads();

    if (tid < 96) {
        const int br = tid / 6;
        const int bu = tid - br * 6;
        *reinterpret_cast<uint4*>(P_out + hc * (kWyChunkB * kWyChunkM) + br * kWyChunkM + bu * 8) =
            *reinterpret_cast<const uint4*>(&sm.u.p2.s_P[br][bu * 8]);
    }
    gdp_fast_tri_inv_48(sm.u.p2.s_L16, sm.u.p2.s_T16, sm.s_M16, warp, lane, group, tig);

    __half* Md = M16_out + hc * (kWyChunkM * kWyChunkM);
    for (int i = tid; i < 288; i += kThreads) {
        const int r = i / 6;
        const int u = i - r * 6;
        *reinterpret_cast<uint4*>(Md + r * kWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_M16[r][u * 8]);
    }
}

struct alignas(16) GdpFactScanBuf {
    __half s_k[kWyChunkM][136];
    __half s_M16[kWyChunkM][56];
    __half s_q[kWyChunkB][136];
    __half s_P[kWyChunkB][56];
    __half s_v[kWyChunkM][32];
    float s_sc[kWyScFloats];
};

struct alignas(16) GdpFactScanSmem {
    GdpFactScanBuf buf[2];
    __half s_T[32][56];
    float s_O[kWyChunkB][33];
    union {
        __half s_S[32][136];
        __half s_VnewT[32][56];
    } u;
};
static_assert(sizeof(GdpFactScanSmem) <= 71680, "GdpFactScanSmem must fit dynamic SMEM");

// Double-buffered factored scan stage: computes Vnew = M16 @ (Vs - sc_w * (K @ S^T))
// and reads K directly in registers without transposing KendT.
__device__ void gdp_fact_scan_stage(
    int v_blk,
    int head,
    int tid,
    uint8_t* smem_raw,
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in,
    const __half* __restrict__ P_in,
    const float* __restrict__ SC_in,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    int d_conv,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int t_base,
    int out_row_base,
    int T_total,
    int n_chunks,
    int n_heads) {
    const int v0 = v_blk * 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    GdpFactScanSmem& sm = *reinterpret_cast<GdpFactScanSmem*>(smem_raw);

    float S_reg[2][2][4];
    const int k_w0 = warp * 16;
    const size_t s_head_base = static_cast<size_t>(head) * kVDim * kQkDim;
#pragma unroll
    for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            const int vr = v0 + vh * 16 + group;
            S_reg[vh][nt][0] = ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 0];
            S_reg[vh][nt][1] = ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 1];
            S_reg[vh][nt][2] = ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 0];
            S_reg[vh][nt][3] = ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 1];
        }
    }

    auto issue_chunk = [&](int c, int slot) {
        GdpFactScanBuf& bf = sm.buf[slot];
        const size_t hc = static_cast<size_t>(head) * n_chunks + c;
        const __half* Kp = K_in + hc * (kWyChunkM * kQkDim);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp_async_ca_16(&bf.s_k[idx >> 4][(idx & 15) * 8], Kp + idx * 8);
        }
        gdp_cp_async_ca_16(&bf.s_q[tid >> 4][(tid & 15) * 8], Q_in + hc * (kWyChunkB * kQkDim) + tid * 8);
        if (tid < 96) {
            const int r = tid / 6;
            const int u = tid - r * 6;
            gdp_cp_async_ca_16(&bf.s_P[r][u * 8], P_in + hc * (kWyChunkB * kWyChunkM) + tid * 8);
        }
        if (tid < 192) {
            const int r = tid >> 2;
            const int u = tid & 3;
            gdp_cp_async_ca_16(&bf.s_v[r][u * 8], V_in + hc * (kWyChunkM * kVDim) + r * kVDim + v0 + u * 8);
        }
        const __half* Mp = M16_in + hc * (kWyChunkM * kWyChunkM);
        gdp_cp_async_ca_16(&bf.s_M16[tid / 6][(tid % 6) * 8], Mp + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp_async_ca_16(&bf.s_M16[idx / 6][(idx % 6) * 8], Mp + idx * 8);
        }
        if (tid < 21) {
            gdp_cp_async_ca_16(&bf.s_sc[tid * 4], SC_in + hc * kWyScFloats + tid * 4);
        }
        gdp_cp_commit();
    };

    issue_chunk(0, 0);
    const int z_off = d_conv + head * kVDim + v0;

    for (int c = 0; c < n_chunks; ++c) {
        const int cur = c & 1;
        const int t_rel = c * kWyChunkB;
        const int t0 = t_base + t_rel;
        const int B = min(kWyChunkB, T_total - t0);

        if (c + 1 < n_chunks) {
            issue_chunk(c + 1, cur ^ 1);
        }
#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kc = k_w0 + nt * 8 + tig * 2;
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group][kc]) =
                    __floats2half2_rn(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group + 8][kc]) =
                    __floats2half2_rn(S_reg[vh][nt][2], S_reg[vh][nt][3]);
            }
        }
        if (c + 1 < n_chunks) {
            gdp_cp_wait<1>();
        } else {
            gdp_cp_wait<0>();
        }
        __syncthreads();

        const GdpFactScanBuf& bf = sm.buf[cur];

        if (warp < 6) {
            const int mi = warp >> 1;
            const int vh = warp & 1;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(bf.s_k[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(bf.s_k[r1]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float sc_w0 = bf.s_sc[32 + r0];
            const float sc_w1 = bf.s_sc[32 + r1];
            auto store_t = [&](int vc0, const float (&a)[4]) {
                const float2 v0f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r0][vc0]));
                const float2 v1f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r1][vc0]));
                sm.s_T[vc0 + 0][r0] = __float2half(v0f.x - sc_w0 * a[0]);
                sm.s_T[vc0 + 1][r0] = __float2half(v0f.y - sc_w0 * a[1]);
                sm.s_T[vc0 + 0][r1] = __float2half(v1f.x - sc_w1 * a[2]);
                sm.s_T[vc0 + 1][r1] = __float2half(v1f.y - sc_w1 * a[3]);
            };
            store_t(vh * 16 + tig * 2, acc0);
            store_t(vh * 16 + 8 + tig * 2, acc1);
        } else {
            const int vh = warp - 6;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(bf.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(bf.s_q[group + 8]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float g0 = bf.s_sc[group];
            const float g1 = bf.s_sc[group + 8];
            const int vc0 = vh * 16 + tig * 2;
            const int vc1 = vc0 + 8;
            sm.s_O[group][vc0 + 0] = g0 * acc0[0];
            sm.s_O[group][vc0 + 1] = g0 * acc0[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * acc0[2];
            sm.s_O[group + 8][vc0 + 1] = g1 * acc0[3];
            sm.s_O[group][vc1 + 0] = g0 * acc1[0];
            sm.s_O[group][vc1 + 1] = g0 * acc1[1];
            sm.s_O[group + 8][vc1 + 0] = g1 * acc1[2];
            sm.s_O[group + 8][vc1 + 1] = g1 * acc1[3];
        }
        __syncthreads();

        if (warp < 6) {
            const int mi = warp >> 1;
            const int vh = warp & 1;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(bf.s_M16[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(bf.s_M16[r1]);
            const uint32_t* tc0 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + group]);
            const uint32_t* tc1 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + 8 + group]);
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc0, af, tc0[ks * 8 + tig], tc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc1, af, tc1[ks * 8 + tig], tc1[ks * 8 + 4 + tig]);
            }
            const int vc0 = vh * 16 + tig * 2;
            const int vc1 = vc0 + 8;
            sm.u.s_VnewT[vc0 + 0][r0] = __float2half(acc0[0]);
            sm.u.s_VnewT[vc0 + 1][r0] = __float2half(acc0[1]);
            sm.u.s_VnewT[vc0 + 0][r1] = __float2half(acc0[2]);
            sm.u.s_VnewT[vc0 + 1][r1] = __float2half(acc0[3]);
            sm.u.s_VnewT[vc1 + 0][r0] = __float2half(acc1[0]);
            sm.u.s_VnewT[vc1 + 1][r0] = __float2half(acc1[1]);
            sm.u.s_VnewT[vc1 + 0][r1] = __float2half(acc1[2]);
            sm.u.s_VnewT[vc1 + 1][r1] = __float2half(acc1[3]);
        }
        __syncthreads();

        if (warp < 4) {
            const int nj = warp;
            const int vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(bf.s_P[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(bf.s_P[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            if (group < B) {
                const float2 zv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    gdp_in_buf + static_cast<size_t>(t0 + group) * in_stride + z_off + vc0));
                *reinterpret_cast<float2*>(
                    gated_out_f32 + (static_cast<size_t>(out_row_base + t_rel + group) * n_heads + head) * kVDim + v0 + vc0) =
                    make_float2(acc[0] * silu_fast(zv.x), acc[1] * silu_fast(zv.y));
            }
            if (group + 8 < B) {
                const float2 zv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    gdp_in_buf + static_cast<size_t>(t0 + group + 8) * in_stride + z_off + vc0));
                *reinterpret_cast<float2*>(
                    gated_out_f32 + (static_cast<size_t>(out_row_base + t_rel + group + 8) * n_heads + head) * kVDim + v0 + vc0) =
                    make_float2(acc[2] * silu_fast(zv.x), acc[3] * silu_fast(zv.y));
            }
        }

        const float cdec = bf.s_sc[80];
#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                S_reg[vh][nt][0] *= cdec;
                S_reg[vh][nt][1] *= cdec;
                S_reg[vh][nt][2] *= cdec;
                S_reg[vh][nt][3] *= cdec;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2;
            const int i1 = i0 + 8;
            const __half2 se0 = __floats2half2_rn(bf.s_sc[16 + (i0 / 3)], bf.s_sc[16 + ((i0 + 1) / 3)]);
            const __half2 se1 = __floats2half2_rn(bf.s_sc[16 + (i1 / 3)], bf.s_sc[16 + ((i1 + 1) / 3)]);
            const uint32_t* vr00 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group]);
            const uint32_t* vr01 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group + 8]);
            const uint32_t* vr10 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group]);
            const uint32_t* vr11 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group + 8]);
            const uint32_t af0[4] = {vr00[ks * 8 + tig], vr01[ks * 8 + tig], vr00[ks * 8 + 4 + tig], vr01[ks * 8 + 4 + tig]};
            const uint32_t af1[4] = {vr10[ks * 8 + tig], vr11[ks * 8 + tig], vr10[ks * 8 + 4 + tig], vr11[ks * 8 + 4 + tig]};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const __half2 bk0 = __hmul2(__halves2half2(bf.s_k[i0][kcol], bf.s_k[i0 + 1][kcol]), se0);
                const __half2 bk1 = __hmul2(__halves2half2(bf.s_k[i1][kcol], bf.s_k[i1 + 1][kcol]), se1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bk0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bk1);
                gdp_mma_f16_m16n8k16(S_reg[0][nt], af0, b0, b1);
                gdp_mma_f16_m16n8k16(S_reg[1][nt], af1, b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            const int vr = v0 + vh * 16 + group;
            ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 0] = S_reg[vh][nt][0];
            ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 1] = S_reg[vh][nt][1];
            ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 0] = S_reg[vh][nt][2];
            ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 1] = S_reg[vh][nt][3];
        }
    }

    // On the final superchunk, update rolling 3-token conv_state after all WY reads have completed.
    if (conv_state != nullptr && t_base + n_chunks * kWyChunkB >= T_total && T_total >= 3) {
        const int q_dim = n_heads * kQkDim;
        const int k_dim = n_heads * kNumHH * kQkDim;
        const int q_off = head * kQkDim;
        const int k_off = q_dim + head * (kNumHH * kQkDim);
        const int v_off = q_dim + k_dim + head * (kNumHH * kVDim);
        const __nv_bfloat16* r0 = gdp_in_buf + static_cast<size_t>(T_total - 3) * in_stride;
        const __nv_bfloat16* r1 = gdp_in_buf + static_cast<size_t>(T_total - 2) * in_stride;
        const __nv_bfloat16* r2 = gdp_in_buf + static_cast<size_t>(T_total - 1) * in_stride;
        if (v_blk == 0) {
            if (tid < 128) {
                __nv_bfloat16* st = conv_state + static_cast<size_t>(q_off + tid) * 3;
                st[0] = r0[q_off + tid];
                st[1] = r1[q_off + tid];
                st[2] = r2[q_off + tid];
            }
            for (int ch = tid; ch < 384; ch += 256) {
                __nv_bfloat16* st = conv_state + static_cast<size_t>(k_off + ch) * 3;
                st[0] = r0[k_off + ch];
                st[1] = r1[k_off + ch];
                st[2] = r2[k_off + ch];
            }
        }
        if (tid < 96) {
            const int hr = tid >> 5;
            const int vc = tid & 31;
            const int gch = v_off + hr * kVDim + v0 + vc;
            __nv_bfloat16* st = conv_state + static_cast<size_t>(gch) * 3;
            st[0] = r0[gch];
            st[1] = r1[gch];
            st[2] = r2[gch];
        }
    }
}

struct alignas(16) GdpFactScanV16Buf {
    __half s_k[kWyChunkM][136];
    __half s_M16[kWyChunkM][56];
    __half s_q[kWyChunkB][136];
    __half s_P[kWyChunkB][56];
    __half s_v[kWyChunkM][16];
    float s_sc[kWyScFloats];
};

struct alignas(16) GdpFactScanV16Smem {
    GdpFactScanV16Buf buf[2];
    __half s_T[16][56];
    float s_O[kWyChunkB][17];
    union {
        __half s_S[16][136];
        __half s_VnewT[16][56];
    } u;
};
static_assert(sizeof(GdpFactScanV16Smem) <= 65536, "GdpFactScanV16Smem must fit dynamic SMEM");

// High-SM 16-V-row-per-CTA factored scan stage (grid = (kVDim/16, n_heads), 256 threads).
__device__ void gdp_fact_scan_v16_stage(
    int v_blk,
    int head,
    int tid,
    uint8_t* smem_raw,
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in,
    const __half* __restrict__ P_in,
    const float* __restrict__ SC_in,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    int d_conv,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int t_base,
    int out_row_base,
    int T_total,
    int n_chunks,
    int n_heads) {
    const int v0 = v_blk * 16;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    GdpFactScanV16Smem& sm = *reinterpret_cast<GdpFactScanV16Smem*>(smem_raw);

    float S_reg[2][4];
    const int k_w0 = warp * 16;
    const size_t s_head_base = static_cast<size_t>(head) * kVDim * kQkDim;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int kc = k_w0 + nt * 8 + tig * 2;
        const int vr = v0 + group;
        S_reg[nt][0] = ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 0];
        S_reg[nt][1] = ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 1];
        S_reg[nt][2] = ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 0];
        S_reg[nt][3] = ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 1];
    }

    auto issue_chunk = [&](int c, int slot) {
        GdpFactScanV16Buf& bf = sm.buf[slot];
        const size_t hc = static_cast<size_t>(head) * n_chunks + c;
        const __half* Kp = K_in + hc * (kWyChunkM * kQkDim);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp_async_ca_16(&bf.s_k[idx >> 4][(idx & 15) * 8], Kp + idx * 8);
        }
        gdp_cp_async_ca_16(&bf.s_q[tid >> 4][(tid & 15) * 8], Q_in + hc * (kWyChunkB * kQkDim) + tid * 8);
        if (tid < 96) {
            const int r = tid / 6;
            const int u = tid - r * 6;
            gdp_cp_async_ca_16(&bf.s_P[r][u * 8], P_in + hc * (kWyChunkB * kWyChunkM) + tid * 8);
        }
        if (tid < 96) {
            const int r = tid >> 1;
            const int u = tid & 1;
            gdp_cp_async_ca_16(&bf.s_v[r][u * 8], V_in + hc * (kWyChunkM * kVDim) + r * kVDim + v0 + u * 8);
        }
        const __half* Mp = M16_in + hc * (kWyChunkM * kWyChunkM);
        gdp_cp_async_ca_16(&bf.s_M16[tid / 6][(tid % 6) * 8], Mp + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp_async_ca_16(&bf.s_M16[idx / 6][(idx % 6) * 8], Mp + idx * 8);
        }
        if (tid < 21) {
            gdp_cp_async_ca_16(&bf.s_sc[tid * 4], SC_in + hc * kWyScFloats + tid * 4);
        }
        gdp_cp_commit();
    };

    issue_chunk(0, 0);
    const int z_off = d_conv + head * kVDim + v0;

    for (int c = 0; c < n_chunks; ++c) {
        const int cur = c & 1;
        const int t_rel = c * kWyChunkB;
        const int t0 = t_base + t_rel;
        const int B = min(kWyChunkB, T_total - t0);

        if (c + 1 < n_chunks) {
            issue_chunk(c + 1, cur ^ 1);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            *reinterpret_cast<__half2*>(&sm.u.s_S[group][kc]) =
                __floats2half2_rn(S_reg[nt][0], S_reg[nt][1]);
            *reinterpret_cast<__half2*>(&sm.u.s_S[group + 8][kc]) =
                __floats2half2_rn(S_reg[nt][2], S_reg[nt][3]);
        }
        if (c + 1 < n_chunks) {
            gdp_cp_wait<1>();
        } else {
            gdp_cp_wait<0>();
        }
        __syncthreads();

        const GdpFactScanV16Buf& bf = sm.buf[cur];

        if (warp < 6) {
            const int mi = warp >> 1;
            const int nv = warp & 1;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(bf.s_k[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(bf.s_k[r1]);
            const uint32_t* sc = reinterpret_cast<const uint32_t*>(sm.u.s_S[nv * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, sc[ks * 8 + tig], sc[ks * 8 + 4 + tig]);
            }
            const float sc_w0 = bf.s_sc[32 + r0];
            const float sc_w1 = bf.s_sc[32 + r1];
            const int vc0 = nv * 8 + tig * 2;
            const float2 v0f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r0][vc0]));
            const float2 v1f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r1][vc0]));
            sm.s_T[vc0 + 0][r0] = __float2half(v0f.x - sc_w0 * acc[0]);
            sm.s_T[vc0 + 1][r0] = __float2half(v0f.y - sc_w0 * acc[1]);
            sm.s_T[vc0 + 0][r1] = __float2half(v1f.x - sc_w1 * acc[2]);
            sm.s_T[vc0 + 1][r1] = __float2half(v1f.y - sc_w1 * acc[3]);
        } else {
            const int nv = warp - 6;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(bf.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(bf.s_q[group + 8]);
            const uint32_t* sc = reinterpret_cast<const uint32_t*>(sm.u.s_S[nv * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, sc[ks * 8 + tig], sc[ks * 8 + 4 + tig]);
            }
            const float g0 = bf.s_sc[group];
            const float g1 = bf.s_sc[group + 8];
            const int vc0 = nv * 8 + tig * 2;
            sm.s_O[group][vc0 + 0] = g0 * acc[0];
            sm.s_O[group][vc0 + 1] = g0 * acc[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * acc[2];
            sm.s_O[group + 8][vc0 + 1] = g1 * acc[3];
        }
        __syncthreads();

        if (warp < 6) {
            const int mi = warp >> 1;
            const int nv = warp & 1;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(bf.s_M16[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(bf.s_M16[r1]);
            const uint32_t* tc = reinterpret_cast<const uint32_t*>(sm.s_T[nv * 8 + group]);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, tc[ks * 8 + tig], tc[ks * 8 + 4 + tig]);
            }
            const int vc0 = nv * 8 + tig * 2;
            sm.u.s_VnewT[vc0 + 0][r0] = __float2half(acc[0]);
            sm.u.s_VnewT[vc0 + 1][r0] = __float2half(acc[1]);
            sm.u.s_VnewT[vc0 + 0][r1] = __float2half(acc[2]);
            sm.u.s_VnewT[vc0 + 1][r1] = __float2half(acc[3]);
        }
        __syncthreads();

        if (warp < 2) {
            const int nj = warp;
            const int vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(bf.s_P[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(bf.s_P[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            if (group < B) {
                const float2 zv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    gdp_in_buf + static_cast<size_t>(t0 + group) * in_stride + z_off + vc0));
                *reinterpret_cast<float2*>(
                    gated_out_f32 + (static_cast<size_t>(out_row_base + t_rel + group) * n_heads + head) * kVDim + v0 + vc0) =
                    make_float2(acc[0] * silu_fast(zv.x), acc[1] * silu_fast(zv.y));
            }
            if (group + 8 < B) {
                const float2 zv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    gdp_in_buf + static_cast<size_t>(t0 + group + 8) * in_stride + z_off + vc0));
                *reinterpret_cast<float2*>(
                    gated_out_f32 + (static_cast<size_t>(out_row_base + t_rel + group + 8) * n_heads + head) * kVDim + v0 + vc0) =
                    make_float2(acc[2] * silu_fast(zv.x), acc[3] * silu_fast(zv.y));
            }
        }

        const float cdec = bf.s_sc[80];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            S_reg[nt][0] *= cdec;
            S_reg[nt][1] *= cdec;
            S_reg[nt][2] *= cdec;
            S_reg[nt][3] *= cdec;
        }
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2;
            const int i1 = i0 + 8;
            const __half2 se0 = __floats2half2_rn(bf.s_sc[16 + (i0 / 3)], bf.s_sc[16 + ((i0 + 1) / 3)]);
            const __half2 se1 = __floats2half2_rn(bf.s_sc[16 + (i1 / 3)], bf.s_sc[16 + ((i1 + 1) / 3)]);
            const uint32_t* vr00 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group]);
            const uint32_t* vr01 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group + 8]);
            const uint32_t af0[4] = {vr00[ks * 8 + tig], vr01[ks * 8 + tig], vr00[ks * 8 + 4 + tig], vr01[ks * 8 + 4 + tig]};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const __half2 bk0 = __hmul2(__halves2half2(bf.s_k[i0][kcol], bf.s_k[i0 + 1][kcol]), se0);
                const __half2 bk1 = __hmul2(__halves2half2(bf.s_k[i1][kcol], bf.s_k[i1 + 1][kcol]), se1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bk0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bk1);
                gdp_mma_f16_m16n8k16(S_reg[nt], af0, b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int kc = k_w0 + nt * 8 + tig * 2;
        const int vr = v0 + group;
        ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 0] = S_reg[nt][0];
        ssm_state[s_head_base + static_cast<size_t>(vr) * kQkDim + kc + 1] = S_reg[nt][1];
        ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 0] = S_reg[nt][2];
        ssm_state[s_head_base + static_cast<size_t>(vr + 8) * kQkDim + kc + 1] = S_reg[nt][3];
    }

    if (conv_state != nullptr && t_base + n_chunks * kWyChunkB >= T_total && T_total >= 3) {
        const int q_dim = n_heads * kQkDim;
        const int k_dim = n_heads * kNumHH * kQkDim;
        const int q_off = head * kQkDim;
        const int k_off = q_dim + head * (kNumHH * kQkDim);
        const int v_off = q_dim + k_dim + head * (kNumHH * kVDim);
        const __nv_bfloat16* r0 = gdp_in_buf + static_cast<size_t>(T_total - 3) * in_stride;
        const __nv_bfloat16* r1 = gdp_in_buf + static_cast<size_t>(T_total - 2) * in_stride;
        const __nv_bfloat16* r2 = gdp_in_buf + static_cast<size_t>(T_total - 1) * in_stride;
        if (v_blk == 0) {
            if (tid < 128) {
                __nv_bfloat16* st = conv_state + static_cast<size_t>(q_off + tid) * 3;
                st[0] = r0[q_off + tid];
                st[1] = r1[q_off + tid];
                st[2] = r2[q_off + tid];
            }
            for (int ch = tid; ch < 384; ch += 256) {
                __nv_bfloat16* st = conv_state + static_cast<size_t>(k_off + ch) * 3;
                st[0] = r0[k_off + ch];
                st[1] = r1[k_off + ch];
                st[2] = r2[k_off + ch];
            }
        }
        if (tid < 48) {
            const int hr = tid >> 4;
            const int vc = tid & 15;
            const int gch = v_off + hr * kVDim + v0 + vc;
            __nv_bfloat16* st = conv_state + static_cast<size_t>(gch) * 3;
            st[0] = r0[gch];
            st[1] = r1[gch];
            st[2] = r2[gch];
        }
    }
}

int gdp_cached_sm_count() {
    static thread_local int cached_dev = -1;
    static thread_local int cached_sms = 48;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != cached_dev) {
        int sms = 48;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess && sms > 0) {
            cached_sms = sms;
        }
        cached_dev = cur_dev;
    }
    return cached_sms;
}

int gdp_wy_super_chunks() {
    return (gdp_cached_sm_count() >= 120) ? 64 : kWySuperChunks;
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 2) void gdp_fact_wy_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    __half* __restrict__ M16_out,
    __half* __restrict__ Q_out,
    __half* __restrict__ P_out,
    float* __restrict__ SC_out,
    int t_base,
    int T_total,
    int n_chunks,
    int n_heads,
    int d_conv) {
    gdp_fact_wy_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        gdp_in_buf, in_stride, conv_w, conv_state, a_log, dt_bias,
        K_out, V_out, M16_out, Q_out, P_out, SC_out, t_base, T_total, n_chunks, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(256) void gdp_o_rmsnorm_quant_swz_kernel(
    const float* __restrict__ gated_out_f32,
    const float* __restrict__ o_norm_w,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_swz,
    int t_base,
    int sub_M,
    int sub_M_pad,
    int n_heads,
    float norm_eps) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int blk_idx = static_cast<int>(blockIdx.x) * 8 + warp;
    gdp_o_rmsnorm_quant_swz_stage(
        blk_idx, lane, gated_out_f32, o_norm_w, x_u32, xs_swz, t_base, sub_M, sub_M_pad, n_heads, norm_eps);
}

extern "C" __global__ __launch_bounds__(256, 1) void gdp_fact_scan_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in,
    const __half* __restrict__ P_in,
    const float* __restrict__ SC_in,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    int d_conv,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int t_base,
    int out_row_base,
    int T_total,
    int n_chunks,
    int n_heads) {
    extern __shared__ uint8_t smem_raw[];
    gdp_fact_scan_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x), smem_raw,
        K_in, V_in, M16_in, Q_in, P_in, SC_in, gdp_in_buf, in_stride, d_conv,
        conv_state, ssm_state, gated_out_f32, t_base, out_row_base, T_total, n_chunks, n_heads);
}

extern "C" __global__ __launch_bounds__(256, 1) void gdp_fact_scan_v16_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in,
    const __half* __restrict__ P_in,
    const float* __restrict__ SC_in,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    int d_conv,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int t_base,
    int out_row_base,
    int T_total,
    int n_chunks,
    int n_heads) {
    extern __shared__ uint8_t smem_raw[];
    gdp_fact_scan_v16_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x), smem_raw,
        K_in, V_in, M16_in, Q_in, P_in, SC_in, gdp_in_buf, in_stride, d_conv,
        conv_state, ssm_state, gated_out_f32, t_base, out_row_base, T_total, n_chunks, n_heads);
}

extern "C" __global__ __launch_bounds__(kConvThreads) void gdp_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    gdp_conv1d_silu_stage(ch, x_in, conv_w, conv_state, conv_snapshots, y_out, num_tokens, d_conv);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void gdp_rank3_step_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int n_heads,
    float norm_eps) {
    gdp_rank3_step_stage(
        blockIdx.x, threadIdx.x, qkv_silu, z_gate, decay_raw, beta_raw,
        a_log, dt_bias, o_norm_w, ssm_state, ssm_snapshots, out, num_tokens, n_heads, norm_eps);
}

extern "C" __global__ __launch_bounds__(256) void gdp_rollback_all_v4_kernel(
    const float* const* __restrict__ d_ssm_snaps,
    float* const* __restrict__ d_ssm_states,
    const __nv_bfloat16* const* __restrict__ d_conv_snaps,
    __nv_bfloat16* const* __restrict__ d_conv_states,
    int accept_idx,
    int ssm_v4,
    int conv_v4) {
    const int layer = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < ssm_v4) {
        const float4* src = reinterpret_cast<const float4*>(d_ssm_snaps[layer]);
        float4* dst = reinterpret_cast<float4*>(d_ssm_states[layer]);
        dst[idx] = src[static_cast<size_t>(accept_idx) * ssm_v4 + idx];
    }
    if (idx < conv_v4) {
        const uint2* src = reinterpret_cast<const uint2*>(d_conv_snaps[layer]);
        uint2* dst = reinterpret_cast<uint2*>(d_conv_states[layer]);
        dst[idx] = src[static_cast<size_t>(accept_idx) * conv_v4 + idx];
    }
}

extern "C" __global__ __launch_bounds__(256) void gdp_rollback_v4_kernel(
    const float4* __restrict__ ssm_snapshots,
    float4* __restrict__ ssm_state,
    const uint2* __restrict__ conv_snapshots,
    uint2* __restrict__ conv_state,
    int accept_idx,
    int ssm_v4,
    int conv_v4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ssm_v4) {
        ssm_state[idx] = ssm_snapshots[static_cast<size_t>(accept_idx) * ssm_v4 + idx];
    }
    if (idx < conv_v4) {
        conv_state[idx] = conv_snapshots[static_cast<size_t>(accept_idx) * conv_v4 + idx];
    }
}

extern "C" __global__ __launch_bounds__(256) void gdp_rollback_kernel(
    const float* __restrict__ ssm_snapshots,
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ conv_state,
    int accept_idx,
    int ssm_elems,
    int conv_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ssm_elems) {
        ssm_state[idx] = ssm_snapshots[static_cast<size_t>(accept_idx) * ssm_elems + idx];
    }
    if (idx < conv_elems) {
        conv_state[idx] = conv_snapshots[static_cast<size_t>(accept_idx) * conv_elems + idx];
    }
}

extern "C" __global__ __launch_bounds__(kConvThreads) void gdp_conv1d_silu_strided_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    gdp_conv1d_silu_strided_stage(blockIdx.x * blockDim.x + threadIdx.x, x_in, in_stride, conv_w,
                                  conv_state, conv_snapshots, y_out, num_tokens, d_conv);
}

extern "C" __global__ __launch_bounds__(128) void gdp_l2norm_prep_f32_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ vz_hm,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    gdp_l2norm_prep_stage<false>(blockIdx.x, blockIdx.y, threadIdx.x, qkv_silu, gdp_in_buf, in_stride,
                                 a_log, dt_bias, vz_hm, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(128) void gdp_l2norm_prep_f16_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ vz_hm,
    __half* __restrict__ qk_norm_hm16,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    gdp_l2norm_prep_stage<true>(blockIdx.x, blockIdx.y, threadIdx.x, qkv_silu, gdp_in_buf, in_stride,
                                a_log, dt_bias, vz_hm, qk_norm_hm16, gates_f32, num_tokens, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(512, 1) void gdp_rank3_decode_mega_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ db_buf,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int n_heads,
    int d_conv,
    float norm_eps,
    const int32_t* __restrict__ d_active_slot,
    int ssm_ring_stride,
    int conv_ring_stride,
    int ring_slots) {
    gdp_rank3_decode_mega_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        gdp_in_buf, in_stride, db_buf, conv_w, conv_state, conv_snapshots,
        a_log, dt_bias, o_norm_w, ssm_state, ssm_snapshots, out,
        num_tokens, n_heads, d_conv, norm_eps,
        d_active_slot, ssm_ring_stride, conv_ring_stride, ring_slots);
}

extern "C" __global__ __launch_bounds__(512, 1) void gdp_rank3_decode_mega_batch_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ db_buf,
    const __nv_bfloat16* __restrict__ conv_w,
    GdpBatchSlots slots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int d_conv,
    float norm_eps) {
    const int s = static_cast<int>(blockIdx.z);
    const int n_tok = slots.s[s].n_tok;
    if (n_tok <= 0) return;
    const size_t row_off = static_cast<size_t>(slots.s[s].row_off);
    gdp_rank3_decode_mega_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        gdp_in_buf + row_off * in_stride, in_stride,
        (db_buf != nullptr) ? (db_buf + row_off * (n_heads * (1 + kNumHH))) : nullptr,
        conv_w, slots.s[s].conv_state, slots.s[s].conv_snapshots,
        a_log, dt_bias, o_norm_w, slots.s[s].ssm_state, slots.s[s].ssm_snapshots,
        out + row_off * (n_heads * kVDim), n_tok, n_heads, d_conv, norm_eps);
}

extern "C" __global__ __launch_bounds__(256) void gdp_conv1d_l2norm_fused_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ qkv_silu,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv,
    const int32_t* __restrict__ d_active_slot,
    int conv_ring_stride,
    int ring_slots) {
    gdp_conv1d_l2norm_fused_stage(blockIdx.x, threadIdx.x, gdp_in_buf, in_stride, conv_w, conv_state, conv_snapshots,
                                  a_log, dt_bias, qkv_silu, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv,
                                  d_active_slot, conv_ring_stride, ring_slots);
}

extern "C" __global__ __launch_bounds__(256) void gdp_conv1d_l2norm_fused_batch_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    GdpBatchSlots slots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ qkv_silu,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int n_heads,
    int d_conv) {
    const int s = blockIdx.z;
    const int n_tok = slots.s[s].n_tok;
    if (n_tok <= 0) return;
    const size_t row_off = static_cast<size_t>(slots.s[s].row_off);
    gdp_conv1d_l2norm_fused_stage(
        blockIdx.x, threadIdx.x,
        gdp_in_buf + row_off * in_stride, in_stride, conv_w,
        slots.s[s].conv_state, slots.s[s].conv_snapshots,
        a_log, dt_bias,
        qkv_silu + row_off * d_conv,
        qk_norm_f32 + row_off * (n_heads * 4 * kQkDim),
        gates_f32 + row_off * (n_heads * 4),
        n_tok, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(kWarpStepWarps * 32) void gdp_rank3_warp_step_kernel(
    const float* __restrict__ qk_norm_f32,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ gates_f32,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads,
    int d_conv,
    const int32_t* __restrict__ d_active_slot,
    int ssm_ring_stride,
    int ring_slots) {
    gdp_rank3_warp_step_stage(blockIdx.x, blockIdx.y, threadIdx.x, qk_norm_f32, qkv_silu, gdp_in_buf, in_stride,
                              gates_f32, ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads, d_conv,
                              d_active_slot, ssm_ring_stride, ring_slots);
}

extern "C" __global__ __launch_bounds__(kWarpStepWarps * 32) void gdp_rank3_warp_step_batch_kernel(
    const float* __restrict__ qk_norm_f32,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ gates_f32,
    GdpBatchSlots slots,
    float* __restrict__ gated_out_f32,
    int n_heads,
    int d_conv) {
    const int s = blockIdx.z;
    const int n_tok = slots.s[s].n_tok;
    if (n_tok <= 0) return;
    const size_t row_off = static_cast<size_t>(slots.s[s].row_off);
    gdp_rank3_warp_step_stage(
        blockIdx.x, blockIdx.y, threadIdx.x,
        qk_norm_f32 + row_off * (n_heads * 4 * kQkDim),
        qkv_silu + row_off * d_conv,
        gdp_in_buf + row_off * in_stride, in_stride,
        gates_f32 + row_off * (n_heads * 4),
        slots.s[s].ssm_state, slots.s[s].ssm_snapshots,
        gated_out_f32 + row_off * (n_heads * kVDim),
        n_tok, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(kWarpStepWarps * 32) void gdp_rank3_warp_step_hm_kernel(
    const float* __restrict__ qk_norm_hm,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    gdp_rank3_warp_step_hm_stage(blockIdx.x, blockIdx.y, threadIdx.x, qk_norm_hm, vz_hm, gates_hm,
                                 ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads);
}

extern "C" __global__ __launch_bounds__(256) void gdp_rank3_warp_step_hm_ilp_kernel(
    const __half* __restrict__ qk_norm_hm16,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    gdp_rank3_warp_step_hm_ilp_stage<16>(blockIdx.x, blockIdx.y, threadIdx.x, qk_norm_hm16, vz_hm, gates_hm,
                                         ssm_state, gated_out_f32, num_tokens, n_heads);
}

extern "C" __global__ __launch_bounds__(64) void gdp_o_rmsnorm_kernel(
    const float* __restrict__ gated_out_f32,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    float norm_eps) {
    gdp_o_rmsnorm_stage(blockIdx.x, blockIdx.y, threadIdx.x, gated_out_f32, o_norm_w, out, n_heads, norm_eps);
}

void launch_gdp_conv1d_silu(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* y_out,
    int num_tokens,
    int d_conv,
    cudaStream_t stream) {
    if (num_tokens <= 0 || d_conv <= 0) return;
    const int grid = (d_conv + kConvThreads - 1) / kConvThreads;
    gdp_conv1d_silu_kernel<<<grid, kConvThreads, 0, stream>>>(
        x_in, conv_w, conv_state, conv_snapshots, y_out, num_tokens, d_conv);
}

void launch_gdp_rank3_step(
    const __nv_bfloat16* qkv_silu,
    const __nv_bfloat16* z_gate,
    const __nv_bfloat16* decay_raw,
    const __nv_bfloat16* beta_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* out,
    int num_tokens,
    int n_heads,
    float norm_eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_heads <= 0) return;
    gdp_rank3_step_kernel<<<n_heads, kBlockThreads, 0, stream>>>(
        qkv_silu, z_gate, decay_raw, beta_raw, a_log, dt_bias, o_norm_w,
        ssm_state, ssm_snapshots, out, num_tokens, n_heads, norm_eps);
}

void launch_gdp_rollback_all(
    const float* const* d_ssm_snaps,
    float* const* d_ssm_states,
    const __nv_bfloat16* const* d_conv_snaps,
    __nv_bfloat16* const* d_conv_states,
    int n_layers,
    int accept_idx,
    int ssm_elems,
    int conv_elems,
    cudaStream_t stream) {
    if (n_layers <= 0 || accept_idx < 0) return;
    if ((ssm_elems & 3) == 0 && (conv_elems & 3) == 0) {
        const int ssm_v4 = ssm_elems >> 2;
        const int conv_v4 = conv_elems >> 2;
        const int nv = ssm_v4 > conv_v4 ? ssm_v4 : conv_v4;
        if (nv <= 0) return;
        const dim3 grid(static_cast<unsigned>((nv + 255) / 256), static_cast<unsigned>(n_layers));
        gdp_rollback_all_v4_kernel<<<grid, 256, 0, stream>>>(
            d_ssm_snaps, d_ssm_states, d_conv_snaps, d_conv_states, accept_idx, ssm_v4, conv_v4);
    }
}

void launch_gdp_rollback(
    const float* ssm_snapshots,
    float* ssm_state,
    const __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* conv_state,
    int accept_idx,
    int ssm_elems,
    int conv_elems,
    cudaStream_t stream) {
    const int n = ssm_elems > conv_elems ? ssm_elems : conv_elems;
    if (n <= 0 || accept_idx < 0) return;
    if ((ssm_elems & 3) == 0 && (conv_elems & 3) == 0) {
        const int ssm_v4 = ssm_elems >> 2;
        const int conv_v4 = conv_elems >> 2;
        const int nv = ssm_v4 > conv_v4 ? ssm_v4 : conv_v4;
        const int grid = (nv + 255) / 256;
        gdp_rollback_v4_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(ssm_snapshots), reinterpret_cast<float4*>(ssm_state),
            reinterpret_cast<const uint2*>(conv_snapshots), reinterpret_cast<uint2*>(conv_state),
            accept_idx, ssm_v4, conv_v4);
        return;
    }
    const int grid = (n + 255) / 256;
    gdp_rollback_kernel<<<grid, 256, 0, stream>>>(
        ssm_snapshots, ssm_state, conv_snapshots, conv_state, accept_idx, ssm_elems, conv_elems);
}

size_t gdp_wy_scratch_bytes(int max_tokens, int n_heads) {
    if (max_tokens <= 0 || n_heads <= 0) return 0;
    const int super_chunks = gdp_wy_super_chunks();
    const int total_chunks = (max_tokens + kWyChunkB - 1) / kWyChunkB;
    const size_t nc = static_cast<size_t>(total_chunks < super_chunks ? total_chunks : super_chunks);
    const size_t nhc = static_cast<size_t>(n_heads) * nc;
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~static_cast<size_t>(255u); };
    size_t off = 0;
    off += align256(nhc * kWyChunkM * kQkDim * sizeof(__half));    // K
    off += align256(nhc * kWyChunkM * kVDim * sizeof(__half));     // V
    off += align256(nhc * kWyChunkM * kWyChunkM * sizeof(__half)); // M16
    off += align256(nhc * kWyChunkB * kQkDim * sizeof(__half));    // Q
    off += align256(nhc * kWyChunkB * kWyChunkM * sizeof(__half)); // P
    off += align256(nhc * kWyScFloats * sizeof(float));            // SC
    return off;
}

void launch_gdp_rank3_fast(
    const __nv_bfloat16* gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* qkv_silu,
    __nv_bfloat16* vz_hm,
    float* qk_norm_f32,
    float* gates_f32,
    float* gated_out_f32,
    __nv_bfloat16* out,
    int num_tokens,
    int n_heads,
    int d_conv,
    float norm_eps,
    cudaStream_t stream,
    void* wy_scratch,
    uint32_t* out_fp8_u32,
    uint8_t* out_xs_swz,
    const int32_t* d_active_slot,
    int ssm_ring_stride,
    int conv_ring_stride,
    int ring_slots,
    const __nv_bfloat16* db_buf) {
    if (num_tokens <= 0 || n_heads <= 0) return;
    const dim3 wgrid(n_heads, kVDim / kWarpStepWarps);
    const bool do_quant_swz = (out_fp8_u32 != nullptr && out_xs_swz != nullptr && (n_heads & 1) == 0);
    bool norm_done = false;
    if (num_tokens <= 8 && !do_quant_swz) {
        gdp_rank3_decode_mega_kernel<<<n_heads, 512, 0, stream>>>(
            gdp_in_buf, in_stride, db_buf, conv_w, conv_state, conv_snapshots,
            a_log, dt_bias, o_norm_w, ssm_state, ssm_snapshots, out,
            num_tokens, n_heads, d_conv, norm_eps,
            d_active_slot, ssm_ring_stride, conv_ring_stride, ring_slots);
        return;
    }
    if (num_tokens <= 8) {
        gdp_conv1d_l2norm_fused_kernel<<<n_heads, 256, 0, stream>>>(
            gdp_in_buf, in_stride, conv_w, conv_state, conv_snapshots, a_log, dt_bias,
            qkv_silu, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv,
            d_active_slot, conv_ring_stride, ring_slots);
        gdp_rank3_warp_step_kernel<<<wgrid, kWarpStepWarps * 32, 0, stream>>>(
            qk_norm_f32, qkv_silu, gdp_in_buf, in_stride, gates_f32,
            ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads, d_conv,
            d_active_slot, ssm_ring_stride, ring_slots);
    } else if (wy_scratch != nullptr && ssm_snapshots == nullptr && conv_snapshots == nullptr &&
               num_tokens >= 64 && d_conv == n_heads * (kQkDim + kNumHH * kQkDim + kNumHH * kVDim)) {
        const int n_chunks = (num_tokens + kWyChunkB - 1) / kWyChunkB;
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~static_cast<size_t>(255u); };

        const bool wide_sm = (gdp_cached_sm_count() >= 120);
        const int super_chunks = gdp_wy_super_chunks();
        static bool scan_smem_init = false;
        if (!scan_smem_init) {
            cudaFuncSetAttribute(
                gdp_fact_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(sizeof(GdpFactScanSmem)));
            cudaFuncSetAttribute(
                gdp_fact_scan_v16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(sizeof(GdpFactScanV16Smem)));
            scan_smem_init = true;
        }
        for (int c0 = 0; c0 < n_chunks; c0 += super_chunks) {
            const int nc = (n_chunks - c0 < super_chunks) ? (n_chunks - c0) : super_chunks;
            const int t_base = c0 * kWyChunkB;
            const int sub_M = (num_tokens - t_base < nc * kWyChunkB) ? (num_tokens - t_base) : (nc * kWyChunkB);
            const size_t nhc = static_cast<size_t>(n_heads) * static_cast<size_t>(nc);
            uint8_t* p = static_cast<uint8_t*>(wy_scratch);
            __half* d_K = reinterpret_cast<__half*>(p);
            p += align256(nhc * kWyChunkM * kQkDim * sizeof(__half));
            __half* d_V = reinterpret_cast<__half*>(p);
            p += align256(nhc * kWyChunkM * kVDim * sizeof(__half));
            __half* d_M16 = reinterpret_cast<__half*>(p);
            p += align256(nhc * kWyChunkM * kWyChunkM * sizeof(__half));
            __half* d_Q = reinterpret_cast<__half*>(p);
            p += align256(nhc * kWyChunkB * kQkDim * sizeof(__half));
            __half* d_P = reinterpret_cast<__half*>(p);
            p += align256(nhc * kWyChunkB * kWyChunkM * sizeof(__half));
            float* d_SC = reinterpret_cast<float*>(p);

            gdp_fact_wy_kernel<<<dim3(static_cast<unsigned>(nc), static_cast<unsigned>(n_heads)), 256, 0, stream>>>(
                gdp_in_buf, in_stride, conv_w, conv_state, a_log, dt_bias,
                d_K, d_V, d_M16, d_Q, d_P, d_SC, t_base, num_tokens, nc, n_heads, d_conv);
            if (wide_sm) {
                gdp_fact_scan_v16_kernel<<<dim3(kVDim / 16, static_cast<unsigned>(n_heads)), 256, sizeof(GdpFactScanV16Smem), stream>>>(
                    d_K, d_V, d_M16, d_Q, d_P, d_SC, gdp_in_buf, in_stride, d_conv,
                    conv_state, ssm_state, gated_out_f32, t_base, do_quant_swz ? 0 : t_base, num_tokens, nc, n_heads);
            } else {
                gdp_fact_scan_kernel<<<dim3(kVDim / 32, static_cast<unsigned>(n_heads)), 256, sizeof(GdpFactScanSmem), stream>>>(
                    d_K, d_V, d_M16, d_Q, d_P, d_SC, gdp_in_buf, in_stride, d_conv,
                    conv_state, ssm_state, gated_out_f32, t_base, do_quant_swz ? 0 : t_base, num_tokens, nc, n_heads);
            }
            if (do_quant_swz) {
                const int sub_M_pad = ((sub_M + 127) / 128) * 128;
                const int total_blks = sub_M_pad * ((n_heads * kVDim) / 128);
                const int grid = (total_blks + 7) / 8;
                gdp_o_rmsnorm_quant_swz_kernel<<<grid, 256, 0, stream>>>(
                    gated_out_f32, o_norm_w, out_fp8_u32, out_xs_swz, t_base, sub_M, sub_M_pad, n_heads, norm_eps);
            }
        }
        norm_done = do_quant_swz;
    } else {
        const int cgrid = (d_conv + kConvThreads - 1) / kConvThreads;
        gdp_conv1d_silu_strided_kernel<<<cgrid, kConvThreads, 0, stream>>>(
            gdp_in_buf, in_stride, conv_w, conv_state, conv_snapshots, qkv_silu, num_tokens, d_conv);
        const dim3 lgrid(n_heads, num_tokens);
        if (ssm_snapshots == nullptr) {
            __half* qk_hm16 = reinterpret_cast<__half*>(qk_norm_f32);
            gdp_l2norm_prep_f16_kernel<<<lgrid, 128, 0, stream>>>(
                qkv_silu, gdp_in_buf, in_stride, a_log, dt_bias, vz_hm, qk_hm16, gates_f32, num_tokens, n_heads, d_conv);
            const dim3 ilp_grid(kVDim / 16, n_heads);
            gdp_rank3_warp_step_hm_ilp_kernel<<<ilp_grid, 256, 0, stream>>>(
                qk_hm16, vz_hm, gates_f32, ssm_state, gated_out_f32, num_tokens, n_heads);
        } else {
            gdp_l2norm_prep_f32_kernel<<<lgrid, 128, 0, stream>>>(
                qkv_silu, gdp_in_buf, in_stride, a_log, dt_bias, vz_hm, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv);
            gdp_rank3_warp_step_hm_kernel<<<wgrid, kWarpStepWarps * 32, 0, stream>>>(
                qk_norm_f32, vz_hm, gates_f32, ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads);
        }
    }
    if (!norm_done) {
        if (do_quant_swz) {
            const int m_pad = ((num_tokens + 127) / 128) * 128;
            const int total_blks = m_pad * ((n_heads * kVDim) / 128);
            const int grid = (total_blks + 7) / 8;
            gdp_o_rmsnorm_quant_swz_kernel<<<grid, 256, 0, stream>>>(
                gated_out_f32, o_norm_w, out_fp8_u32, out_xs_swz, 0, num_tokens, m_pad, n_heads, norm_eps);
        } else {
            const dim3 ngrid(n_heads, num_tokens);
            gdp_o_rmsnorm_kernel<<<ngrid, kVDim, 0, stream>>>(
                gated_out_f32, o_norm_w, out, n_heads, norm_eps);
        }
    }
}

void launch_gdp_rank3_fast_batch(
    const __nv_bfloat16* gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* conv_w,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    GdpBatchSlots slots,
    int n_slots,
    int total_tokens,
    __nv_bfloat16* qkv_silu,
    float* qk_norm_f32,
    float* gates_f32,
    float* gated_out_f32,
    __nv_bfloat16* out,
    int n_heads,
    int d_conv,
    float norm_eps,
    cudaStream_t stream,
    const __nv_bfloat16* db_buf) {
    if (n_slots <= 0 || total_tokens <= 0 || n_heads <= 0) return;
    (void) qkv_silu;
    (void) qk_norm_f32;
    (void) gates_f32;
    (void) gated_out_f32;
    const dim3 fgrid(n_heads, 1, n_slots);
    gdp_rank3_decode_mega_batch_kernel<<<fgrid, 512, 0, stream>>>(
        gdp_in_buf, in_stride, db_buf, conv_w, slots, a_log, dt_bias, o_norm_w,
        out, n_heads, d_conv, norm_eps);
}

}  // namespace basalt::models::nemochonk
