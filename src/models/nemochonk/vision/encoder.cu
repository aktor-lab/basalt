// src/models/nemochonk/vision/encoder.cu - Pixtral BF16-weight FP32-compute CUDA vision encoder (sm_120a / sm_121a, zero spills).
//
// Weights stay BF16 verbatim from `vision/pixtral` in one contiguous allocation (3.11 GiB) and expand on the fly into
// a single 64 MiB FP32 scratch matrix so all 30 transformer layers, attention, 2x2 patch merger, and GELU-tanh adapter
// execute in exact FP32 without 30-layer BF16 rounding drift. Attention tiles queries in BQ=512 chunks and FFN tiles
// tokens in BF=2048 chunks so peak work memory stays bounded even at 1540x1540 (12,100 patches).
#include "models/nemochonk/vision/encoder.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/file.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace basalt::models::nemochonk {
namespace {

constexpr int E = kVisionHidden;           // 2048
constexpr int F = kVisionIntermediate;     // 6144
constexpr int H = kVisionHeads;            // 16
constexpr int D = kVisionHeadDim;          // 128
constexpr int MERGED = kVisionMergedDim;   // 8192
constexpr size_t kMaxWeightElems = static_cast<size_t>(E) * static_cast<size_t>(MERGED);  // 2048 * 8192 = 16M (64 MiB FP32)
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kAttnTileQ = 512;
constexpr int kFfnTile = 2048;
constexpr float kAttnScale = 0.08838834764831844f;   // 1 / sqrt(128)
constexpr float kGeluSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCoeff = 0.044715f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int tid) {
    v = warp_reduce_sum(v);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem, int tid) {
    v = warp_reduce_max(v);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < kWarps) ? smem[lane] : -INFINITY;
        mx = warp_reduce_max(mx);
        if (lane == 0) smem[0] = mx;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

// Stage: Expand BF16 weight matrix [n] into FP32 scratch.
__device__ void pixtral_bf16_to_f32_stage(size_t i, const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                          size_t n) {
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    pixtral_bf16_to_f32_stage(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, src, dst, n);
}

// Stage: RMSNorm(x [N, 2048] FP32; w [2048] BF16, eps) -> y [N, 2048] FP32 (in-place safe).
__device__ void pixtral_rmsnorm_stage(int row, int tid, const float* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ w, float* __restrict__ out, float eps) {
    __shared__ float smem[kWarps];
    const float* r = x + static_cast<size_t>(row) * E;
    float ss = 0.0f;
    for (int i = tid; i < E; i += kThreads) {
        const float v = r[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_reduce_sum(ss, smem, tid) * (1.0f / static_cast<float>(E)) + eps);
    float* dst = out + static_cast<size_t>(row) * E;
    for (int i = tid; i < E; i += kThreads) {
        dst[i] = r[i] * inv * __bfloat162float(w[i]);
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_rmsnorm_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ out, float eps) {
    pixtral_rmsnorm_stage(blockIdx.x, threadIdx.x, x, w, out, eps);
}

// Stage: Interleaved 2D axial RoPE on Q and K ([N, 16, 128] FP32).
// Complex pair p in [0..63] rotates (2*p, 2*p+1):
//   p in [0..31]: height py = t / gx, freq = theta^(-4*p / 128)
//   p in [32..63]: width px = t % gx, freq = theta^(-(4*(p-32) + 2) / 128)
__device__ void pixtral_rope2d_stage(size_t idx, float* __restrict__ q, float* __restrict__ k, int n, int gx) {
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H * (D / 2));
    if (idx >= total) return;
    const int t = static_cast<int>(idx / (H * (D / 2)));
    const int hp = static_cast<int>(idx % (H * (D / 2)));
    const int h = hp / (D / 2);
    const int p = hp % (D / 2);
    const int is_w = (p >= 32) ? 1 : 0;
    const int kp = p & 31;
    const float pos = static_cast<float>(is_w ? (t % gx) : (t / gx));
    const float exp_num = static_cast<float>(4 * kp + 2 * is_w);
    const float angle = pos * powf(kVisionRopeTheta, -exp_num * (1.0f / static_cast<float>(D)));
    float sn = 0.0f;
    float cs = 1.0f;
    sincosf(angle, &sn, &cs);

    const size_t base = static_cast<size_t>(t) * E + static_cast<size_t>(h) * D + static_cast<size_t>(2 * p);
    const float q0 = q[base];
    const float q1 = q[base + 1];
    q[base] = q0 * cs - q1 * sn;
    q[base + 1] = q0 * sn + q1 * cs;

    const float k0 = k[base];
    const float k1 = k[base + 1];
    k[base] = k0 * cs - k1 * sn;
    k[base + 1] = k0 * sn + k1 * cs;
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_rope2d_kernel(
    float* __restrict__ q, float* __restrict__ k, int n, int gx) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    pixtral_rope2d_stage(idx, q, k, n, gx);
}

// Stage: Scaled row softmax on S [rows, n] FP32.
__device__ void pixtral_softmax_stage(int row, int tid, float* __restrict__ s, int n, float scale) {
    __shared__ float smem[kWarps];
    float* r = s + static_cast<size_t>(row) * n;
    float mx = -INFINITY;
    for (int i = tid; i < n; i += kThreads) {
        mx = fmaxf(mx, r[i] * scale);
    }
    mx = block_reduce_max(mx, smem, tid);
    float sum = 0.0f;
    for (int i = tid; i < n; i += kThreads) {
        const float e = expf(r[i] * scale - mx);
        r[i] = e;
        sum += e;
    }
    const float inv = 1.0f / block_reduce_sum(sum, smem, tid);
    for (int i = tid; i < n; i += kThreads) {
        r[i] *= inv;
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_softmax_kernel(
    float* __restrict__ s, int n, float scale) {
    pixtral_softmax_stage(blockIdx.x, threadIdx.x, s, n, scale);
}

__device__ void pixtral_residual_add_stage(size_t i, float* __restrict__ x, const float* __restrict__ g, size_t n) {
    if (i < n) x[i] += g[i];
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_residual_add_kernel(
    float* __restrict__ x, const float* __restrict__ g, size_t n) {
    pixtral_residual_add_stage(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, x, g, n);
}

__device__ void pixtral_swiglu_f32_stage(size_t i, const float* __restrict__ gate, const float* __restrict__ up,
                                         float* __restrict__ y, size_t n) {
    if (i < n) {
        const float a = gate[i];
        const float silu = a / (1.0f + expf(-a));
        y[i] = silu * up[i];
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_swiglu_f32_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ y, size_t n) {
    pixtral_swiglu_f32_stage(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, gate, up, y, n);
}

// Stage: 2x2 spatial patch unfold matching F.unfold([1, E, gy, gx], kernel=2, stride=2).view(E*4, -1).T.
// Output row (oy * mw + ox), col (c * 4 + ky * 2 + kx) reads y[((oy*2 + ky) * gx + (ox*2 + kx)) * E + c].
__device__ void pixtral_patch_merge_2x2_stage(size_t i, const float* __restrict__ y, float* __restrict__ out,
                                              int gx, int mw, int mh) {
    const size_t total = static_cast<size_t>(mw) * static_cast<size_t>(mh) * static_cast<size_t>(MERGED);
    if (i >= total) return;
    const size_t row = i / MERGED;
    const int col = static_cast<int>(i % MERGED);
    const int oy = static_cast<int>(row / mw);
    const int ox = static_cast<int>(row % mw);
    const int c = col >> 2;
    const int ky = (col >> 1) & 1;
    const int kx = col & 1;
    const int py = oy * 2 + ky;
    const int px = ox * 2 + kx;
    out[i] = y[(static_cast<size_t>(py) * gx + px) * E + c];
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_patch_merge_2x2_kernel(
    const float* __restrict__ y, float* __restrict__ out, int gx, int mw, int mh) {
    pixtral_patch_merge_2x2_stage(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, y, out, gx, mw, mh);
}

__device__ void pixtral_gelu_tanh_f32_stage(size_t i, float* __restrict__ y, size_t n) {
    if (i < n) {
        const float a = y[i];
        const float inner = kGeluSqrt2OverPi * (a + kGeluCoeff * a * a * a);
        y[i] = 0.5f * a * (1.0f + tanhf(inner));
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_gelu_tanh_f32_kernel(float* __restrict__ y, size_t n) {
    pixtral_gelu_tanh_f32_stage(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, y, n);
}

// Stage: Assemble Tekken v15 block [mh * (mw + 1), proj] inserting [IMG_BREAK] and [IMG_END] token embeddings.
__device__ void pixtral_assemble_tekken_stage(int r, int tid, const float* __restrict__ aligned,
                                              const __nv_bfloat16* __restrict__ tok_embd, float* __restrict__ out,
                                              int mw, int mh, int proj, int break_id, int end_id) {
    const int row = r / (mw + 1);
    const int col = r % (mw + 1);
    float* dst = out + static_cast<size_t>(r) * proj;
    if (col < mw) {
        const float* src = aligned + (static_cast<size_t>(row) * mw + col) * proj;
        for (int d = tid; d < proj; d += kThreads) {
            dst[d] = src[d];
        }
    } else {
        const int tok_id = (row + 1 < mh) ? break_id : end_id;
        const __nv_bfloat16* src = tok_embd + static_cast<size_t>(tok_id) * proj;
        for (int d = tid; d < proj; d += kThreads) {
            dst[d] = __bfloat162float(src[d]);
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void pixtral_assemble_tekken_kernel(
    const float* __restrict__ aligned, const __nv_bfloat16* __restrict__ tok_embd, float* __restrict__ out, int mw,
    int mh, int proj, int break_id, int end_id) {
    pixtral_assemble_tekken_stage(blockIdx.x, threadIdx.x, aligned, tok_embd, out, mw, mh, proj, break_id, end_id);
}

// Stage: Convert FP32 embedding row to BF16 and tile across wide_residual streams.
__device__ void embed_rows_f32_tile_wide_stage(int tok, int tid, const float* __restrict__ emb_rows,
                                               __nv_bfloat16* __restrict__ wide_streams, int hidden_size,
                                               int num_streams) {
    const float* src = emb_rows + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = wide_streams + static_cast<size_t>(tok) * (num_streams * hidden_size);
    for (int d = tid; d < hidden_size; d += kThreads) {
        const __nv_bfloat16 v = __float2bfloat16(src[d]);
        for (int s = 0; s < num_streams; ++s) {
            dst[static_cast<size_t>(s) * hidden_size + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void embed_rows_f32_tile_wide_kernel(
    const float* __restrict__ emb_rows, __nv_bfloat16* __restrict__ wide_streams, int hidden_size, int num_streams) {
    embed_rows_f32_tile_wide_stage(blockIdx.x, threadIdx.x, emb_rows, wide_streams, hidden_size, num_streams);
}

// Stage: Megatron MTP concat-norm for FP32 embedding rows + BF16 h_prev.
__device__ void mtp_megatron_concat_norm_rows_f32_stage(int tok, int tid, const float* __restrict__ emb_rows,
                                                        const __nv_bfloat16* __restrict__ h_prev,
                                                        const float* __restrict__ norm_e_w,
                                                        const float* __restrict__ norm_h_w,
                                                        __nv_bfloat16* __restrict__ out_2d, int hidden_size,
                                                        float eps) {
    __shared__ float smem[kWarps];
    const float* esrc = emb_rows + static_cast<size_t>(tok) * hidden_size;
    const __nv_bfloat16* hsrc = h_prev + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = out_2d + static_cast<size_t>(tok) * (2 * hidden_size);

    float ss_e = 0.0f;
    float ss_h = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float ev = __bfloat162float(__float2bfloat16(esrc[d]));
        const float hv = __bfloat162float(hsrc[d]);
        ss_e = fmaf(ev, ev, ss_e);
        ss_h = fmaf(hv, hv, ss_h);
    }
    const float inv_e = rsqrtf(block_reduce_sum(ss_e, smem, tid) / static_cast<float>(hidden_size) + eps);
    const float inv_h = rsqrtf(block_reduce_sum(ss_h, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float ev = __bfloat162float(__float2bfloat16(esrc[d]));
        const float hv = __bfloat162float(hsrc[d]);
        dst[d] = __float2bfloat16(ev * inv_e * norm_e_w[d]);
        dst[hidden_size + d] = __float2bfloat16(hv * inv_h * norm_h_w[d]);
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void mtp_megatron_concat_norm_rows_f32_kernel(
    const float* __restrict__ emb_rows, const __nv_bfloat16* __restrict__ h_prev, const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w, __nv_bfloat16* __restrict__ out_2d, int hidden_size, float eps) {
    mtp_megatron_concat_norm_rows_f32_stage(blockIdx.x, threadIdx.x, emb_rows, h_prev, norm_e_w, norm_h_w, out_2d,
                                            hidden_size, eps);
}

static int grid_blocks(size_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

}  // namespace

void launch_embed_rows_f32_tile_wide(const float* emb_rows, __nv_bfloat16* wide_streams, int num_tokens,
                                     int hidden_size, int num_streams, cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0 || num_streams <= 0) return;
    embed_rows_f32_tile_wide_kernel<<<num_tokens, kThreads, 0, stream>>>(emb_rows, wide_streams, hidden_size,
                                                                         num_streams);
}

void launch_mtp_megatron_concat_norm_rows_f32(const float* emb_rows, const __nv_bfloat16* h_prev,
                                              const float* norm_e_w, const float* norm_h_w, __nv_bfloat16* out_2d,
                                              int num_tokens, int hidden_size, float eps, cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    mtp_megatron_concat_norm_rows_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(emb_rows, h_prev, norm_e_w, norm_h_w,
                                                                                  out_2d, hidden_size, eps);
}

struct PixtralBlas::Impl {
    cublasHandle_t blas = nullptr;
    ~Impl() {
        if (blas) cublasDestroy(blas);
    }
};

PixtralBlas::PixtralBlas() : impl_(new Impl) {}
PixtralBlas::~PixtralBlas() = default;
cublasHandle_t PixtralBlas::handle() const { return impl_->blas; }

bool PixtralBlas::open(std::string& err) {
    if (impl_->blas) return true;
    if (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS) {
        impl_->blas = nullptr;
        err = "cannot create cuBLAS handle for Pixtral encoder";
        return false;
    }
    return true;
}

struct PixtralEncoder::Impl {
    struct Layer {
        const __nv_bfloat16* attn_norm = nullptr;
        const __nv_bfloat16* wq = nullptr;
        const __nv_bfloat16* wk = nullptr;
        const __nv_bfloat16* wv = nullptr;
        const __nv_bfloat16* wo = nullptr;
        const __nv_bfloat16* ffn_norm = nullptr;
        const __nv_bfloat16* w1 = nullptr;
        const __nv_bfloat16* w2 = nullptr;
        const __nv_bfloat16* w3 = nullptr;
    };

    cublasHandle_t blas = nullptr;
    int proj = 0;
    uint8_t* d_weights = nullptr;
    size_t weight_bytes = 0;

    const __nv_bfloat16* patch_conv = nullptr;
    const __nv_bfloat16* ln_pre = nullptr;
    const __nv_bfloat16* pre_mm_norm = nullptr;
    const __nv_bfloat16* merge_w = nullptr;
    const __nv_bfloat16* adapter_w_in = nullptr;
    const __nv_bfloat16* adapter_w_out = nullptr;
    Layer layers[kVisionLayers];

    int cap_n = 0;
    int cap_ng = 0;
    int cap_ntok = 0;
    std::vector<void*> work;
    float* w_tmp = nullptr;
    float* d_rows_f32 = nullptr;
    float* x = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* ao = nullptr;
    float* S = nullptr;
    float* act_e = nullptr;
    float* ffn_gate = nullptr;
    float* ffn_up = nullptr;
    float* ffn_act = nullptr;
    float* m_out = nullptr;
    float* a_mid = nullptr;
    float* a_out = nullptr;
    float* d_out = nullptr;

    ~Impl() { release(); }

    void drop_work() {
        for (void* p : work) cudaFree(p);
        work.clear();
        w_tmp = d_rows_f32 = x = q = k = v = ao = S = act_e = ffn_gate = ffn_up = ffn_act = m_out = a_mid = a_out =
            d_out = nullptr;
        cap_n = cap_ng = cap_ntok = 0;
    }

    void release() {
        drop_work();
        if (d_weights) {
            cudaFree(d_weights);
            d_weights = nullptr;
        }
        weight_bytes = 0;
        patch_conv = ln_pre = pre_mm_norm = merge_w = adapter_w_in = adapter_w_out = nullptr;
        for (int i = 0; i < kVisionLayers; ++i) layers[i] = Layer{};
        proj = 0;
        blas = nullptr;
    }

    template <class T>
    T* alloc_work(T*& slot, size_t count) {
        void* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        work.push_back(p);
        return slot = static_cast<T*>(p);
    }

    size_t calc_work_bytes(int n, int ng, int ntok) const {
        const size_t N = static_cast<size_t>(n);
        const size_t NG = static_cast<size_t>(ng);
        const size_t NTOK = static_cast<size_t>(ntok);
        const size_t bq = static_cast<size_t>(std::min(n, kAttnTileQ));
        const size_t bf = static_cast<size_t>(std::min(n, kFfnTile));
        const size_t P = static_cast<size_t>(proj > 0 ? proj : 3072);
        const size_t w_elems = std::max(kMaxWeightElems, P * P);
        return (w_elems +
                N * kVisionPatchValues +
                N * (6 * E) +
                bq * N +
                bf * (3 * F) +
                NG * E +
                NG * (2 * P) +
                NTOK * P) * sizeof(float);
    }

    bool ensure_work(int n, int ng, int ntok) {
        if (n <= cap_n && ng <= cap_ng && ntok <= cap_ntok) return true;
        const int want_n = std::max(n, cap_n);
        const int want_ng = std::max(ng, cap_ng);
        const int want_ntok = std::max(ntok, cap_ntok);
        drop_work();
        const size_t N = static_cast<size_t>(want_n);
        const size_t NG = static_cast<size_t>(want_ng);
        const size_t NTOK = static_cast<size_t>(want_ntok);
        const size_t bq = static_cast<size_t>(std::min(want_n, kAttnTileQ));
        const size_t bf = static_cast<size_t>(std::min(want_n, kFfnTile));
        const size_t P = static_cast<size_t>(proj);
        const size_t w_elems = std::max(kMaxWeightElems, P * P);
        const bool ok = alloc_work(w_tmp, w_elems) &&
                        alloc_work(d_rows_f32, N * kVisionPatchValues) &&
                        alloc_work(x, N * E) &&
                        alloc_work(q, N * E) &&
                        alloc_work(k, N * E) &&
                        alloc_work(v, N * E) &&
                        alloc_work(ao, N * E) &&
                        alloc_work(S, bq * N) &&
                        alloc_work(act_e, N * E) &&
                        alloc_work(ffn_gate, bf * F) &&
                        alloc_work(ffn_up, bf * F) &&
                        alloc_work(ffn_act, bf * F) &&
                        alloc_work(m_out, NG * E) &&
                        alloc_work(a_mid, NG * P) &&
                        alloc_work(a_out, NG * P) &&
                        alloc_work(d_out, NTOK * P);
        if (!ok) {
            drop_work();
            return false;
        }
        cap_n = want_n;
        cap_ng = want_ng;
        cap_ntok = want_ntok;
        return true;
    }

    // Y[M, N] = X[M, K] @ W_bf16[N, K]^T in exact IEEE FP32.
    bool gemm_w_bf16(const float* X, int ldx, const __nv_bfloat16* W_bf16, int ldw, float* Y, int ldy, int M, int N,
                     int K) const {
        const size_t w_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
        pixtral_bf16_to_f32_kernel<<<grid_blocks(w_elems), kThreads>>>(W_bf16, w_tmp, w_elems);
        const float one = 1.0f;
        const float zero = 0.0f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, w_tmp, CUDA_R_32F, ldw, X, CUDA_R_32F, ldx,
                            &zero, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) ==
               CUBLAS_STATUS_SUCCESS;
    }

    bool init(const Pack& pack, int fd_in, cublasHandle_t h_blas, std::string& err) {
        release();
        if (!h_blas) {
            err = "pixtral encoder requires a valid cuBLAS handle";
            return false;
        }
        if (pack.vision_range.empty() || pack.vision_range.bytes == 0 || pack.vision_tensors.empty()) {
            err = "pack has no vision/pixtral section";
            return false;
        }
        proj = pack.geo.n_embd;
        if (proj <= 0) {
            err = "invalid text embedding width";
            return false;
        }

        std::unordered_map<std::string, const VisionTensorRef*> by_name;
        by_name.reserve(pack.vision_tensors.size() * 2);
        for (const VisionTensorRef& vr : pack.vision_tensors) {
            by_name.emplace(vr.name, &vr);
        }

        auto check_tensor = [&](const std::string& name, uint64_t expected_elems, uint64_t& off_out) -> bool {
            auto it = by_name.find(name);
            if (it == by_name.end()) {
                err = "missing Pixtral tensor '" + name + "'";
                return false;
            }
            const VisionTensorRef& vr = *it->second;
            if (vr.dtype != "BF16") {
                err = "Pixtral tensor '" + name + "' has dtype '" + vr.dtype + "', expected BF16";
                return false;
            }
            const uint64_t need_bytes = expected_elems * sizeof(__nv_bfloat16);
            if ((vr.offset % sizeof(__nv_bfloat16)) != 0) {
                err = "Pixtral tensor '" + name + "' offset is not 2-byte BF16 aligned";
                return false;
            }
            if (vr.bytes != need_bytes || vr.offset > pack.vision_range.bytes ||
                vr.bytes > pack.vision_range.bytes - vr.offset) {
                err = "Pixtral tensor '" + name + "' size/bounds mismatch";
                return false;
            }
            off_out = vr.offset;
            return true;
        };

        uint64_t off_patch = 0, off_ln_pre = 0, off_pre_mm = 0, off_merge = 0, off_win = 0, off_wout = 0;
        if (!check_tensor("vision_encoder.patch_conv.weight", static_cast<uint64_t>(E) * kVisionPatchValues, off_patch) ||
            !check_tensor("vision_encoder.ln_pre.weight", E, off_ln_pre) ||
            !check_tensor("pre_mm_projector_norm.weight", E, off_pre_mm) ||
            !check_tensor("patch_merger.merging_layer.weight", static_cast<uint64_t>(E) * MERGED, off_merge) ||
            !check_tensor("vision_language_adapter.w_in.weight", static_cast<uint64_t>(proj) * E, off_win) ||
            !check_tensor("vision_language_adapter.w_out.weight", static_cast<uint64_t>(proj) * proj, off_wout)) {
            return false;
        }

        struct LayerOffs {
            uint64_t attn_norm = 0, wq = 0, wk = 0, wv = 0, wo = 0, ffn_norm = 0, w1 = 0, w2 = 0, w3 = 0;
        };
        LayerOffs loffs[kVisionLayers];
        for (int i = 0; i < kVisionLayers; ++i) {
            const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
            LayerOffs& o = loffs[i];
            if (!check_tensor(pfx + "attention_norm.weight", E, o.attn_norm) ||
                !check_tensor(pfx + "attention.wq.weight", static_cast<uint64_t>(E) * E, o.wq) ||
                !check_tensor(pfx + "attention.wk.weight", static_cast<uint64_t>(E) * E, o.wk) ||
                !check_tensor(pfx + "attention.wv.weight", static_cast<uint64_t>(E) * E, o.wv) ||
                !check_tensor(pfx + "attention.wo.weight", static_cast<uint64_t>(E) * E, o.wo) ||
                !check_tensor(pfx + "ffn_norm.weight", E, o.ffn_norm) ||
                !check_tensor(pfx + "feed_forward.w1.weight", static_cast<uint64_t>(F) * E, o.w1) ||
                !check_tensor(pfx + "feed_forward.w2.weight", static_cast<uint64_t>(E) * F, o.w2) ||
                !check_tensor(pfx + "feed_forward.w3.weight", static_cast<uint64_t>(F) * E, o.w3)) {
                return false;
            }
        }

        const size_t total_bytes = static_cast<size_t>(pack.vision_range.bytes);
        if (cudaMalloc(&d_weights, total_bytes) != cudaSuccess) {
            cudaGetLastError();
            d_weights = nullptr;
            err = "no device memory for Pixtral vision weights (" + std::to_string(total_bytes >> 20) + " MiB)";
            return false;
        }
        weight_bytes = total_bytes;

        int fd = fd_in;
        bool close_fd = false;
        if (fd < 0) {
            fd = platform::open_fd_utf8(pack.vision_range.path);
            if (fd < 0) {
                release();
                err = "cannot open pack for vision/pixtral: " + pack.vision_range.path;
                return false;
            }
            close_fd = true;
        }

        constexpr size_t kChunk = 64u << 20;
        std::vector<uint8_t> staging(std::min(kChunk, total_bytes));
        size_t done = 0;
        bool copy_ok = true;
        while (done < total_bytes) {
            const size_t cur = std::min(staging.size(), total_bytes - done);
            if (!platform::pread_all(fd, staging.data(), cur, pack.vision_range.offset + done)) {
                err = "short read streaming vision/pixtral weights";
                copy_ok = false;
                break;
            }
            if (basalt::core::device_copy(d_weights + done, staging.data(), cur, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
                cudaGetLastError();
                err = "H2D copy failed for vision/pixtral weights";
                copy_ok = false;
                break;
            }
            done += cur;
        }
        if (close_fd) platform::close_fd(fd);
        if (!copy_ok) {
            release();
            return false;
        }

        auto ptr_at = [&](uint64_t off) -> const __nv_bfloat16* {
            return reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
        };
        patch_conv = ptr_at(off_patch);
        ln_pre = ptr_at(off_ln_pre);
        pre_mm_norm = ptr_at(off_pre_mm);
        merge_w = ptr_at(off_merge);
        adapter_w_in = ptr_at(off_win);
        adapter_w_out = ptr_at(off_wout);
        for (int i = 0; i < kVisionLayers; ++i) {
            const LayerOffs& o = loffs[i];
            Layer& ly = layers[i];
            ly.attn_norm = ptr_at(o.attn_norm);
            ly.wq = ptr_at(o.wq);
            ly.wk = ptr_at(o.wk);
            ly.wv = ptr_at(o.wv);
            ly.wo = ptr_at(o.wo);
            ly.ffn_norm = ptr_at(o.ffn_norm);
            ly.w1 = ptr_at(o.w1);
            ly.w2 = ptr_at(o.w2);
            ly.w3 = ptr_at(o.w3);
        }
        blas = h_blas;
        return true;
    }
};

PixtralEncoder::PixtralEncoder() : impl_(new Impl) {}
PixtralEncoder::~PixtralEncoder() = default;

bool PixtralEncoder::init(const Pack& pack, int fd, cublasHandle_t blas, std::string& err) {
    return impl_->init(pack, fd, blas, err);
}

bool PixtralEncoder::reserve(const VisionPlan& plan, std::string& err) {
    Impl& s = *impl_;
    const int n = plan.n_patches();
    const int ng = plan.n_merged();
    const int ntok = plan.n_tokens();
    if (n <= 0 || ng <= 0 || ntok <= 0) {
        err = "invalid vision plan";
        return false;
    }
    if (s.ensure_work(n, ng, ntok)) return true;
    err = "no device memory for Pixtral work buffers (" + std::to_string(s.calc_work_bytes(n, ng, ntok) >> 20) +
          " MiB)";
    return false;
}

size_t PixtralEncoder::work_bytes(const VisionPlan& plan) const {
    return impl_->calc_work_bytes(plan.n_patches(), plan.n_merged(), plan.n_tokens());
}

size_t PixtralEncoder::weight_bytes() const { return impl_->weight_bytes; }

void PixtralEncoder::release() { impl_->release(); }

int PixtralEncoder::proj_width() const { return impl_->proj; }

bool PixtralEncoder::encode(const std::vector<float>& rows, const VisionPlan& pl, const __nv_bfloat16* d_tok_embd,
                            std::vector<float>& out, std::string& err) {
    Impl& s = *impl_;
    if (!s.d_weights || !s.blas) {
        err = "Pixtral encoder not initialized";
        return false;
    }
    if (pl.mw <= 0 || pl.mh <= 0 || pl.gx != pl.mw * kVisionSpatialMerge || pl.gy != pl.mh * kVisionSpatialMerge) {
        err = "invalid VisionPlan grid dimensions";
        return false;
    }
    const int n = pl.n_patches();
    const int ng = pl.n_merged();
    const int ntok = pl.n_tokens();
    if (static_cast<size_t>(n) * static_cast<size_t>(kVisionPatchValues) != rows.size()) {
        err = "patch rows size does not match VisionPlan";
        return false;
    }
    if (!reserve(pl, err)) return false;

    cudaStream_t prev_stream = nullptr;
    cublasGetStream(s.blas, &prev_stream);
    struct StreamRestore {
        cublasHandle_t h;
        cudaStream_t st;
        ~StreamRestore() { cublasSetStream(h, st); }
    } restore_stream{s.blas, prev_stream};
    cublasSetStream(s.blas, nullptr);

    if (basalt::core::device_copy(s.d_rows_f32, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        cudaGetLastError();
        err = "H2D copy failed for patch rows";
        return false;
    }

    // 1. patch_conv: [N, 588] @ [2048, 588]^T -> x [N, 2048] FP32
    bool ok = s.gemm_w_bf16(s.d_rows_f32, kVisionPatchValues, s.patch_conv, kVisionPatchValues, s.x, E, n, E,
                            kVisionPatchValues);
    // 2. ln_pre: RMSNorm(x; ln_pre.weight, eps=1e-5) -> x (FP32)
    pixtral_rmsnorm_kernel<<<n, kThreads>>>(s.x, s.ln_pre, s.x, kVisionNormEps);

    // 3. 30 Pixtral transformer layers
    const float one = 1.0f;
    const float zero = 0.0f;
    for (int l = 0; l < kVisionLayers && ok; ++l) {
        const Impl::Layer& ly = s.layers[l];

        // Attention block
        pixtral_rmsnorm_kernel<<<n, kThreads>>>(s.x, ly.attn_norm, s.act_e, kVisionNormEps);
        ok &= s.gemm_w_bf16(s.act_e, E, ly.wq, E, s.q, E, n, E, E);
        ok &= s.gemm_w_bf16(s.act_e, E, ly.wk, E, s.k, E, n, E, E);
        ok &= s.gemm_w_bf16(s.act_e, E, ly.wv, E, s.v, E, n, E, E);
        pixtral_rope2d_kernel<<<grid_blocks(static_cast<size_t>(n) * H * (D / 2)), kThreads>>>(s.q, s.k, n, pl.gx);

        // Full bidirectional self-attention, tiled over query blocks of kAttnTileQ rows per head.
        for (int h = 0; h < H && ok; ++h) {
            const float* kh = s.k + h * D;
            const float* vh = s.v + h * D;
            for (int q0 = 0; q0 < n && ok; q0 += kAttnTileQ) {
                const int bq = std::min(kAttnTileQ, n - q0);
                const float* qh = s.q + static_cast<size_t>(q0) * E + h * D;
                float* ah = s.ao + static_cast<size_t>(q0) * E + h * D;
                ok &= cublasGemmEx(s.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, bq, D, &one, kh, CUDA_R_32F, E, qh, CUDA_R_32F,
                                   E, &zero, s.S, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) ==
                      CUBLAS_STATUS_SUCCESS;
                pixtral_softmax_kernel<<<bq, kThreads>>>(s.S, n, kAttnScale);
                ok &= cublasGemmEx(s.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, bq, n, &one, vh, CUDA_R_32F, E, s.S, CUDA_R_32F,
                                   n, &zero, ah, CUDA_R_32F, E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) ==
                      CUBLAS_STATUS_SUCCESS;
            }
        }

        ok &= s.gemm_w_bf16(s.ao, E, ly.wo, E, s.act_e, E, n, E, E);
        pixtral_residual_add_kernel<<<grid_blocks(static_cast<size_t>(n) * E), kThreads>>>(s.x, s.act_e,
                                                                                           static_cast<size_t>(n) * E);

        // SwiGLU FFN block: w2(silu(w1(h)) * w3(h)), tiled in kFfnTile token chunks.
        pixtral_rmsnorm_kernel<<<n, kThreads>>>(s.x, ly.ffn_norm, s.act_e, kVisionNormEps);
        for (int t0 = 0; t0 < n && ok; t0 += kFfnTile) {
            const int bt = std::min(kFfnTile, n - t0);
            const float* x_tile = s.act_e + static_cast<size_t>(t0) * E;
            float* out_tile = s.ao + static_cast<size_t>(t0) * E;
            ok &= s.gemm_w_bf16(x_tile, E, ly.w1, E, s.ffn_gate, F, bt, F, E);
            ok &= s.gemm_w_bf16(x_tile, E, ly.w3, E, s.ffn_up, F, bt, F, E);
            pixtral_swiglu_f32_kernel<<<grid_blocks(static_cast<size_t>(bt) * F), kThreads>>>(
                s.ffn_gate, s.ffn_up, s.ffn_act, static_cast<size_t>(bt) * F);
            ok &= s.gemm_w_bf16(s.ffn_act, F, ly.w2, F, out_tile, E, bt, E, F);
        }
        pixtral_residual_add_kernel<<<grid_blocks(static_cast<size_t>(n) * E), kThreads>>>(s.x, s.ao,
                                                                                           static_cast<size_t>(n) * E);
    }
    if (!ok) {
        cudaGetLastError();
        err = "Pixtral transformer GEMM failed";
        return false;
    }

    // 4. pre_mm_projector_norm -> 2x2 patch_merger (reuses s.act_e [ng * 8192 == n * 2048] FP32)
    pixtral_rmsnorm_kernel<<<n, kThreads>>>(s.x, s.pre_mm_norm, s.ao, kVisionNormEps);
    pixtral_patch_merge_2x2_kernel<<<grid_blocks(static_cast<size_t>(ng) * MERGED), kThreads>>>(
        s.ao, s.act_e, pl.gx, pl.mw, pl.mh);
    ok &= s.gemm_w_bf16(s.act_e, MERGED, s.merge_w, MERGED, s.m_out, E, ng, E, MERGED);

    // 5. vision_language_adapter: w_out(gelu_tanh(w_in(m)))
    ok &= s.gemm_w_bf16(s.m_out, E, s.adapter_w_in, E, s.a_mid, s.proj, ng, s.proj, E);
    pixtral_gelu_tanh_f32_kernel<<<grid_blocks(static_cast<size_t>(ng) * s.proj), kThreads>>>(
        s.a_mid, static_cast<size_t>(ng) * s.proj);
    ok &= s.gemm_w_bf16(s.a_mid, s.proj, s.adapter_w_out, s.proj, s.a_out, s.proj, ng, s.proj, s.proj);
    if (!ok) {
        cudaGetLastError();
        err = "Pixtral projector GEMM failed";
        return false;
    }

    const float* d_result = s.a_out;
    int out_rows = ng;
    if (d_tok_embd != nullptr) {
        pixtral_assemble_tekken_kernel<<<ntok, kThreads>>>(
            s.a_out, d_tok_embd, s.d_out, pl.mw, pl.mh, s.proj, kVisionImageBreakTokenId, kVisionImageEndTokenId);
        d_result = s.d_out;
        out_rows = ntok;
    }

    out.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(s.proj));
    const cudaError_t ce =
        basalt::core::device_copy(out.data(), d_result, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) {
        cudaGetLastError();
        err = std::string("Pixtral encode D2H failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::models::nemochonk
