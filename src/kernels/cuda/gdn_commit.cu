// src/kernels/cuda/gdn_commit.cu - the plain GDN commit: see include/basalt/kernels/gdn_window.hpp.
#include "basalt/kernels/gdn_commit.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

using namespace gdn_dev;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    gdn_conv_commit_n(hist, qkv, C, *n_keep, blockIdx.x * blockDim.x + threadIdx.x);
}

template <int MAXT>
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_pipe_kernel(GdnCommitLayers a, int conv_blocks) {
    const int n = min(*a.n_keep, MAXT);
    if (n <= 0) return;
    commit_layers_body<MAXT>(a, n, conv_blocks);
}

__global__ void __launch_bounds__(32 * RG) gdn_commit_fp16s_kernel(GdnCommitLayers a, int conv_blocks, int max_n) {
    const int n = min(*a.n_keep, max_n);
    if (n > 0) commit_fp16s_layers_body(a, n, conv_blocks);
}

__global__ void __launch_bounds__(32 * RG) gdn_commit_fp8s_kernel(GdnCommitLayers a, int conv_blocks, int max_n) {
    const int n = min(*a.n_keep, max_n);
    if (n > 0) commit_fp8s_layers_body(a, n, conv_blocks);
}

template<bool PACK, GdnStateDtype STY>
__device__ __forceinline__ void gdn_state_convert_body(const float* src, float* dst, int h_v) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) kGdnRG * h_v * kGdnS;
    if (idx >= total) return;
    const int col = (int) (idx % kGdnS);
    const int tmp = (int) (idx / kGdnS);
    const int head = tmp % h_v;
    const int rg = tmp / h_v;
    const size_t row_stride = (size_t) h_v * kGdnS;
    const size_t first = ((size_t) (rg * kGdnRPG) * h_v + head) * kGdnS + col;
    float s[kGdnRPG];
    if constexpr (PACK) {
#pragma unroll
        for (int r = 0; r < kGdnRPG; ++r) s[r] = src[first + r * row_stride];
        if constexpr (STY == GdnStateDtype::Fp8Scaled) state_store_fp8s(dst, h_v, rg, head, col, s);
        else state_store_fp16s(dst, h_v, rg, head, col, s);
    } else {
        if constexpr (STY == GdnStateDtype::Fp8Scaled) state_load_fp8s(src, h_v, rg, head, col, s);
        else state_load_fp16s(src, h_v, rg, head, col, s);
#pragma unroll
        for (int r = 0; r < kGdnRPG; ++r) dst[first + r * row_stride] = s[r];
    }
}

template<bool PACK>
__global__ void gdn_state_fp16s_convert_kernel(const float* src, float* dst, int h_v) {
    gdn_state_convert_body<PACK, GdnStateDtype::Fp16Scaled>(src, dst, h_v);
}

template<bool PACK>
__global__ void gdn_state_fp8s_convert_kernel(const float* src, float* dst, int h_v) {
    gdn_state_convert_body<PACK, GdnStateDtype::Fp8Scaled>(src, dst, h_v);
}

}  // namespace

void gdn_state_unpack_fp16s(const float* packed, float* fp32, int h_v, void* stream) {
    const size_t total = (size_t) kGdnRG * h_v * kGdnS;
    gdn_state_fp16s_convert_kernel<false><<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        packed, fp32, h_v);
    check("gdn_state_unpack_fp16s");
}

void gdn_state_pack_fp16s(const float* fp32, float* packed, int h_v, void* stream) {
    const size_t total = (size_t) kGdnRG * h_v * kGdnS;
    gdn_state_fp16s_convert_kernel<true><<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        fp32, packed, h_v);
    check("gdn_state_pack_fp16s");
}

void gdn_state_unpack_fp8s(const float* packed, float* fp32, int h_v, void* stream) {
    const size_t total = (size_t) kGdnRG * h_v * kGdnS;
    gdn_state_fp8s_convert_kernel<false><<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        packed, fp32, h_v);
    check("gdn_state_unpack_fp8s");
}

void gdn_state_pack_fp8s(const float* fp32, float* packed, int h_v, void* stream) {
    const size_t total = (size_t) kGdnRG * h_v * kGdnS;
    gdn_state_fp8s_convert_kernel<true><<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        fp32, packed, h_v);
    check("gdn_state_pack_fp8s");
}

void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks, int max_n) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    if (a.state_dtype == GdnStateDtype::Fp16Scaled)
        gdn_commit_fp16s_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks,
                                                                           gdn_commit_fp16s_keep_limit(max_n));
    else if (a.state_dtype == GdnStateDtype::Fp8Scaled)
        gdn_commit_fp8s_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks,
                                                                          gdn_commit_fp16s_keep_limit(max_n));
    else if (max_n <= 8) gdn_commit_layers_pipe_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else gdn_commit_layers_pipe_kernel<kDecMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

}  // namespace basalt::kernels
