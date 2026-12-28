// src/models/nemochonk/kernels/exl3_linear.hpp - Dense EXL3 linear GEMM (fused output FWHT_128 + svh + Clamped-ReLU^2),
// K2=8 v8.u32 repacker, prefill BF16 dequantizer, and strided column copy helper for sm_120a / sm_121a.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

/// Scratch bytes required by launch_exl3_dense_linear_* for up to max_tokens and max_K.
size_t exl3_dense_act_scratch_bytes(int max_tokens, int max_K) noexcept;

/// Repack a standard output-major K2=8 (4.0 bpw) trellis [N/16, K/16, 32] uint32 into lane-interleaved v8.u32 layout
/// [N/16, K/128, 32, 8] uint32 (distinct buffers, exact same byte size).
void launch_exl3_k2_8_repack_v8(
    const uint32_t* src,
    uint32_t* dst,
    int N,
    int K,
    cudaStream_t stream);

/// Dense EXL3 linear -> BF16: Y[t, 0..N) at stride ld_y = (H_N(inner^T(H_K(suh * X[t])))) * svh,
/// with optional fused Clamped-ReLU^2 epilogue when clamp_relu2_scale > 0.
/// `w_dev` is laid out per exl3_dev_layout(k2, K, N) with K2=8 trellis repacked via launch_exl3_k2_8_repack_v8.
void launch_exl3_dense_linear_bf16(
    const __nv_bfloat16* x_bf16,
    const void* w_dev,
    __nv_bfloat16* y_bf16,
    int k2,
    int T,
    int N,
    int K,
    int ld_y,
    float clamp_relu2_scale,
    void* act_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream);

/// Dense EXL3 linear -> FP32 (e.g. calibrated 6-bit or 4-bit lm_head): Y[T, N] FP32.
void launch_exl3_dense_linear_f32(
    const __nv_bfloat16* x_bf16,
    const void* w_dev,
    float* y_f32,
    int k2,
    int T,
    int N,
    int K,
    void* act_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream);

/// Dequantize a contiguous slice of EXL3 output blocks [ob_offset .. ob_offset + n_ob_chunk) -> BF16 [n_ob_chunk*128, K].
void launch_exl3_dequant_blocks_to_bf16(
    const void* w_dev,
    __nv_bfloat16* w_bf16_chunk,
    int k2,
    int ob_offset,
    int n_ob_chunk,
    int N,
    int K,
    cudaStream_t stream);

/// Dequantize a dense EXL3 matrix (laid out per exl3_dev_layout, K2=8 repacked) -> BF16 [N, K] for prefill cuBLAS GEMM.
void launch_exl3_dequant_to_bf16(
    const void* w_dev,
    __nv_bfloat16* w_bf16,
    int k2,
    int N,
    int K,
    cudaStream_t stream);

/// Fused EXL3 K2=8 dequantization directly into planar FP8 E4M3 [N, K] + 128x4 swizzled UE8M0 scales for cuBLASLt MXFP8 prefill.
void launch_exl3_dequant_to_mxfp8_swizzled(
    const void* w_dev,
    uint8_t* w_fp8,
    uint8_t* ws_swz,
    int N,
    int K,
    cudaStream_t stream);

/// Copy [T, cols] BF16 into dst[t * ld_dst + dst_col_off .. +cols] (CUDA Graph safe).
void launch_copy_strided_cols_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int T,
    int cols,
    int ld_dst,
    int dst_col_off,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
