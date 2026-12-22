// src/models/nemochonk/vision/encoder.hpp - Pixtral BF16 CUDA vision encoder and trunk embedding injection kernels.
#pragma once

#include "models/nemochonk/pack.hpp"
#include "models/nemochonk/vision/plan.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

/// Standalone cuBLAS handle owner for parity tests or when borrowing a session handle is not desired.
class PixtralBlas {
public:
    PixtralBlas();
    ~PixtralBlas();
    PixtralBlas(const PixtralBlas&) = delete;
    PixtralBlas& operator=(const PixtralBlas&) = delete;

    bool open(std::string& err);
    cublasHandle_t handle() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// In-engine Pixtral CUDA vision encoder reading all 276 BF16 tensors directly from `pack.vision_range`
/// (`vision/pixtral` + `vision/pixtral.index`). Holds zero VRAM until `init()` and releases all VRAM on
/// destruction or `release()`.
class PixtralEncoder {
public:
    PixtralEncoder();
    ~PixtralEncoder();
    PixtralEncoder(const PixtralEncoder&) = delete;
    PixtralEncoder& operator=(const PixtralEncoder&) = delete;

    /// Upload all 276 BF16 vision tensors from `pack.vision_range` (using `fd` if >= 0, else opening `pack.file.path()`).
    /// `blas` must be a valid cuBLAS handle on the current CUDA device that outlives this encoder.
    /// Returns false with `err` on missing tensors or OOM (leaving no sticky CUDA error).
    bool init(const Pack& pack, int fd, cublasHandle_t blas, std::string& err);

    /// Reserve work buffers for `plan` (grows monotonically; on OOM releases all work buffers and clears CUDA error).
    bool reserve(const VisionPlan& plan, std::string& err);

    /// Estimated work buffer bytes for `plan`.
    size_t work_bytes(const VisionPlan& plan) const;

    /// Total BF16 weight bytes held on device (0 when released).
    size_t weight_bytes() const;

    /// Encode `rows` ([plan.n_patches(), 588] normalized floats) through patch_conv, ln_pre, 30 Pixtral ViT layers,
    /// pre_mm_projector_norm, 2x2 patch_merger, and GELU-tanh vision_language_adapter.
    /// - When `d_tok_embd == nullptr`: outputs raw `[plan.n_merged(), proj]` floats (for PyTorch parity).
    /// - When `d_tok_embd != nullptr`: outputs full Tekken v15 block `[plan.n_tokens(), proj]` floats with
    ///   `d_tok_embd[kVisionImageBreakTokenId]` at the end of rows 0..mh-2 and `d_tok_embd[kVisionImageEndTokenId]`
    ///   at the end of row mh-1.
    bool encode(const std::vector<float>& rows, const VisionPlan& plan, const __nv_bfloat16* d_tok_embd,
                std::vector<float>& out, std::string& err);

    /// Free all device weight and work buffers.
    void release();

    int proj_width() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// Convert [num_tokens, hidden_size] FP32 embedding rows to BF16 and tile `num_streams`x into `wide_streams`.
void launch_embed_rows_f32_tile_wide(
    const float* emb_rows,
    __nv_bfloat16* wide_streams,
    int num_tokens,
    int hidden_size,
    int num_streams,
    cudaStream_t stream);

/// Fused Megatron MTP input prep for FP32 embedding rows:
///   [RMSNorm(bf16(emb_rows); norm_e), RMSNorm(h_prev; norm_h)] -> [num_tokens, 2 * hidden_size] BF16.
void launch_mtp_megatron_concat_norm_rows_f32(
    const float* emb_rows,
    const __nv_bfloat16* h_prev,
    const float* norm_e_w,
    const float* norm_h_w,
    __nv_bfloat16* out_2d,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
