// src/models/nemochonk/vision/plan.hpp - Pixtral image resize planning, patch extraction, and Tekken v15 grid layout.
#pragma once

#include "basalt/vision/preprocess.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

inline constexpr int kVisionPatch = 14;
inline constexpr int kVisionSpatialMerge = 2;
inline constexpr int kVisionCell = kVisionPatch * kVisionSpatialMerge;  // 28 px per merged token
inline constexpr int kVisionPatchValues = 3 * kVisionPatch * kVisionPatch;  // 588 floats per patch
inline constexpr int kVisionMaxImageSize = 1540;
inline constexpr int kVisionHidden = 2048;
inline constexpr int kVisionIntermediate = 6144;
inline constexpr int kVisionHeads = 16;
inline constexpr int kVisionHeadDim = 128;
inline constexpr int kVisionLayers = 30;
inline constexpr float kVisionRopeTheta = 10000.0f;
inline constexpr float kVisionNormEps = 1e-5f;
inline constexpr int kVisionMergedDim = kVisionHidden * kVisionSpatialMerge * kVisionSpatialMerge;  // 8192

inline constexpr int32_t kVisionImageTokenId = 10;       // [IMG]
inline constexpr int32_t kVisionImageBreakTokenId = 12;  // [IMG_BREAK]
inline constexpr int32_t kVisionImageEndTokenId = 13;    // [IMG_END]

struct VisionPlan {
    int width = 0;   // resized image width in pixels (multiple of 28, <= max_image_size)
    int height = 0;  // resized image height in pixels (multiple of 28, <= max_image_size)
    int gx = 0;      // patch columns (width / 14, even)
    int gy = 0;      // patch rows (height / 14, even)
    int mw = 0;      // merged token columns (gx / 2)
    int mh = 0;      // merged token rows (gy / 2)

    int n_patches() const { return gx * gy; }
    int n_merged() const { return mw * mh; }
    // Tekken v15 sequence length: mh rows of (mw [IMG] tokens + 1 [IMG_BREAK] or [IMG_END] token).
    int n_tokens() const { return mh * (mw + 1); }
};

/// Aspect-ratio-preserving Pixtral resize plan, rounded up to multiples of patch_size * spatial_merge_size (28)
/// and capped at max_image_size (1540). False with `err` on invalid dimensions.
bool plan_image(int w, int h, VisionPlan& out, std::string& err, int max_image_size = kVisionMaxImageSize);

/// Resize `src` (bicubic) to (plan.width, plan.height), scale to [0, 1], normalize with CLIP RGB mean/std,
/// and flatten into [plan.n_patches(), 588] patch rows in raster (py, px) and [c, y, x] order.
void image_patches(const basalt::vision::Image& src, const VisionPlan& plan, std::vector<float>& rows);

/// Build the Tekken v15 placeholder token ID sequence for `plan`:
///   ([IMG] * mw, [IMG_BREAK]) * (mh - 1) + ([IMG] * mw, [IMG_END]).
std::vector<int32_t> tekken_image_tokens(const VisionPlan& plan);

}  // namespace basalt::models::nemochonk
