// src/models/nemochonk/vision/plan.cpp - Pixtral resize math, CLIP RGB normalization, patchify, and Tekken grid tokens.
#include "models/nemochonk/vision/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace basalt::models::nemochonk {

bool plan_image(int w, int h, VisionPlan& out, std::string& err, int max_image_size) {
    out = VisionPlan{};
    if (w <= 0 || h <= 0) {
        err = "image dimensions must be positive";
        return false;
    }
    if (max_image_size < kVisionCell) {
        err = "max_image_size must be at least patch_size * spatial_merge_size";
        return false;
    }
    const int max_edge = (max_image_size / kVisionCell) * kVisionCell;
    const double ratio = std::max(static_cast<double>(w) / static_cast<double>(max_edge),
                                  static_cast<double>(h) / static_cast<double>(max_edge));
    int rw = w;
    int rh = h;
    if (ratio > 1.0) {
        // Floor ensures resized dimensions never exceed max_edge before ceiling to the 28 px merge grid.
        rw = std::max(1, static_cast<int>(std::floor(static_cast<double>(w) / ratio)));
        rh = std::max(1, static_cast<int>(std::floor(static_cast<double>(h) / ratio)));
    }
    const int mw = (rw - 1) / kVisionCell + 1;
    const int mh = (rh - 1) / kVisionCell + 1;

    out.mw = mw;
    out.mh = mh;
    out.gx = mw * kVisionSpatialMerge;
    out.gy = mh * kVisionSpatialMerge;
    out.width = mw * kVisionCell;
    out.height = mh * kVisionCell;
    return true;
}

void image_patches(const basalt::vision::Image& src, const VisionPlan& plan, std::vector<float>& rows) {
    const int bw = plan.width;
    const int bh = plan.height;
    if (src.w <= 0 || src.h <= 0 || bw <= 0 || bh <= 0 || plan.gx <= 0 || plan.gy <= 0 ||
        static_cast<int64_t>(plan.gx) * kVisionPatch != bw ||
        static_cast<int64_t>(plan.gy) * kVisionPatch != bh ||
        src.rgb.size() < static_cast<size_t>(src.w) * static_cast<size_t>(src.h) * 3u) {
        rows.clear();
        return;
    }

    const basalt::vision::Image resized =
        (src.w == bw && src.h == bh) ? src : basalt::vision::resize_bicubic_to(src, bw, bh);

    constexpr int p = kVisionPatch;
    constexpr float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {
        1.0f / basalt::vision::kClipStd[0],
        1.0f / basalt::vision::kClipStd[1],
        1.0f / basalt::vision::kClipStd[2],
    };

    rows.assign(static_cast<size_t>(plan.n_patches()) * static_cast<size_t>(kVisionPatchValues), 0.0f);
    for (int py = 0; py < plan.gy; ++py) {
        for (int px = 0; px < plan.gx; ++px) {
            float* dst = rows.data() +
                         (static_cast<size_t>(py) * static_cast<size_t>(plan.gx) + static_cast<size_t>(px)) *
                             static_cast<size_t>(kVisionPatchValues);
            for (int c = 0; c < 3; ++c) {
                const float mean_c = basalt::vision::kClipMean[c];
                const float istd_c = inv_std[c];
                float* ch_dst = dst + static_cast<size_t>(c) * static_cast<size_t>(p * p);
                for (int y = 0; y < p; ++y) {
                    const size_t row_off =
                        (static_cast<size_t>(py * p + y) * static_cast<size_t>(bw) + static_cast<size_t>(px * p)) * 3u;
                    for (int x = 0; x < p; ++x) {
                        const uint8_t v = resized.rgb[row_off + static_cast<size_t>(x) * 3u + static_cast<size_t>(c)];
                        ch_dst[y * p + x] = (static_cast<float>(v) * inv255 - mean_c) * istd_c;
                    }
                }
            }
        }
    }
}

std::vector<int32_t> tekken_image_tokens(const VisionPlan& plan) {
    std::vector<int32_t> ids;
    if (plan.mw <= 0 || plan.mh <= 0) return ids;
    ids.reserve(static_cast<size_t>(plan.n_tokens()));
    for (int r = 0; r < plan.mh; ++r) {
        for (int c = 0; c < plan.mw; ++c) {
            ids.push_back(kVisionImageTokenId);
        }
        ids.push_back(r + 1 < plan.mh ? kVisionImageBreakTokenId : kVisionImageEndTokenId);
    }
    return ids;
}

}  // namespace basalt::models::nemochonk
