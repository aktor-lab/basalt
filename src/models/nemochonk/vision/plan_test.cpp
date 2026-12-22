// src/models/nemochonk/vision/plan_test.cpp - CPU unit tests for NemoChonk Pixtral resize, patchify, and Tekken grid.
#include "models/nemochonk/vision/plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

using namespace basalt::models::nemochonk;

static void test_plan_dimensions() {
    VisionPlan p;
    std::string err;

    // Invalid inputs
    CHECK(!plan_image(0, 100, p, err));
    CHECK(!plan_image(100, -5, p, err));

    // Exact multiple of 28 below max_image_size
    CHECK(plan_image(280, 140, p, err));
    CHECK(p.width == 280 && p.height == 140);
    CHECK(p.gx == 20 && p.gy == 10);
    CHECK(p.mw == 10 && p.mh == 5);
    CHECK(p.n_patches() == 200);
    CHECK(p.n_merged() == 50);
    CHECK(p.n_tokens() == 5 * 11);

    // Non-multiple below max_image_size rounds up to next multiple of 28
    CHECK(plan_image(100, 60, p, err));
    CHECK(p.width == 112 && p.height == 84);
    CHECK(p.mw == 4 && p.mh == 3);
    CHECK(p.gx == 8 && p.gy == 6);
    CHECK(p.n_tokens() == 3 * 5);

    // Tiny 1x1 image yields 1x1 merged token (28x28 pixels, 2x2 patches, 2 Tekken tokens)
    CHECK(plan_image(1, 1, p, err));
    CHECK(p.width == 28 && p.height == 28);
    CHECK(p.mw == 1 && p.mh == 1);
    CHECK(p.gx == 2 && p.gy == 2);
    CHECK(p.n_tokens() == 2);

    // Oversized landscape 3080x1540 downscales by 2x -> 1540x770 -> ceil to 28 -> 1540x784
    CHECK(plan_image(3080, 1540, p, err));
    CHECK(p.width == 1540 && p.height == 784);
    CHECK(p.width <= kVisionMaxImageSize && p.height <= kVisionMaxImageSize);
    CHECK(p.width % kVisionCell == 0 && p.height % kVisionCell == 0);
    CHECK(p.mw == 55 && p.mh == 28);

    // Oversized square 4000x4000 caps at 1540x1540 (55x55 merged, 110x110 patches)
    CHECK(plan_image(4000, 4000, p, err));
    CHECK(p.width == 1540 && p.height == 1540);
    CHECK(p.mw == 55 && p.mh == 55);
    CHECK(p.gx == 110 && p.gy == 110);
    CHECK(p.n_patches() == 12100);
    CHECK(p.n_merged() == 3025);
    CHECK(p.n_tokens() == 55 * 56);

    // Oversized portrait 1000x3000 preserves aspect ratio
    CHECK(plan_image(1000, 3000, p, err));
    CHECK(p.height == 1540);
    CHECK(p.width == 532);  // floor(1000 * 1540 / 3000) = 513 -> ceil28 = 532
    CHECK(p.mw == 19 && p.mh == 55);
}

static void test_tekken_tokens() {
    VisionPlan p;
    std::string err;
    CHECK(plan_image(84, 56, p, err));  // mw=3, mh=2
    const std::vector<int32_t> ids = tekken_image_tokens(p);
    const std::vector<int32_t> want = {
        10, 10, 10, 12,
        10, 10, 10, 13,
    };
    CHECK(ids == want);

    // 1x1 merged grid: [IMG], [IMG_END] (no [IMG_BREAK])
    CHECK(plan_image(28, 28, p, err));
    const std::vector<int32_t> ids1 = tekken_image_tokens(p);
    const std::vector<int32_t> want1 = {10, 13};
    CHECK(ids1 == want1);
}

static void test_patch_extraction_and_clip_norm() {
    VisionPlan p;
    std::string err;
    CHECK(plan_image(28, 28, p, err));  // 2x2 patches

    basalt::vision::Image img;
    img.w = 28;
    img.h = 28;
    img.rgb.assign(28u * 28u * 3u, 0);
    // Distinct solid RGB colors in each of the 4 14x14 quadrants:
    // (0,0): (255, 0, 0), (0,1): (0, 255, 0), (1,0): (0, 0, 255), (1,1): (128, 64, 32)
    const uint8_t quad[4][3] = {
        {255, 0, 0},
        {0, 255, 0},
        {0, 0, 255},
        {128, 64, 32},
    };
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            const int q = (y >= 14 ? 2 : 0) + (x >= 14 ? 1 : 0);
            const size_t off = (static_cast<size_t>(y) * 28u + static_cast<size_t>(x)) * 3u;
            img.rgb[off + 0] = quad[q][0];
            img.rgb[off + 1] = quad[q][1];
            img.rgb[off + 2] = quad[q][2];
        }
    }

    std::vector<float> rows;
    image_patches(img, p, rows);
    CHECK(rows.size() == 4u * static_cast<size_t>(kVisionPatchValues));
    for (int q = 0; q < 4; ++q) {
        const float* row = rows.data() + static_cast<size_t>(q) * kVisionPatchValues;
        for (int c = 0; c < 3; ++c) {
            const float want = (static_cast<float>(quad[q][c]) / 255.0f - basalt::vision::kClipMean[c]) /
                               basalt::vision::kClipStd[c];
            for (int i = 0; i < 196; ++i) {
                CHECK(std::fabs(row[c * 196 + i] - want) < 1e-6f);
            }
        }
    }
}

int main() {
    test_plan_dimensions();
    test_tekken_tokens();
    test_patch_extraction_and_clip_norm();
    std::printf("nemochonk_vision_plan_test: ALL PASSED\n");
    return 0;
}
