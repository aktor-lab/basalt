// src/models/nemochonk/vision/parity.cpp - Standalone GPU parity test for NemoChonk Pixtral vision encoder.
//
// Compares Basalt's CUDA Pixtral output embeddings against a PyTorch reference binary:
//   Header: [int32 n_merged, int32 width, int32 mw, int32 mh] followed by n_merged * width float32 values.
// Usage:
//   nemochonk_vision_parity PACK.basalt IMAGE.png REF.bin [OUT.bin]
#include "basalt/vision/preprocess.hpp"
#include "models/nemochonk/pack.hpp"
#include "models/nemochonk/vision/encoder.hpp"
#include "models/nemochonk/vision/plan.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace basalt::models::nemochonk;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s PACK.basalt IMAGE REF.bin [OUT.bin]\n", argv[0]);
        return 2;
    }

    std::string err;
    Pack pack;
    if (!open_pack(argv[1], pack, err)) {
        std::fprintf(stderr, "open_pack failed: %s\n", err.c_str());
        return 1;
    }

    std::ifstream img_in(argv[2], std::ios::binary);
    if (!img_in) {
        std::fprintf(stderr, "cannot open image: %s\n", argv[2]);
        return 1;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(img_in)), std::istreambuf_iterator<char>());
    basalt::vision::Image img;
    if (!basalt::vision::decode_image(bytes.data(), bytes.size(), img, err)) {
        std::fprintf(stderr, "decode_image failed: %s\n", err.c_str());
        return 1;
    }

    VisionPlan pl;
    if (!plan_image(img.w, img.h, pl, err)) {
        std::fprintf(stderr, "plan_image failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> patch_rows;
    image_patches(img, pl, patch_rows);
    std::printf("image %dx%d -> resized %dx%d, patches %dx%d (%d), merged %dx%d (%d), tekken tokens %d\n",
                img.w, img.h, pl.width, pl.height, pl.gx, pl.gy, pl.n_patches(), pl.mw, pl.mh, pl.n_merged(),
                pl.n_tokens());

    PixtralBlas blas;
    if (!blas.open(err)) {
        std::fprintf(stderr, "PixtralBlas::open failed: %s\n", err.c_str());
        return 1;
    }
    PixtralEncoder enc;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!enc.init(pack, -1, blas.handle(), err)) {
        std::fprintf(stderr, "PixtralEncoder::init failed: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("loaded vision/pixtral (%.2f GiB) in %.1f ms\n",
                static_cast<double>(enc.weight_bytes()) / (1024.0 * 1024.0 * 1024.0), load_ms);

    std::vector<float> out;
    for (int rep = 0; rep < 2; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.encode(patch_rows, pl, nullptr, out, err)) {
            std::fprintf(stderr, "PixtralEncoder::encode failed: %s\n", err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("encode %s: %.1f ms\n", rep ? "warm" : "cold", ms);
    }

    if (argc > 4) {
        std::ofstream o(argv[4], std::ios::binary);
        const int32_t hdr[4] = {pl.n_merged(), enc.proj_width(), pl.mw, pl.mh};
        o.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        o.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    }

    std::ifstream ref_in(argv[3], std::ios::binary);
    if (!ref_in) {
        std::fprintf(stderr, "cannot open reference: %s\n", argv[3]);
        return 1;
    }
    int32_t hdr[4] = {0, 0, 0, 0};
    ref_in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ref_in || hdr[0] != pl.n_merged() || hdr[1] != enc.proj_width() || hdr[2] != pl.mw || hdr[3] != pl.mh) {
        std::printf("FAIL shape: ref n=%d w=%d grid=%dx%d, ours n=%d w=%d grid=%dx%d\n",
                    hdr[0], hdr[1], hdr[2], hdr[3], pl.n_merged(), enc.proj_width(), pl.mw, pl.mh);
        return 1;
    }
    std::vector<float> ref(static_cast<size_t>(hdr[0]) * static_cast<size_t>(hdr[1]));
    ref_in.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
    if (!ref_in) {
        std::fprintf(stderr, "short reference read: %s\n", argv[3]);
        return 1;
    }

    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    double diff_sq = 0.0;
    double worst_row_l2 = 0.0;
    double max_abs = 0.0;
    int bad_vals = 0;
    for (int r = 0; r < hdr[0]; ++r) {
        double r_diff = 0.0;
        double r_ref = 0.0;
        for (int c = 0; c < hdr[1]; ++c) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(hdr[1]) + static_cast<size_t>(c);
            const double a = static_cast<double>(out[idx]);
            const double b = static_cast<double>(ref[idx]);
            if (!std::isfinite(a) || !std::isfinite(b)) ++bad_vals;
            const double d = a - b;
            dot += a * b;
            norm_a += a * a;
            norm_b += b * b;
            diff_sq += d * d;
            r_diff += d * d;
            r_ref += b * b;
            max_abs = std::max(max_abs, std::fabs(d));
        }
        worst_row_l2 = std::max(worst_row_l2, std::sqrt(r_diff / (r_ref + 1e-30)));
    }

    const double cos_sim = dot / (std::sqrt(norm_a * norm_b) + 1e-30);
    const double rel_l2 = std::sqrt(diff_sq / (norm_b + 1e-30));
    std::printf("parity: cos=%.7f rel_l2=%.3e worst_row_l2=%.3e max_abs=%.3e non_finite=%d\n",
                cos_sim, rel_l2, worst_row_l2, max_abs, bad_vals);
    const bool pass = (bad_vals == 0) && (cos_sim >= 0.9999) && (rel_l2 < 1e-3);
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
