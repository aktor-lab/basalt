// src/models/nemochonk/cpu_offload_oracle_test.cpp - Verifies Basalt's CPU offload MXFP4 non-gated w1/w2 +
// Clamped-ReLU^2 kernels (native_expert.cpp + mxfp4_avx2_rows.inc) AND ShortcutMoeOverlap async execution
// against a deterministic synthetic FP64 oracle and (when provided via --golden or BASALT_NEMOCHONK_GOLDEN_DIR)
// the Tier A FP64/FP32 golden reference oracle.
#include "basalt/ggml/ggml.h"
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/system.hpp"
#include "models/nemochonk/shortcut_overlap.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

constexpr int kT = 4;
constexpr int kDLat = 768;
constexpr int kDFf = 4096;

std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK(f.good());
    const size_t n = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
    CHECK(f.good());
    return buf;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Repack OCP MXFP4 (linear-pair nibbles [rows, cols/2] + scales [rows, cols/32]) into Basalt block_mxfp4 (17B/32).
std::vector<uint8_t> repack_ocp_to_block_mxfp4(const std::vector<uint8_t>& codes,
                                               const std::vector<uint8_t>& scales,
                                               int rows, int cols) {
    const int nb = cols / 32;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * static_cast<size_t>(nb) * 17u);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* cr = codes.data() + static_cast<size_t>(r) * (cols / 2);
        const uint8_t* sr = scales.data() + static_cast<size_t>(r) * nb;
        for (int b = 0; b < nb; ++b) {
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = cr[b * 16 + j];
                vals[2 * j + 0] = byte & 0x0Fu;
                vals[2 * j + 1] = (byte >> 4) & 0x0Fu;
            }
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 17u;
            dst[0] = sr[b];
            for (int j = 0; j < 16; ++j) {
                dst[1 + j] = static_cast<uint8_t>(vals[j] | (vals[j + 16] << 4));
            }
        }
    }
    return out;
}

void dequant_ocp_row_f64(const uint8_t* codes_row, const uint8_t* scales_row, int cols, double* out) {
    static constexpr double kE2M1[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const double scale = std::ldexp(1.0, static_cast<int>(scales_row[b]) - 127);
        const uint8_t* src = codes_row + b * 16;
        double* dst = out + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = src[j];
            dst[2 * j + 0] = kE2M1[byte & 0x0Fu] * scale;
            dst[2 * j + 1] = kE2M1[(byte >> 4) & 0x0Fu] * scale;
        }
    }
}

void verify_expert_oracle(const char* label,
                          const std::vector<float>& h_lat,
                          const std::vector<uint8_t>& w1_ocp,
                          const std::vector<uint8_t>& w1_sc,
                          const std::vector<uint8_t>& w2_ocp,
                          const std::vector<uint8_t>& w2_sc,
                          const std::vector<double>& y_ref) {
    using namespace basalt::kernels::cpu;
    using namespace basalt::models::nemochonk;

    // Build exact Basalt non-gated [w1 | w2] MXFP4 expert blob (3,342,336 B)
    const auto w1_ggml = repack_ocp_to_block_mxfp4(w1_ocp, w1_sc, kDFf, kDLat);
    const auto w2_ggml = repack_ocp_to_block_mxfp4(w2_ocp, w2_sc, kDLat, kDFf);
    std::vector<uint8_t> blob;
    blob.reserve(w1_ggml.size() + w2_ggml.size());
    blob.insert(blob.end(), w1_ggml.begin(), w1_ggml.end());
    blob.insert(blob.end(), w2_ggml.begin(), w2_ggml.end());
    CHECK(blob.size() == 3342336u);

    NativeFmt fmt;
    std::string err;
    CHECK(native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kDLat, kDFf, fmt, err, 0.f, -1, true, 16.0f));
    CHECK(fmt.bytes == blob.size());

    // 1. Verify AVX2/VNNI mxfp4_256_nongated_rows matches ggml single-token vec_dot BIT-EXACTLY
    std::vector<uint8_t> act_buf(kT * fmt.act_bytes);
    const void* act_ptrs[kT];
    for (int t = 0; t < kT; ++t) {
        native_quant_act(fmt, h_lat.data() + t * kDLat, act_buf.data() + t * fmt.act_bytes);
        act_ptrs[t] = act_buf.data() + t * fmt.act_bytes;
    }

    std::vector<float> ff_avx(kT * kDFf, 0.f);
    float* ff_ptrs[kT];
    for (int t = 0; t < kT; ++t) ff_ptrs[t] = ff_avx.data() + t * kDFf;
    native_gu_rows(fmt, blob.data(), act_ptrs, kT, ff_ptrs, 0, kDFf);

    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    float max_bit_diff = 0.f;
    for (int r = 0; r < kDFf; ++r) {
        const uint8_t* row = blob.data() + static_cast<size_t>(r) * fmt.gu_row;
        for (int t = 0; t < kT; ++t) {
            float g = 0.f;
            tr->vec_dot(kDLat, &g, 0, row, 0, act_ptrs[t], 0, 1);
            const float want = clamped_relu2(16.0f, g);
            const float diff = std::fabs(ff_avx[t * kDFf + r] - want);
            if (diff > max_bit_diff) max_bit_diff = diff;
        }
    }
    std::printf("[%s] AVX2/VNNI nongated w1 + Clamped-ReLU^2 vs ggml vec_dot max_diff = %.3e\n",
                label, max_bit_diff);
    CHECK(max_bit_diff == 0.0f);

    // 2. Run full expert W1 -> Clamped-ReLU^2 -> W2 via ShortcutMoeOverlap (both sync & async) vs FP64 reference
    std::vector<CpuExpertTask> tasks;
    for (int t = 0; t < kT; ++t) tasks.push_back({blob.data(), t, 1.0f});

    ShortcutMoeOverlap sync_ov, async_ov;
    sync_ov.launch(fmt, h_lat.data(), kT, tasks, /*async_overlap=*/false);
    async_ov.launch(fmt, h_lat.data(), kT, tasks, /*async_overlap=*/true);
    const auto& y_sync = sync_ov.join();
    const auto& y_async = async_ov.join();
    CHECK(y_sync == y_async);

    double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
    for (int i = 0; i < kT * kDLat; ++i) {
        const double e = std::fabs(static_cast<double>(y_sync[i]) - y_ref[i]);
        if (e > max_abs) max_abs = e;
        sum_sq_err += e * e;
        sum_sq_ref += y_ref[i] * y_ref[i];
    }
    CHECK(sum_sq_ref > 0.0);
    const double rel_l2 = std::sqrt(sum_sq_err / sum_sq_ref);
    std::printf("[%s] CPU offload full non-gated MXFP4 expert vs FP64 oracle: rel_l2 = %.4e, max_abs = %.4e\n",
                label, rel_l2, max_abs);
    CHECK(rel_l2 < 1.5e-2);
}

void run_synthetic_oracle() {
    std::mt19937 rng(0x4E43484Bu);
    std::normal_distribution<float> h_dist(0.0f, 0.4f);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(114, 121);

    std::vector<float> h_lat(kT * kDLat);
    for (float& v : h_lat) v = bf16_to_f32(f32_to_bf16(h_dist(rng)));

    std::vector<uint8_t> w1_ocp(static_cast<size_t>(kDFf) * (kDLat / 2));
    std::vector<uint8_t> w1_sc(static_cast<size_t>(kDFf) * (kDLat / 32));
    std::vector<uint8_t> w2_ocp(static_cast<size_t>(kDLat) * (kDFf / 2));
    std::vector<uint8_t> w2_sc(static_cast<size_t>(kDLat) * (kDFf / 32));
    for (uint8_t& b : w1_ocp) b = static_cast<uint8_t>(u8_dist(rng));
    for (uint8_t& b : w1_sc) b = static_cast<uint8_t>(sc_dist(rng));
    for (uint8_t& b : w2_ocp) b = static_cast<uint8_t>(u8_dist(rng));
    for (uint8_t& b : w2_sc) b = static_cast<uint8_t>(sc_dist(rng));

    // Exact FP64 reference matching Tier A golden capture (W1 -> Clamped-ReLU^2 -> W2)
    std::vector<double> mid(static_cast<size_t>(kT) * kDFf, 0.0);
    std::vector<double> wrow(kDFf, 0.0);
    for (int r = 0; r < kDFf; ++r) {
        dequant_ocp_row_f64(w1_ocp.data() + static_cast<size_t>(r) * (kDLat / 2),
                            w1_sc.data() + static_cast<size_t>(r) * (kDLat / 32),
                            kDLat, wrow.data());
        for (int t = 0; t < kT; ++t) {
            double s = 0.0;
            const float* ht = h_lat.data() + static_cast<size_t>(t) * kDLat;
            for (int k = 0; k < kDLat; ++k) s += static_cast<double>(ht[k]) * wrow[k];
            const double c = 16.0 * std::tanh(s / 16.0);
            mid[static_cast<size_t>(t) * kDFf + r] = c > 0.0 ? c * c : 0.0;
        }
    }

    std::vector<double> y_ref(static_cast<size_t>(kT) * kDLat, 0.0);
    for (int o = 0; o < kDLat; ++o) {
        dequant_ocp_row_f64(w2_ocp.data() + static_cast<size_t>(o) * (kDFf / 2),
                            w2_sc.data() + static_cast<size_t>(o) * (kDFf / 32),
                            kDFf, wrow.data());
        for (int t = 0; t < kT; ++t) {
            double s = 0.0;
            const double* mt = mid.data() + static_cast<size_t>(t) * kDFf;
            for (int r = 0; r < kDFf; ++r) s += mt[r] * wrow[r];
            y_ref[static_cast<size_t>(t) * kDLat + o] = s;
        }
    }

    verify_expert_oracle("synthetic", h_lat, w1_ocp, w1_sc, w2_ocp, w2_sc, y_ref);
}

std::string resolve_latent_moe_dir(const std::string& raw) {
    if (raw.empty()) return {};
    namespace fs = std::filesystem;
    const fs::path base(raw);
    const fs::path candidates[] = {
        base,
        base / "latent_shortcut_moe",
        base / "tier_a" / "latent_shortcut_moe",
    };
    for (const fs::path& cand : candidates) {
        if (fs::is_regular_file(cand / "h_lat.bin")) return cand.string();
    }
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    std::string golden_arg;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--golden") == 0) golden_arg = argv[++i];
    }
    if (golden_arg.empty()) golden_arg = basalt::platform::get_env("BASALT_NEMOCHONK_GOLDEN_DIR");

    // Always run the fast deterministic synthetic CPU parity check (works on any machine without external fixtures).
    run_synthetic_oracle();

    if (!golden_arg.empty()) {
        const std::string dir = resolve_latent_moe_dir(golden_arg);
        if (dir.empty()) {
            std::fprintf(stderr, "FATAL: Tier A latent_shortcut_moe golden fixtures not found under '%s'\n",
                         golden_arg.c_str());
            return 1;
        }
        const auto h_lat_raw = read_bin(dir + "/h_lat.bin");
        const auto w1_ocp = read_bin(dir + "/w1_ocp_u8.bin");
        const auto w1_sc = read_bin(dir + "/w1_scale_u8.bin");
        const auto w2_ocp = read_bin(dir + "/w2_ocp_u8.bin");
        const auto w2_sc = read_bin(dir + "/w2_scale_u8.bin");
        const auto y_f64_raw = read_bin(dir + "/y_lat_f64.bin");

        std::vector<float> h_lat(kT * kDLat);
        for (int i = 0; i < kT * kDLat; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, h_lat_raw.data() + i * 2, 2);
            h_lat[i] = bf16_to_f32(h);
        }
        std::vector<double> y_ref(kT * kDLat);
        std::memcpy(y_ref.data(), y_f64_raw.data(), y_f64_raw.size());

        verify_expert_oracle("tier_a_golden", h_lat, w1_ocp, w1_sc, w2_ocp, w2_sc, y_ref);
    } else {
        std::printf("No --golden or BASALT_NEMOCHONK_GOLDEN_DIR set; external Tier A fixture check skipped.\n");
    }

    std::printf("nemochonk_cpu_offload_oracle_test: ALL PASSED\n");
    return 0;
}
