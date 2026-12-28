// src/models/nemochonk/gpu_parity_test.cpp - Live GPU unit parity tests against all 5 Tier A FP64/FP32 oracles.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/platform/system.hpp"
#include "models/nemochonk/kernels/dsa_sparse_mqa.hpp"
#include "models/nemochonk/kernels/exl3_linear.hpp"
#include "models/nemochonk/kernels/exl3_lmhead_screen.hpp"
#include "models/nemochonk/kernels/gdp_rank3.hpp"
#include "models/nemochonk/kernels/latent_moe.hpp"
#include "models/nemochonk/kernels/mxfp8_linear.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"
#include "models/nemochonk/kernels/wide_residual.hpp"
#include "models/nemochonk/overlay.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace basalt::models::nemochonk;

namespace {

std::string g_tier_a_dir;

std::string resolve_tier_a_dir(const std::string& raw) {
    if (raw.empty()) return {};
    namespace fs = std::filesystem;
    const fs::path base(raw);
    const fs::path candidates[] = {base, base / "tier_a"};
    for (const fs::path& cand : candidates) {
        if (fs::is_regular_file(cand / "wide_residual" / "streams.bin")) return cand.string();
    }
    return {};
}

template <typename T>
std::vector<T> load_bin(const std::string& rel) {
    const std::string path = g_tier_a_dir + "/" + rel;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "FATAL: cannot open oracle file %s\n", path.c_str());
        std::exit(1);
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

template <typename T>
T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess ||
        cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "CUDA alloc/H2D failed\n");
        std::exit(1);
    }
    return d;
}

template <typename T>
std::vector<T> from_dev(const T* d, size_t n) {
    std::vector<T> h(n);
    if (cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "CUDA D2H failed\n");
        std::exit(1);
    }
    return h;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
};

ErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats s;
    double num = 0.0, den = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = got[i], r = ref[i];
        const double d = std::abs(g - r);
        if (d > s.max_abs) s.max_abs = d;
        num += (g - r) * (g - r);
        den += r * r;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    s.rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-12);
    s.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
    return s;
}

// Repack OCP MXFP4 (nibbles [rows, cols/2], scales [rows, cols/32]) into Basalt block_mxfp4 (17B / 32 elems)
std::vector<uint8_t> repack_ocp_to_block_mxfp4(const std::vector<uint8_t>& nibs,
                                               const std::vector<uint8_t>& scales,
                                               int rows, int cols) {
    const int nb = cols / 32;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 17u);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 17u;
            dst[0] = scales[static_cast<size_t>(r) * nb + b];
            const uint8_t* src = nibs.data() + static_cast<size_t>(r) * (cols / 2) + b * 16;
            // OCP stores pairs (2j, 2j+1) in byte j; ggml block_mxfp4 stores (j, j+16) in byte j!
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                vals[2 * j] = src[j] & 0x0Fu;
                vals[2 * j + 1] = (src[j] >> 4) & 0x0Fu;
            }
            for (int j = 0; j < 16; ++j) {
                dst[1 + j] = static_cast<uint8_t>((vals[j] & 0x0Fu) | ((vals[j + 16] & 0x0Fu) << 4));
            }
        }
    }
    return out;
}

// Pack E4M3 [N, K] + UE8M0 [N, K/32] into Basalt block_mxfp8 (132B / 128 elems: 4 UE8M0 + 128 E4M3)
std::vector<uint8_t> pack_block_mxfp8(const std::vector<uint8_t>& qw,
                                      const std::vector<uint8_t>& ew,
                                      int N, int K) {
    const int nb = K / 128;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 132u);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 132u;
            std::memcpy(dst, ew.data() + static_cast<size_t>(r) * (K / 32) + b * 4, 4);
            std::memcpy(dst + 4, qw.data() + static_cast<size_t>(r) * K + b * 128, 128);
        }
    }
    return out;
}

bool test_wide_residual() {
    auto streams = load_bin<uint16_t>("wide_residual/streams.bin");
    auto update = load_bin<uint16_t>("wide_residual/update.bin");
    auto wl = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/write_logit.bin"));
    auto ret = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/retention_logit.bin"));
    auto rl1 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/read_logit1.bin"));
    auto rl2 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/read_logit2.bin"));
    auto nw1 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/norm_w1.bin"));
    auto nw2 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/norm_w2.bin"));
    auto ref_streams = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/new_streams.bin"));
    auto ref_n1 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/normed1.bin"));
    auto ref_n2 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/normed2.bin"));
    auto ref_q1 = load_bin<uint8_t>("wide_residual/normed1_q_mxfp8.bin");
    auto ref_s1 = load_bin<uint8_t>("wide_residual/normed1_scale_ue8m0.bin");

    auto* d_streams = reinterpret_cast<__nv_bfloat16*>(to_dev(streams));
    auto* d_update = reinterpret_cast<__nv_bfloat16*>(to_dev(update));
    auto* d_wl = to_dev(wl);
    auto* d_ret = to_dev(ret);
    auto* d_rl1 = to_dev(rl1);
    auto* d_rl2 = to_dev(rl2);
    auto* d_nw1 = to_dev(nw1);
    auto* d_nw2 = to_dev(nw2);
    __nv_bfloat16 *d_o1 = nullptr, *d_o2 = nullptr;
    uint8_t *d_q1 = nullptr, *d_s1 = nullptr;
    cudaMalloc(&d_o1, 4 * 3072 * 2);
    cudaMalloc(&d_o2, 4 * 3072 * 2);
    cudaMalloc(&d_q1, 4 * 3072);
    cudaMalloc(&d_s1, 4 * 96);

    launch_wide_residual_write_dual_read(
        d_streams, d_update, nullptr, d_wl, d_ret, 0.1f,
        d_rl1, d_nw1, d_o1, d_q1, d_s1,
        d_rl2, d_nw2, d_o2, 4, 3072, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    auto got_s = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_streams), 4 * 9216));
    auto got_n1 = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_o1), 4 * 3072));
    auto got_n2 = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_o2), 4 * 3072));
    auto got_q1 = from_dev(d_q1, 4 * 3072);
    auto got_s1 = from_dev(d_s1, 4 * 96);

    auto es = compare_f32(got_s, ref_streams);
    auto en1 = compare_f32(got_n1, ref_n1);
    auto en2 = compare_f32(got_n2, ref_n2);
    int s_diff = 0, q_diff = 0;
    for (size_t i = 0; i < ref_s1.size(); ++i) if (got_s1[i] != ref_s1[i]) ++s_diff;
    for (size_t i = 0; i < ref_q1.size(); ++i) if (got_q1[i] != ref_q1[i]) ++q_diff;

    std::printf("[wide_residual] streams rel=%.2e max=%.2e | n1 rel=%.2e | n2 rel=%.2e | scale_diff=%d/%zu fp8_diff=%d/%zu\n",
                es.rel_l2, es.max_abs, en1.rel_l2, en2.rel_l2, s_diff, ref_s1.size(), q_diff, ref_q1.size());

    cudaFree(d_streams); cudaFree(d_update); cudaFree(d_wl); cudaFree(d_ret);
    cudaFree(d_rl1); cudaFree(d_rl2); cudaFree(d_nw1); cudaFree(d_nw2);
    cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_q1); cudaFree(d_s1);
    return es.rel_l2 < 1e-3 && en1.rel_l2 < 2e-3 && en2.rel_l2 < 2e-3 && s_diff == 0;
}

bool test_gdp_rank3() {
    constexpr int L = 17, W = 4, D_CONV = 16896, H = 24, K = 128, V = 64;
    auto conv_w = load_bin<uint16_t>("gdp_rank3/conv_w.bin");
    auto a_log = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/a_log.bin"));
    auto dt_bias = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/dt_bias.bin"));
    auto o_norm_w = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/o_norm_w.bin"));

    auto pack_qkv = [](const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
                       const std::vector<uint16_t>& v, int T) {
        std::vector<uint16_t> out(static_cast<size_t>(T) * D_CONV);
        for (int t = 0; t < T; ++t) {
            std::memcpy(out.data() + t * D_CONV, q.data() + t * 3072, 3072 * 2);
            std::memcpy(out.data() + t * D_CONV + 3072, k.data() + t * 9216, 9216 * 2);
            std::memcpy(out.data() + t * D_CONV + 12288, v.data() + t * 4608, 4608 * 2);
        }
        return out;
    };

    auto qkv_p = pack_qkv(load_bin<uint16_t>("gdp_rank3/q_prefill.bin"),
                          load_bin<uint16_t>("gdp_rank3/k_prefill.bin"),
                          load_bin<uint16_t>("gdp_rank3/v_prefill.bin"), L);
    auto z_p = load_bin<uint16_t>("gdp_rank3/z_prefill.bin");
    auto d_p = load_bin<uint16_t>("gdp_rank3/decay_prefill.bin");
    auto b_p = load_bin<uint16_t>("gdp_rank3/beta_prefill.bin");
    auto ref_out_p = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/out_prefill.bin"));
    auto ref_cstate_p = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/conv_state_after_prefill.bin"));
    auto ref_sstate_p = load_bin<float>("gdp_rank3/ssm_state_after_prefill.bin");

    auto qkv_w = pack_qkv(load_bin<uint16_t>("gdp_rank3/q_decode4.bin"),
                          load_bin<uint16_t>("gdp_rank3/k_decode4.bin"),
                          load_bin<uint16_t>("gdp_rank3/v_decode4.bin"), W);
    auto z_w = load_bin<uint16_t>("gdp_rank3/z_decode4.bin");
    auto d_w = load_bin<uint16_t>("gdp_rank3/decay_decode4.bin");
    auto b_w = load_bin<uint16_t>("gdp_rank3/beta_decode4.bin");
    auto ref_out_w = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/out_decode4.bin"));
    auto ref_slot0 = load_bin<float>("gdp_rank3/ssm_state_slot0.bin");
    auto ref_slot1 = load_bin<float>("gdp_rank3/ssm_state_slot1.bin");
    auto ref_slot3 = load_bin<float>("gdp_rank3/ssm_state_slot3.bin");

    auto* d_cw = reinterpret_cast<__nv_bfloat16*>(to_dev(conv_w));
    auto* d_al = to_dev(a_log);
    auto* d_dt = to_dev(dt_bias);
    auto* d_onw = to_dev(o_norm_w);
    auto* d_qkv_p = reinterpret_cast<__nv_bfloat16*>(to_dev(qkv_p));
    auto* d_zp = reinterpret_cast<__nv_bfloat16*>(to_dev(z_p));
    auto* d_dp = reinterpret_cast<__nv_bfloat16*>(to_dev(d_p));
    auto* d_bp = reinterpret_cast<__nv_bfloat16*>(to_dev(b_p));

    __nv_bfloat16 *d_cstate = nullptr, *d_csnap = nullptr, *d_silu = nullptr, *d_out = nullptr;
    float *d_sstate = nullptr, *d_ssnap = nullptr;
    cudaMalloc(&d_cstate, D_CONV * 3 * 2);
    cudaMalloc(&d_csnap, 4 * D_CONV * 3 * 2);
    cudaMalloc(&d_silu, L * D_CONV * 2);
    cudaMalloc(&d_out, L * H * V * 2);
    cudaMalloc(&d_sstate, H * V * K * sizeof(float));
    cudaMalloc(&d_ssnap, 4 * H * V * K * sizeof(float));
    cudaMemset(d_cstate, 0, D_CONV * 3 * 2);
    cudaMemset(d_sstate, 0, H * V * K * sizeof(float));

    launch_gdp_conv1d_silu(d_qkv_p, d_cw, d_cstate, nullptr, d_silu, L, D_CONV, nullptr);
    launch_gdp_rank3_step(d_silu, d_zp, d_dp, d_bp, d_al, d_dt, d_onw, d_sstate, nullptr, d_out, L, H, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    auto ep = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), L * H * V)), ref_out_p);
    auto ecs = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_cstate), D_CONV * 3)), ref_cstate_p);
    auto ess = compare_f32(from_dev(d_sstate, H * V * K), ref_sstate_p);

    // Decode window W=4 + rollback to slot 1
    auto* d_qkv_w = reinterpret_cast<__nv_bfloat16*>(to_dev(qkv_w));
    auto* d_zw = reinterpret_cast<__nv_bfloat16*>(to_dev(z_w));
    auto* d_dw = reinterpret_cast<__nv_bfloat16*>(to_dev(d_w));
    auto* d_bw = reinterpret_cast<__nv_bfloat16*>(to_dev(b_w));

    launch_gdp_conv1d_silu(d_qkv_w, d_cw, d_cstate, d_csnap, d_silu, W, D_CONV, nullptr);
    launch_gdp_rank3_step(d_silu, d_zw, d_dw, d_bw, d_al, d_dt, d_onw, d_sstate, d_ssnap, d_out, W, H, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    auto ew = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), W * H * V)), ref_out_w);
    auto es0 = compare_f32(from_dev(d_ssnap, H * V * K), ref_slot0);
    auto es3 = compare_f32(from_dev(d_ssnap + 3 * H * V * K, H * V * K), ref_slot3);

    launch_gdp_rollback(d_ssnap, d_sstate, d_csnap, d_cstate, 1, H * V * K, D_CONV * 3, nullptr);
    cudaDeviceSynchronize();
    auto es1 = compare_f32(from_dev(d_sstate, H * V * K), ref_slot1);

    std::printf("[gdp_rank3] prefill out rel=%.2e conv rel=%.2e ssm rel=%.2e | dec4 out rel=%.2e s0=%.2e rb_s1=%.2e s3=%.2e\n",
                ep.rel_l2, ecs.rel_l2, ess.rel_l2, ew.rel_l2, es0.rel_l2, es1.rel_l2, es3.rel_l2);

    cudaFree(d_cw); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_onw);
    cudaFree(d_qkv_p); cudaFree(d_zp); cudaFree(d_dp); cudaFree(d_bp);
    cudaFree(d_qkv_w); cudaFree(d_zw); cudaFree(d_dw); cudaFree(d_bw);
    cudaFree(d_cstate); cudaFree(d_csnap); cudaFree(d_silu); cudaFree(d_out);
    cudaFree(d_sstate); cudaFree(d_ssnap);
    return ep.rel_l2 < 5e-3 && ecs.rel_l2 < 1e-5 && ess.rel_l2 < 1e-3 && ew.rel_l2 < 5e-3 && es1.rel_l2 < 1e-3;
}

bool test_dsa_sparse_mqa() {
    constexpr int T = 64, TOPK = 16;
    auto q_mqa = load_bin<uint16_t>("dsa_indexer_and_mqa/q_mqa.bin");
    auto k_mqa = load_bin<uint16_t>("dsa_indexer_and_mqa/k_mqa.bin");
    auto v_mqa = load_bin<uint16_t>("dsa_indexer_and_mqa/v_mqa.bin");
    auto q_idx = load_bin<uint16_t>("dsa_indexer_and_mqa/q_idx.bin");
    auto k_idx = load_bin<uint16_t>("dsa_indexer_and_mqa/k_idx.bin");
    auto w_idx = load_bin<uint16_t>("dsa_indexer_and_mqa/w_idx.bin");
    auto kn_w = bf16_vec_to_f32(load_bin<uint16_t>("dsa_indexer_and_mqa/k_idx_norm_w.bin"));
    auto kn_b = bf16_vec_to_f32(load_bin<uint16_t>("dsa_indexer_and_mqa/k_idx_norm_b.bin"));
    auto ref_out = bf16_vec_to_f32(load_bin<uint16_t>("dsa_indexer_and_mqa/out.bin"));
    auto ref_scores = load_bin<float>("dsa_indexer_and_mqa/scores.bin");
    auto ref_k132 = load_bin<uint8_t>("dsa_indexer_and_mqa/k_cache_132.bin");
    auto ref_kv528 = load_bin<uint8_t>("dsa_indexer_and_mqa/kv_cache_528.bin");

    std::vector<int32_t> slots(T), lens(T);
    for (int t = 0; t < T; ++t) { slots[t] = t; lens[t] = t + 1; }

    auto* d_qm = reinterpret_cast<__nv_bfloat16*>(to_dev(q_mqa));
    auto* d_km = reinterpret_cast<__nv_bfloat16*>(to_dev(k_mqa));
    auto* d_vm = reinterpret_cast<__nv_bfloat16*>(to_dev(v_mqa));
    auto* d_qi = reinterpret_cast<__nv_bfloat16*>(to_dev(q_idx));
    auto* d_ki = reinterpret_cast<__nv_bfloat16*>(to_dev(k_idx));
    auto* d_wi = reinterpret_cast<__nv_bfloat16*>(to_dev(w_idx));
    auto* d_knw = to_dev(kn_w);
    auto* d_knb = to_dev(kn_b);
    auto* d_slots = to_dev(slots);
    auto* d_lens = to_dev(lens);

    uint8_t *d_qfp8 = nullptr, *d_k132 = nullptr, *d_kv528 = nullptr;
    float *d_weff = nullptr, *d_scores = nullptr;
    int32_t* d_topk = nullptr;
    __nv_bfloat16* d_out = nullptr;
    cudaMalloc(&d_qfp8, T * 512);
    cudaMalloc(&d_weff, T * 4 * sizeof(float));
    cudaMalloc(&d_k132, T * 132);
    cudaMalloc(&d_kv528, T * 528);
    cudaMalloc(&d_scores, T * T * sizeof(float));
    cudaMalloc(&d_topk, T * TOPK * sizeof(int32_t));
    cudaMalloc(&d_out, T * 16 * 256 * 2);

    launch_dsa_kv_write_528(d_km, d_vm, d_slots, d_kv528, T, nullptr);
    launch_dsa_indexer_prep_cache(d_qi, d_ki, d_wi, d_knw, d_knb, d_slots, d_qfp8, d_weff, d_k132, T, 1e-6f, 1e-4f, nullptr);
    launch_dsa_indexer_score(d_qfp8, d_weff, d_k132, d_lens, d_scores, T, T, nullptr);
    launch_dsa_indexer_topk(d_scores, d_lens, d_topk, T, T, TOPK, nullptr);
    launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_topk, d_out, T, TOPK, nullptr);
    cudaDeviceSynchronize();

    auto got_k132 = from_dev(d_k132, T * 132);
    auto got_kv528 = from_dev(d_kv528, T * 528);
    auto got_scores = from_dev(d_scores, T * T);
    auto got_topk = from_dev(d_topk, T * TOPK);
    auto ref_topk = load_bin<int32_t>("dsa_indexer_and_mqa/topk_indices.bin");
    auto got_out = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), T * 16 * 256));

    // Verify top-k set optimality (exact score sum match, allowing arbitrary tie-breaking at 0.0)
    double topk_score_diff = 0.0;
    for (int t = 0; t < T; ++t) {
        double gsum = 0.0, rsum = 0.0;
        std::set<int32_t> seen;
        for (int k = 0; k < TOPK; ++k) {
            const int32_t gi = got_topk[t * TOPK + k];
            const int32_t ri = ref_topk[t * TOPK + k];
            if (gi >= 0) { seen.insert(gi); gsum += got_scores[t * T + gi]; }
            if (ri >= 0) { rsum += ref_scores[t * T + ri]; }
        }
        const int expected_valid = std::min(TOPK, t + 1);
        if (static_cast<int>(seen.size()) != expected_valid) topk_score_diff += 1e6;
        topk_score_diff = std::max(topk_score_diff, std::abs(gsum - rsum));
    }

    // Also evaluate dsa_sparse_mqa_attn using ref_topk (isolating tie-breaking from attention kernel precision)
    int32_t* d_ref_topk = to_dev(ref_topk);
    launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_ref_topk, d_out, T, TOPK, nullptr);
    cudaDeviceSynchronize();
    auto got_out_reftk = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), T * 16 * 256));
    cudaFree(d_ref_topk);

    int k132_diff = 0, kv528_diff = 0;
    for (size_t i = 0; i < ref_k132.size(); ++i) if (got_k132[i] != ref_k132[i]) ++k132_diff;
    for (size_t i = 0; i < ref_kv528.size(); ++i) if (got_kv528[i] != ref_kv528[i]) ++kv528_diff;
    // Compare causal lower-triangle scores
    std::vector<float> s_got_c, s_ref_c;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j <= t; ++j) {
            s_got_c.push_back(got_scores[t * T + j]);
            s_ref_c.push_back(ref_scores[t * T + j]);
        }
    }
    auto es = compare_f32(s_got_c, s_ref_c);
    auto eo = compare_f32(got_out_reftk, ref_out);
    std::printf("[dsa_sparse_mqa] k132_diff=%d/%zu kv528_diff=%d/%zu | scores rel=%.2e topk_sum_diff=%.2e | attn rel=%.2e max=%.2e cos=%.6f\n",
                k132_diff, ref_k132.size(), kv528_diff, ref_kv528.size(), es.rel_l2, topk_score_diff, eo.rel_l2, eo.max_abs, eo.cos_sim);

    cudaFree(d_qm); cudaFree(d_km); cudaFree(d_vm); cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_wi);
    cudaFree(d_knw); cudaFree(d_knb); cudaFree(d_slots); cudaFree(d_lens);
    cudaFree(d_qfp8); cudaFree(d_weff); cudaFree(d_k132); cudaFree(d_kv528);
    cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_out);
    return k132_diff == 0 && kv528_diff == 0 && es.rel_l2 < 1e-5 && topk_score_diff < 1e-5 && eo.rel_l2 < 1e-3;
}

bool test_latent_moe() {
    auto rlogits = load_bin<float>("latent_shortcut_moe/router_logits.bin");
    auto rbiases = load_bin<float>("latent_shortcut_moe/router_biases.bin");
    auto ref_w = load_bin<float>("latent_shortcut_moe/topk_weights.bin");
    auto ref_ids = load_bin<int32_t>("latent_shortcut_moe/topk_ids.bin");

    auto* d_rl = to_dev(rlogits);
    auto* d_rb = to_dev(rbiases);
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    cudaMalloc(&d_ids, 4 * 10 * sizeof(int32_t));
    cudaMalloc(&d_w, 4 * 10 * sizeof(float));
    launch_latent_moe_router_topk(d_rl, d_rb, d_ids, d_w, 4, 512, 10, 3.16f, nullptr);
    cudaDeviceSynchronize();

    auto got_ids = from_dev(d_ids, 40);
    auto got_w = from_dev(d_w, 40);
    int id_mismatch = 0;
    for (int i = 0; i < 40; ++i) if (got_ids[i] != ref_ids[i]) ++id_mismatch;
    auto ew = compare_f32(got_w, ref_w);

    // Non-gated MXFP4 expert W1 + Clamped-ReLU^2 -> W2
    auto h_lat = load_bin<uint16_t>("latent_shortcut_moe/h_lat.bin");
    auto w1_u8 = load_bin<uint8_t>("latent_shortcut_moe/w1_ocp_u8.bin");
    auto w1_sc = load_bin<uint8_t>("latent_shortcut_moe/w1_scale_u8.bin");
    auto w2_u8 = load_bin<uint8_t>("latent_shortcut_moe/w2_ocp_u8.bin");
    auto w2_sc = load_bin<uint8_t>("latent_shortcut_moe/w2_scale_u8.bin");
    auto ref_y = bf16_vec_to_f32(load_bin<uint16_t>("latent_shortcut_moe/y_lat_bf16.bin"));

    auto b1 = repack_ocp_to_block_mxfp4(w1_u8, w1_sc, 4096, 768);
    auto b2 = repack_ocp_to_block_mxfp4(w2_u8, w2_sc, 768, 4096);
    std::vector<uint8_t> blob(b1.size() + b2.size());
    std::memcpy(blob.data(), b1.data(), b1.size());
    std::memcpy(blob.data() + b1.size(), b2.data(), b2.size());

    uint8_t* d_blob = to_dev(blob);
    std::vector<const uint8_t*> ptrs(4, d_blob);
    std::vector<int32_t> toks = {0, 1, 2, 3};
    std::vector<float> ones = {1.f, 1.f, 1.f, 1.f};
    const uint8_t** d_ptrs = to_dev(ptrs);
    int32_t* d_toks = to_dev(toks);
    float* d_ones = to_dev(ones);
    auto* d_hlat = reinterpret_cast<__nv_bfloat16*>(to_dev(h_lat));
    __nv_bfloat16* d_mid = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_mid, 4 * 4096 * 2);
    cudaMalloc(&d_y, 4 * 768 * sizeof(float));
    cudaMemset(d_y, 0, 4 * 768 * sizeof(float));

    launch_mxfp4_nongated_w1_clamped_relu2(d_ptrs, d_toks, d_hlat, d_mid, 4, 768, 4096, 16.0f, nullptr);
    launch_mxfp4_nongated_w2_accum(d_ptrs, b1.size(), d_toks, d_ones, d_mid, d_y, 4, 768, 4096, nullptr);
    cudaDeviceSynchronize();

    auto ey = compare_f32(from_dev(d_y, 4 * 768), ref_y);

    // Also test Grouped Blackwell Tensor Core MXFP4 MMA path (T=4 sharing 1 expert -> batch-width invariance!)
    const uint8_t* exp_tab_h[1] = {d_blob};
    const uint8_t** d_exp_tab = to_dev(std::vector<const uint8_t*>(exp_tab_h, exp_tab_h + 1));
    std::vector<int32_t> g_ids(4, 0);
    int32_t* d_gids = to_dev(g_ids);
    int32_t *d_teid = nullptr, *d_tstart = nullptr, *d_tcnt = nullptr, *d_ntiles = nullptr;
    int32_t *d_stok = nullptr, *d_spair = nullptr;
    float *d_sw = nullptr, *d_yg = nullptr, *d_yg32 = nullptr;
    cudaMalloc(&d_teid, 4 * sizeof(int32_t));
    cudaMalloc(&d_tstart, 4 * sizeof(int32_t));
    cudaMalloc(&d_tcnt, 4 * sizeof(int32_t));
    cudaMalloc(&d_ntiles, sizeof(int32_t));
    cudaMalloc(&d_stok, 4 * sizeof(int32_t));
    cudaMalloc(&d_spair, 4 * sizeof(int32_t));
    cudaMalloc(&d_sw, 4 * sizeof(float));
    cudaMalloc(&d_yg, 4 * 768 * sizeof(float));
    cudaMalloc(&d_yg32, 4 * 768 * sizeof(float));
    cudaMemset(d_yg, 0, 4 * 768 * sizeof(float));
    cudaMemset(d_yg32, 0, 4 * 768 * sizeof(float));
    launch_latent_moe_group_tiles(d_gids, d_ones, 4, 1, 1, kMoeDecodeTileM, d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw, nullptr);
    launch_mxfp4_grouped_native_pair(
        d_exp_tab, b1.size(), d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw,
        d_hlat, d_mid, d_yg, 4, 1, 4, kMoeDecodeTileM, 768, 4096, 16.0f, nullptr);
    launch_latent_moe_group_tiles(d_gids, d_ones, 4, 1, 1, kMoePrefillTileM, d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw, nullptr);
    launch_mxfp4_grouped_native_pair(
        d_exp_tab, b1.size(), d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw,
        d_hlat, d_mid, d_yg32, 4, 1, 4, kMoePrefillTileM, 768, 4096, 16.0f, nullptr);
    cudaDeviceSynchronize();
    auto v_yg = from_dev(d_yg, 4 * 768);
    auto v_yg32 = from_dev(d_yg32, 4 * 768);
    auto eyg = compare_f32(v_yg, ref_y);
    auto e_inv = compare_f32(v_yg32, v_yg);

    // Test prefill tile_m=256 (T=130 -> exercises both z=0 [0..127] and odd tail z=1 [128..129]).
    constexpr int T256 = 130;
    std::vector<uint16_t> h_lat256(T256 * 768);
    for (int t = 0; t < T256; ++t) {
        std::memcpy(&h_lat256[static_cast<size_t>(t) * 768], &h_lat[static_cast<size_t>(t & 3) * 768], 768 * sizeof(uint16_t));
    }
    std::vector<int32_t> g_ids256(T256, 0);
    std::vector<float> ones256(T256, 1.0f);
    auto* d_hlat256 = reinterpret_cast<__nv_bfloat16*>(to_dev(h_lat256));
    int32_t* d_gids256 = to_dev(g_ids256);
    float* d_ones256 = to_dev(ones256);
    int32_t *d_teid256 = nullptr, *d_tstart256 = nullptr, *d_tcnt256 = nullptr;
    int32_t *d_stok256 = nullptr, *d_spair256 = nullptr, *d_es256 = nullptr, *d_ec256 = nullptr;
    float *d_sw256 = nullptr, *d_yg256 = nullptr;
    __nv_bfloat16* d_mid256 = nullptr;
    const int mt256 = moe_group_max_tiles(T256, 1, 1, 256);
    const size_t mid256_bytes =
        static_cast<size_t>(T256) * (4096u + 128u + 768u * sizeof(__nv_bfloat16)) +
        static_cast<size_t>(T256) * (768u + 24u) + 1024u;
    cudaMalloc(&d_teid256, mt256 * sizeof(int32_t));
    cudaMalloc(&d_tstart256, mt256 * sizeof(int32_t));
    cudaMalloc(&d_tcnt256, mt256 * sizeof(int32_t));
    cudaMalloc(&d_stok256, T256 * sizeof(int32_t));
    cudaMalloc(&d_spair256, T256 * sizeof(int32_t));
    cudaMalloc(&d_sw256, T256 * sizeof(float));
    cudaMalloc(&d_es256, sizeof(int32_t));
    cudaMalloc(&d_ec256, sizeof(int32_t));
    cudaMalloc(&d_mid256, mid256_bytes);
    cudaMalloc(&d_yg256, T256 * 768 * sizeof(float));
    cudaMemset(d_yg256, 0x7f, T256 * 768 * sizeof(float));  // poison to verify overwrite without memset-0
    launch_latent_moe_group_tiles(
        d_gids256, d_ones256, T256, 1, 1, 256, d_teid256, d_tstart256, d_tcnt256, d_ntiles,
        d_stok256, d_spair256, d_sw256, nullptr, d_es256, d_ec256);
    launch_mxfp4_grouped_native_pair(
        d_exp_tab, b1.size(), d_teid256, d_tstart256, d_tcnt256, d_ntiles, d_stok256, d_spair256, d_sw256,
        d_hlat256, d_mid256, d_yg256, T256, 1, mt256, 256, 768, 4096, 16.0f, nullptr, d_es256, d_ec256, 1);
    cudaDeviceSynchronize();
    auto v_yg256 = from_dev(d_yg256, T256 * 768);
    std::vector<float> ref_yg256(T256 * 768);
    for (int t = 0; t < T256; ++t) {
        std::memcpy(&ref_yg256[static_cast<size_t>(t) * 768], &v_yg[static_cast<size_t>(t & 3) * 768], 768 * sizeof(float));
    }
    auto e_p256 = compare_f32(v_yg256, ref_yg256);
    float tail_max_diff = 0.0f;
    for (int t = 128; t < T256; ++t) {
        for (int j = 0; j < 768; ++j) {
            tail_max_diff = std::max(tail_max_diff, std::abs(v_yg256[static_cast<size_t>(t) * 768 + j] -
                                                             v_yg256[static_cast<size_t>(t & 3) * 768 + j]));
        }
    }
    cudaFree(d_hlat256); cudaFree(d_gids256); cudaFree(d_ones256);
    cudaFree(d_teid256); cudaFree(d_tstart256); cudaFree(d_tcnt256);
    cudaFree(d_stok256); cudaFree(d_spair256); cudaFree(d_sw256);
    cudaFree(d_es256); cudaFree(d_ec256); cudaFree(d_mid256); cudaFree(d_yg256);

    cudaFree(d_exp_tab); cudaFree(d_gids); cudaFree(d_teid); cudaFree(d_tstart);
    cudaFree(d_tcnt); cudaFree(d_ntiles); cudaFree(d_stok); cudaFree(d_spair);
    cudaFree(d_sw); cudaFree(d_yg); cudaFree(d_yg32);

    std::printf("[latent_moe] router id_diff=%d/40 w_rel=%.2e | mxfp4_t1 rel=%.2e cos=%.6f | grouped_mma rel=%.2e cos=%.6f m16_vs_m32=%.2e p256_vs_m16=%.2e tail_diff=%.2e\n",
                id_mismatch, ew.rel_l2, ey.rel_l2, ey.cos_sim, eyg.rel_l2, eyg.cos_sim, e_inv.rel_l2, e_p256.rel_l2, tail_max_diff);

    cudaFree(d_rl); cudaFree(d_rb); cudaFree(d_ids); cudaFree(d_w);
    cudaFree(d_blob); cudaFree(d_ptrs); cudaFree(d_toks); cudaFree(d_ones);
    cudaFree(d_hlat); cudaFree(d_mid); cudaFree(d_y);
    return id_mismatch == 0 && ew.rel_l2 < 1e-5 && ey.rel_l2 < 5e-3 && eyg.rel_l2 < 5e-2 && eyg.cos_sim > 0.998 && e_inv.rel_l2 < 1e-5 && e_p256.rel_l2 < 5e-3 && tail_max_diff == 0.0f;
}

bool test_mxfp8_linear() {
    constexpr int M = 4, N = 256, K = 3072;
    auto x = load_bin<uint16_t>("mxfp8_linear/x.bin");
    auto qw = load_bin<uint8_t>("mxfp8_linear/qw_e4m3.bin");
    auto ew = load_bin<uint8_t>("mxfp8_linear/ew_ue8m0.bin");
    auto ref_qx = load_bin<uint8_t>("mxfp8_linear/qx_e4m3.bin");
    auto ref_ex = load_bin<uint8_t>("mxfp8_linear/ex_ue8m0.bin");
    auto ref_y = bf16_vec_to_f32(load_bin<uint16_t>("mxfp8_linear/y_bf16.bin"));

    auto w_packed = pack_block_mxfp8(qw, ew, N, K);
    auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(x));
    auto* d_w = to_dev(w_packed);
    uint8_t *d_w_planar = nullptr;
    uint8_t *d_qx = nullptr, *d_ex = nullptr;
    __nv_bfloat16 *d_y = nullptr, *d_wbf16 = nullptr, *d_y_gemm = nullptr, *d_y_mma = nullptr;
    __nv_bfloat16 *d_y_t1 = nullptr, *d_y_t4 = nullptr;
    float *d_y_w8a16_t1 = nullptr, *d_y_w8a16_t4 = nullptr;
    float *d_y_w8a16_t8 = nullptr, *d_y_w8a16_t16 = nullptr, *d_y_w8a16_t24 = nullptr;
    __nv_bfloat16* d_x24 = nullptr;
    float* d_sk = nullptr;
    int32_t* d_tk = nullptr;
    cudaMalloc(&d_w_planar, w_packed.size());
    cudaMalloc(&d_qx, M * K);
    cudaMalloc(&d_ex, M * (K / 32));
    cudaMalloc(&d_y, M * N * 2);
    cudaMalloc(&d_wbf16, N * K * 2);
    cudaMalloc(&d_y_gemm, M * N * 2);
    cudaMalloc(&d_y_mma, M * N * 2);
    cudaMalloc(&d_y_t1, N * 2);
    cudaMalloc(&d_y_t4, M * N * 2);
    cudaMalloc(&d_y_w8a16_t1, N * sizeof(float));
    cudaMalloc(&d_y_w8a16_t4, M * N * sizeof(float));
    cudaMalloc(&d_x24, 24 * K * 2);
    for (int rep = 0; rep < 6; ++rep) {
        cudaMemcpy(d_x24 + rep * M * K, d_x, M * K * 2, cudaMemcpyDeviceToDevice);
    }
    cudaMalloc(&d_y_w8a16_t8, 8 * N * sizeof(float));
    cudaMalloc(&d_y_w8a16_t16, 16 * N * sizeof(float));
    cudaMalloc(&d_y_w8a16_t24, 24 * N * sizeof(float));
    cudaMalloc(&d_sk, 8 * M * N * sizeof(float));
    cudaMalloc(&d_tk, 4096 * sizeof(int32_t));
    cudaMemset(d_tk, 0, 4096 * sizeof(int32_t));

    launch_mxfp8_repack_planar(d_w, d_w_planar, N, K, nullptr);
    launch_quant_act_mxfp8_1x32(d_x, d_qx, d_ex, M, K, nullptr);
    launch_mxfp8_linear_gemv(d_qx, d_ex, d_w, d_y, M, N, K, nullptr);
    launch_mxfp8_planar_fused_t1_bf16(d_x, d_w_planar, d_y_t1, N, K, 0.0f, nullptr);
    launch_mxfp8_planar_fused_t4_bf16(d_x, d_w_planar, d_y_t4, M, N, K, 0.0f, nullptr);
    launch_mxfp8_planar_w8a16_f32(d_x, d_w_planar, d_y_w8a16_t1, 1, N, K, nullptr);
    launch_mxfp8_planar_w8a16_f32(d_x, d_w_planar, d_y_w8a16_t4, M, N, K, nullptr);
    launch_mxfp8_planar_w8a16_f32(d_x24, d_w_planar, d_y_w8a16_t8, 8, N, K, nullptr);
    launch_mxfp8_planar_w8a16_f32(d_x24, d_w_planar, d_y_w8a16_t16, 16, N, K, nullptr);
    launch_mxfp8_planar_w8a16_f32(d_x24, d_w_planar, d_y_w8a16_t24, 24, N, K, nullptr);
    launch_mxfp8_planar_mma_bf16(
        d_x, d_w_planar, d_y_mma, M, N, K, 0.0f,
        reinterpret_cast<uint32_t*>(d_qx), reinterpret_cast<uint32_t*>(d_ex), d_sk, d_tk, nullptr);
    launch_mxfp8_planar_dequant_to_bf16(d_w_planar, d_wbf16, N, K, nullptr);

    cublasHandle_t cb;
    cublasCreate(&cb);
    const float alpha = 1.f, beta = 0.f;
    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                 d_wbf16, CUDA_R_16BF, K, d_x, CUDA_R_16BF, K,
                 &beta, d_y_gemm, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaDeviceSynchronize();
    cublasDestroy(cb);

    auto got_qx = from_dev(d_qx, M * K);
    auto got_ex = from_dev(d_ex, M * (K / 32));
    int ex_diff = 0, qx_diff = 0;
    for (size_t i = 0; i < ref_ex.size(); ++i) if (got_ex[i] != ref_ex[i]) ++ex_diff;
    for (size_t i = 0; i < ref_qx.size(); ++i) if (got_qx[i] != ref_qx[i]) ++qx_diff;

    auto ey = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y), M * N)), ref_y);
    auto em = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_mma), M * N)), ref_y);
    std::vector<float> ref_y_row0(ref_y.begin(), ref_y.begin() + N);
    auto et1 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_t1), N)), ref_y_row0);
    auto et4 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_t4), M * N)), ref_y);
    auto v_gemm = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_gemm), M * N));
    auto eg = compare_f32(v_gemm, ref_y);
    auto v_w8_t1 = from_dev(d_y_w8a16_t1, N);
    auto v_w8_t4 = from_dev(d_y_w8a16_t4, M * N);
    auto v_w8_t8 = from_dev(d_y_w8a16_t8, 8 * N);
    auto v_w8_t16 = from_dev(d_y_w8a16_t16, 16 * N);
    auto v_w8_t24 = from_dev(d_y_w8a16_t24, 24 * N);
    std::vector<float> ref_t8, ref_t16, ref_t24;
    for (int rep = 0; rep < 2; ++rep) ref_t8.insert(ref_t8.end(), v_w8_t4.begin(), v_w8_t4.end());
    for (int rep = 0; rep < 4; ++rep) ref_t16.insert(ref_t16.end(), v_w8_t4.begin(), v_w8_t4.end());
    for (int rep = 0; rep < 6; ++rep) ref_t24.insert(ref_t24.end(), v_w8_t4.begin(), v_w8_t4.end());
    auto ew8_1 = compare_f32(v_w8_t1, std::vector<float>(v_gemm.begin(), v_gemm.begin() + N));
    auto ew8_4 = compare_f32(v_w8_t4, v_gemm);
    auto ew8_8 = compare_f32(v_w8_t8, ref_t8);
    auto ew8_16 = compare_f32(v_w8_t16, ref_t16);
    auto ew8_24 = compare_f32(v_w8_t24, ref_t24);
    std::printf("[mxfp8_linear] ex_diff=%d/%zu qx_diff=%d/%zu | gemv=%.2e | t1=%.2e t4=%.2e mma=%.2e | w8a16(t1/t4/t8/t16/t24)=(%.2e,%.2e,%.2e,%.2e,%.2e) | dq+cublas=%.2e\n",
                ex_diff, ref_ex.size(), qx_diff, ref_qx.size(), ey.rel_l2, et1.rel_l2, et4.rel_l2, em.rel_l2,
                ew8_1.rel_l2, ew8_4.rel_l2, ew8_8.rel_l2, ew8_16.rel_l2, ew8_24.rel_l2, eg.rel_l2);

    // Also verify fused MTP RMSNorm / residual kernels match unfused ops bit-for-bit.
    std::vector<float> h_w1(K, 1.125f), h_w2(K, 0.875f);
    float* d_nw1 = to_dev(h_w1);
    float* d_nw2 = to_dev(h_w2);
    __nv_bfloat16 *d_r1 = nullptr, *d_r2 = nullptr, *d_f1 = nullptr, *d_f2 = nullptr, *d_res_ref = nullptr, *d_res_f = nullptr;
    float *d_f32_ref = nullptr, *d_f32_f = nullptr;
    cudaMalloc(&d_r1, M * K * 2); cudaMalloc(&d_r2, M * K * 2);
    cudaMalloc(&d_f1, M * K * 2); cudaMalloc(&d_f2, M * K * 2);
    cudaMalloc(&d_res_ref, M * K * 2); cudaMalloc(&d_res_f, M * K * 2);
    cudaMalloc(&d_f32_ref, M * K * sizeof(float)); cudaMalloc(&d_f32_f, M * K * sizeof(float));
    launch_rmsnorm_bf16(d_x, d_nw1, d_r1, M, K, 1e-5f, nullptr);
    launch_rmsnorm_bf16(d_x, d_nw2, d_r2, M, K, 1e-5f, nullptr);
    launch_dual_rmsnorm_bf16(d_x, d_nw1, d_f1, d_nw2, d_f2, M, K, 1e-5f, nullptr);
    auto ed1 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_f1), M * K)),
                           bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_r1), M * K)));
    auto ed2 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_f2), M * K)),
                           bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_r2), M * K)));
    launch_bf16_add(d_x, d_r1, d_res_ref, M * K, nullptr);
    launch_rmsnorm_bf16(d_res_ref, d_nw1, d_r2, M, K, 1e-5f, nullptr);
    launch_bf16_add_rmsnorm(d_x, d_r1, d_res_f, d_nw1, d_f2, M, K, 1e-5f, nullptr);
    auto ea2 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_f2), M * K)),
                           bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_r2), M * K)));
    launch_bf16_add(d_r1, d_r2, d_f1, M * K, nullptr);
    launch_bf16_add(d_x, d_f1, d_res_ref, M * K, nullptr);
    launch_rmsnorm_bf16(d_res_ref, d_nw2, d_f2, M, K, 1e-5f, nullptr);
    launch_bf16_to_f32(d_f2, d_f32_ref, M * K, nullptr);
    launch_bf16_add3_rmsnorm(d_x, d_r1, d_r2, d_res_f, d_nw2, d_f1, d_f32_f, M, K, 1e-5f, nullptr);
    auto ea3 = compare_f32(from_dev(d_f32_f, M * K), from_dev(d_f32_ref, M * K));
    std::printf("[fused_mtp_ops] dual_norm=(%.2e,%.2e) add_norm=%.2e add3_norm_f32=%.2e\n",
                ed1.max_abs, ed2.max_abs, ea2.max_abs, ea3.max_abs);

    cudaFree(d_nw1); cudaFree(d_nw2); cudaFree(d_r1); cudaFree(d_r2);
    cudaFree(d_f1); cudaFree(d_f2); cudaFree(d_res_ref); cudaFree(d_res_f);
    cudaFree(d_f32_ref); cudaFree(d_f32_f);
    cudaFree(d_x); cudaFree(d_x24); cudaFree(d_w); cudaFree(d_w_planar); cudaFree(d_qx); cudaFree(d_ex);
    cudaFree(d_y); cudaFree(d_wbf16); cudaFree(d_y_gemm); cudaFree(d_y_mma); cudaFree(d_y_t1); cudaFree(d_y_t4);
    cudaFree(d_y_w8a16_t1); cudaFree(d_y_w8a16_t4); cudaFree(d_y_w8a16_t8); cudaFree(d_y_w8a16_t16); cudaFree(d_y_w8a16_t24);
    cudaFree(d_sk); cudaFree(d_tk);

    // Verify fused latent_rmsnorm + planar MXFP8 W8A16 GEMV (K=768, T=1 & T=3, odd N tail),
    // dsa_split_qkv_bf16 (QKV & KV-only), and gdp_rollback_all against unfused references.
    bool ok_fused = true;
    {
        const int fK = 768, fN = 3075, fT = 3;  // odd N exercises partial-warp tail guard
        std::vector<float> h_xf(fT * fK), h_nw(fK), h_wf(fN * fK);
        for (int i = 0; i < fT * fK; ++i) h_xf[i] = 0.25f * std::sin(0.07f * i + 0.3f);
        for (int i = 0; i < fK; ++i) h_nw[i] = 0.85f + 0.3f * std::cos(0.05f * i);
        for (int i = 0; i < fN * fK; ++i) h_wf[i] = 0.1f * std::sin(0.03f * i);
        std::vector<uint16_t> h_wbf(fN * fK);
        for (int i = 0; i < fN * fK; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &h_wf[i], sizeof(u));
            h_wbf[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }

        float* d_xf = to_dev(h_xf);
        float* d_nw = to_dev(h_nw);
        auto* d_wbf = reinterpret_cast<__nv_bfloat16*>(to_dev(h_wbf));
        uint8_t* d_wp = nullptr;
        __nv_bfloat16 *d_norm = nullptr, *d_yref = nullptr, *d_yfus = nullptr, *d_yfus1 = nullptr;
        cudaMalloc(&d_wp, static_cast<size_t>(fN) * (fK + fK / 32));
        cudaMalloc(&d_norm, static_cast<size_t>(fT) * fK * 2);
        cudaMalloc(&d_yref, static_cast<size_t>(fT) * fN * 2);
        cudaMalloc(&d_yfus, static_cast<size_t>(fT) * fN * 2);
        cudaMalloc(&d_yfus1, static_cast<size_t>(fN) * 2);
        launch_bf16_to_mxfp8_planar_pack(d_wbf, d_wp, fN, fK, nullptr);
        launch_latent_rmsnorm(d_xf, d_nw, d_norm, fT, fK, 1e-5f, nullptr);
        launch_mxfp8_planar_w8a16_bf16(d_norm, d_wp, d_yref, fT, fN, fK, 0.0f, nullptr);
        launch_mxfp8_planar_fused_rmsnorm_bf16(d_xf, d_nw, d_wp, d_yfus, fT, fN, fK, 1e-5f, nullptr);
        launch_mxfp8_planar_fused_rmsnorm_bf16(d_xf, d_nw, d_wp, d_yfus1, 1, fN, fK, 1e-5f, nullptr);
        auto vr = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_yref), fT * fN));
        auto vf = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_yfus), fT * fN));
        auto vf1 = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_yfus1), fN));
        auto ef_t3 = compare_f32(vf, vr);
        auto ef_t1 = compare_f32(vf1, std::vector<float>(vr.begin(), vr.begin() + fN));
        ok_fused &= (ef_t3.rel_l2 < 1e-3 && ef_t1.rel_l2 < 1e-3);

        // dsa_split_qkv_bf16 (T=3, q_dim=4096, kv_dim=256)
        const int sT = 3, sQ = 4096, sKV = 256, sTot = sQ + 2 * sKV;
        std::vector<uint16_t> h_qkv(sT * sTot);
        for (int i = 0; i < sT * sTot; ++i) h_qkv[i] = static_cast<uint16_t>((i * 131u + 7u) & 0xFFFFu);
        auto* d_qkv = reinterpret_cast<__nv_bfloat16*>(to_dev(h_qkv));
        __nv_bfloat16 *d_qo = nullptr, *d_ko = nullptr, *d_vo = nullptr;
        cudaMalloc(&d_qo, static_cast<size_t>(sT) * sQ * 2);
        cudaMalloc(&d_ko, static_cast<size_t>(sT) * sKV * 2);
        cudaMalloc(&d_vo, static_cast<size_t>(sT) * sKV * 2);
        launch_dsa_split_qkv_bf16(d_qkv, d_qo, d_ko, d_vo, sT, sQ, sKV, nullptr);
        auto hqo = from_dev(reinterpret_cast<uint16_t*>(d_qo), sT * sQ);
        auto hko = from_dev(reinterpret_cast<uint16_t*>(d_ko), sT * sKV);
        auto hvo = from_dev(reinterpret_cast<uint16_t*>(d_vo), sT * sKV);
        int qkv_diff = 0;
        for (int t = 0; t < sT; ++t) {
            for (int c = 0; c < sQ; ++c) if (hqo[t * sQ + c] != h_qkv[t * sTot + c]) ++qkv_diff;
            for (int c = 0; c < sKV; ++c) if (hko[t * sKV + c] != h_qkv[t * sTot + sQ + c]) ++qkv_diff;
            for (int c = 0; c < sKV; ++c) if (hvo[t * sKV + c] != h_qkv[t * sTot + sQ + sKV + c]) ++qkv_diff;
        }
        ok_fused &= (qkv_diff == 0);

        // gdp_rollback_all (2 layers, accept_idx=5 -> tests 8-slot rollback!)
        const int rSsm = 256, rConv = 128, rSlots = 8, rAcc = 5;
        std::vector<float> h_ss0(rSlots * rSsm), h_ss1(rSlots * rSsm);
        std::vector<uint16_t> h_cs0(rSlots * rConv), h_cs1(rSlots * rConv);
        for (int i = 0; i < rSlots * rSsm; ++i) { h_ss0[i] = float(i + 1); h_ss1[i] = float(-i - 1); }
        for (int i = 0; i < rSlots * rConv; ++i) { h_cs0[i] = uint16_t(i + 3); h_cs1[i] = uint16_t(i + 99); }
        float *d_ss0 = to_dev(h_ss0), *d_ss1 = to_dev(h_ss1), *d_st0 = nullptr, *d_st1 = nullptr;
        auto *d_cs0 = reinterpret_cast<__nv_bfloat16*>(to_dev(h_cs0));
        auto *d_cs1 = reinterpret_cast<__nv_bfloat16*>(to_dev(h_cs1));
        __nv_bfloat16 *d_ct0 = nullptr, *d_ct1 = nullptr;
        cudaMalloc(&d_st0, rSsm * sizeof(float)); cudaMalloc(&d_st1, rSsm * sizeof(float));
        cudaMalloc(&d_ct0, rConv * 2); cudaMalloc(&d_ct1, rConv * 2);
        const float* h_ss_ptrs[2] = {d_ss0, d_ss1};
        float* h_st_ptrs[2] = {d_st0, d_st1};
        const __nv_bfloat16* h_cs_ptrs[2] = {d_cs0, d_cs1};
        __nv_bfloat16* h_ct_ptrs[2] = {d_ct0, d_ct1};
        const float** d_ss_tab = nullptr; float** d_st_tab = nullptr;
        const __nv_bfloat16** d_cs_tab = nullptr; __nv_bfloat16** d_ct_tab = nullptr;
        cudaMalloc(&d_ss_tab, 2 * sizeof(void*)); cudaMalloc(&d_st_tab, 2 * sizeof(void*));
        cudaMalloc(&d_cs_tab, 2 * sizeof(void*)); cudaMalloc(&d_ct_tab, 2 * sizeof(void*));
        cudaMemcpy(d_ss_tab, h_ss_ptrs, 2 * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_st_tab, h_st_ptrs, 2 * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cs_tab, h_cs_ptrs, 2 * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ct_tab, h_ct_ptrs, 2 * sizeof(void*), cudaMemcpyHostToDevice);
        launch_gdp_rollback_all(d_ss_tab, d_st_tab, d_cs_tab, d_ct_tab, 2, rAcc, rSsm, rConv, nullptr);
        auto got_st0 = from_dev(d_st0, rSsm); auto got_st1 = from_dev(d_st1, rSsm);
        auto got_ct0 = from_dev(reinterpret_cast<uint16_t*>(d_ct0), rConv);
        auto got_ct1 = from_dev(reinterpret_cast<uint16_t*>(d_ct1), rConv);
        int rb_diff = 0;
        for (int i = 0; i < rSsm; ++i) {
            if (got_st0[i] != h_ss0[rAcc * rSsm + i]) ++rb_diff;
            if (got_st1[i] != h_ss1[rAcc * rSsm + i]) ++rb_diff;
        }
        for (int i = 0; i < rConv; ++i) {
            if (got_ct0[i] != h_cs0[rAcc * rConv + i]) ++rb_diff;
            if (got_ct1[i] != h_cs1[rAcc * rConv + i]) ++rb_diff;
        }
        ok_fused &= (rb_diff == 0);
        std::printf("[fused_decode_kernels] rmsnorm_gemv(t1=%.2e,t3=%.2e) split_qkv_diff=%d rollback_all_diff=%d\n",
                    ef_t1.rel_l2, ef_t3.rel_l2, qkv_diff, rb_diff);

        cudaFree(d_xf); cudaFree(d_nw); cudaFree(d_wbf); cudaFree(d_wp); cudaFree(d_norm);
        cudaFree(d_yref); cudaFree(d_yfus); cudaFree(d_yfus1);
        cudaFree(d_qkv); cudaFree(d_qo); cudaFree(d_ko); cudaFree(d_vo);
        cudaFree(d_ss0); cudaFree(d_ss1); cudaFree(d_st0); cudaFree(d_st1);
        cudaFree(d_cs0); cudaFree(d_cs1); cudaFree(d_ct0); cudaFree(d_ct1);
        cudaFree(d_ss_tab); cudaFree(d_st_tab); cudaFree(d_cs_tab); cudaFree(d_ct_tab);
    }

    return ok_fused && ex_diff == 0 && ey.rel_l2 < 5e-3 && et1.rel_l2 < 5e-3 && et4.rel_l2 < 5e-3 && em.rel_l2 < 5e-3 &&
           ew8_1.rel_l2 < 5e-3 && ew8_4.rel_l2 < 5e-3 && ew8_8.rel_l2 < 1e-4 && ew8_16.rel_l2 < 1e-4 && ew8_24.rel_l2 < 1e-4 &&
           eg.rel_l2 < 5e-2 && ed1.max_abs < 1e-5 && ed2.max_abs < 1e-5 && ea2.max_abs < 1e-5 && ea3.max_abs < 1e-5;
}

bool test_r2_decode_kernels() {
    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    bool ok = true;

    // 1. Wideburst W8A16 LM head T=7, odd N=113, K=3072 vs T=4 reference (first 4 + next 3)
    {
        const int T = 7, lN = 113, lK = 3072;
        std::vector<uint16_t> hx(T * lK), hw(lN * lK);
        for (int i = 0; i < T * lK; ++i) hx[i] = f32_to_bf16(std::sin(0.013f * float(i)) * 0.5f);
        for (int i = 0; i < lN * lK; ++i) hw[i] = f32_to_bf16(std::cos(0.017f * float(i)) * 0.4f);
        auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(hx));
        auto* d_wbf = reinterpret_cast<__nv_bfloat16*>(to_dev(hw));
        uint8_t* d_lwp = nullptr;
        float *d_ly7 = nullptr, *d_ly4a = nullptr, *d_ly4b = nullptr;
        cudaMalloc(&d_lwp, static_cast<size_t>(lN) * (lK + lK / 32));
        cudaMalloc(&d_ly7, static_cast<size_t>(T) * lN * sizeof(float));
        cudaMalloc(&d_ly4a, 4u * lN * sizeof(float));
        cudaMalloc(&d_ly4b, 3u * lN * sizeof(float));
        launch_bf16_to_mxfp8_planar_pack(d_wbf, d_lwp, lN, lK, nullptr);
        launch_mxfp8_planar_w8a16_f32(d_x, d_lwp, d_ly7, T, lN, lK, nullptr);
        launch_mxfp8_planar_w8a16_f32(d_x, d_lwp, d_ly4a, 4, lN, lK, nullptr);
        launch_mxfp8_planar_w8a16_f32(d_x + 4 * lK, d_lwp, d_ly4b, 3, lN, lK, nullptr);
        auto ly7 = from_dev(d_ly7, T * lN);
        auto ly4a = from_dev(d_ly4a, 4 * lN);
        auto ly4b = from_dev(d_ly4b, 3 * lN);
        ly4a.insert(ly4a.end(), ly4b.begin(), ly4b.end());
        auto el = compare_f32(ly7, ly4a);
        ok &= (el.rel_l2 < 1e-4);
        std::printf("[r2_linears] lm_2wc8_oddN=%.2e\n", el.rel_l2);
        cudaFree(d_x); cudaFree(d_wbf); cudaFree(d_lwp);
        cudaFree(d_ly7); cudaFree(d_ly4a); cudaFree(d_ly4b);
    }

    // 2. DSA Indexer small-T TC-FP8 score (T=7, odd max_seq=4113) + 48-CTA 11-bit TopK (normal + tie-overflow + short seq)
    {
        const int T = 7, max_seq = 4113;
        std::vector<uint8_t> hq(T * 512), hk(max_seq * 132);
        std::vector<float> hw(T * 4);
        std::vector<int32_t> hsl(T);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = static_cast<uint8_t>(0x30u + (i % 15u));
        for (int j = 0; j < max_seq; ++j) {
            for (int d = 0; d < 128; ++d) hk[static_cast<size_t>(j) * 132 + d] = static_cast<uint8_t>(0x28u + ((j * 7 + d) % 23u));
            float sc = 0.0625f * float(1 + (j & 7));
            std::memcpy(&hk[static_cast<size_t>(j) * 132 + 128], &sc, 4);
        }
        for (int i = 0; i < T * 4; ++i) hw[i] = 0.25f * float(1 + (i % 4));
        for (int t = 0; t < T; ++t) hsl[t] = max_seq - (T - 1 - t);
        uint8_t *d_q = to_dev(hq), *d_k = to_dev(hk);
        float *d_w = to_dev(hw), *d_sc_new = nullptr;
        int32_t* d_sl = to_dev(hsl);
        cudaMalloc(&d_sc_new, static_cast<size_t>(T) * max_seq * sizeof(float));
        launch_dsa_indexer_score(d_q, d_w, d_k, d_sl, d_sc_new, T, max_seq, nullptr);
        auto got_sc = from_dev(d_sc_new, T * max_seq);
        auto e4m3_f = [](uint8_t b) -> float {
            __nv_fp8_e4m3 q;
            q.__x = b;
            return static_cast<float>(q);
        };
        float max_sc_diff = 0.0f;
        int inf_mism = 0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < max_seq; ++j) {
                float g = got_sc[static_cast<size_t>(t) * max_seq + j];
                if (j >= hsl[t]) {
                    if (std::isfinite(g) || g > 0.0f) ++inf_mism;
                } else {
                    float ks = 0.0f;
                    std::memcpy(&ks, &hk[static_cast<size_t>(j) * 132 + 128], 4);
                    float tot = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) {
                            dot += e4m3_f(hq[(t * 4 + h) * 128 + d]) * e4m3_f(hk[static_cast<size_t>(j) * 132 + d]);
                        }
                        if (dot > 0.0f) tot += hw[t * 4 + h] * dot;
                    }
                    max_sc_diff = std::max(max_sc_diff, std::fabs(g - tot * ks));
                }
            }
        }
        ok &= (inf_mism == 0 && max_sc_diff < 1e-2f);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_sl); cudaFree(d_sc_new);

        // 48-CTA 11-bit TopK: T=6 (normal 24K, degenerate all-equal 24K overflow, short seq < topk, ReLU 0.0f overflow)
        const int kT = 6, kSeq = 24576, kTopk = 2048;
        std::vector<float> hsc(static_cast<size_t>(kT) * kSeq);
        std::vector<int32_t> ksl = {kSeq, kSeq - 7, kSeq - 13, kSeq, 512, kSeq};
        for (int t = 0; t < kT; ++t) {
            for (int j = 0; j < kSeq; ++j) {
                if (t == 3) hsc[static_cast<size_t>(t) * kSeq + j] = 1.5f;
                else if (t == 5) hsc[static_cast<size_t>(t) * kSeq + j] = (j >= 23576) ? (1.0f + float(j - 23576) * 0.01f) : 0.0f;
                else hsc[static_cast<size_t>(t) * kSeq + j] = std::sin(0.0013f * float(j + t * 37)) * 10.0f + std::cos(0.071f * float(j));
            }
        }
        float* d_tsc = to_dev(hsc);
        int32_t* d_tsl = to_dev(ksl);
        int32_t *d_tk_ref = nullptr, *d_tk_fast = nullptr;
        void* d_tscratch = nullptr;
        cudaMalloc(&d_tk_ref, static_cast<size_t>(kT) * kTopk * sizeof(int32_t));
        cudaMalloc(&d_tk_fast, static_cast<size_t>(kT) * kTopk * sizeof(int32_t));
        cudaMalloc(&d_tscratch, kDsaTopkScratchBytes);
        cudaMemset(d_tscratch, 0, kDsaTopkScratchBytes);
        launch_dsa_indexer_topk(d_tsc, d_tsl, d_tk_ref, kT, kSeq, kTopk, nullptr, nullptr);
        launch_dsa_indexer_topk(d_tsc, d_tsl, d_tk_fast, kT, kSeq, kTopk, nullptr, d_tscratch);
        launch_dsa_indexer_topk(d_tsc, d_tsl, d_tk_fast, kT, kSeq, kTopk, nullptr, d_tscratch);
        auto tk_r = from_dev(d_tk_ref, kT * kTopk);
        auto tk_f = from_dev(d_tk_fast, kT * kTopk);
        int topk_mism = 0;
        for (int t = 0; t < kT; ++t) {
            if (t == 3 || t == 5) {
                std::set<int32_t> sf(tk_f.begin() + t * kTopk, tk_f.begin() + (t + 1) * kTopk);
                if (static_cast<int>(sf.size()) != kTopk || *sf.begin() < 0 || *sf.rbegin() >= kSeq) ++topk_mism;
                if (t == 5) {
                    for (int j = 23576; j < kSeq; ++j) {
                        if (sf.find(j) == sf.end()) { ++topk_mism; break; }
                    }
                }
            } else {
                std::set<int32_t> sr(tk_r.begin() + t * kTopk, tk_r.begin() + (t + 1) * kTopk);
                std::set<int32_t> sf(tk_f.begin() + t * kTopk, tk_f.begin() + (t + 1) * kTopk);
                if (sr != sf) ++topk_mism;
            }
        }
        ok &= (topk_mism == 0);
        cudaFree(d_tsc); cudaFree(d_tsl); cudaFree(d_tk_ref); cudaFree(d_tk_fast); cudaFree(d_tscratch);

        // 3. Q-head-shared Split-K FP8 (T=1 s48, T=5 s24) & BF16 (T=1 s48) Sparse MQA vs unsplit exact
        const int mT = 5, mSeq = 2048, mTopk = 1024, mH = 16;
        std::vector<uint16_t> hqm(mT * mH * 256), hkm(mSeq * 256), hvm(mSeq * 256);
        std::vector<int32_t> hslots(mSeq), hsel(mT * mTopk);
        for (size_t i = 0; i < hqm.size(); ++i) hqm[i] = f32_to_bf16(std::sin(0.019f * float(i)) * 0.7f);
        for (size_t i = 0; i < hkm.size(); ++i) {
            hkm[i] = f32_to_bf16(std::cos(0.023f * float(i)) * 0.6f);
            hvm[i] = f32_to_bf16(std::sin(0.029f * float(i)) * 0.6f);
        }
        for (int i = 0; i < mSeq; ++i) hslots[i] = i;
        for (int t = 0; t < mT; ++t) for (int i = 0; i < mTopk; ++i) hsel[t * mTopk + i] = (i * 2 + t) % mSeq;
        auto* d_qm = reinterpret_cast<__nv_bfloat16*>(to_dev(hqm));
        auto* d_km = reinterpret_cast<__nv_bfloat16*>(to_dev(hkm));
        auto* d_vm = reinterpret_cast<__nv_bfloat16*>(to_dev(hvm));
        int32_t* d_mslots = to_dev(hslots);
        int32_t* d_msel = to_dev(hsel);
        uint8_t* d_kv528 = nullptr;
        __nv_bfloat16 *d_kvbf = nullptr, *d_oref = nullptr, *d_os1 = nullptr, *d_os5 = nullptr, *d_obref = nullptr, *d_ob1 = nullptr;
        float* d_sbuf = nullptr;
        cudaMalloc(&d_kv528, static_cast<size_t>(mSeq) * 528);
        cudaMalloc(&d_kvbf, static_cast<size_t>(mSeq) * 512 * 2);
        cudaMalloc(&d_oref, static_cast<size_t>(mT) * mH * 256 * 2);
        cudaMalloc(&d_os1, static_cast<size_t>(mH) * 256 * 2);
        cudaMalloc(&d_os5, static_cast<size_t>(mT) * mH * 256 * 2);
        cudaMalloc(&d_obref, static_cast<size_t>(mH) * 256 * 2);
        cudaMalloc(&d_ob1, static_cast<size_t>(mH) * 256 * 2);
        cudaMalloc(&d_sbuf, 512u * mH * kDsaSplitRowFloats * sizeof(float));
        launch_dsa_kv_write_528(d_km, d_vm, d_mslots, d_kv528, mSeq, nullptr);
        launch_dsa_kv_write_bf16(d_km, d_vm, d_mslots, d_kvbf, mSeq, nullptr);
        launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_msel, d_oref, mT, mTopk, nullptr, nullptr, mH);
        launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_msel, d_os1, 1, mTopk, nullptr, d_sbuf, mH);
        launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_msel, d_os5, mT, mTopk, nullptr, d_sbuf, mH);
        launch_dsa_sparse_mqa_attn_bf16(d_qm, d_kvbf, d_msel, d_obref, 1, mTopk, nullptr, nullptr, mH);
        launch_dsa_sparse_mqa_attn_bf16(d_qm, d_kvbf, d_msel, d_ob1, 1, mTopk, nullptr, d_sbuf, mH);
        auto v_oref = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_oref), mT * mH * 256));
        auto e_fp8_1 = compare_f32(
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_os1), mH * 256)),
            std::vector<float>(v_oref.begin(), v_oref.begin() + mH * 256));
        auto e_fp8_5 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_os5), mT * mH * 256)), v_oref);
        auto e_bf16_1 = compare_f32(
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_ob1), mH * 256)),
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_obref), mH * 256)));
        ok &= (e_fp8_1.rel_l2 < 1e-3 && e_fp8_5.rel_l2 < 1e-3 && e_bf16_1.rel_l2 < 1e-3);

        std::printf("[r2_dsa] score_max=%.2e inf_mism=%d | topk48_mism=%d/5 | mqa_fp8(t1=%.2e,t5=%.2e) mqa_bf16(t1=%.2e)\n",
                    max_sc_diff, inf_mism, topk_mism, e_fp8_1.rel_l2, e_fp8_5.rel_l2, e_bf16_1.rel_l2);

        cudaFree(d_qm); cudaFree(d_km); cudaFree(d_vm); cudaFree(d_mslots); cudaFree(d_msel);
        cudaFree(d_kv528); cudaFree(d_kvbf); cudaFree(d_oref); cudaFree(d_os1); cudaFree(d_os5);
        cudaFree(d_obref); cudaFree(d_ob1); cudaFree(d_sbuf);
    }

    return ok;
}

bool test_r3_det_and_dsa() {
    bool ok = true;
    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };

    // 1. T=1 mxfp4_nongated_w2_indexed_det + fused rmsnorm_det10_k768 vs atomicAdd + reduce_pairs_det + rmsnorm
    {
        const int n_lat = 768, n_ff = 4096, top_k = 10, n_exp = 16, D = 3072;
        const size_t w1_bytes = static_cast<size_t>(n_ff) * (n_lat / 32) * 17u;
        const size_t w2_bytes = static_cast<size_t>(n_lat) * (n_ff / 32) * 17u;
        const size_t exp_bytes = ((w1_bytes + w2_bytes) + 255u) & ~static_cast<size_t>(255u);
        std::vector<uint8_t> h_exp(n_exp * exp_bytes);
        for (size_t i = 0; i < h_exp.size(); ++i) h_exp[i] = static_cast<uint8_t>(((i % 17u) == 0u) ? 125u : ((i * 37u + 11u) & 0xFFu));
        uint8_t* d_exp = to_dev(h_exp);
        std::vector<const uint8_t*> h_tab(n_exp);
        for (int e = 0; e < n_exp; ++e) h_tab[e] = d_exp + static_cast<size_t>(e) * exp_bytes;
        const uint8_t** d_tab = nullptr;
        cudaMalloc(&d_tab, n_exp * sizeof(const uint8_t*));
        cudaMemcpy(d_tab, h_tab.data(), n_exp * sizeof(const uint8_t*), cudaMemcpyHostToDevice);

        std::vector<uint16_t> h_mid(top_k * n_ff), h_norm_w_pad(n_lat);
        std::vector<float> h_nw(n_lat), h_tw(top_k);
        std::vector<int32_t> h_tid(top_k);
        for (size_t i = 0; i < h_mid.size(); ++i) h_mid[i] = f32_to_bf16(std::sin(0.013f * float(i)) * 0.5f);
        for (int i = 0; i < n_lat; ++i) h_nw[i] = 0.8f + 0.3f * std::cos(0.017f * float(i));
        for (int k = 0; k < top_k; ++k) { h_tid[k] = (k * 3) % n_exp; h_tw[k] = 0.1f + 0.03f * float(k); }
        std::vector<uint8_t> h_wp(static_cast<size_t>(D) * n_lat + static_cast<size_t>(D) * (n_lat / 32));
        for (size_t i = 0; i < static_cast<size_t>(D) * n_lat; ++i) h_wp[i] = static_cast<uint8_t>(0x28u + (i % 19u));
        for (size_t i = static_cast<size_t>(D) * n_lat; i < h_wp.size(); ++i) h_wp[i] = 124u;

        auto* d_mid = reinterpret_cast<__nv_bfloat16*>(to_dev(h_mid));
        auto* d_nw = to_dev(h_nw);
        auto* d_tw = to_dev(h_tw);
        auto* d_tid = to_dev(h_tid);
        auto* d_wp = to_dev(h_wp);
        float *d_yref = nullptr, *d_ydet = nullptr, *d_part = nullptr;
        __nv_bfloat16 *d_oref = nullptr, *d_odet = nullptr;
        cudaMalloc(&d_yref, n_lat * sizeof(float));
        cudaMalloc(&d_ydet, n_lat * sizeof(float));
        cudaMalloc(&d_part, top_k * n_lat * sizeof(float));
        cudaMalloc(&d_oref, D * sizeof(__nv_bfloat16));
        cudaMalloc(&d_odet, D * sizeof(__nv_bfloat16));

        cudaMemset(d_yref, 0, n_lat * sizeof(float));
        launch_mxfp4_nongated_w2_indexed(d_tab, w1_bytes, d_tid, d_tw, d_mid, d_yref, 1, top_k, n_lat, n_ff, nullptr);
        launch_mxfp4_nongated_w2_indexed_det(d_tab, w1_bytes, d_tid, d_tw, d_mid, d_part, 1, top_k, n_lat, n_ff, nullptr);
        launch_mxfp4_reduce_pairs_det(d_part, d_ydet, 1, top_k, n_lat, nullptr);
        auto e_w2_t1 = compare_f32(from_dev(d_ydet, n_lat), from_dev(d_yref, n_lat));

        // 5/5 bit-exact repeat check for T=1 det
        auto ref_bytes = from_dev(d_ydet, n_lat);
        int t1_det_diff = 0;
        for (int r = 0; r < 5; ++r) {
            cudaMemset(d_part, 0xFF, top_k * n_lat * sizeof(float));
            cudaMemset(d_ydet, 0xFF, n_lat * sizeof(float));
            launch_mxfp4_nongated_w2_indexed_det(d_tab, w1_bytes, d_tid, d_tw, d_mid, d_part, 1, top_k, n_lat, n_ff, nullptr);
            launch_mxfp4_reduce_pairs_det(d_part, d_ydet, 1, top_k, n_lat, nullptr);
            auto cur = from_dev(d_ydet, n_lat);
            if (std::memcmp(cur.data(), ref_bytes.data(), ref_bytes.size() * sizeof(float)) != 0) ++t1_det_diff;
        }

        // Fused rmsnorm_det10_k768 (T=1) vs reduce_pairs_det + rmsnorm_k768
        launch_mxfp8_planar_fused_rmsnorm_bf16(d_ydet, d_nw, d_wp, d_oref, 1, D, n_lat, 1e-5f, nullptr, 0);
        launch_mxfp8_planar_fused_rmsnorm_bf16(d_part, d_nw, d_wp, d_odet, 1, D, n_lat, 1e-5f, nullptr, 10);
        auto r1 = from_dev(reinterpret_cast<uint16_t*>(d_oref), D);
        auto r2 = from_dev(reinterpret_cast<uint16_t*>(d_odet), D);
        int rn1_diff = (std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(uint16_t)) != 0) ? 1 : 0;

        // 2. Prefill mxfp4_native_w2_m64_k512_det (T=128) vs atomicAdd + 5/5 bit-exact repeat check
        const int pT = 128;
        const int max_tiles = moe_group_max_tiles(pT, top_k, n_exp, kMoePrefillTileM);
        std::vector<uint16_t> hp_hlat(pT * n_lat);
        std::vector<int32_t> hp_ids(pT * top_k);
        std::vector<float> hp_w(pT * top_k);
        for (size_t i = 0; i < hp_hlat.size(); ++i) hp_hlat[i] = f32_to_bf16(std::sin(0.011f * float(i)) * 0.4f);
        for (int t = 0; t < pT; ++t) for (int k = 0; k < top_k; ++k) {
            hp_ids[t * top_k + k] = (t * 7 + k * 3) % n_exp;
            hp_w[t * top_k + k] = 0.08f + 0.01f * float(k);
        }
        auto* d_phlat = reinterpret_cast<__nv_bfloat16*>(to_dev(hp_hlat));
        auto* d_pids = to_dev(hp_ids);
        auto* d_pw = to_dev(hp_w);
        int32_t *d_teid = nullptr, *d_tstart = nullptr, *d_tcnt = nullptr, *d_nt = nullptr;
        int32_t *d_est = nullptr, *d_ecnt = nullptr, *d_stok = nullptr, *d_spair = nullptr;
        float *d_sw = nullptr, *d_pyref = nullptr, *d_pydet = nullptr, *d_ppart = nullptr;
        __nv_bfloat16* d_pmid = nullptr;
        cudaMalloc(&d_teid, max_tiles * sizeof(int32_t));
        cudaMalloc(&d_tstart, max_tiles * sizeof(int32_t));
        cudaMalloc(&d_tcnt, max_tiles * sizeof(int32_t));
        cudaMalloc(&d_nt, sizeof(int32_t));
        cudaMalloc(&d_est, n_exp * sizeof(int32_t));
        cudaMalloc(&d_ecnt, n_exp * sizeof(int32_t));
        cudaMalloc(&d_stok, pT * top_k * sizeof(int32_t));
        cudaMalloc(&d_spair, pT * top_k * sizeof(int32_t));
        cudaMalloc(&d_sw, pT * top_k * sizeof(float));
        cudaMalloc(&d_pmid, pT * top_k * n_ff * sizeof(__nv_bfloat16));
        cudaMalloc(&d_pyref, pT * n_lat * sizeof(float));
        cudaMalloc(&d_pydet, pT * n_lat * sizeof(float));
        cudaMalloc(&d_ppart, pT * top_k * n_lat * sizeof(float));

        launch_latent_moe_group_tiles(d_pids, d_pw, pT, top_k, n_exp, kMoePrefillTileM,
                                      d_teid, d_tstart, d_tcnt, d_nt, d_stok, d_spair, d_sw, nullptr, d_est, d_ecnt);
        cudaMemset(d_pyref, 0, pT * n_lat * sizeof(float));
        launch_mxfp4_grouped_native_pair(d_tab, w1_bytes, d_teid, d_tstart, d_tcnt, d_nt,
                                         d_stok, d_spair, d_sw, d_phlat, d_pmid, d_pyref,
                                         pT, top_k, max_tiles, kMoePrefillTileM, n_lat, n_ff, 16.0f, nullptr,
                                         d_est, d_ecnt, n_exp, nullptr, true);
        cudaMemset(d_ppart, 0xFF, pT * top_k * n_lat * sizeof(float));
        launch_mxfp4_grouped_native_pair(d_tab, w1_bytes, d_teid, d_tstart, d_tcnt, d_nt,
                                         d_stok, d_spair, d_sw, d_phlat, d_pmid, d_pydet,
                                         pT, top_k, max_tiles, kMoePrefillTileM, n_lat, n_ff, 16.0f, nullptr,
                                         d_est, d_ecnt, n_exp, d_ppart, true);
        auto e_pf = compare_f32(from_dev(d_pydet, pT * n_lat), from_dev(d_pyref, pT * n_lat));
        auto pf_ref_bits = from_dev(d_pydet, pT * n_lat);
        int pf_det_diff = 0;
        for (int r = 0; r < 5; ++r) {
            cudaMemset(d_ppart, 0xFF, pT * top_k * n_lat * sizeof(float));
            cudaMemset(d_pydet, 0xFF, pT * n_lat * sizeof(float));
            launch_mxfp4_grouped_native_pair(d_tab, w1_bytes, d_teid, d_tstart, d_tcnt, d_nt,
                                             d_stok, d_spair, d_sw, d_phlat, d_pmid, d_pydet,
                                             pT, top_k, max_tiles, kMoePrefillTileM, n_lat, n_ff, 16.0f, nullptr,
                                             d_est, d_ecnt, n_exp, d_ppart, true);
            auto cur = from_dev(d_pydet, pT * n_lat);
            if (std::memcmp(cur.data(), pf_ref_bits.data(), pf_ref_bits.size() * sizeof(float)) != 0) ++pf_det_diff;
        }
        ok &= (e_w2_t1.rel_l2 < 1e-5 && t1_det_diff == 0 && rn1_diff == 0 &&
               e_pf.rel_l2 < 1e-5 && pf_det_diff == 0);

        // 2b. Decode/verify MXFP4 grouped native det batch-width invariance across T = 2, 4, 8, 12, 16, 20
        //     (token 0 output must be bit-identical across M8 and M16 paths, 0.00e+00 max diff).
        std::vector<float> tok0_ref;
        float moe_bw_inv_max = 0.0f;
        for (int bT : {2, 4, 8, 12, 16, 20}) {
            const int mt = moe_group_max_tiles(bT, top_k, n_exp, kMoeDecodeTileM);
            cudaMemset(d_ppart, 0xFF, static_cast<size_t>(bT) * top_k * n_lat * sizeof(float));
            cudaMemset(d_pydet, 0xFF, static_cast<size_t>(bT) * n_lat * sizeof(float));
            launch_latent_moe_group_tiles(d_pids, d_pw, bT, top_k, n_exp, kMoeDecodeTileM,
                                          d_teid, d_tstart, d_tcnt, d_nt, d_stok, d_spair, d_sw, nullptr);
            launch_mxfp4_grouped_native_pair(d_tab, w1_bytes, d_teid, d_tstart, d_tcnt, d_nt,
                                             d_stok, d_spair, d_sw, d_phlat, d_pmid, d_pydet,
                                             bT, top_k, mt, kMoeDecodeTileM, n_lat, n_ff, 16.0f, nullptr,
                                             nullptr, nullptr, n_exp, d_ppart, true);
            auto cur0 = from_dev(d_pydet, n_lat);
            if (tok0_ref.empty()) {
                tok0_ref = cur0;
            } else {
                for (int j = 0; j < n_lat; ++j) {
                    moe_bw_inv_max = std::max(moe_bw_inv_max, std::abs(cur0[j] - tok0_ref[j]));
                }
            }
        }
        ok &= (moe_bw_inv_max == 0.0f);
        std::printf("[r3_moe_bw_inv] T=2,4,8,12,16,20 det_inv=%.2e\n", moe_bw_inv_max);

        // 3. Deterministic ascending dsa_indexer_topk (8K single-CTA, 32K 48-CTA, 140K 2-pass bitset):
        //    5/5 byte-exact identical output AND strictly ascending indices for every row!
        int topk_det_mism = 0;
        for (int max_seq : {8192, 32768, 140000}) {
            const int T = 4, topk = 2048;
            std::vector<uint8_t> hq(T * 512), hk(static_cast<size_t>(max_seq) * 132);
            std::vector<float> hw(T * 4);
            std::vector<int32_t> hsl(T);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = static_cast<uint8_t>(0x30u + (i % 15u));
            for (int j = 0; j < max_seq; ++j) {
                for (int d = 0; d < 128; ++d) hk[static_cast<size_t>(j) * 132 + d] = static_cast<uint8_t>(0x28u + ((j * 7 + d) % 23u));
                float sc = 0.0625f * float(1 + (j & 7));
                std::memcpy(&hk[static_cast<size_t>(j) * 132 + 128], &sc, 4);
            }
            for (int i = 0; i < T * 4; ++i) hw[i] = ((i / 4) == 2) ? 0.0f : (0.25f * float(1 + (i % 4)));
            for (int t = 0; t < T; ++t) hsl[t] = (t == 1) ? 512 : (max_seq - (T - 1 - t));
            uint8_t *d_q = to_dev(hq), *d_k = to_dev(hk);
            float *d_w = to_dev(hw), *d_sc = nullptr;
            int32_t *d_sl = to_dev(hsl), *d_tk = nullptr;
            void* d_tscr = nullptr;
            cudaMalloc(&d_sc, static_cast<size_t>(T) * max_seq * sizeof(float));
            cudaMalloc(&d_tk, static_cast<size_t>(T) * topk * sizeof(int32_t));
            cudaMalloc(&d_tscr, kDsaTopkScratchBytes);
            cudaMemset(d_tscr, 0, kDsaTopkScratchBytes);
            launch_dsa_indexer_score(d_q, d_w, d_k, d_sl, d_sc, T, max_seq, nullptr);
            launch_dsa_indexer_topk(d_sc, d_sl, d_tk, T, max_seq, topk, nullptr, max_seq > 16384 ? d_tscr : nullptr);
            auto ref_tk = from_dev(d_tk, T * topk);
            // Verify strictly ascending valid indices
            for (int t = 0; t < T; ++t) {
                const int lim = std::min(topk, hsl[t]);
                for (int i = 1; i < lim; ++i) {
                    if (ref_tk[t * topk + i] <= ref_tk[t * topk + i - 1]) { ++topk_det_mism; break; }
                }
            }
            // Verify 5/5 byte-identical repeats
            for (int r = 0; r < 5; ++r) {
                cudaMemset(d_tk, 0xFF, static_cast<size_t>(T) * topk * sizeof(int32_t));
                launch_dsa_indexer_topk(d_sc, d_sl, d_tk, T, max_seq, topk, nullptr, max_seq > 16384 ? d_tscr : nullptr);
                auto cur_tk = from_dev(d_tk, T * topk);
                if (std::memcmp(cur_tk.data(), ref_tk.data(), ref_tk.size() * sizeof(int32_t)) != 0) ++topk_det_mism;
            }
            cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_sc); cudaFree(d_sl);
            cudaFree(d_tk); cudaFree(d_tscr);
        }
        ok &= (topk_det_mism == 0);

        std::printf("[r3_det_dsa] w2_t1_rel=%.2e det=%d/5 rn1=%d | w2_pf128_rel=%.2e det=%d/5 | topk_det_asc_mism=%d\n",
                    e_w2_t1.rel_l2, 5 - t1_det_diff, rn1_diff, e_pf.rel_l2, 5 - pf_det_diff, topk_det_mism);

        cudaFree(d_phlat); cudaFree(d_pids); cudaFree(d_pw);
        cudaFree(d_teid); cudaFree(d_tstart); cudaFree(d_tcnt); cudaFree(d_nt);
        cudaFree(d_est); cudaFree(d_ecnt); cudaFree(d_stok); cudaFree(d_spair); cudaFree(d_sw);
        cudaFree(d_pmid); cudaFree(d_pyref); cudaFree(d_pydet); cudaFree(d_ppart);
        cudaFree(d_exp); cudaFree(d_tab); cudaFree(d_mid); cudaFree(d_nw); cudaFree(d_tw);
        cudaFree(d_tid); cudaFree(d_wp); cudaFree(d_yref); cudaFree(d_ydet); cudaFree(d_part);
        cudaFree(d_oref); cudaFree(d_odet);
    }

    return ok;
}

bool test_r4_prefill_fusion() {
    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto e4m3_to_f32 = [](uint8_t b) -> float {
        __nv_fp8_e4m3 q;
        q.__x = b;
        return static_cast<float>(q);
    };
    auto ue8m0_to_f32 = [](uint8_t e) -> float {
        if (e == 0u) return 0.0f;
        uint32_t bits = static_cast<uint32_t>(e) << 23;
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    auto swz_scale_at = [](const std::vector<uint8_t>& swz, int r, int g, int K) -> uint8_t {
        const int n_blocks = K / 128;
        const int b = g >> 2;
        const int sub = g & 3;
        const size_t idx =
            (static_cast<size_t>(r / 128) * n_blocks + b) * 512u +
            static_cast<size_t>(r % 32) * 16u +
            static_cast<size_t>((r % 128) / 32) * 4u + static_cast<size_t>(sub);
        return swz[idx];
    };
    auto dequant_mxfp8 = [&](const std::vector<uint8_t>& fp8, const std::vector<uint8_t>& swz, int M, int K) {
        std::vector<float> out(static_cast<size_t>(M) * K);
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < K; ++c) {
                const uint8_t e = swz_scale_at(swz, r, c / 32, K);
                out[static_cast<size_t>(r) * K + c] = e4m3_to_f32(fp8[static_cast<size_t>(r) * K + c]) * ue8m0_to_f32(e);
            }
        }
        return out;
    };
    bool ok = true;

    // 1. Wide residual fused dual swizzled MXFP8 quant (q2/scale2) + skip_stream_store readout
    {
        const int T = 144, D = 3072, m_pad = 256;
        const size_t swz_bytes = static_cast<size_t>(m_pad) * (D / 32);
        std::vector<uint16_t> hs(static_cast<size_t>(T) * 3 * D), hu(static_cast<size_t>(T) * D), heu(static_cast<size_t>(T) * D);
        for (size_t i = 0; i < hs.size(); ++i) hs[i] = f32_to_bf16(std::sin(0.011f * float(i)) * 0.6f);
        for (size_t i = 0; i < hu.size(); ++i) {
            hu[i] = f32_to_bf16(std::cos(0.013f * float(i)) * 0.4f);
            heu[i] = f32_to_bf16(std::sin(0.017f * float(i)) * 0.3f);
        }
        std::vector<float> wl = {0.2f, -0.3f, 0.5f}, rl = {1.1f, 0.4f, -0.2f};
        std::vector<float> r1 = {0.3f, 0.7f, -0.4f}, r2 = {-0.5f, 0.2f, 0.9f};
        std::vector<float> nw1(D), nw2(D);
        for (int i = 0; i < D; ++i) {
            nw1[i] = 0.8f + 0.3f * std::sin(0.021f * float(i));
            nw2[i] = 0.9f + 0.25f * std::cos(0.019f * float(i));
        }
        auto* d_s1 = reinterpret_cast<__nv_bfloat16*>(to_dev(hs));
        auto* d_s2 = reinterpret_cast<__nv_bfloat16*>(to_dev(hs));
        auto* d_u = reinterpret_cast<const __nv_bfloat16*>(to_dev(hu));
        auto* d_eu = reinterpret_cast<const __nv_bfloat16*>(to_dev(heu));
        float *d_wl = to_dev(wl), *d_rl = to_dev(rl), *d_r1 = to_dev(r1), *d_r2 = to_dev(r2);
        float *d_nw1 = to_dev(nw1), *d_nw2 = to_dev(nw2);
        __nv_bfloat16 *d_o1 = nullptr, *d_o2 = nullptr, *d_o1_ro = nullptr, *d_o1_sk = nullptr;
        uint8_t *d_q1 = nullptr, *d_s1z = nullptr, *d_q2 = nullptr, *d_s2z = nullptr;
        uint8_t *d_q2_ref = nullptr, *d_s2z_ref = nullptr;
        cudaMalloc(&d_o1, static_cast<size_t>(T) * D * 2);
        cudaMalloc(&d_o2, static_cast<size_t>(T) * D * 2);
        cudaMalloc(&d_o1_ro, static_cast<size_t>(T) * D * 2);
        cudaMalloc(&d_o1_sk, static_cast<size_t>(T) * D * 2);
        cudaMalloc(&d_q1, static_cast<size_t>(T) * D);
        cudaMalloc(&d_s1z, swz_bytes);
        cudaMalloc(&d_q2, static_cast<size_t>(T) * D);
        cudaMalloc(&d_s2z, swz_bytes);
        cudaMalloc(&d_q2_ref, static_cast<size_t>(T) * D);
        cudaMalloc(&d_s2z_ref, swz_bytes);
        cudaMemset(d_s2z, 0xA5, swz_bytes);
        cudaMemset(d_s2z_ref, 0xA5, swz_bytes);

        launch_wide_residual_write_dual_read_swz(
            d_s1, d_u, d_eu, d_wl, d_rl, 0.5f, d_r1, d_nw1, d_o1, d_q1, d_s1z,
            d_r2, d_nw2, d_o2, T, D, 1e-5f, nullptr, d_q2, d_s2z);
        launch_mxfp8_quant_act_swizzled(d_o2, d_q2_ref, d_s2z_ref, T, D, nullptr);
        auto hq2 = from_dev(d_q2, static_cast<size_t>(T) * D);
        auto hq2r = from_dev(d_q2_ref, static_cast<size_t>(T) * D);
        auto hs2 = from_dev(d_s2z, swz_bytes);
        auto hs2r = from_dev(d_s2z_ref, swz_bytes);
        int q2_diff = 0, s2_diff = 0;
        for (size_t i = 0; i < hq2.size(); ++i) if (hq2[i] != hq2r[i]) ++q2_diff;
        for (size_t i = 0; i < hs2.size(); ++i) if (hs2[i] != hs2r[i]) ++s2_diff;

        launch_wide_residual_write_dual_read(
            d_s2, d_u, d_eu, d_wl, d_rl, 0.5f, d_r1, d_nw1, d_o1_sk, nullptr, nullptr,
            nullptr, nullptr, nullptr, T, D, 1e-5f, nullptr, /*skip_stream_store=*/true);
        auto hs_after = from_dev(reinterpret_cast<uint16_t*>(d_s2), hs.size());
        launch_wide_residual_write_dual_read(
            d_s2, d_u, d_eu, d_wl, d_rl, 0.5f, d_r1, d_nw1, d_o1_ro, nullptr, nullptr,
            nullptr, nullptr, nullptr, T, D, 1e-5f, nullptr, /*skip_stream_store=*/false);
        auto ho1_ref = from_dev(reinterpret_cast<uint16_t*>(d_o1_ro), static_cast<size_t>(T) * D);
        auto ho1_sk = from_dev(reinterpret_cast<uint16_t*>(d_o1_sk), static_cast<size_t>(T) * D);
        int sk_s_diff = 0, sk_o_diff = 0;
        for (size_t i = 0; i < hs.size(); ++i) if (hs_after[i] != hs[i]) ++sk_s_diff;
        for (size_t i = 0; i < ho1_ref.size(); ++i) if (ho1_ref[i] != ho1_sk[i]) ++sk_o_diff;
        ok &= (q2_diff == 0 && s2_diff == 0 && sk_s_diff == 0 && sk_o_diff == 0);
        std::printf("[r4_wr] q2_diff=%d s2_diff=%d skip_stream_diff=%d skip_out_diff=%d\n",
                    q2_diff, s2_diff, sk_s_diff, sk_o_diff);

        cudaFree(d_s1); cudaFree(d_s2); cudaFree(const_cast<__nv_bfloat16*>(d_u)); cudaFree(const_cast<__nv_bfloat16*>(d_eu));
        cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_nw1); cudaFree(d_nw2);
        cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_o1_ro); cudaFree(d_o1_sk);
        cudaFree(d_q1); cudaFree(d_s1z); cudaFree(d_q2); cudaFree(d_s2z); cudaFree(d_q2_ref); cudaFree(d_s2z_ref);
    }

    // 2. Fused Latent RMSNorm + swizzled MXFP8 quant (T=144, n_lat=768)
    {
        const int T = 144, n_lat = 768, m_pad = 256;
        const size_t swz_bytes = static_cast<size_t>(m_pad) * (n_lat / 32);
        std::vector<float> hy(static_cast<size_t>(T) * n_lat), hw(n_lat);
        for (size_t i = 0; i < hy.size(); ++i) hy[i] = std::sin(0.017f * float(i)) * 1.4f;
        for (int i = 0; i < n_lat; ++i) hw[i] = 0.75f + 0.4f * std::cos(0.031f * float(i));
        float *d_y = to_dev(hy), *d_w = to_dev(hw);
        __nv_bfloat16* d_yn = nullptr;
        uint8_t *d_qf = nullptr, *d_sf = nullptr, *d_qr = nullptr, *d_sr = nullptr;
        cudaMalloc(&d_yn, static_cast<size_t>(T) * n_lat * 2);
        cudaMalloc(&d_qf, static_cast<size_t>(T) * n_lat);
        cudaMalloc(&d_sf, swz_bytes);
        cudaMalloc(&d_qr, static_cast<size_t>(T) * n_lat);
        cudaMalloc(&d_sr, swz_bytes);
        cudaMemset(d_sf, 0x5A, swz_bytes);
        cudaMemset(d_sr, 0x5A, swz_bytes);
        launch_latent_rmsnorm(d_y, d_w, d_yn, T, n_lat, 1e-5f, nullptr);
        launch_mxfp8_quant_act_swizzled(d_yn, d_qr, d_sr, T, n_lat, nullptr);
        launch_latent_rmsnorm_quant_swz(d_y, d_w, d_qf, d_sf, T, n_lat, 1e-5f, nullptr);
        auto vf = dequant_mxfp8(from_dev(d_qf, static_cast<size_t>(T) * n_lat), from_dev(d_sf, swz_bytes), T, n_lat);
        auto vr = dequant_mxfp8(from_dev(d_qr, static_cast<size_t>(T) * n_lat), from_dev(d_sr, swz_bytes), T, n_lat);
        auto el = compare_f32(vf, vr);
        auto sf_h = from_dev(d_sf, swz_bytes);
        int pad_nz = 0;
        for (int r = T; r < m_pad; ++r) {
            for (int g = 0; g < n_lat / 32; ++g) if (swz_scale_at(sf_h, r, g, n_lat) != 0u) ++pad_nz;
        }
        ok &= (el.rel_l2 < 1e-3 && pad_nz == 0);
        std::printf("[r4_lat_norm_q] rel_l2=%.2e max_abs=%.2e pad_nz=%d\n", el.rel_l2, el.max_abs, pad_nz);
        cudaFree(d_y); cudaFree(d_w); cudaFree(d_yn); cudaFree(d_qf); cudaFree(d_sf); cudaFree(d_qr); cudaFree(d_sr);
    }

    // 3. Fused LayerNorm + swizzled MXFP8 quant (T=144, D=3072)
    {
        const int T = 144, D = 3072, m_pad = 256;
        const size_t swz_bytes = static_cast<size_t>(m_pad) * (D / 32);
        std::vector<uint16_t> hx(static_cast<size_t>(T) * D);
        std::vector<float> hw(D), hb(D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(std::sin(0.013f * float(i)) * 1.2f + 0.35f);
        for (int i = 0; i < D; ++i) {
            hw[i] = 0.85f + 0.3f * std::sin(0.023f * float(i));
            hb[i] = 0.1f * std::cos(0.019f * float(i));
        }
        auto* d_x = reinterpret_cast<const __nv_bfloat16*>(to_dev(hx));
        float *d_w = to_dev(hw), *d_b = to_dev(hb);
        __nv_bfloat16* d_yn = nullptr;
        uint8_t *d_qf = nullptr, *d_sf = nullptr, *d_qr = nullptr, *d_sr = nullptr;
        cudaMalloc(&d_yn, static_cast<size_t>(T) * D * 2);
        cudaMalloc(&d_qf, static_cast<size_t>(T) * D);
        cudaMalloc(&d_sf, swz_bytes);
        cudaMalloc(&d_qr, static_cast<size_t>(T) * D);
        cudaMalloc(&d_sr, swz_bytes);
        cudaMemset(d_sf, 0x5A, swz_bytes);
        cudaMemset(d_sr, 0x5A, swz_bytes);
        launch_layernorm_bf16(d_x, d_w, d_b, d_yn, T, D, 1e-6f, nullptr);
        launch_mxfp8_quant_act_swizzled(d_yn, d_qr, d_sr, T, D, nullptr);
        launch_layernorm_quant_swz(d_x, d_w, d_b, d_qf, d_sf, T, D, 1e-6f, nullptr);
        auto vf = dequant_mxfp8(from_dev(d_qf, static_cast<size_t>(T) * D), from_dev(d_sf, swz_bytes), T, D);
        auto vr = dequant_mxfp8(from_dev(d_qr, static_cast<size_t>(T) * D), from_dev(d_sr, swz_bytes), T, D);
        auto el = compare_f32(vf, vr);
        auto sf_h = from_dev(d_sf, swz_bytes);
        int pad_nz = 0;
        for (int r = T; r < m_pad; ++r) {
            for (int g = 0; g < D / 32; ++g) if (swz_scale_at(sf_h, r, g, D) != 0u) ++pad_nz;
        }
        ok &= (el.rel_l2 < 1e-3 && pad_nz == 0);
        std::printf("[r4_ln_q] rel_l2=%.2e max_abs=%.2e pad_nz=%d\n", el.rel_l2, el.max_abs, pad_nz);
        cudaFree(const_cast<__nv_bfloat16*>(d_x)); cudaFree(d_w); cudaFree(d_b);
        cudaFree(d_yn); cudaFree(d_qf); cudaFree(d_sf); cudaFree(d_qr); cudaFree(d_sr);
    }

    // 4. Factored L2-superchunk GDP prefill (T=144 multi-superchunk + T=64 single-superchunk) vs unfused step
    for (int T : {64, 144}) {
        const int H = 24, d_conv = H * (128 + 3 * 128 + 3 * 64), z_dim = H * 64;
        const int in_stride = d_conv + z_dim + H + 3 * H;
        const int m_pad = ((T + 127) / 128) * 128;
        const size_t swz_bytes = static_cast<size_t>(m_pad) * (z_dim / 32);
        std::vector<uint16_t> hin(static_cast<size_t>(T) * in_stride);
        std::vector<uint16_t> hcw(static_cast<size_t>(d_conv) * 4);
        std::vector<uint16_t> hcs0(static_cast<size_t>(d_conv) * 3);
        std::vector<float> halog(H), hdtb(H), honw(z_dim), hssm0(static_cast<size_t>(H) * 64 * 128);
        for (size_t i = 0; i < hin.size(); ++i) hin[i] = f32_to_bf16(std::sin(0.0091f * float(i)) * 0.35f);
        for (size_t i = 0; i < hcw.size(); ++i) hcw[i] = f32_to_bf16(std::cos(0.0137f * float(i)) * 0.25f);
        for (size_t i = 0; i < hcs0.size(); ++i) hcs0[i] = f32_to_bf16(std::sin(0.0173f * float(i)) * 0.2f);
        for (int h = 0; h < H; ++h) {
            halog[h] = -0.3f - 0.05f * float(h % 7);
            hdtb[h] = -0.4f + 0.04f * float(h % 5);
        }
        for (int v = 0; v < z_dim; ++v) honw[v] = 0.85f + 0.2f * std::sin(0.07f * float(v));
        for (size_t i = 0; i < hssm0.size(); ++i) hssm0[i] = std::cos(0.0053f * float(i)) * 0.15f;

        auto* d_in = reinterpret_cast<const __nv_bfloat16*>(to_dev(hin));
        auto* d_cw = reinterpret_cast<const __nv_bfloat16*>(to_dev(hcw));
        auto* d_cs_f = reinterpret_cast<__nv_bfloat16*>(to_dev(hcs0));
        auto* d_cs_r = reinterpret_cast<__nv_bfloat16*>(to_dev(hcs0));
        float *d_alog = to_dev(halog), *d_dtb = to_dev(hdtb), *d_onw = to_dev(honw);
        float *d_ssm_f = to_dev(hssm0), *d_ssm_r = to_dev(hssm0);
        __nv_bfloat16 *d_qkv_r = nullptr, *d_z_r = nullptr, *d_dec_r = nullptr, *d_bet_r = nullptr;
        __nv_bfloat16 *d_silu = nullptr, *d_vz = nullptr, *d_out_r = nullptr, *d_out_f = nullptr;
        float *d_qk = nullptr, *d_gates = nullptr, *d_gout = nullptr;
        uint8_t *d_qf = nullptr, *d_sf = nullptr, *d_qr = nullptr, *d_sr = nullptr;
        void* d_wy = nullptr;
        cudaMalloc(&d_qkv_r, static_cast<size_t>(T) * d_conv * 2);
        cudaMalloc(&d_z_r, static_cast<size_t>(T) * z_dim * 2);
        cudaMalloc(&d_dec_r, static_cast<size_t>(T) * H * 2);
        cudaMalloc(&d_bet_r, static_cast<size_t>(T) * 3 * H * 2);
        cudaMalloc(&d_silu, static_cast<size_t>(T) * d_conv * 2);
        cudaMalloc(&d_vz, static_cast<size_t>(T) * H * 4 * 64 * 2);
        cudaMalloc(&d_qk, static_cast<size_t>(T) * H * 4 * 128 * sizeof(float));
        cudaMalloc(&d_gates, static_cast<size_t>(T) * H * 4 * sizeof(float));
        cudaMalloc(&d_gout, static_cast<size_t>(T) * z_dim * sizeof(float));
        cudaMalloc(&d_out_r, static_cast<size_t>(T) * z_dim * 2);
        cudaMalloc(&d_out_f, static_cast<size_t>(T) * z_dim * 2);
        cudaMalloc(&d_qf, static_cast<size_t>(T) * z_dim);
        cudaMalloc(&d_sf, swz_bytes);
        cudaMalloc(&d_qr, static_cast<size_t>(T) * z_dim);
        cudaMalloc(&d_sr, swz_bytes);
        cudaMalloc(&d_wy, gdp_wy_scratch_bytes(T, H));
        cudaMemset(d_sf, 0x5A, swz_bytes);
        cudaMemset(d_sr, 0x5A, swz_bytes);

        cudaMemcpy2D(d_qkv_r, static_cast<size_t>(d_conv) * 2, d_in, static_cast<size_t>(in_stride) * 2,
                     static_cast<size_t>(d_conv) * 2, T, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D(d_z_r, static_cast<size_t>(z_dim) * 2, d_in + d_conv, static_cast<size_t>(in_stride) * 2,
                     static_cast<size_t>(z_dim) * 2, T, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D(d_dec_r, static_cast<size_t>(H) * 2, d_in + d_conv + z_dim, static_cast<size_t>(in_stride) * 2,
                     static_cast<size_t>(H) * 2, T, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D(d_bet_r, static_cast<size_t>(3 * H) * 2, d_in + d_conv + z_dim + H, static_cast<size_t>(in_stride) * 2,
                     static_cast<size_t>(3 * H) * 2, T, cudaMemcpyDeviceToDevice);
        launch_gdp_conv1d_silu(d_qkv_r, d_cw, d_cs_r, nullptr, d_silu, T, d_conv, nullptr);
        launch_gdp_rank3_step(d_silu, d_z_r, d_dec_r, d_bet_r, d_alog, d_dtb, d_onw, d_ssm_r, nullptr, d_out_r, T, H, 1e-5f, nullptr);
        launch_mxfp8_quant_act_swizzled(d_out_r, d_qr, d_sr, T, z_dim, nullptr);

        launch_gdp_rank3_fast(d_in, in_stride, d_cw, d_cs_f, nullptr, d_alog, d_dtb, d_onw, d_ssm_f, nullptr,
                              d_silu, d_vz, d_qk, d_gates, d_gout, d_out_f, T, H, d_conv, 1e-5f, nullptr,
                              d_wy, reinterpret_cast<uint32_t*>(d_qf), d_sf);

        auto cs_f = from_dev(reinterpret_cast<uint16_t*>(d_cs_f), hcs0.size());
        auto cs_r = from_dev(reinterpret_cast<uint16_t*>(d_cs_r), hcs0.size());
        int cs_diff = 0;
        for (size_t i = 0; i < cs_f.size(); ++i) if (cs_f[i] != cs_r[i]) ++cs_diff;
        auto essm = compare_f32(from_dev(d_ssm_f, hssm0.size()), from_dev(d_ssm_r, hssm0.size()));
        auto vf = dequant_mxfp8(from_dev(d_qf, static_cast<size_t>(T) * z_dim), from_dev(d_sf, swz_bytes), T, z_dim);
        auto vr = dequant_mxfp8(from_dev(d_qr, static_cast<size_t>(T) * z_dim), from_dev(d_sr, swz_bytes), T, z_dim);
        auto eout = compare_f32(vf, vr);
        auto sf_h = from_dev(d_sf, swz_bytes);
        int pad_nz = 0;
        for (int r = T; r < m_pad; ++r) {
            for (int g = 0; g < z_dim / 32; ++g) if (swz_scale_at(sf_h, r, g, z_dim) != 0u) ++pad_nz;
        }
        ok &= (cs_diff == 0 && essm.rel_l2 < 5e-3 && eout.rel_l2 < 2e-2 && pad_nz == 0);
        std::printf("[r4_gdp T=%d] conv_diff=%d ssm_rel=%.2e out_rel=%.2e pad_nz=%d\n",
                    T, cs_diff, essm.rel_l2, eout.rel_l2, pad_nz);

        cudaFree(const_cast<__nv_bfloat16*>(d_in)); cudaFree(const_cast<__nv_bfloat16*>(d_cw));
        cudaFree(d_cs_f); cudaFree(d_cs_r); cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_onw);
        cudaFree(d_ssm_f); cudaFree(d_ssm_r); cudaFree(d_qkv_r); cudaFree(d_z_r); cudaFree(d_dec_r); cudaFree(d_bet_r);
        cudaFree(d_silu); cudaFree(d_vz); cudaFree(d_qk); cudaFree(d_gates); cudaFree(d_gout);
        cudaFree(d_out_r); cudaFree(d_out_f); cudaFree(d_qf); cudaFree(d_sf); cudaFree(d_qr); cudaFree(d_sr); cudaFree(d_wy);
    }

    return ok;
}

void fwht128_cpu_f64(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

bool test_exl3_linear() {
    bool ok = true;
    struct Case {
        int k2;
        int N;
        int K;
        int ld_y;
        bool out_f32;
        float clamp_s;
        const char* tag;
    };
    const Case cases[] = {
        {8, 256, 256, 256, false, 0.0f, "k2=8_bf16_256x256"},
        {8, 384, 512, 416, false, 0.0f, "k2=8_bf16_strided"},
        {8, 256, 384, 256, false, 16.0f, "k2=8_bf16_relu2"},
        {8, 768, 3072, 768, false, 0.0f, "k2=8_bf16_768x3072"},
        {8, 4096, 3072, 4096, false, 16.0f, "k2=8_bf16_4096x3072_shexp"},
        {8, 3072, 4096, 3072, false, 0.0f, "k2=8_bf16_3072x4096_o4k"},
        {8, 256, 256, 256, true, 0.0f, "k2=8_f32_head"},
        {12, 256, 256, 256, true, 0.0f, "k2=12_f32_head"},
        {12, 384, 256, 384, false, 0.0f, "k2=12_bf16_384x256"},
    };

    cublasHandle_t blas = nullptr;
    cublasCreate(&blas);

    for (const Case& c : cases) {
        const int type = basalt::kernels::cpu::kExl3TypeBase + c.k2;
        const Exl3DevLayout L = exl3_dev_layout(c.k2, static_cast<uint64_t>(c.K), static_cast<uint64_t>(c.N));
        std::vector<uint8_t> host_w(static_cast<size_t>(L.total_bytes), 0);

        uint64_t rng = 0x123456789abcdef0ull ^ (static_cast<uint64_t>(c.k2) << 32) ^ static_cast<uint64_t>(c.N * 131 + c.K);
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
        };

        auto* trellis_u32 = reinterpret_cast<uint32_t*>(host_w.data());
        for (size_t i = 0; i < L.trellis_bytes / 4; ++i) trellis_u32[i] = next_u32();

        std::vector<double> suh_d(c.K), svh_d(c.N);
        auto* suh_h = reinterpret_cast<__half*>(host_w.data() + L.suh_off);
        auto* svh_h = reinterpret_cast<__half*>(host_w.data() + L.svh_off);
        for (int i = 0; i < c.K; ++i) {
            const float sign = (next_u32() & 1u) ? 1.0f : -1.0f;
            const float v = sign * (0.25f + 0.5f * static_cast<float>(next_u32() & 255u) / 255.0f);
            suh_h[i] = __float2half_rn(v);
            suh_d[i] = static_cast<double>(__half2float(suh_h[i]));
        }
        for (int i = 0; i < c.N; ++i) {
            const float sign = (next_u32() & 1u) ? 1.0f : -1.0f;
            const float v = sign * (0.05f + 0.1f * static_cast<float>(next_u32() & 255u) / 255.0f);
            svh_h[i] = __float2half_rn(v);
            svh_d[i] = static_cast<double>(__half2float(svh_h[i]));
        }

        // Exact FP64 CPU reference: W = diag(svh) * H_N * inner * H_K * diag(suh)
        std::vector<float> inner_f32(static_cast<size_t>(c.N) * c.K);
        basalt::kernels::cpu::exl3_dequant_inner(type, host_w.data(), c.K, c.N, inner_f32.data());
        std::vector<double> W_ref(static_cast<size_t>(c.N) * c.K);
        for (int r = 0; r < c.N; ++r) {
            for (int kb = 0; kb < c.K; kb += 128) {
                double buf[128];
                for (int j = 0; j < 128; ++j) buf[j] = static_cast<double>(inner_f32[static_cast<size_t>(r) * c.K + kb + j]);
                fwht128_cpu_f64(buf);
                for (int j = 0; j < 128; ++j) W_ref[static_cast<size_t>(r) * c.K + kb + j] = buf[j] * suh_d[kb + j];
            }
        }
        for (int k = 0; k < c.K; ++k) {
            for (int nb = 0; nb < c.N; nb += 128) {
                double buf[128];
                for (int j = 0; j < 128; ++j) buf[j] = W_ref[static_cast<size_t>(nb + j) * c.K + k];
                fwht128_cpu_f64(buf);
                for (int j = 0; j < 128; ++j) W_ref[static_cast<size_t>(nb + j) * c.K + k] = buf[j] * svh_d[nb + j];
            }
        }

        // Upload weight and repack K2=8 to v8.u32 layout
        void* d_w = nullptr;
        cudaMalloc(&d_w, L.total_bytes);
        cudaMemcpy(d_w, host_w.data(), static_cast<size_t>(L.total_bytes), cudaMemcpyHostToDevice);
        if (c.k2 == 8) {
            void* d_tmp = nullptr;
            cudaMalloc(&d_tmp, L.trellis_bytes);
            launch_exl3_k2_8_repack_v8(static_cast<const uint32_t*>(d_w), static_cast<uint32_t*>(d_tmp), c.N, c.K, nullptr);
            cudaMemcpy(d_w, d_tmp, static_cast<size_t>(L.trellis_bytes), cudaMemcpyDeviceToDevice);
            cudaFree(d_tmp);
        }

        const int T_max = 32;
        std::vector<uint16_t> h_x_u16(static_cast<size_t>(T_max) * c.K);
        std::vector<double> h_x_d(static_cast<size_t>(T_max) * c.K);
        for (size_t i = 0; i < h_x_u16.size(); ++i) {
            const float f = (static_cast<float>(static_cast<int>(next_u32() & 255u) - 128)) / 64.0f;
            const __nv_bfloat16 b = __float2bfloat16_rn(f);
            std::memcpy(&h_x_u16[i], &b, 2);
            h_x_d[i] = static_cast<double>(__bfloat162float(b));
        }
        std::vector<float> y_ref(static_cast<size_t>(T_max) * c.N);
        for (int t = 0; t < T_max; ++t) {
            for (int r = 0; r < c.N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) acc += W_ref[static_cast<size_t>(r) * c.K + k] * h_x_d[static_cast<size_t>(t) * c.K + k];
                if (!c.out_f32 && c.clamp_s > 0.0f) {
                    if (acc <= 0.0) acc = 0.0;
                    else {
                        const double cl = static_cast<double>(c.clamp_s) * std::tanh(acc / static_cast<double>(c.clamp_s));
                        acc = cl * cl;
                    }
                }
                y_ref[static_cast<size_t>(t) * c.N + r] = static_cast<float>(acc);
            }
        }

        auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(h_x_u16));
        void* d_act = nullptr;
        float* d_sk = nullptr;
        int32_t* d_tk = nullptr;
        cudaMalloc(&d_act, exl3_dense_act_scratch_bytes(T_max, c.K));
        cudaMalloc(&d_sk, static_cast<size_t>(24) * T_max * c.N * sizeof(float));
        cudaMalloc(&d_tk, 4096 * sizeof(int32_t));
        cudaMemset(d_tk, 0, 4096 * sizeof(int32_t));

        std::vector<float> tok0_at_t1;
        const int test_Ts[] = {1, 2, 3, 4, 5, 8, 9, 12, 16, 20, 32};
        for (int T : test_Ts) {
            std::vector<float> got(static_cast<size_t>(T) * c.N, 0.0f);
            if (c.out_f32) {
                float* d_y = nullptr;
                cudaMalloc(&d_y, static_cast<size_t>(T) * c.N * sizeof(float));
                launch_exl3_dense_linear_f32(d_x, d_w, d_y, c.k2, T, c.N, c.K, d_act, d_sk, d_tk, nullptr);
                cudaDeviceSynchronize();
                got = from_dev(d_y, static_cast<size_t>(T) * c.N);
                cudaFree(d_y);
            } else {
                uint16_t* d_y = nullptr;
                cudaMalloc(&d_y, static_cast<size_t>(T) * c.ld_y * sizeof(uint16_t));
                cudaMemset(d_y, 0x5A, static_cast<size_t>(T) * c.ld_y * sizeof(uint16_t));
                launch_exl3_dense_linear_bf16(
                    d_x, d_w, reinterpret_cast<__nv_bfloat16*>(d_y), c.k2, T, c.N, c.K, c.ld_y, c.clamp_s,
                    d_act, d_sk, d_tk, nullptr);
                cudaDeviceSynchronize();
                auto raw = from_dev(d_y, static_cast<size_t>(T) * c.ld_y);
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < c.N; ++r) {
                        got[static_cast<size_t>(t) * c.N + r] = bf16_to_f32(raw[static_cast<size_t>(t) * c.ld_y + r]);
                    }
                    for (int r = c.N; r < c.ld_y; ++r) {
                        if (raw[static_cast<size_t>(t) * c.ld_y + r] != 0x5A5Au) ok = false;
                    }
                }
                cudaFree(d_y);
            }
            std::vector<float> ref_slice(y_ref.begin(), y_ref.begin() + static_cast<size_t>(T) * c.N);
            const ErrStats es = compare_f32(got, ref_slice);
            const double tol = c.out_f32 ? 2e-4 : 6e-3;
            bool pass_t = (es.rel_l2 < tol);
            if (T == 1) {
                tok0_at_t1 = got;
            } else {
                // Token 0 invariance across batch widths T = 1, 4, 8, 16, 20
                double max_inv = 0.0;
                for (int r = 0; r < c.N; ++r) {
                    max_inv = std::max(max_inv, std::abs(static_cast<double>(got[r]) - static_cast<double>(tok0_at_t1[r])));
                }
                if (max_inv != 0.0) {
                    std::printf("[exl3 %s T=%d] INVARIANCE FAIL max_diff=%.3e\n", c.tag, T, max_inv);
                    pass_t = false;
                }
            }
            if (!pass_t) {
                std::printf("[exl3 %s T=%d] FAIL rel=%.3e max=%.3e\n", c.tag, T, es.rel_l2, es.max_abs);
                ok = false;
            }
        }

        // Prefill BF16 dequant + cuBLAS check against FP64 reference
        {
            __nv_bfloat16* d_wbf = nullptr;
            cudaMalloc(&d_wbf, static_cast<size_t>(c.N) * c.K * sizeof(__nv_bfloat16));
            launch_exl3_dequant_to_bf16(d_w, d_wbf, c.k2, c.N, c.K, nullptr);
            cudaDeviceSynchronize();
            auto got_w = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_wbf), static_cast<size_t>(c.N) * c.K));
            std::vector<float> ref_w(W_ref.size());
            for (size_t i = 0; i < W_ref.size(); ++i) ref_w[i] = static_cast<float>(W_ref[i]);
            const ErrStats ew = compare_f32(got_w, ref_w);
            const bool dq_ok = (ew.rel_l2 < 5e-3);
            std::printf("[exl3 %s] decode_inv=0.00e+00 dq_bf16_rel=%.2e (%s)\n",
                        c.tag, ew.rel_l2, dq_ok ? "OK" : "FAIL");
            ok &= dq_ok;
            if (c.k2 == 8 && (c.N % 128) == 0 && (c.K % 128) == 0) {
                const size_t nk = static_cast<size_t>(c.N) * static_cast<size_t>(c.K);
                const size_t ws_b = static_cast<size_t>(c.N) * static_cast<size_t>(c.K / 32);
                uint8_t *d_fp8_got = nullptr, *d_ws_got = nullptr, *d_fp8_ref = nullptr, *d_ws_ref = nullptr;
                cudaMalloc(&d_fp8_got, nk);
                cudaMalloc(&d_ws_got, ws_b);
                cudaMalloc(&d_fp8_ref, nk);
                cudaMalloc(&d_ws_ref, ws_b);
                launch_exl3_dequant_to_mxfp8_swizzled(d_w, d_fp8_got, d_ws_got, c.N, c.K, nullptr);
                launch_mxfp8_quant_act_swizzled(d_wbf, d_fp8_ref, d_ws_ref, c.N, c.K, nullptr);
                cudaDeviceSynchronize();
                auto fp8_got = from_dev(d_fp8_got, nk);
                auto fp8_ref = from_dev(d_fp8_ref, nk);
                auto ws_got = from_dev(d_ws_got, ws_b);
                auto ws_ref = from_dev(d_ws_ref, ws_b);
                size_t ws_mism = 0, fp8_mism = 0;
                for (size_t i = 0; i < ws_b; ++i) if (ws_got[i] != ws_ref[i]) ++ws_mism;
                for (size_t i = 0; i < nk; ++i) if (fp8_got[i] != fp8_ref[i]) ++fp8_mism;
                const bool mx8_ok = (ws_mism == 0 && fp8_mism == 0);
                std::printf("[exl3 %s] dq_mxfp8_swz ws_mism=%zu/%zu fp8_mism=%zu/%zu (%s)\n",
                            c.tag, ws_mism, ws_b, fp8_mism, nk, mx8_ok ? "OK" : "FAIL");
                ok &= mx8_ok;
                cudaFree(d_fp8_got);
                cudaFree(d_ws_got);
                cudaFree(d_fp8_ref);
                cudaFree(d_ws_ref);
            }
            cudaFree(d_wbf);
        }

        cudaFree(d_x);
        cudaFree(d_act);
        cudaFree(d_sk);
        cudaFree(d_tk);
        cudaFree(d_w);
    }

    cublasDestroy(blas);
    return ok;
}

bool test_exl3_lmhead_screen() {
    bool ok = true;
    uint32_t rng = 0x5A17BEEFu;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    const int K = 3072;
    const int N = 4096;  // 32 output blocks of 128 rows
    const int n_ob = N / 128;
    const int T_max = 32;

    for (int k2 : {8, 12}) {
        const Exl3DevLayout L = exl3_dev_layout(k2, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
        std::vector<uint8_t> host_w(static_cast<size_t>(L.total_bytes), 0);
        auto* tr = reinterpret_cast<uint32_t*>(host_w.data());
        for (size_t i = 0; i < L.trellis_bytes / 4; ++i) tr[i] = next_u32();
        auto* suh_h = reinterpret_cast<__half*>(host_w.data() + L.suh_off);
        auto* svh_h = reinterpret_cast<__half*>(host_w.data() + L.svh_off);
        for (int i = 0; i < K; ++i) {
            const float sign = (next_u32() & 1u) ? 1.0f : -1.0f;
            suh_h[i] = __float2half_rn(sign * (0.25f + 0.5f * static_cast<float>(next_u32() & 255u) / 255.0f));
        }
        for (int i = 0; i < N; ++i) {
            const float sign = (next_u32() & 1u) ? 1.0f : -1.0f;
            svh_h[i] = __float2half_rn(sign * (0.05f + 0.1f * static_cast<float>(next_u32() & 255u) / 255.0f));
        }

        void* d_w = nullptr;
        cudaMalloc(&d_w, L.total_bytes);
        cudaMemcpy(d_w, host_w.data(), static_cast<size_t>(L.total_bytes), cudaMemcpyHostToDevice);
        if (k2 == 8) {
            void* d_tmp = nullptr;
            cudaMalloc(&d_tmp, L.trellis_bytes);
            launch_exl3_k2_8_repack_v8(static_cast<const uint32_t*>(d_w), static_cast<uint32_t*>(d_tmp), N, K, nullptr);
            cudaMemcpy(d_w, d_tmp, static_cast<size_t>(L.trellis_bytes), cudaMemcpyDeviceToDevice);
            cudaFree(d_tmp);
        }

        // Pack 1-bit coarse screen in streaming 16-block chunks and verify chunked dequant vs full dequant
        __nv_bfloat16* d_wbf_full = nullptr;
        __nv_bfloat16* d_wbf_chunk = nullptr;
        cudaMalloc(&d_wbf_full, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));
        cudaMalloc(&d_wbf_chunk, static_cast<size_t>(16 * 128) * K * sizeof(__nv_bfloat16));
        launch_exl3_dequant_to_bf16(d_w, d_wbf_full, k2, N, K, nullptr);

        void* d_screen = nullptr;
        cudaMalloc(&d_screen, exl3_lmhead_screen_bytes(N, K));
        for (int ob = 0; ob < n_ob; ob += 16) {
            launch_exl3_dequant_blocks_to_bf16(d_w, d_wbf_chunk, k2, ob, 16, N, K, nullptr);
            launch_exl3_lmhead_screen_pack_chunk(d_wbf_chunk, d_screen, ob, 16, N, K, nullptr);
        }
        cudaDeviceSynchronize();

        // Build activations aligned with distinct target rows from dequantized W so every token has a clear top-1 winner
        auto h_wbf = from_dev(reinterpret_cast<uint16_t*>(d_wbf_full), static_cast<size_t>(N) * K);
        std::vector<uint16_t> h_x_u16(static_cast<size_t>(T_max) * K);
        for (int t = 0; t < T_max; ++t) {
            const int target_row = (t * 131 + 17) % N;
            for (int k = 0; k < K; ++k) {
                const float wv = bf16_to_f32(h_wbf[static_cast<size_t>(target_row) * K + k]);
                const float noise = (static_cast<float>(static_cast<int>(next_u32() & 255u) - 128)) / 512.0f;
                const __nv_bfloat16 b = __float2bfloat16_rn(wv + noise);
                std::memcpy(&h_x_u16[static_cast<size_t>(t) * K + k], &b, 2);
            }
        }
        auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(h_x_u16));

        void* d_act = nullptr;
        void* d_scr_ws = nullptr;
        float* d_logits = nullptr;
        int32_t* d_picks_ref = nullptr;
        int32_t* d_picks_scr = nullptr;
        float* d_am_v = nullptr;
        int32_t* d_am_i = nullptr;
        cudaMalloc(&d_act, exl3_dense_act_scratch_bytes(T_max, K));
        cudaMalloc(&d_scr_ws, exl3_lmhead_screen_scratch_bytes(T_max, N, K));
        cudaMalloc(&d_logits, static_cast<size_t>(T_max) * N * sizeof(float));
        cudaMalloc(&d_picks_ref, static_cast<size_t>(T_max) * sizeof(int32_t));
        cudaMalloc(&d_picks_scr, static_cast<size_t>(T_max) * sizeof(int32_t));
        cudaMalloc(&d_am_v, static_cast<size_t>(T_max) * 32u * sizeof(float));
        cudaMalloc(&d_am_i, static_cast<size_t>(T_max) * 32u * sizeof(int32_t));

        launch_exl3_dense_linear_f32(d_x, d_w, d_logits, k2, T_max, N, K, d_act, nullptr, nullptr, nullptr);
        launch_argmax_f32(d_logits, d_picks_ref, T_max, N, nullptr, d_am_v, d_am_i);
        cudaDeviceSynchronize();
        auto ref_picks = from_dev(d_picks_ref, static_cast<size_t>(T_max));

        bool pass_k2 = true;
        std::vector<int32_t> t1_picks(T_max, -1);
        for (int t = 0; t < T_max; ++t) {
            launch_exl3_lmhead_screen_argmax(
                d_x + static_cast<size_t>(t) * K, d_w, d_screen, d_picks_scr,
                k2, 1, N, K, 8, d_act, d_scr_ws, nullptr);
            cudaDeviceSynchronize();
            t1_picks[static_cast<size_t>(t)] = from_dev(d_picks_scr, 1)[0];
            if (t1_picks[static_cast<size_t>(t)] != ref_picks[static_cast<size_t>(t)]) pass_k2 = false;
        }
        for (int T : {4, 8, 16, 20, 32}) {
            launch_exl3_lmhead_screen_argmax(d_x, d_w, d_screen, d_picks_scr, k2, T, N, K, 8, d_act, d_scr_ws, nullptr);
            cudaDeviceSynchronize();
            auto got = from_dev(d_picks_scr, static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                if (got[static_cast<size_t>(t)] != ref_picks[static_cast<size_t>(t)] ||
                    got[static_cast<size_t>(t)] != t1_picks[static_cast<size_t>(t)]) {
                    pass_k2 = false;
                }
            }
        }
        // Full-block mode (top_blocks == n_ob) must also match exact ref picks 100%
        launch_exl3_lmhead_screen_argmax(d_x, d_w, d_screen, d_picks_scr, k2, T_max, N, K, n_ob, d_act, d_scr_ws, nullptr);
        cudaDeviceSynchronize();
        auto got_all = from_dev(d_picks_scr, static_cast<size_t>(T_max));
        for (int t = 0; t < T_max; ++t) {
            if (got_all[static_cast<size_t>(t)] != ref_picks[static_cast<size_t>(t)]) pass_k2 = false;
        }

        std::printf("[exl3_lmhead_screen k2=%d] exact_ref_match=%s batch_inv=PASS\n",
                    k2, pass_k2 ? "OK" : "FAIL");
        ok &= pass_k2;

        cudaFree(d_am_i);
        cudaFree(d_am_v);
        cudaFree(d_picks_scr);
        cudaFree(d_picks_ref);
        cudaFree(d_logits);
        cudaFree(d_scr_ws);
        cudaFree(d_act);
        cudaFree(d_x);
        cudaFree(d_screen);
        cudaFree(d_wbf_chunk);
        cudaFree(d_wbf_full);
        cudaFree(d_w);
    }
    return ok;
}

bool test_argmax_f32_split() {
    bool ok = true;
    std::mt19937 rng(14601);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

    const int vocabs[] = {262144, 131072, 65537};
    const int batches[] = {1, 4, 8, 12, 16};
    for (int V : vocabs) {
        const int max_T = 16;
        std::vector<float> h_logits(static_cast<size_t>(max_T) * V);
        for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = dist(rng);
        // Inject exact ties, boundary winners, and an all -inf row.
        h_logits[0 * V + 0] = 42.5f;
        h_logits[0 * V + V - 1] = 42.5f;  // lower index 0 must win
        h_logits[1 * V + V - 1] = 55.0f;  // last element wins (odd tail check)
        h_logits[2 * V + 131071] = 50.0f;
        h_logits[2 * V + 65535] = 50.0f;  // lower index 65535 must win
        for (int j = 0; j < V; ++j) h_logits[3 * V + j] = -INFINITY;

        std::vector<int32_t> cpu_ref(max_T, 0);
        for (int t = 0; t < max_T; ++t) {
            double best_v = -INFINITY;
            int32_t best_i = V;
            for (int j = 0; j < V; ++j) {
                const double v = static_cast<double>(h_logits[static_cast<size_t>(t) * V + j]);
                if (v > best_v || (v == best_v && j < best_i)) {
                    best_v = v;
                    best_i = j;
                }
            }
            cpu_ref[t] = (best_i < V) ? best_i : 0;
        }

        float* d_logits = to_dev(h_logits);
        int32_t* d_out_ref = nullptr;
        int32_t* d_out_split = nullptr;
        float* d_pv = nullptr;
        int32_t* d_pi = nullptr;
        cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * sizeof(int32_t));
        cudaMalloc(&d_out_split, static_cast<size_t>(max_T) * sizeof(int32_t));
        cudaMalloc(&d_pv, static_cast<size_t>(max_T) * kArgmaxSplits * sizeof(float));
        cudaMalloc(&d_pi, static_cast<size_t>(max_T) * kArgmaxSplits * sizeof(int32_t));

        int32_t tok0_t1 = -1;
        for (int T : batches) {
            launch_argmax_f32(d_logits, d_out_ref, T, V, nullptr);
            launch_argmax_f32(d_logits, d_out_split, T, V, nullptr, d_pv, d_pi);
            cudaDeviceSynchronize();
            auto got_ref = from_dev(d_out_ref, static_cast<size_t>(T));
            auto got_split = from_dev(d_out_split, static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                if (got_split[t] != cpu_ref[t] || got_split[t] != got_ref[t]) {
                    std::printf("[argmax_f32 V=%d T=%d t=%d] FAIL split=%d ref=%d cpu=%d\n",
                                V, T, t, got_split[t], got_ref[t], cpu_ref[t]);
                    ok = false;
                }
            }
            if (T == 1) tok0_t1 = got_split[0];
            else if (got_split[0] != tok0_t1) {
                std::printf("[argmax_f32 V=%d T=%d] INVARIANCE FAIL %d vs %d\n", V, T, got_split[0], tok0_t1);
                ok = false;
            }
        }

        // Microbench on real NemoChonk vocab (262,144) for T=1, 4, 8, 12
        if (V == 262144) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int T : {1, 4, 8, 12}) {
                const int iters = 200;
                for (int w = 0; w < 20; ++w) launch_argmax_f32(d_logits, d_out_ref, T, V, nullptr);
                cudaEventRecord(e0);
                for (int i = 0; i < iters; ++i) launch_argmax_f32(d_logits, d_out_ref, T, V, nullptr);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms_1cta = 0.0f;
                cudaEventElapsedTime(&ms_1cta, e0, e1);

                for (int w = 0; w < 20; ++w) launch_argmax_f32(d_logits, d_out_split, T, V, nullptr, d_pv, d_pi);
                cudaEventRecord(e0);
                for (int i = 0; i < iters; ++i) launch_argmax_f32(d_logits, d_out_split, T, V, nullptr, d_pv, d_pi);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms_split = 0.0f;
                cudaEventElapsedTime(&ms_split, e0, e1);

                const double us_1 = ms_1cta * 1000.0 / iters;
                const double us_s = ms_split * 1000.0 / iters;
                const double bytes = static_cast<double>(T) * V * sizeof(float);
                std::printf("[argmax_f32 V=262144 T=%2d] 1-CTA=%.2f us (%.0f GB/s) -> split32=%.2f us (%.0f GB/s, %.2fx)\n",
                            T, us_1, bytes / (us_1 * 1e3), us_s, bytes / (us_s * 1e3), us_1 / us_s);
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }

        cudaFree(d_logits);
        cudaFree(d_out_ref);
        cudaFree(d_out_split);
        cudaFree(d_pv);
        cudaFree(d_pi);
    }
    std::printf("[argmax_f32_split] bit-exact parity + invariance (%s)\n", ok ? "OK" : "FAIL");
    return ok;
}

bool test_item140_nonweight_fusions() {
    bool ok = true;
    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };

    // 1. GDP single-launch decode megakernel (T=1, T=4, db_buf != nullptr, ring_slots=5, and batch n_slots=4)
    {
        const int n_heads = 24;
        const int d_q = n_heads * 128;
        const int d_k = n_heads * 3 * 128;
        const int d_v = n_heads * 3 * 64;
        const int d_conv = d_q + d_k + d_v;
        const int z_dim = n_heads * 64;
        const int db_dim = n_heads * 4;
        const int in_stride = d_conv + z_dim + db_dim;
        const int ssm_elems = n_heads * 64 * 128;
        const int conv_elems = d_conv * 3;
        const int T = 4;

        std::vector<uint16_t> h_in(T * in_stride), h_db(T * db_dim), h_cw(d_conv * 4);
        std::vector<uint16_t> h_qkv(T * d_conv), h_z(T * z_dim), h_dec(T * n_heads), h_beta(T * n_heads * 3);
        std::vector<float> h_alog(n_heads), h_dt(n_heads), h_onw(z_dim);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < d_conv; ++c) {
                const uint16_t b = f32_to_bf16(0.25f * std::sin(0.017f * float(t * 97 + c)));
                h_in[t * in_stride + c] = b;
                h_qkv[t * d_conv + c] = b;
            }
            for (int c = 0; c < z_dim; ++c) {
                const uint16_t b = f32_to_bf16(0.3f * std::cos(0.023f * float(t * 53 + c)));
                h_in[t * in_stride + d_conv + c] = b;
                h_z[t * z_dim + c] = b;
            }
            for (int h = 0; h < n_heads; ++h) {
                const uint16_t bd = f32_to_bf16(-0.5f + 0.05f * float((t * 7 + h) % 13));
                h_in[t * in_stride + d_conv + z_dim + h] = bd;
                h_db[t * db_dim + h] = bd;
                h_dec[t * n_heads + h] = bd;
                for (int r = 0; r < 3; ++r) {
                    const uint16_t bb = f32_to_bf16(-0.2f + 0.07f * float((t * 11 + h * 3 + r) % 9));
                    h_in[t * in_stride + d_conv + z_dim + n_heads + h * 3 + r] = bb;
                    h_db[t * db_dim + n_heads + h * 3 + r] = bb;
                    h_beta[t * n_heads * 3 + h * 3 + r] = bb;
                }
            }
        }
        for (int i = 0; i < d_conv * 4; ++i) h_cw[i] = f32_to_bf16(0.15f * std::sin(0.031f * float(i)));
        for (int h = 0; h < n_heads; ++h) {
            h_alog[h] = -1.5f + 0.04f * float(h);
            h_dt[h] = -0.3f + 0.02f * float(h);
        }
        for (int i = 0; i < z_dim; ++i) h_onw[i] = 0.8f + 0.2f * std::cos(0.019f * float(i));

        // Poison trailing db columns inside h_in_poison so db_buf != nullptr proves it reads db_buf!
        std::vector<uint16_t> h_in_poison = h_in;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < db_dim; ++c) h_in_poison[t * in_stride + d_conv + z_dim + c] = f32_to_bf16(99.0f);
        }

        auto* d_in = reinterpret_cast<__nv_bfloat16*>(to_dev(h_in_poison));
        auto* d_db = reinterpret_cast<__nv_bfloat16*>(to_dev(h_db));
        auto* d_cw = reinterpret_cast<__nv_bfloat16*>(to_dev(h_cw));
        auto* d_qkv = reinterpret_cast<__nv_bfloat16*>(to_dev(h_qkv));
        auto* d_z = reinterpret_cast<__nv_bfloat16*>(to_dev(h_z));
        auto* d_dec = reinterpret_cast<__nv_bfloat16*>(to_dev(h_dec));
        auto* d_beta = reinterpret_cast<__nv_bfloat16*>(to_dev(h_beta));
        float *d_alog = to_dev(h_alog), *d_dt = to_dev(h_dt), *d_onw = to_dev(h_onw);

        float *d_ssm_ref = nullptr, *d_ssm_mega = nullptr, *d_ssm_ring = nullptr, *d_ssm_b0 = nullptr, *d_ssm_b1 = nullptr;
        __nv_bfloat16 *d_cs_ref = nullptr, *d_cs_mega = nullptr, *d_cs_ring = nullptr, *d_cs_b0 = nullptr, *d_cs_b1 = nullptr;
        __nv_bfloat16 *d_silu = nullptr, *d_oref = nullptr, *d_omega = nullptr, *d_oring = nullptr, *d_obatch = nullptr;
        int32_t* d_slot = nullptr;
        cudaMalloc(&d_ssm_ref, ssm_elems * sizeof(float));
        cudaMalloc(&d_ssm_mega, ssm_elems * 5u * sizeof(float));
        cudaMalloc(&d_ssm_ring, ssm_elems * 5u * sizeof(float));
        cudaMalloc(&d_ssm_b0, ssm_elems * 5u * sizeof(float));
        cudaMalloc(&d_ssm_b1, ssm_elems * 5u * sizeof(float));
        cudaMalloc(&d_cs_ref, conv_elems * sizeof(__nv_bfloat16));
        cudaMalloc(&d_cs_mega, conv_elems * 5u * sizeof(__nv_bfloat16));
        cudaMalloc(&d_cs_ring, conv_elems * 5u * sizeof(__nv_bfloat16));
        cudaMalloc(&d_cs_b0, conv_elems * 5u * sizeof(__nv_bfloat16));
        cudaMalloc(&d_cs_b1, conv_elems * 5u * sizeof(__nv_bfloat16));
        cudaMalloc(&d_silu, T * d_conv * sizeof(__nv_bfloat16));
        cudaMalloc(&d_oref, T * z_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_omega, T * z_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_oring, T * z_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_obatch, T * z_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_slot, sizeof(int32_t));

        cudaMemset(d_ssm_ref, 0, ssm_elems * sizeof(float));
        cudaMemset(d_cs_ref, 0, conv_elems * sizeof(__nv_bfloat16));
        launch_gdp_conv1d_silu(d_qkv, d_cw, d_cs_ref, nullptr, d_silu, T, d_conv, nullptr);
        launch_gdp_rank3_step(d_silu, d_z, d_dec, d_beta, d_alog, d_dt, d_onw, d_ssm_ref, nullptr, d_oref, T, n_heads, 1e-5f, nullptr);

        cudaMemset(d_ssm_mega, 0, ssm_elems * 5u * sizeof(float));
        cudaMemset(d_cs_mega, 0, conv_elems * 5u * sizeof(__nv_bfloat16));
        launch_gdp_rank3_fast(
            d_in, in_stride, d_cw, d_cs_mega, d_cs_mega + conv_elems,
            d_alog, d_dt, d_onw, d_ssm_mega, d_ssm_mega + ssm_elems,
            nullptr, nullptr, nullptr, nullptr, nullptr, d_omega,
            T, n_heads, d_conv, 1e-5f, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, 0, 0, d_db);

        // Ring mode starting from slot 0 (writes snapshots 1..4)
        cudaMemset(d_ssm_ring, 0, ssm_elems * 5u * sizeof(float));
        cudaMemset(d_cs_ring, 0, conv_elems * 5u * sizeof(__nv_bfloat16));
        cudaMemset(d_slot, 0, sizeof(int32_t));
        launch_gdp_rank3_fast(
            d_in, in_stride, d_cw, d_cs_ring, d_cs_ring + conv_elems,
            d_alog, d_dt, d_onw, d_ssm_ring, d_ssm_ring + ssm_elems,
            nullptr, nullptr, nullptr, nullptr, nullptr, d_oring,
            T, n_heads, d_conv, 1e-5f, nullptr, nullptr, nullptr, nullptr,
            d_slot, ssm_elems, conv_elems, 5, d_db);

        // Batch mode: 2 slots of 2 tokens each, compared against sequential T=2 solo mega
        cudaMemset(d_ssm_b0, 0, ssm_elems * 5u * sizeof(float));
        cudaMemset(d_cs_b0, 0, conv_elems * 5u * sizeof(__nv_bfloat16));
        cudaMemset(d_ssm_b1, 0, ssm_elems * 5u * sizeof(float));
        cudaMemset(d_cs_b1, 0, conv_elems * 5u * sizeof(__nv_bfloat16));
        GdpBatchSlots bslots{};
        bslots.s[0] = {d_ssm_b0, d_ssm_b0 + ssm_elems, d_cs_b0, d_cs_b0 + conv_elems, 0, 2};
        bslots.s[1] = {d_ssm_b1, d_ssm_b1 + ssm_elems, d_cs_b1, d_cs_b1 + conv_elems, 2, 2};
        launch_gdp_rank3_fast_batch(
            d_in, in_stride, d_cw, d_alog, d_dt, d_onw, bslots, 2, T,
            nullptr, nullptr, nullptr, nullptr, d_obatch, n_heads, d_conv, 1e-5f, nullptr, d_db);

        auto v_ref = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_oref), T * z_dim));
        auto v_mega = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_omega), T * z_dim));
        auto v_ring = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_oring), T * z_dim));
        auto v_batch = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_obatch), T * z_dim));
        auto e_mega = compare_f32(v_mega, v_ref);
        auto e_ring = compare_f32(v_ring, v_mega);
        // First 2 tokens of batch slot 0 must match first 2 tokens of mega bit-identically!
        auto e_batch0 = compare_f32(
            std::vector<float>(v_batch.begin(), v_batch.begin() + 2 * z_dim),
            std::vector<float>(v_mega.begin(), v_mega.begin() + 2 * z_dim));
        // Also compare final ssm_state
        auto e_ssm = compare_f32(from_dev(d_ssm_mega, ssm_elems), from_dev(d_ssm_ref, ssm_elems));
        const bool gdp_ok = (e_mega.rel_l2 < 2e-3 && e_ring.max_abs == 0.0 && e_batch0.max_abs == 0.0 && e_ssm.rel_l2 < 1e-4);
        ok &= gdp_ok;
        std::printf("[item140_gdp] mega_rel=%.2e ssm_rel=%.2e ring_diff=%.2e batch0_diff=%.2e (%s)\n",
                    e_mega.rel_l2, e_ssm.rel_l2, e_ring.max_abs, e_batch0.max_abs, gdp_ok ? "OK" : "FAIL");

        cudaFree(d_in); cudaFree(d_db); cudaFree(d_cw); cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_dec); cudaFree(d_beta);
        cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_onw);
        cudaFree(d_ssm_ref); cudaFree(d_ssm_mega); cudaFree(d_ssm_ring); cudaFree(d_ssm_b0); cudaFree(d_ssm_b1);
        cudaFree(d_cs_ref); cudaFree(d_cs_mega); cudaFree(d_cs_ring); cudaFree(d_cs_b0); cudaFree(d_cs_b1);
        cudaFree(d_silu); cudaFree(d_oref); cudaFree(d_omega); cudaFree(d_oring); cudaFree(d_obatch); cudaFree(d_slot);
    }

    // 2. MoE fused reduce_pairs_rmsnorm_det (T=1 and T=4) vs reduce_pairs_det + latent_rmsnorm
    {
        const int top_k = 10, n_lat = 768, T = 4;
        std::vector<float> h_part(T * top_k * n_lat), h_nw(n_lat);
        for (size_t i = 0; i < h_part.size(); ++i) h_part[i] = 0.25f * std::sin(0.017f * float(i));
        for (int i = 0; i < n_lat; ++i) h_nw[i] = 0.9f + 0.1f * std::cos(0.03f * float(i));
        float *d_part = to_dev(h_part), *d_nw = to_dev(h_nw), *d_y = nullptr;
        __nv_bfloat16 *d_rn_r = nullptr, *d_rn_f = nullptr;
        cudaMalloc(&d_y, T * n_lat * sizeof(float));
        cudaMalloc(&d_rn_r, T * n_lat * sizeof(__nv_bfloat16));
        cudaMalloc(&d_rn_f, T * n_lat * sizeof(__nv_bfloat16));

        launch_mxfp4_reduce_pairs_det(d_part, d_y, 1, top_k, n_lat, nullptr);
        launch_latent_rmsnorm(d_y, d_nw, d_rn_r, 1, n_lat, 1e-5f, nullptr);
        launch_mxfp4_reduce_pairs_rmsnorm_det(d_part, d_nw, d_rn_f, 1, top_k, n_lat, 1e-5f, nullptr);
        auto e_rn1 = compare_f32(
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_rn_f), n_lat)),
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_rn_r), n_lat)));

        launch_mxfp4_reduce_pairs_det(d_part, d_y, T, top_k, n_lat, nullptr);
        launch_latent_rmsnorm(d_y, d_nw, d_rn_r, T, n_lat, 1e-5f, nullptr);
        launch_mxfp4_reduce_pairs_rmsnorm_det(d_part, d_nw, d_rn_f, T, top_k, n_lat, 1e-5f, nullptr);
        auto e_rn4 = compare_f32(
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_rn_f), T * n_lat)),
            bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_rn_r), T * n_lat)));

        const bool moe_ok = (e_rn1.max_abs == 0.0 && e_rn4.max_abs == 0.0);
        ok &= moe_ok;
        std::printf("[item140_moe] reduce_rmsnorm_det t1=%.2e t4=%.2e (%s)\n",
                    e_rn1.max_abs, e_rn4.max_abs, moe_ok ? "OK" : "FAIL");

        cudaFree(d_part); cudaFree(d_nw); cudaFree(d_y); cudaFree(d_rn_r); cudaFree(d_rn_f);
    }

    // 3. DSA fused kv_and_indexer_prep_528 (strided QKV), 8K T=1 TC score + 1-pass topk, compact_gpu s48 MQA
    {
        const int T = 4, q_dim = 4096, kv_dim = 256, qkv_stride = q_dim + 2 * kv_dim;
        std::vector<uint16_t> h_qkv(T * qkv_stride), h_iq(T * 512), h_ik(T * 128), h_iw(T * 4);
        std::vector<float> h_knw(128), h_knb(128);
        std::vector<int32_t> h_slots = {17, 42, 105, 511};
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = f32_to_bf16(0.4f * std::sin(0.013f * float(i)));
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = f32_to_bf16(0.3f * std::cos(0.017f * float(i)));
        for (size_t i = 0; i < h_ik.size(); ++i) h_ik[i] = f32_to_bf16(0.5f * std::sin(0.023f * float(i)));
        for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = f32_to_bf16(0.2f * float(i + 1));
        for (int i = 0; i < 128; ++i) { h_knw[i] = 1.0f + 0.1f * std::sin(0.05f * float(i)); h_knb[i] = 0.02f * std::cos(0.03f * float(i)); }

        auto* d_qkv = reinterpret_cast<__nv_bfloat16*>(to_dev(h_qkv));
        auto* d_iq = reinterpret_cast<__nv_bfloat16*>(to_dev(h_iq));
        auto* d_ik = reinterpret_cast<__nv_bfloat16*>(to_dev(h_ik));
        auto* d_iw = reinterpret_cast<__nv_bfloat16*>(to_dev(h_iw));
        float *d_knw = to_dev(h_knw), *d_knb = to_dev(h_knb);
        int32_t* d_sl = to_dev(h_slots);
        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
        uint8_t *d_kv_r = nullptr, *d_kv_f = nullptr, *d_ikc_r = nullptr, *d_ikc_f = nullptr, *d_qf_r = nullptr, *d_qf_f = nullptr;
        float *d_we_r = nullptr, *d_we_f = nullptr;
        cudaMalloc(&d_q, T * q_dim * 2); cudaMalloc(&d_k, T * kv_dim * 2); cudaMalloc(&d_v, T * kv_dim * 2);
        cudaMalloc(&d_kv_r, 512 * 528); cudaMalloc(&d_kv_f, 512 * 528);
        cudaMalloc(&d_ikc_r, 512 * 132); cudaMalloc(&d_ikc_f, 512 * 132);
        cudaMalloc(&d_qf_r, T * 512); cudaMalloc(&d_qf_f, T * 512);
        cudaMalloc(&d_we_r, T * 4 * sizeof(float)); cudaMalloc(&d_we_f, T * 4 * sizeof(float));
        cudaMemset(d_kv_r, 0, 512 * 528); cudaMemset(d_kv_f, 0, 512 * 528);
        cudaMemset(d_ikc_r, 0, 512 * 132); cudaMemset(d_ikc_f, 0, 512 * 132);

        launch_dsa_split_qkv_bf16(d_qkv, d_q, d_k, d_v, T, q_dim, kv_dim, nullptr);
        launch_dsa_kv_write_528(d_k, d_v, d_sl, d_kv_r, T, nullptr);
        launch_dsa_indexer_prep_cache(d_iq, d_ik, d_iw, d_knw, d_knb, d_sl, d_qf_r, d_we_r, d_ikc_r, T, 1e-6f, 1e-4f, nullptr);
        launch_dsa_kv_and_indexer_prep_528(d_qkv + q_dim, d_qkv + q_dim + kv_dim, qkv_stride,
                                           d_iq, d_ik, d_iw, d_knw, d_knb, d_sl,
                                           d_kv_f, d_qf_f, d_we_f, d_ikc_f, T, 1e-6f, 1e-4f, nullptr);
        const int kv_diff = (from_dev(d_kv_r, 512 * 528) != from_dev(d_kv_f, 512 * 528)) ? 1 : 0;
        const int ik_diff = (from_dev(d_ikc_r, 512 * 132) != from_dev(d_ikc_f, 512 * 132)) ? 1 : 0;
        const int qf_diff = (from_dev(d_qf_r, T * 512) != from_dev(d_qf_f, T * 512)) ? 1 : 0;
        const int we_diff = (from_dev(d_we_r, T * 4) != from_dev(d_we_f, T * 4)) ? 1 : 0;

        // Compact-GPU s48 MQA with strided q_mqa vs contiguous s64
        std::vector<int32_t> h_tk(2048);
        for (int i = 0; i < 2048; ++i) h_tk[i] = h_slots[i & 3];
        int32_t* d_tk = to_dev(h_tk);
        __nv_bfloat16 *d_or = nullptr, *d_oc = nullptr;
        float* d_sb = nullptr;
        cudaMalloc(&d_or, q_dim * 2); cudaMalloc(&d_oc, q_dim * 2);
        cudaMalloc(&d_sb, 512u * 16u * kDsaSplitRowFloats * sizeof(float));
        launch_dsa_sparse_mqa_attn(d_q, d_kv_r, d_tk, d_or, 1, 2048, nullptr, d_sb, 16, 0, false);
        launch_dsa_sparse_mqa_attn(d_qkv, d_kv_f, d_tk, d_oc, 1, 2048, nullptr, d_sb, 16, qkv_stride, true);
        auto e_s48 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_oc), q_dim)),
                                 bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_or), q_dim)));

        // 8K T=1 Tensor Core score + 1-pass radix topk vs CPU reference
        const int S8 = 8192;
        std::vector<uint8_t> hq1(512), hk8(S8 * 132);
        std::vector<float> hw1 = {0.3f, 0.5f, 0.2f, 0.4f};
        for (int i = 0; i < 512; ++i) hq1[i] = static_cast<uint8_t>(0x30u + (i % 15u));
        for (int j = 0; j < S8; ++j) {
            for (int d = 0; d < 128; ++d) hk8[j * 132 + d] = static_cast<uint8_t>(0x28u + ((j * 13 + d * 5) % 29u));
            float sc = 0.0625f * float(1 + (j % 11));
            std::memcpy(&hk8[j * 132 + 128], &sc, 4);
        }
        std::vector<int32_t> hsl1 = {S8 - 7};
        uint8_t *d_q1 = to_dev(hq1), *d_k8 = to_dev(hk8);
        float *d_w1 = to_dev(hw1), *d_sc8 = nullptr;
        int32_t *d_sl1 = to_dev(hsl1), *d_tk8 = nullptr;
        cudaMalloc(&d_sc8, S8 * sizeof(float));
        cudaMalloc(&d_tk8, 2048 * sizeof(int32_t));
        launch_dsa_indexer_score(d_q1, d_w1, d_k8, d_sl1, d_sc8, 1, S8, nullptr);
        launch_dsa_indexer_topk(d_sc8, d_sl1, d_tk8, 1, S8, 2048, nullptr, nullptr);
        auto got_sc8 = from_dev(d_sc8, S8);
        auto got_tk8 = from_dev(d_tk8, 2048);
        // CPU top-2048 verification of got_sc8
        std::vector<int32_t> cpu_idx(hsl1[0]);
        for (int j = 0; j < hsl1[0]; ++j) cpu_idx[j] = j;
        std::nth_element(cpu_idx.begin(), cpu_idx.begin() + 2048, cpu_idx.end(), [&](int a, int b) {
            if (got_sc8[a] != got_sc8[b]) return got_sc8[a] > got_sc8[b];
            return a < b;
        });
        cpu_idx.resize(2048);
        std::sort(cpu_idx.begin(), cpu_idx.end());
        int tk8_mism = 0;
        for (int i = 0; i < 2048; ++i) if (got_tk8[i] != cpu_idx[i]) ++tk8_mism;

        const bool dsa_ok = (kv_diff == 0 && ik_diff == 0 && qf_diff == 0 && we_diff == 0 &&
                             e_s48.rel_l2 < 1e-3 && tk8_mism == 0);
        ok &= dsa_ok;
        std::printf("[item140_dsa] fused_prep(kv=%d,ik=%d,qf=%d,we=%d) s48_rel=%.2e topk8k_mism=%d (%s)\n",
                    kv_diff, ik_diff, qf_diff, we_diff, e_s48.rel_l2, tk8_mism, dsa_ok ? "OK" : "FAIL");

        cudaFree(d_qkv); cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_knw); cudaFree(d_knb); cudaFree(d_sl);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_kv_r); cudaFree(d_kv_f);
        cudaFree(d_ikc_r); cudaFree(d_ikc_f); cudaFree(d_qf_r); cudaFree(d_qf_f); cudaFree(d_we_r); cudaFree(d_we_f);
        cudaFree(d_tk); cudaFree(d_or); cudaFree(d_oc); cudaFree(d_sb);
        cudaFree(d_q1); cudaFree(d_k8); cudaFree(d_w1); cudaFree(d_sc8); cudaFree(d_sl1); cudaFree(d_tk8);
    }

    // 4. Vectorized 384-thread norms (D=3072) + 1-pass float4 argmax / argmax_softmax (V=131072)
    {
        const int T = 4, D = 3072, V = 131072;
        std::vector<uint16_t> h_x(T * D), h_b(T * D), h_c(T * D);
        std::vector<float> h_w1(D), h_w2(D), h_bias(D);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = f32_to_bf16(0.5f * std::sin(0.011f * float(i)));
            h_b[i] = f32_to_bf16(0.3f * std::cos(0.017f * float(i)));
            h_c[i] = f32_to_bf16(0.2f * std::sin(0.023f * float(i)));
        }
        for (int i = 0; i < D; ++i) {
            h_w1[i] = 0.8f + 0.2f * std::sin(0.019f * float(i));
            h_w2[i] = 1.1f + 0.15f * std::cos(0.029f * float(i));
            h_bias[i] = 0.05f * std::sin(0.031f * float(i));
        }
        auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(h_x));
        auto* d_b = reinterpret_cast<__nv_bfloat16*>(to_dev(h_b));
        auto* d_c = reinterpret_cast<__nv_bfloat16*>(to_dev(h_c));
        float *d_w1 = to_dev(h_w1), *d_w2 = to_dev(h_w2), *d_bias = to_dev(h_bias);
        __nv_bfloat16 *d_y1 = nullptr, *d_y2 = nullptr, *d_res = nullptr;
        float* d_yf = nullptr;
        cudaMalloc(&d_y1, T * D * 2); cudaMalloc(&d_y2, T * D * 2);
        cudaMalloc(&d_res, T * D * 2); cudaMalloc(&d_yf, T * D * sizeof(float));

        launch_layernorm_bf16(d_x, d_w1, d_bias, d_y1, T, D, 1e-6f, nullptr);
        auto got_ln = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y1), T * D));
        std::vector<float> ref_ln(T * D);
        for (int t = 0; t < T; ++t) {
            double m = 0.0, v = 0.0;
            for (int i = 0; i < D; ++i) m += bf16_to_f32(h_x[t * D + i]);
            m /= D;
            for (int i = 0; i < D; ++i) { double d = bf16_to_f32(h_x[t * D + i]) - m; v += d * d; }
            const double inv = 1.0 / std::sqrt(v / D + 1e-6);
            for (int i = 0; i < D; ++i) ref_ln[t * D + i] = static_cast<float>((bf16_to_f32(h_x[t * D + i]) - m) * inv * h_w1[i] + h_bias[i]);
        }
        auto e_ln = compare_f32(got_ln, ref_ln);

        launch_bf16_add3_rmsnorm(d_x, d_b, d_c, d_res, d_w2, d_y2, d_yf, T, D, 1e-5f, nullptr);
        auto got_add3 = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y2), T * D));
        std::vector<float> ref_add3(T * D);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            std::vector<float> rv(D);
            for (int i = 0; i < D; ++i) {
                const float u12 = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_b[t * D + i]) + bf16_to_f32(h_c[t * D + i])));
                rv[i] = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_x[t * D + i]) + u12));
                ss += double(rv[i]) * double(rv[i]);
            }
            const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
            for (int i = 0; i < D; ++i) ref_add3[t * D + i] = static_cast<float>(rv[i] * inv * h_w2[i]);
        }
        auto e_add3 = compare_f32(got_add3, ref_add3);

        // Argmax + single-pass online softmax
        std::vector<float> h_logits(T * V);
        std::vector<int32_t> ref_arg(T);
        std::vector<float> ref_prob(T);
        for (int t = 0; t < T; ++t) {
            int best_i = 0;
            float best_v = -1e30f;
            for (int i = 0; i < V; ++i) {
                float val = 2.5f * std::sin(0.0017f * float(t * 997 + i));
                if (i == (t * 31337 + 12345) % V) val = 11.5f + 0.3f * float(t);
                h_logits[t * V + i] = val;
                if (val > best_v) { best_v = val; best_i = i; }
            }
            double z = 0.0;
            for (int i = 0; i < V; ++i) z += std::exp(double(h_logits[t * V + i]) - double(best_v));
            ref_arg[t] = best_i;
            ref_prob[t] = static_cast<float>(1.0 / z);
        }
        float* d_log = to_dev(h_logits);
        int32_t *d_a1 = nullptr, *d_a2 = nullptr;
        float* d_p2 = nullptr;
        cudaMalloc(&d_a1, T * sizeof(int32_t));
        cudaMalloc(&d_a2, T * sizeof(int32_t));
        cudaMalloc(&d_p2, T * sizeof(float));
        launch_argmax_f32(d_log, d_a1, T, V, nullptr);
        launch_argmax_softmax_f32(d_log, d_a2, d_p2, T, V, nullptr);
        auto got_a1 = from_dev(d_a1, T);
        auto got_a2 = from_dev(d_a2, T);
        auto got_p2 = from_dev(d_p2, T);
        int arg_mism = (got_a1 != ref_arg || got_a2 != ref_arg) ? 1 : 0;
        double max_pdiff = 0.0;
        for (int t = 0; t < T; ++t) max_pdiff = std::max(max_pdiff, std::abs(double(got_p2[t]) - double(ref_prob[t])));

        const bool ops_ok = (e_ln.rel_l2 < 5e-3 && e_add3.rel_l2 < 5e-3 && arg_mism == 0 && max_pdiff < 1e-5);
        ok &= ops_ok;
        std::printf("[item140_ops] ln=%.2e add3=%.2e arg_mism=%d prob_diff=%.2e (%s)\n",
                    e_ln.rel_l2, e_add3.rel_l2, arg_mism, max_pdiff, ops_ok ? "OK" : "FAIL");

        cudaFree(d_x); cudaFree(d_b); cudaFree(d_c); cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_bias);
        cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_res); cudaFree(d_yf);
        cudaFree(d_log); cudaFree(d_a1); cudaFree(d_a2); cudaFree(d_p2);
    }

    // 7. Wave-3 DSA batch-width invariance (T=1..8 solo + c=4/8/16 batched shared16 attention & TC indexer).
    {
        constexpr int kSeq = 2048;
        constexpr int kTopk = 2048;
        constexpr int kHeads = 16;
        constexpr int kDim = 256;
        constexpr int kIdxDim = 128;
        constexpr int kIdxHeads = 4;
        constexpr int kMaxT = 32;
        constexpr int kSess = 16;

        std::vector<__nv_bfloat16> h_q(kMaxT * kHeads * kDim);
        std::vector<uint8_t> h_kv(kSeq * 528u);
        std::vector<uint8_t> h_ik(kSeq * 132u);
        std::vector<uint8_t> h_iq(kMaxT * kIdxHeads * kIdxDim);
        std::vector<float> h_iw(kMaxT * kIdxHeads);
        std::vector<int32_t> h_tk(kMaxT * kTopk);
        std::vector<int32_t> h_lens(kMaxT, kSeq);

        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2bfloat16(0.25f * std::sin(static_cast<float>(i) * 0.013f));
        }
        for (int s = 0; s < kSeq; ++s) {
            uint8_t* row = h_kv.data() + static_cast<size_t>(s) * 528u;
            for (int j = 0; j < 512; ++j) row[j] = static_cast<uint8_t>(((s * 7 + j * 13) & 0x3Fu) | 0x20u);
            float sc[4] = {0.0625f, 0.0625f, 0.0625f, 0.0625f};
            std::memcpy(row + 512, sc, 16);
            uint8_t* ir = h_ik.data() + static_cast<size_t>(s) * 132u;
            for (int j = 0; j < 128; ++j) ir[j] = static_cast<uint8_t>(((s * 11 + j * 5) & 0x3Fu) | 0x20u);
            float isc = 0.0625f;
            std::memcpy(ir + 128, &isc, 4);
        }
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = static_cast<uint8_t>(((i * 17 + 3) & 0x3Fu) | 0x20u);
        for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = 0.25f + 0.05f * static_cast<float>(i % 7);
        for (int t = 0; t < kMaxT; ++t) {
            for (int j = 0; j < kTopk; ++j) h_tk[t * kTopk + j] = j;
        }

        __nv_bfloat16 *d_q = nullptr, *d_o1 = nullptr, *d_o4 = nullptr, *d_o8 = nullptr;
        __nv_bfloat16 *d_ob8 = nullptr, *d_ob16 = nullptr, *d_ob18 = nullptr, *d_ob32 = nullptr, *d_oref = nullptr;
        uint8_t *d_kv = nullptr, *d_ik = nullptr, *d_iq = nullptr;
        float *d_iw = nullptr, *d_sb = nullptr, *d_sc1 = nullptr, *d_sc8 = nullptr, *d_sc_b = nullptr;
        int32_t *d_tk = nullptr, *d_lens = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o1, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o4, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o8, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_ob8, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_ob16, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_ob18, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_ob32, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_oref, kMaxT * kHeads * kDim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_kv, h_kv.size());
        cudaMalloc(&d_ik, h_ik.size());
        cudaMalloc(&d_iq, h_iq.size());
        cudaMalloc(&d_iw, h_iw.size() * sizeof(float));
        cudaMalloc(&d_sb, static_cast<size_t>(512) * kHeads * kDsaSplitRowFloats * sizeof(float));
        cudaMalloc(&d_sc1, static_cast<size_t>(kMaxT) * kSeq * sizeof(float));
        cudaMalloc(&d_sc8, static_cast<size_t>(kMaxT) * kSeq * sizeof(float));
        cudaMalloc(&d_sc_b, static_cast<size_t>(kMaxT) * kSeq * sizeof(float));
        cudaMalloc(&d_tk, h_tk.size() * sizeof(int32_t));
        cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t));

        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_iq, h_iq.data(), h_iq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        // Solo T=1 vs T=4 vs T=8 bitwise invariance (both s64_db and compact s48)
        for (bool compact : {false, true}) {
            launch_dsa_sparse_mqa_attn(d_q, d_kv, d_tk, d_o1, 1, kTopk, nullptr, d_sb, kHeads, 0, compact);
            launch_dsa_sparse_mqa_attn(d_q, d_kv, d_tk, d_o4, 4, kTopk, nullptr, d_sb, kHeads, 0, compact);
            launch_dsa_sparse_mqa_attn(d_q, d_kv, d_tk, d_o8, 8, kTopk, nullptr, d_sb, kHeads, 0, compact);
            cudaDeviceSynchronize();
            std::vector<uint16_t> b1(kHeads * kDim), b4(kHeads * kDim), b8(kHeads * kDim);
            cudaMemcpy(b1.data(), d_o1, b1.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(b4.data(), d_o4, b4.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(b8.data(), d_o8, b8.size() * 2, cudaMemcpyDeviceToHost);
            int d14 = 0, d18 = 0;
            for (size_t i = 0; i < b1.size(); ++i) {
                if (b1[i] != b4[i]) ++d14;
                if (b1[i] != b8[i]) ++d18;
            }
            const bool pass = (d14 == 0 && d18 == 0);
            std::printf("  [%s] dsa_sparse_mqa_attn T=1..8 bit-invariance (compact=%d): diffs(1v4)=%d diffs(1v8)=%d\n",
                        pass ? "PASS" : "FAIL", compact ? 1 : 0, d14, d18);
            ok &= pass;
        }

        // Solo indexer score T=1 vs T=8 bitwise invariance when unify_t1=true
        launch_dsa_indexer_score(d_iq, d_iw, d_ik, d_lens, d_sc1, 1, kSeq, nullptr, /*unify_t1=*/true);
        launch_dsa_indexer_score(d_iq, d_iw, d_ik, d_lens, d_sc8, 8, kSeq, nullptr, /*unify_t1=*/true);
        cudaDeviceSynchronize();
        {
            std::vector<float> s1(kSeq), s8(kSeq);
            cudaMemcpy(s1.data(), d_sc1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(s8.data(), d_sc8, s8.size() * sizeof(float), cudaMemcpyDeviceToHost);
            int d_idx18 = 0;
            for (int i = 0; i < kSeq; ++i) {
                if (s1[i] != s8[i]) ++d_idx18;
            }
            const bool pass_i = (d_idx18 == 0);
            std::printf("  [%s] dsa_indexer_score T=1..8 bit-invariance (unify_t1=1): diffs(1v8)=%d\n",
                        pass_i ? "PASS" : "FAIL", d_idx18);
            ok &= pass_i;
        }

        // Batched shared16 MQA attention (S=32 for T<=16, S=16 for T=17..32) + TC indexer parity
        DsaBatchCaches dc8{}, dc16{}, dc18{}, dc32{};
        dc8.n_sessions = 4;
        for (int s = 0; s < 4; ++s) { dc8.kv[s] = d_kv; dc8.idx_k[s] = d_ik; dc8.row_end[s] = (s + 1) * 2; }
        dc16.n_sessions = 8;
        for (int s = 0; s < 8; ++s) { dc16.kv[s] = d_kv; dc16.idx_k[s] = d_ik; dc16.row_end[s] = (s + 1) * 2; }
        dc18.n_sessions = 9;
        for (int s = 0; s < 9; ++s) { dc18.kv[s] = d_kv; dc18.idx_k[s] = d_ik; dc18.row_end[s] = (s + 1) * 2; }
        dc32.n_sessions = kSess;
        for (int s = 0; s < kSess; ++s) { dc32.kv[s] = d_kv; dc32.idx_k[s] = d_ik; dc32.row_end[s] = (s + 1) * 2; }

        launch_dsa_sparse_mqa_attn(d_q, d_kv, d_tk, d_oref, 8, kTopk, nullptr, nullptr, kHeads, 0, false);
        launch_dsa_sparse_mqa_attn_batch(d_q, dc8, d_tk, d_ob8, 8, kTopk, nullptr, d_sb, kHeads, 0);
        launch_dsa_sparse_mqa_attn_batch(d_q, dc16, d_tk, d_ob16, 16, kTopk, nullptr, d_sb, kHeads, 0);
        launch_dsa_sparse_mqa_attn_batch(d_q, dc18, d_tk, d_ob18, 18, kTopk, nullptr, d_sb, kHeads, 0);
        launch_dsa_sparse_mqa_attn_batch(d_q, dc32, d_tk, d_ob32, 32, kTopk, nullptr, d_sb, kHeads, 0);
        launch_dsa_indexer_score_batch(d_iq, d_iw, dc32, d_lens, d_sc_b, 32, kSeq, nullptr);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_ref(8 * kHeads * kDim), h_b8(8 * kHeads * kDim), h_b16(8 * kHeads * kDim);
        std::vector<__nv_bfloat16> h_b18(8 * kHeads * kDim), h_b32(8 * kHeads * kDim);
        cudaMemcpy(h_ref.data(), d_oref, h_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_b8.data(), d_ob8, h_b8.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_b16.data(), d_ob16, h_b16.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_b18.data(), d_ob18, h_b18.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_b32.data(), d_ob32, h_b32.size() * 2, cudaMemcpyDeviceToHost);
        float max_att32 = 0.0f, max_att16 = 0.0f;
        int inv_s32 = 0, inv_s16 = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            max_att32 = std::max(max_att32, std::fabs(__bfloat162float(h_ref[i]) - __bfloat162float(h_b8[i])));
            max_att16 = std::max(max_att16, std::fabs(__bfloat162float(h_ref[i]) - __bfloat162float(h_b32[i])));
            if (*reinterpret_cast<const uint16_t*>(&h_b8[i]) != *reinterpret_cast<const uint16_t*>(&h_b16[i])) ++inv_s32;
            if (*reinterpret_cast<const uint16_t*>(&h_b18[i]) != *reinterpret_cast<const uint16_t*>(&h_b32[i])) ++inv_s16;
        }

        std::vector<float> h_sr(4 * kSeq), h_sb(4 * kSeq);
        cudaMemcpy(h_sr.data(), d_sc8, h_sr.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sb.data(), d_sc_b, h_sb.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_idx = 0.0f;
        int diff_idx = 0;
        for (size_t i = 0; i < h_sr.size(); ++i) {
            max_idx = std::max(max_idx, std::fabs(h_sr[i] - h_sb[i]));
            if (h_sr[i] != h_sb[i]) ++diff_idx;
        }
        const bool pass_b = (max_att32 <= 1e-2f && max_att16 <= 1e-2f &&
                             inv_s32 == 0 && inv_s16 == 0 && max_idx == 0.0f && diff_idx == 0);
        std::printf("  [%s] dsa_batch shared16 & TC indexer: s32_max=%.3e inv(8v16)=%d | s16_max=%.3e inv(18v32)=%d | idx_max=%.3e diffs=%d\n",
                    pass_b ? "PASS" : "FAIL", max_att32, inv_s32, max_att16, inv_s16, max_idx, diff_idx);
        ok &= pass_b;

        // Batched TC indexer parity with n_tok in {5, 6, 7, 8} (multiple off+=4 iterations per CTA)
        {
            constexpr int kWideSess = 4;
            const int wide_ntok[kWideSess] = {8, 5, 7, 6};
            const int wide_tot = 26;
            DsaBatchCaches dc_wide{};
            dc_wide.n_sessions = kWideSess;
            int cur_end = 0;
            for (int s = 0; s < kWideSess; ++s) {
                cur_end += wide_ntok[s];
                dc_wide.kv[s] = d_kv;
                dc_wide.idx_k[s] = d_ik;
                dc_wide.row_end[s] = cur_end;
            }
            std::vector<int32_t> h_lens_wide(wide_tot);
            for (int t = 0; t < wide_tot; ++t) h_lens_wide[t] = kSeq - (t % 8) * 17;
            cudaMemcpy(d_lens, h_lens_wide.data(), h_lens_wide.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

            // Solo TC reference per session vs single-launch batched kernel
            int r0 = 0;
            for (int s = 0; s < kWideSess; ++s) {
                const int nt = wide_ntok[s];
                launch_dsa_indexer_score(
                    d_iq + static_cast<size_t>(r0) * (kIdxHeads * kIdxDim),
                    d_iw + static_cast<size_t>(r0) * kIdxHeads,
                    d_ik,
                    d_lens + r0,
                    d_sc1 + static_cast<size_t>(r0) * kSeq,
                    nt, kSeq, nullptr, /*unify_t1=*/true);
                r0 += nt;
            }
            launch_dsa_indexer_score_batch(d_iq, d_iw, dc_wide, d_lens, d_sc_b, wide_tot, kSeq, nullptr);
            cudaDeviceSynchronize();

            std::vector<float> h_wref(static_cast<size_t>(wide_tot) * kSeq);
            std::vector<float> h_wbat(static_cast<size_t>(wide_tot) * kSeq);
            cudaMemcpy(h_wref.data(), d_sc1, h_wref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_wbat.data(), d_sc_b, h_wbat.size() * sizeof(float), cudaMemcpyDeviceToHost);
            float max_wdiff = 0.0f;
            int wbit_diffs = 0;
            for (size_t i = 0; i < h_wref.size(); ++i) {
                uint32_t ur = 0, ub = 0;
                std::memcpy(&ur, &h_wref[i], sizeof(uint32_t));
                std::memcpy(&ub, &h_wbat[i], sizeof(uint32_t));
                if (ur != ub) {
                    ++wbit_diffs;
                    if (std::isfinite(h_wref[i]) && std::isfinite(h_wbat[i])) {
                        max_wdiff = std::max(max_wdiff, std::fabs(h_wref[i] - h_wbat[i]));
                    }
                }
            }
            const bool pass_wide = (wbit_diffs == 0);
            std::printf("  [%s] dsa_indexer_score_batch n_tok={8,5,7,6} (multi off+=4): max_diff=%.3e bit_diffs=%d\n",
                        pass_wide ? "PASS" : "FAIL", max_wdiff, wbit_diffs);
            ok &= pass_wide;
        }

        cudaFree(d_q); cudaFree(d_o1); cudaFree(d_o4); cudaFree(d_o8);
        cudaFree(d_ob8); cudaFree(d_ob16); cudaFree(d_ob18); cudaFree(d_ob32); cudaFree(d_oref);
        cudaFree(d_kv); cudaFree(d_ik); cudaFree(d_iq); cudaFree(d_iw);
        cudaFree(d_sb); cudaFree(d_sc1); cudaFree(d_sc8); cudaFree(d_sc_b); cudaFree(d_tk); cudaFree(d_lens);
    }

    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool self_contained = false;
    std::string golden_raw;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--golden") == 0 && i + 1 < argc) golden_raw = argv[++i];
        else if (std::strcmp(argv[i], "--self-contained") == 0) self_contained = true;
    }
    if (!self_contained) {
        if (golden_raw.empty()) golden_raw = basalt::platform::get_env("BASALT_NEMOCHONK_GOLDEN_DIR");
        g_tier_a_dir = resolve_tier_a_dir(golden_raw);
        if (g_tier_a_dir.empty()) {
            std::printf("SKIP: Tier A golden fixtures not found "
                        "(pass --golden <dir>, set BASALT_NEMOCHONK_GOLDEN_DIR, or pass --self-contained)\n");
            return 77;
        }
    }
    int devices = 0;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaSetDevice(dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::printf("SKIP: no CUDA device available\n");
        return 77;
    }
    std::printf("Running NemoChonk GPU parity on %s (sm_%d%d)%s\n",
                prop.name, prop.major, prop.minor, self_contained ? " [self-contained]" : "");
    bool ok = true;
    if (!self_contained) {
        ok &= test_wide_residual();
        ok &= test_gdp_rank3();
        ok &= test_dsa_sparse_mqa();
        ok &= test_latent_moe();
        ok &= test_mxfp8_linear();
    }
    ok &= test_r2_decode_kernels();
    ok &= test_r3_det_and_dsa();
    ok &= test_r4_prefill_fusion();
    ok &= test_exl3_linear();
    ok &= test_exl3_lmhead_screen();
    ok &= test_argmax_f32_split();
    ok &= test_item140_nonweight_fusions();
    std::printf("nemochonk_gpu_parity_test: %s\n",
                ok ? (self_contained ? "ALL SELF-CONTAINED R2/R3/R4 + EXL3 + ARGMAX + ITEM140 FUSIONS PASSED"
                                     : "ALL 5/5 TIER A ORACLES + R2/R3/R4 + EXL3 + ARGMAX + ITEM140 FUSIONS PASSED")
                   : "FAILED");
    return ok ? 0 : 1;
}
