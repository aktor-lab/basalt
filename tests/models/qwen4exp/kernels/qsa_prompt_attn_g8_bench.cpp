// tests/models/qwen4exp/kernels/qsa_prompt_attn_g8_bench.cpp
// Bitwise kernel parity & cold-L2 microbench for G<=8 int8-KV prompt attention variants
// (`qsa_prompt_attn_g8_screen` vs legacy `prompt_attn_warp_kernel<false>`).
//
// Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
//
// Modes:
//   qsa_prompt_attn_g8_bench --parity
//   qsa_prompt_attn_g8_bench --bench --variant <legacy|g8_auto|g8_pipe_2cta|g8_pipe_occ4_db128|g8_pipe_occ4_1buf|g8_rows2_2cta|g8_rows2_occ3_db128>
//                            --shape <dense2k|sparse4k|full4k|sparse8k|sparse16k|sparse32k> [--iters 30] [--l2-flush-mib 160]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

bool ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        return false;
    }
    return true;
}

template <typename T>
T* upload_vec(const std::vector<T>& h, bool& ok) {
    T* d = nullptr;
    if (!ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "cudaMalloc")) {
        ok = false;
        return nullptr;
    }
    if (!h.empty() && !ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D")) {
        cudaFree(d);
        ok = false;
        return nullptr;
    }
    return d;
}

uint16_t f2h(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

int parse_variant(const std::string& name) {
    if (name == "legacy" || name == "ref" || name == "v0_legacy") return 0;
    if (name == "g8_auto" || name == "auto" || name == "v2_vote_merge1") return 1;
    if (name == "g8_pipe_2cta" || name == "g8_pipe" || name == "pipe") return 2;
    if (name == "g8_rows2_2cta" || name == "g8_rows2" || name == "rows2") return 5;
    std::fprintf(stderr, "Unknown variant: %s\n", name.c_str());
    return -1;
}

struct CaseData {
    k::QsaShapes s;
    int64_t ctx = 0, pos0 = 0, nq = 0, dense_nq = 0, cap = 0;
    int g_heads = 8;
    bool valid = true;
    k::QsaAttnPools pl{};
    int32_t* d_ids = nullptr;
    int32_t* d_steps = nullptr;
    float* d_q = nullptr;
    float* d_q_pad8 = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_cand = nullptr;

    void destroy() {
        cudaFree((void*) pl.k_q);
        cudaFree((void*) pl.v_q);
        cudaFree((void*) pl.k_scale);
        cudaFree((void*) pl.v_scale);
        cudaFree((void*) pl.page_table);
        cudaFree(d_ids);
        cudaFree(d_steps);
        cudaFree(d_q);
        cudaFree(d_q_pad8);
        cudaFree(d_out_ref);
        cudaFree(d_out_cand);
    }
};

CaseData make_case(int g_heads, int64_t ctx, int64_t pos0, int64_t nq, uint32_t seed, bool high_scale_stress = false) {
    CaseData c;
    c.s = k::qsa_real_shapes();
    c.s.n_head_kv = 2;
    c.s.n_head = (int64_t) g_heads * c.s.n_head_kv;
    c.s.head_dim = 256;
    c.g_heads = g_heads;
    c.ctx = ctx;
    c.pos0 = pos0;
    c.nq = nq;
    const int64_t HD = c.s.head_dim, NKV = c.s.n_head_kv, NH = c.s.n_head, PS = c.s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS;
    const int64_t rows = pages * NKV * PS;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);

    std::vector<int8_t> kq((size_t) (rows * HD)), vq((size_t) (rows * HD));
    std::vector<uint16_t> ks((size_t) (rows * 4)), vs((size_t) (rows * 4));
    for (auto& x : kq) x = (int8_t) code(rng);
    for (auto& x : vq) x = (int8_t) code(rng);
    for (auto& x : ks) x = f2h(sc(rng));
    for (auto& x : vs) x = f2h(sc(rng));

    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);

    if (high_scale_stress) {
        for (int64_t kvh = 0; kvh < NKV; ++kvh) {
            const int64_t cell = 15;
            const int64_t row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + (cell % PS);
            vs[(size_t) (row * 4 + 0)] = f2h(512.0f);
            vs[(size_t) (row * 4 + 2)] = f2h(320.0f);
        }
    }

    c.cap = std::max<int64_t>(1, k::qsa_selection_width(ctx, c.s));
    std::vector<int32_t> ids((size_t) (nq * c.cap), 0);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;

    std::vector<int32_t> old_cells;
    bool prefix_still_dense = true;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = pos0 + i;
        const int64_t nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, c.s);
        steps[(size_t) (i * k::kStepCount + k::kStepPos)] = (int32_t) pos;
        steps[(size_t) (i * k::kStepCount + k::kStepNKv)] = (int32_t) nkv;
        steps[(size_t) (i * k::kStepCount + k::kStepNBid)] = (int32_t) (nkv / c.s.idx_block);
        steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = (int32_t) w;
        int32_t* sel = &ids[(size_t) (i * c.cap)];
        if (w == nkv) {
            for (int64_t cell = 0; cell < w; ++cell) sel[cell] = (int32_t) cell;
            if (prefix_still_dense) ++c.dense_nq;
            continue;
        }
        prefix_still_dense = false;
        const int64_t recent = 512;
        const int64_t older = w - recent;
        if (old_cells.size() != (size_t) older) {
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t cell = 0; cell < nkv - recent; ++cell) all[(size_t) cell] = (int32_t) cell;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < std::max<int64_t>(1, older / 32); ++r) {
                const int32_t cand = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), cand) == old_cells.end()) old_cells[(size_t) pick(rng)] = cand;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t cell = nkv - recent; cell < nkv; ++cell) v.push_back((int32_t) cell);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }

    c.pl.k_q = upload_vec(kq, c.valid);
    c.pl.v_q = upload_vec(vq, c.valid);
    c.pl.k_scale = upload_vec(ks, c.valid);
    c.pl.v_scale = upload_vec(vs, c.valid);
    c.pl.page_table = upload_vec(table, c.valid);
    c.d_ids = upload_vec(ids, c.valid);
    c.d_steps = upload_vec(steps, c.valid);
    c.d_q = upload_vec(q, c.valid);

    const int64_t NH8 = 8 * NKV;
    std::vector<float> q_pad8((size_t) (nq * NH8 * HD), 0.0f);
    for (int64_t i = 0; i < nq; ++i) {
        for (int64_t kvh = 0; kvh < NKV; ++kvh) {
            for (int h = 0; h < g_heads; ++h) {
                std::memcpy(&q_pad8[(size_t) ((i * NH8 + kvh * 8 + h) * HD)],
                            &q[(size_t) ((i * NH + kvh * g_heads + h) * HD)], (size_t) HD * sizeof(float));
            }
        }
    }
    c.d_q_pad8 = upload_vec(q_pad8, c.valid);
    if (!ck(cudaMalloc(&c.d_out_ref, (size_t) (nq * NH8 * HD) * sizeof(float) + 64), "cudaMalloc ref")) c.valid = false;
    if (!ck(cudaMalloc(&c.d_out_cand, (size_t) (nq * NH * HD) * sizeof(float) + 64), "cudaMalloc cand")) c.valid = false;
    return c;
}

int64_t compare_bitwise_against_legacy(const CaseData& c, int mode, int64_t& non_finite_out, bool& ok_out) {
    ok_out = true;
    k::QsaShapes s8 = c.s;
    s8.n_head = 8 * c.s.n_head_kv;
    const int64_t HD = c.s.head_dim, NKV = c.s.n_head_kv, NH = c.s.n_head, NH8 = s8.n_head;

    if (!ck(cudaMemset(c.d_out_ref, 0, (size_t) (c.nq * NH8 * HD) * sizeof(float)), "memset ref") ||
        !ck(cudaMemset(c.d_out_cand, 0, (size_t) (c.nq * NH * HD) * sizeof(float)), "memset cand")) {
        ok_out = false;
        return -1;
    }

    if (!k::qsa_prompt_attn_g8_screen(c.d_q_pad8, c.pl, c.d_ids, c.d_steps, c.cap, s8, c.d_out_ref, c.nq, 0, 0,
                                      nullptr)) {
        std::fprintf(stderr, "legacy launch failed\n");
        ok_out = false;
        return -1;
    }
    if (!k::qsa_prompt_attn_g8_screen(c.d_q, c.pl, c.d_ids, c.d_steps, c.cap, c.s, c.d_out_cand, c.nq, c.dense_nq, mode,
                                      nullptr)) {
        std::fprintf(stderr, "candidate mode %d launch failed (G=%d)\n", mode, c.g_heads);
        ok_out = false;
        return -1;
    }
    if (!ck(cudaDeviceSynchronize(), "sync parity")) {
        ok_out = false;
        return -1;
    }

    std::vector<float> ref_h((size_t) (c.nq * NH8 * HD)), cand_h((size_t) (c.nq * NH * HD));
    if (!ck(cudaMemcpy(ref_h.data(), c.d_out_ref, ref_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref") ||
        !ck(cudaMemcpy(cand_h.data(), c.d_out_cand, cand_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H cand")) {
        ok_out = false;
        return -1;
    }

    int64_t diffs = 0;
    int64_t non_fin = 0;
    for (int64_t i = 0; i < c.nq; ++i) {
        for (int64_t kvh = 0; kvh < NKV; ++kvh) {
            for (int h = 0; h < c.g_heads; ++h) {
                const float* rp = &ref_h[(size_t) ((i * NH8 + kvh * 8 + h) * HD)];
                const float* cp = &cand_h[(size_t) ((i * NH + kvh * c.g_heads + h) * HD)];
                for (int64_t d = 0; d < HD; ++d) {
                    if (!std::isfinite(cp[d])) ++non_fin;
                    uint32_t rb = 0, cb = 0;
                    std::memcpy(&rb, &rp[d], 4);
                    std::memcpy(&cb, &cp[d], 4);
                    if (rb != cb) ++diffs;
                }
            }
        }
    }
    non_finite_out = non_fin;
    return diffs;
}

int run_parity_suite() {
    const int g_list[] = {1, 2, 4, 8};
    const int64_t seq_list[] = {4096, 8192, 16384};
    const int modes[] = {1, 2, 5};
    const char* mode_names[] = {"g8_auto", "g8_pipe", "g8_rows2"};
    constexpr int kNumModes = 3;

    int64_t total_cases = 0, total_elems = 0, total_diffs = 0, total_nonfin = 0;
    int fails = 0;

    for (int g : g_list) {
        for (int64_t seq : seq_list) {
            {
                CaseData c = make_case(g, seq, 1984, 131, (uint32_t) (1000 + g * 100 + seq));
                if (!c.valid) { c.destroy(); return 2; }
                for (int mi = 0; mi < kNumModes; ++mi) {
                    int64_t nf = 0;
                    bool ok = true;
                    const int64_t diffs = compare_bitwise_against_legacy(c, modes[mi], nf, ok);
                    total_cases++;
                    total_elems += c.nq * c.s.n_head * c.s.head_dim;
                    if (!ok || diffs != 0 || nf != 0) {
                        std::printf("FAIL mixed G=%d seq=%lld mode=%s ok=%d diffs=%lld nonfin=%lld\n", g,
                                    (long long) seq, mode_names[mi], ok ? 1 : 0, (long long) diffs, (long long) nf);
                        ++fails;
                    } else {
                        total_diffs += diffs;
                        total_nonfin += nf;
                    }
                }
                c.destroy();
            }
            {
                CaseData c = make_case(g, seq, seq - 128, 128, (uint32_t) (2000 + g * 100 + seq));
                if (!c.valid) { c.destroy(); return 2; }
                for (int mi = 0; mi < kNumModes; ++mi) {
                    int64_t nf = 0;
                    bool ok = true;
                    const int64_t diffs = compare_bitwise_against_legacy(c, modes[mi], nf, ok);
                    total_cases++;
                    total_elems += c.nq * c.s.n_head * c.s.head_dim;
                    if (!ok || diffs != 0 || nf != 0) {
                        std::printf("FAIL sparse G=%d seq=%lld mode=%s ok=%d diffs=%lld nonfin=%lld\n", g,
                                    (long long) seq, mode_names[mi], ok ? 1 : 0, (long long) diffs, (long long) nf);
                        ++fails;
                    } else {
                        total_diffs += diffs;
                        total_nonfin += nf;
                    }
                }
                c.destroy();
            }
        }
        {
            CaseData c = make_case(g, 4096, 0, 129, (uint32_t) (3000 + g * 100), true);
            if (!c.valid) { c.destroy(); return 2; }
            for (int mi = 0; mi < kNumModes; ++mi) {
                int64_t nf = 0;
                bool ok = true;
                const int64_t diffs = compare_bitwise_against_legacy(c, modes[mi], nf, ok);
                total_cases++;
                total_elems += c.nq * c.s.n_head * c.s.head_dim;
                if (!ok || diffs != 0 || nf != 0) {
                    std::printf("FAIL dense_stress G=%d mode=%s ok=%d diffs=%lld nonfin=%lld\n", g, mode_names[mi],
                                ok ? 1 : 0, (long long) diffs, (long long) nf);
                    ++fails;
                } else {
                    total_diffs += diffs;
                    total_nonfin += nf;
                }
            }
            c.destroy();
        }
    }

    {
        CaseData c = make_case(8, 4096, 0, 4096, 409608);
        if (!c.valid) { c.destroy(); return 2; }
        for (int mi = 0; mi < kNumModes; ++mi) {
            int64_t nf = 0;
            bool ok = true;
            const int64_t diffs = compare_bitwise_against_legacy(c, modes[mi], nf, ok);
            total_cases++;
            total_elems += c.nq * c.s.n_head * c.s.head_dim;
            if (!ok || diffs != 0 || nf != 0) {
                std::printf("FAIL full4k G=8 mode=%s ok=%d diffs=%lld nonfin=%lld\n", mode_names[mi], ok ? 1 : 0,
                            (long long) diffs, (long long) nf);
                ++fails;
            } else {
                total_diffs += diffs;
                total_nonfin += nf;
            }
        }
        c.destroy();
    }

    std::printf(
        "{\"parity_ok\": %s, \"fails\": %d, \"total_cases\": %lld, \"total_elements\": %lld, "
        "\"total_bit_diffs\": %lld, \"total_nonfinite\": %lld}\n",
        fails == 0 ? "true" : "false", fails, (long long) total_cases, (long long) total_elems,
        (long long) total_diffs, (long long) total_nonfin);
    return fails == 0 ? 0 : 1;
}

int run_bench(const std::string& variant_name, const std::string& shape, int iters, int l2_flush_mib) {
    const int mode = parse_variant(variant_name);
    if (mode < 0) return 2;
    int64_t ctx = 4096, pos0 = 0, nq = 2048;
    int g_heads = 8;
    if (shape == "dense2k") {
        ctx = 4096; pos0 = 0; nq = 2048;
    } else if (shape == "sparse4k") {
        ctx = 4096; pos0 = 2048; nq = 2048;
    } else if (shape == "full4k") {
        ctx = 4096; pos0 = 0; nq = 4096;
    } else if (shape == "sparse8k") {
        ctx = 8192; pos0 = 6144; nq = 2048;
    } else if (shape == "sparse16k") {
        ctx = 16384; pos0 = 14336; nq = 2048;
    } else if (shape == "sparse32k") {
        ctx = 32768; pos0 = 30720; nq = 2048;
    } else {
        std::fprintf(stderr, "Unknown shape: %s\n", shape.c_str());
        return 2;
    }

    CaseData c = make_case(g_heads, ctx, pos0, nq, 7777);
    if (!c.valid) { c.destroy(); return 2; }
    int64_t nf = 0;
    bool parity_launch_ok = true;
    const int64_t bit_diffs = (mode == 0) ? 0 : compare_bitwise_against_legacy(c, mode, nf, parity_launch_ok);
    const bool parity_ok = parity_launch_ok && (bit_diffs == 0 && nf == 0);

    const size_t flush_bytes = (size_t) std::max(0, l2_flush_mib) * 1024ULL * 1024ULL;
    uint8_t* d_flush = nullptr;
    if (flush_bytes > 0 && !ck(cudaMalloc(&d_flush, flush_bytes), "cudaMalloc l2_flush")) {
        c.destroy();
        return 2;
    }

    auto launch_once = [&]() -> bool {
        if (!k::qsa_prompt_attn_g8_screen(c.d_q, c.pl, c.d_ids, c.d_steps, c.cap, c.s, c.d_out_cand, c.nq, c.dense_nq,
                                          mode, nullptr)) {
            std::fprintf(stderr, "launch failed\n");
            return false;
        }
        return true;
    };

    const int warmup = 5;
    for (int i = 0; i < warmup; ++i) {
        if (d_flush && !ck(cudaMemsetAsync(d_flush, i & 0xff, flush_bytes, nullptr), "l2 scrub")) {
            cudaFree(d_flush); c.destroy(); return 2;
        }
        if (!launch_once()) { cudaFree(d_flush); c.destroy(); return 2; }
    }
    if (!ck(cudaDeviceSynchronize(), "warmup sync")) { cudaFree(d_flush); c.destroy(); return 2; }

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (!ck(cudaEventCreate(&e0), "eventCreate") || !ck(cudaEventCreate(&e1), "eventCreate")) {
        if (e0) cudaEventDestroy(e0);
        cudaFree(d_flush); c.destroy(); return 2;
    }
    std::vector<double> samples_us;
    samples_us.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        if (d_flush && !ck(cudaMemsetAsync(d_flush, (i + 17) & 0xff, flush_bytes, nullptr), "l2 scrub")) {
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(d_flush); c.destroy(); return 2;
        }
        if (!ck(cudaEventRecord(e0, nullptr), "eventRecord e0") || !launch_once() ||
            !ck(cudaEventRecord(e1, nullptr), "eventRecord e1") || !ck(cudaEventSynchronize(e1), "eventSync e1")) {
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(d_flush); c.destroy(); return 2;
        }
        float ms = 0.0f;
        if (!ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed")) {
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(d_flush); c.destroy(); return 2;
        }
        samples_us.push_back((double) ms * 1000.0);
    }

    std::sort(samples_us.begin(), samples_us.end());
    const double median_us = samples_us[samples_us.size() / 2];
    const double min_us = samples_us.front();
    double sum_us = 0.0;
    for (double x : samples_us) sum_us += x;
    const double mean_us = sum_us / (double) samples_us.size();

    std::printf(
        "{\"variant\": \"%s\", \"mode\": %d, \"shape\": \"%s\", \"G\": %d, \"ctx\": %lld, \"nq\": %lld, "
        "\"dense_nq\": %lld, \"iters\": %d, \"l2_flush_mib\": %d, \"median_us\": %.3f, \"mean_us\": %.3f, "
        "\"min_us\": %.3f, \"parity_ok\": %s, \"bit_diffs\": %lld, \"nonfinite\": %lld}\n",
        variant_name.c_str(), mode, shape.c_str(), g_heads, (long long) ctx, (long long) nq, (long long) c.dense_nq,
        iters, l2_flush_mib, median_us, mean_us, min_us, parity_ok ? "true" : "false", (long long) bit_diffs,
        (long long) nf);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_flush);
    c.destroy();
    return parity_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool do_parity = false, do_bench = false;
    std::string variant = "g8_auto", shape = "full4k";
    int iters = 30, l2_flush_mib = 160;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--parity") do_parity = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--variant" && i + 1 < argc) variant = argv[++i];
        else if (a == "--shape" && i + 1 < argc) shape = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--l2-flush-mib" && i + 1 < argc) l2_flush_mib = std::atoi(argv[++i]);
    }
    if (do_parity) return run_parity_suite();
    if (do_bench) return run_bench(variant, shape, iters, l2_flush_mib);
    return run_parity_suite();
}
