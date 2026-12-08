// tests/kernels/native_proj_bench.cu - isolated cold-L2 benchmark & accuracy check for prefill::native_proj
// (baseline dequant_f16 + cuBLAS FP16 vs W8A8 INT8 TC dequant_q6k_i8 + i8::gemm_segmented at Qwen4-35B-A3B shapes).
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void l2_scrub_kernel(uint4* __restrict__ buf, size_t n4, uint32_t seed) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t idx = i; idx < n4; idx += stride) {
        const uint32_t v = (uint32_t) idx ^ seed;
        buf[idx] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

struct Q6kWeight {
    std::string name;
    int64_t N, K;
    uint8_t* d_blocks = nullptr;
};

// Synthesize valid deterministic Q6_K blocks (210 B per 256 elements) with realistic Gaussian-like magnitudes.
void make_q6k_weight(Q6kWeight& w, uint32_t seed) {
    const size_t nblocks = (size_t) w.N * (size_t) (w.K / 256);
    std::vector<uint8_t> h(nblocks * 210);
    uint32_t st = seed;
    auto rng = [&]() -> uint32_t {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        return st;
    };
    for (size_t b = 0; b < nblocks; ++b) {
        uint8_t* p = h.data() + b * 210;
        for (int i = 0; i < 192; ++i) p[i] = (uint8_t) (rng() & 0xFFu);
        for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) ((int8_t) ((int) (rng() % 25) - 12));
        // fp16 d ~ 0.002 .. 0.006 (realistic Transformer weight scale)
        const float d = 0.002f + 0.004f * ((float) (rng() & 0xFFFFu) / 65535.0f);
        const __half dh = __float2half_rn(d);
        std::memcpy(p + 208, &dh, 2);
    }
    ck(cudaMalloc(&w.d_blocks, h.size()), "malloc q6k");
    ck(cudaMemcpy(w.d_blocks, h.data(), h.size(), cudaMemcpyHostToDevice), "memcpy q6k");
}

void fill_f16_acts(uint16_t* d_x, int64_t T, int64_t K, uint32_t seed) {
    std::vector<uint16_t> h((size_t) T * (size_t) K);
    uint32_t st = seed;
    for (size_t i = 0; i < h.size(); ++i) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        const float v = ((float) (st & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
        h[i] = __half_as_ushort(__float2half_rn(v));
    }
    ck(cudaMemcpy(d_x, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "memcpy x");
}

struct Accuracy {
    double cosine = 1.0;
    double rel_l2 = 0.0;
};

Accuracy check_accuracy(const float* d_ref, const void* d_cand, bool cand_bf16, int64_t n) {
    const int64_t sample = std::min<int64_t>(n, 262144);
    std::vector<float> href((size_t) sample);
    ck(cudaMemcpy(href.data(), d_ref, (size_t) sample * sizeof(float), cudaMemcpyDeviceToHost), "copy ref");
    std::vector<float> hcand((size_t) sample);
    if (cand_bf16) {
        std::vector<uint16_t> hb((size_t) sample);
        ck(cudaMemcpy(hb.data(), d_cand, (size_t) sample * sizeof(uint16_t), cudaMemcpyDeviceToHost), "copy cand bf16");
        for (int64_t i = 0; i < sample; ++i) {
            const uint32_t u = (uint32_t) hb[(size_t) i] << 16;
            std::memcpy(&hcand[(size_t) i], &u, 4);
        }
    } else {
        ck(cudaMemcpy(hcand.data(), d_cand, (size_t) sample * sizeof(float), cudaMemcpyDeviceToHost), "copy cand f32");
    }
    double dot = 0.0, nr = 0.0, nc = 0.0, diff = 0.0;
    for (int64_t i = 0; i < sample; ++i) {
        const double a = href[(size_t) i], b = hcand[(size_t) i];
        dot += a * b;
        nr += a * a;
        nc += b * b;
        diff += (a - b) * (a - b);
    }
    Accuracy acc;
    acc.cosine = (nr > 0.0 && nc > 0.0) ? dot / std::sqrt(nr * nc) : 1.0;
    acc.rel_l2 = nr > 0.0 ? std::sqrt(diff / nr) : 0.0;
    return acc;
}

}  // namespace

int main(int argc, char** argv) {
    std::string variant = "w8a8_bf16";
    int64_t T = 4096;
    int warmup = 3;
    int iters = 15;
    int l2_flush_mib = 160;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc) variant = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) T = std::atoll(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--l2-flush-mib" && i + 1 < argc) l2_flush_mib = std::atoi(argv[++i]);
    }
    const bool is_ref = (variant == "ref");
    const bool is_bf16 = (variant == "w8a8_bf16");
    if (!is_ref && !is_bf16 && variant != "w8a8_f32") {
        std::fprintf(stderr, "Unknown variant: %s (expected ref, w8a8_f32, w8a8_bf16)\n", variant.c_str());
        return 2;
    }

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");

    // Representative 1-layer Qwen4-35B-A3B (kA3b) dense Q6_K projections (weighted as 3 GDN + 1 QSA + 4 shared,
    // or 1 GDN + 1 QSA + 1 shared composite step):
    // GDN: qkv(8192x2048) + gate(4096x2048), ssm_out(2048x4096)
    // QSA: q(8192x2048) + k(512x2048) + v(512x2048), o(2048x4096)
    // Shared: sgate(512x2048) + sup(512x2048), sdown(2048x512)
    Q6kWeight w_qkv{"gdn_qkv", 8192, 2048}, w_z{"gdn_gate", 4096, 2048}, w_so{"ssm_out", 2048, 4096};
    Q6kWeight w_q{"qsa_q", 8192, 2048}, w_k{"qsa_k", 512, 2048}, w_v{"qsa_v", 512, 2048}, w_o{"qsa_o", 2048, 4096};
    Q6kWeight w_sg{"sh_gate", 512, 2048}, w_su{"sh_up", 512, 2048}, w_sd{"sh_down", 2048, 512};
    uint32_t seed = 1001;
    for (Q6kWeight* w : {&w_qkv, &w_z, &w_so, &w_q, &w_k, &w_v, &w_o, &w_sg, &w_su, &w_sd}) {
        make_q6k_weight(*w, seed += 97);
    }

    uint16_t *d_x2048 = nullptr, *d_x4096 = nullptr, *d_x512 = nullptr;
    ck(cudaMalloc(&d_x2048, (size_t) T * 2048 * sizeof(uint16_t)), "x2048");
    ck(cudaMalloc(&d_x4096, (size_t) T * 4096 * sizeof(uint16_t)), "x4096");
    ck(cudaMalloc(&d_x512, (size_t) T * 512 * sizeof(uint16_t)), "x512");
    fill_f16_acts(d_x2048, T, 2048, 42);
    fill_f16_acts(d_x4096, T, 4096, 43);
    fill_f16_acts(d_x512, T, 512, 44);

    float *d_y8192 = nullptr, *d_y4096 = nullptr, *d_y2048 = nullptr, *d_y512a = nullptr, *d_y512b = nullptr;
    float* d_yref = nullptr;
    ck(cudaMalloc(&d_y8192, (size_t) T * 8192 * sizeof(float)), "y8192");
    ck(cudaMalloc(&d_y4096, (size_t) T * 4096 * sizeof(float)), "y4096");
    ck(cudaMalloc(&d_y2048, (size_t) T * 2048 * sizeof(float)), "y2048");
    ck(cudaMalloc(&d_y512a, (size_t) T * 512 * sizeof(float)), "y512a");
    ck(cudaMalloc(&d_y512b, (size_t) T * 512 * sizeof(float)), "y512b");
    ck(cudaMalloc(&d_yref, (size_t) T * 8192 * sizeof(float)), "yref");

    // Gemm with 40 MiB scratch + 32 MiB workspace + INT8 activation plane
    uint16_t* d_scratch = nullptr;
    void *d_ws = nullptr, *d_i8_act = nullptr;
    constexpr int64_t kScratchElems = 20LL * 1024 * 1024;  // 40 MiB
    constexpr size_t kWsBytes = 32ULL << 20;
    const size_t i8_bytes = basalt::prefill::i8::plane_bytes(T, 4096);
    ck(cudaMalloc(&d_scratch, (size_t) kScratchElems * sizeof(uint16_t)), "scratch");
    ck(cudaMalloc(&d_ws, kWsBytes), "ws");
    ck(cudaMalloc(&d_i8_act, i8_bytes), "i8_act");

    basalt::prefill::Gemm gm;
    std::string err;
    if (!gm.init_external(stream, d_scratch, kScratchElems, d_ws, kWsBytes, err)) {
        std::fprintf(stderr, "Gemm init failed: %s\n", err.c_str());
        return 1;
    }
    gm.bind_i8(d_i8_act, i8_bytes);

    uint4* d_l2 = nullptr;
    const size_t l2_n4 = (size_t) std::max(l2_flush_mib, 0) * (1024ULL * 1024ULL) / sizeof(uint4);
    if (l2_n4 > 0) ck(cudaMalloc(&d_l2, l2_n4 * sizeof(uint4)), "l2");

    auto run_ref_pass = [&]() {
        // 3x GDN + 1x QSA + 4x Shared (exact Qwen4-35B-A3B 3:1 GDN:QSA layer mix!)
        for (int g = 0; g < 3; ++g) {
            gm.native(d_x2048, 14, w_qkv.d_blocks, d_y8192, T, w_qkv.N, w_qkv.K);
            gm.native(d_x2048, 14, w_z.d_blocks, d_y4096, T, w_z.N, w_z.K);
            gm.native(d_x4096, 14, w_so.d_blocks, d_y2048, T, w_so.N, w_so.K);
        }
        gm.native(d_x2048, 14, w_k.d_blocks, d_y512a, T, w_k.N, w_k.K);
        gm.native(d_x2048, 14, w_v.d_blocks, d_y512b, T, w_v.N, w_v.K);
        gm.native(d_x2048, 14, w_q.d_blocks, d_y8192, T, w_q.N, w_q.K);
        gm.native(d_x4096, 14, w_o.d_blocks, d_y2048, T, w_o.N, w_o.K);
        for (int sh = 0; sh < 4; ++sh) {
            gm.native(d_x2048, 14, w_sg.d_blocks, d_y512a, T, w_sg.N, w_sg.K);
            gm.native(d_x2048, 14, w_su.d_blocks, d_y512b, T, w_su.N, w_su.K);
            gm.native(d_x512, 14, w_sd.d_blocks, d_y2048, T, w_sd.N, w_sd.K);
        }
    };

    auto run_w8a8_pass = [&](basalt::prefill::i8::Epilogue epi) {
        using Out = basalt::prefill::Gemm::NativeI8Out;
        for (int g = 0; g < 3; ++g) {
            const Out gdn_in[2] = {{14, w_qkv.d_blocks, w_qkv.N, d_y8192, 0},
                                   {14, w_z.d_blocks, w_z.N, d_y4096, 0}};
            gm.native_i8_multi(d_x2048, 1, T, 2048, gdn_in, 2, epi);
            const Out gdn_out[1] = {{14, w_so.d_blocks, w_so.N, d_y2048, 0}};
            gm.native_i8_multi(d_x4096, 1, T, 4096, gdn_out, 1, epi);
        }
        const Out qsa_in[3] = {{14, w_k.d_blocks, w_k.N, d_y512a, 0},
                               {14, w_v.d_blocks, w_v.N, d_y512b, 0},
                               {14, w_q.d_blocks, w_q.N, d_y8192, 0}};
        gm.native_i8_multi(d_x2048, 1, T, 2048, qsa_in, 3, basalt::prefill::i8::Epilogue::Store);
        const Out qsa_out[1] = {{14, w_o.d_blocks, w_o.N, d_y2048, 0}};
        gm.native_i8_multi(d_x4096, 1, T, 4096, qsa_out, 1, epi);
        for (int sh = 0; sh < 4; ++sh) {
            const Out sh_in[2] = {{14, w_sg.d_blocks, w_sg.N, d_y512a, 0},
                                  {14, w_su.d_blocks, w_su.N, d_y512b, 0}};
            gm.native_i8_multi(d_x2048, 1, T, 2048, sh_in, 2, epi);
            const Out sh_out[1] = {{14, w_sd.d_blocks, w_sd.N, d_y2048, 0}};
            gm.native_i8_multi(d_x512, 1, T, 512, sh_out, 1, epi);
        }
    };

    // Accuracy check against FP16 cuBLAS reference on gdn_qkv (8192x2048)
    gm.native(d_x2048, 14, w_qkv.d_blocks, d_yref, T, w_qkv.N, w_qkv.K);
    Accuracy acc;
    if (!is_ref) {
        const basalt::prefill::Gemm::NativeI8Out o{14, w_qkv.d_blocks, w_qkv.N, d_y8192, 0};
        const auto epi = is_bf16 ? basalt::prefill::i8::Epilogue::StoreBF16 : basalt::prefill::i8::Epilogue::Store;
        if (!gm.native_i8_multi(d_x2048, 1, T, 2048, &o, 1, epi)) {
            std::fprintf(stderr, "native_i8_multi returned false!\n");
            return 1;
        }
        ck(cudaStreamSynchronize(stream), "sync acc");
        acc = check_accuracy(d_yref, d_y8192, is_bf16, T * w_qkv.N);
    }

    auto run_once = [&]() {
        if (is_ref) run_ref_pass();
        else run_w8a8_pass(is_bf16 ? basalt::prefill::i8::Epilogue::StoreBF16 : basalt::prefill::i8::Epilogue::Store);
    };

    for (int i = 0; i < warmup; ++i) {
        if (l2_n4 > 0) l2_scrub_kernel<<<512, 256, 0, stream>>>(d_l2, l2_n4, (uint32_t) i);
        run_once();
    }
    ck(cudaStreamSynchronize(stream), "sync warmup");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    std::vector<double> samples_us;
    samples_us.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        if (l2_n4 > 0) l2_scrub_kernel<<<512, 256, 0, stream>>>(d_l2, l2_n4, (uint32_t) (i + 100));
        ck(cudaEventRecord(ev0, stream), "rec0");
        run_once();
        ck(cudaEventRecord(ev1, stream), "rec1");
        ck(cudaEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        samples_us.push_back((double) ms * 1000.0);
    }
    std::sort(samples_us.begin(), samples_us.end());
    const double med_us = samples_us[samples_us.size() / 2];
    // Full 40-layer Qwen4-35B-A3B has 10x this 4-layer composite block (30 GDN + 10 QSA + 40 shared)
    std::printf(
        "{\"variant\":\"%s\",\"tokens\":%lld,\"iters\":%d,\"l2_flush_mib\":%d,"
        "\"median_us\":%.2f,\"full_40l_ms\":%.3f,\"cosine\":%.6f,\"rel_l2\":%.6f}\n",
        variant.c_str(), (long long) T, iters, l2_flush_mib, med_us, med_us * 10.0 / 1000.0, acc.cosine, acc.rel_l2);
    return 0;
}
