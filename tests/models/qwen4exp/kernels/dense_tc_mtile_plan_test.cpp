// tests/models/qwen4exp/kernels/dense_tc_mtile_plan_test.cpp - CPU unit tests for dense_tc batched M-tiling
// (BM=16..64) tile, grid, SMEM (<= 49,152 B -> 2 CTAs/SM), and exact NG=6 chunk-order invariants.
#include "basalt/models/qwen4exp/kernels/dense_tc_mtile_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace basalt::kernels::dense_tc_mtile;

int g_fail = 0;

void check(bool cond, const char* msg, int a = 0, int b = 0) {
    if (!cond) {
        std::printf("FAIL: %s (a=%d b=%d)\n", msg, a, b);
        ++g_fail;
    }
}

void test_strides_and_smem_bounds() {
    const int types[] = {8, 11, 12, 13, 14, 21, 23, 42};
    for (int t : types) {
        const int sb = sb_bytes(t);
        check(sb > 0, "valid sb_bytes", t, sb);
        const int rs = chunk_row_stride(sb);
        check(rs % 16 == 0, "chunk_row_stride 16-byte aligned", t, rs);
        check(((rs / 16) & 1) == 1, "chunk_row_stride odd 16B units (bank-conflict free)", t, rs);
        check(rs >= 2 * sb + 15, "chunk_row_stride covers 2*sb + alignment slop", t, rs);

        const int max_gw = (t == 8) ? 2 : 4;
        for (int gw : {1, 2, 4}) {
            const int sm = smem_bytes(sb, gw, t == 21);
            if (gw <= max_gw) {
                check(sm <= kSmemLimit, "single-matrix smem <= 49,152 B (2 CTAs/SM)", t, sm);
            } else {
                check(sm > kSmemLimit, "Q8_0 BM=64 exceeds 49,152 B and is capped", t, sm);
            }
        }
    }

    // Verify all pair combinations stay <= 49,152 B at their allowed max_gw.
    for (int t0 : types) {
        for (int t1 : types) {
            const bool lq = t0 == 11 || t0 == 42 || t0 == 8 || t1 == 11 || t1 == 42 || t1 == 8;
            const int max_gw = lq ? 2 : 4;
            for (int gw : {1, 2, 4}) {
                if (gw > max_gw) continue;
                const int sm = pair_smem_bytes(t0, t1, gw);
                check(sm <= kSmemLimit, "pair smem <= 49,152 B (2 CTAs/SM)", t0 * 100 + t1, sm);
            }
        }
    }
}

void test_plan_selection_and_sm_fill() {
    // mode == 0 or ncols <= 8 must stay disabled (untouched c=1..8 fast path).
    for (int ncols : {1, 2, 4, 8}) {
        const auto p = choose_plan(210, false, 128, ncols, 188, 1);
        check(p.g_w == 0, "ncols <= 8 stays on baseline path", ncols, p.g_w);
    }
    for (int ncols : {16, 32, 64}) {
        const auto p = choose_plan(210, false, 128, ncols, 188, 0);
        check(p.g_w == 0, "mode == 0 stays on baseline path", ncols, p.g_w);
    }

    // Qwen4-35B-A3B dense_tc_one (4096->2048, ntiles=128, Q6_K) on PRO 6000 (188 SMs) and RTX 5090 (170 SMs):
    // must expand CTA count >= sm_count at c=32 and c=64 while keeping SMEM <= 49,152 B.
    for (int sms : {188, 170}) {
        const auto p16 = choose_plan(210, false, 128, 16, sms, 1);
        check(p16.bm == 16 && p16.total_work == 128 && p16.smem <= kSmemLimit, "one c=16 plan", sms, p16.total_work);

        const auto p32 = choose_plan(210, false, 128, 32, sms, 1);
        check(p32.bm == 16 && p32.total_work == 256 && p32.total_work >= sms && p32.smem <= kSmemLimit,
              "one c=32 fills >= sm_count CTAs", sms, p32.total_work);

        const auto p64 = choose_plan(210, false, 128, 64, sms, 1);
        check(p64.bm == 32 && p64.total_work == 256 && p64.total_work >= sms && p64.smem <= kSmemLimit,
              "one c=64 BM=32 fills >= sm_count CTAs", sms, p64.total_work);
        const int g64 = choose_grid(p64.total_work, sms, 2);
        check(g64 == 256 && g64 >= sms, "one c=64 grid >= sm_count", sms, g64);
    }

    // On 82-SM PRO 4500, ntiles=128 already >= 82 SMs, so auto picks widest BM (32 at c=32, 64 at c=64).
    const auto p4500_32 = choose_plan(210, false, 128, 32, 82, 1);
    check(p4500_32.bm == 32 && p4500_32.total_work == 128 && p4500_32.smem <= kSmemLimit, "pro4500 one c=32", 32,
          p4500_32.bm);
    const auto p4500_64 = choose_plan(210, false, 128, 64, 82, 1);
    check(p4500_64.bm == 64 && p4500_64.total_work == 128 && p4500_64.smem <= kSmemLimit, "pro4500 one c=64", 64,
          p4500_64.bm);

    // dense_tc_pair (ntiles=768) and dense_tc_tile (ntiles=512) saturate 2 CTAs/SM -> pick widest BM up to 64.
    for (int ntiles : {512, 768}) {
        const auto p16 = choose_plan(210, false, ntiles, 16, 188, 1);
        const auto p32 = choose_plan(210, false, ntiles, 32, 188, 1);
        const auto p64 = choose_plan(210, false, ntiles, 64, 188, 1);
        check(p16.bm == 16 && p16.smem <= kSmemLimit, "wide c=16 BM=16", ntiles, p16.bm);
        check(p32.bm == 32 && p32.smem <= kSmemLimit, "wide c=32 BM=32", ntiles, p32.bm);
        check(p64.bm == 64 && p64.smem <= kSmemLimit, "wide c=64 BM=64", ntiles, p64.bm);
        check(choose_grid(p64.total_work, 188, 2) == 376, "wide c=64 launches 2 CTAs/SM", ntiles,
              choose_grid(p64.total_work, 188, 2));
    }

    // Explicit autotune overrides (16, 32, 64), including Q8_0 clamping 64 -> 32.
    const auto ov64_q6k = choose_plan(210, false, 128, 64, 188, 64);
    check(ov64_q6k.bm == 64 && ov64_q6k.smem <= kSmemLimit, "explicit BM=64 Q6_K", 64, ov64_q6k.bm);
    const auto ov64_q80 = choose_plan(272, false, 128, 64, 188, 64, 2);
    check(ov64_q80.bm == 32 && ov64_q80.smem <= kSmemLimit, "explicit BM=64 Q8_0 clamped to 32", 32, ov64_q80.bm);
}

void test_one_chunk_bijection_and_exact_fp32_order() {
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (int nchunk = 1; nchunk <= 24; ++nchunk) {
        // 1. Verify one_chunk_of is a bijection on [0, nchunk).
        std::vector<int> seen(nchunk, 0);
        for (int k = 0; k < nchunk; ++k) {
            int j = -1;
            const int c = one_chunk_of(k, nchunk, &j);
            check(c >= 0 && c < nchunk, "one_chunk_of in range", nchunk, c);
            check(j >= 0 && j < 6 && (c % 6) == j, "one_chunk_of j matches c % 6", nchunk, j);
            if (c >= 0 && c < nchunk) ++seen[c];
        }
        for (int c = 0; c < nchunk; ++c) {
            check(seen[c] == 1, "one_chunk_of visits every chunk once", nchunk, c);
        }

        // 2. Verify bitwise FP32 equivalence against 24-warp dense_tc_one_block NG=6 reduction (including -0.0f).
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<float> terms(nchunk);
            for (int c = 0; c < nchunk; ++c) {
                terms[c] = (trial == 0) ? -0.0f : (trial == 1 && c == 0) ? -0.0f : dist(rng);
                if (trial == 1 && c > 0) terms[c] = 0.0f;
            }

            // Reference: dense_tc_one_block<TYPE, 24> (NG = 6 warp groups).
            float ref_grp[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 6; ++j) {
                float acc = 0.0f;
                for (int c = j; c < nchunk; c += 6) acc += terms[c];
                ref_grp[j] = acc;
            }
            float ref = ref_grp[0];
            for (int j = 1; j < 6; ++j) ref += ref_grp[j];

            // Candidate: dense_tc_mtile_block single-warp sequential NG=6 order.
            float a0 = 0.0f, a1 = 0.0f;
            for (int k = 0; k < nchunk; ++k) {
                int j = 0;
                const int c = one_chunk_of(k, nchunk, &j);
                a0 += terms[c];
                if (c + 6 >= nchunk) {
                    a1 = (j == 0) ? a0 : (a1 + a0);
                    a0 = 0.0f;
                }
            }
            const float got = nchunk < 6 ? (a1 + 0.0f) : a1;
            uint32_t rb = 0, gb = 0;
            std::memcpy(&rb, &ref, 4);
            std::memcpy(&gb, &got, 4);
            check(rb == gb, "exact bitwise FP32 parity for NG=6 one_chunk_of", nchunk, trial);
        }
    }
}

}  // namespace

int main() {
    test_strides_and_smem_bounds();
    test_plan_selection_and_sm_fill();
    test_one_chunk_bijection_and_exact_fp32_order();
    if (g_fail != 0) {
        std::printf("FAIL (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
