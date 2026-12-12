// src/models/qwen4exp/kernels/qsa_prompt_attn_g8.cuh
// Bitwise-exact G <= 8 int8-KV prompt attention kernels for Blackwell sm_121a / sm_120a
// (ported from FITQ Items #627/#629 fn_attn_fused8 pipe+rows2 and Basalt Item #674, tuned for GB10 sm_121a):
//   - prompt_attn_warp_g8_pipe_kernel: single-query G <= 8 kernel with zero-MOV aligned mma16816 (avoids
//     +218 MOV/tile HMMA quad-repacking overhead discovered via sm_121a SASS audit), half softmax/rescale/merge
//     (halving MUFU.EX2 & FMUL), vectorized LDS.128 K/V scale loads (2x LDS.128 vs 64x LDS.16), shift==0 fast
//     path, division-free power-of-two page_shift, 0 spills, 0 B stack, 0 bit diffs vs legacy.
//   - prompt_attn_warp_g8_rows2_kernel: 2 dense causal queries packed per 128-thread CTA (100% M=16 TC
//     utilization, 2x fewer K/V loads/dequants/MMAs, zero ids reads), reverse CTA launch order for GB10 48-SM
//     causal wave-tail balance, vectorized LDS.128 K/V scales, shift==0 fast path + exact 2-pass shift0!=shift1,
//     division-free page_shift, 0 spills, 0 B stack, 0 bit diffs vs legacy.
//
// Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
// Included inside `namespace Q4_NS { namespace { ... } }` of qsa_prompt_attn_body.inc when Q4_ENABLE_G8 == 1.

inline int g8_page_shift(int page_size) {
    if (page_size > 0 && (page_size & (page_size - 1)) == 0) {
        return __builtin_ctz((unsigned) page_size);
    }
    return -1;
}

// Precompute physical KV pool row index once per tile (int32_t halves SHFL.SYNC count vs int64_t).
__device__ __forceinline__ int32_t row_of_cell(int cell, const int32_t* __restrict__ page_table, int n_kv_heads,
                                               int page_size, int page_shift, int kvh) {
    if (cell < 0) return -1;
    const int pg_idx = page_shift >= 0 ? (cell >> page_shift) : (cell / page_size);
    const int pg_off = page_shift >= 0 ? (cell & (page_size - 1)) : (cell % page_size);
    const int page = __ldg(page_table + pg_idx);
    return (page * n_kv_heads + kvh) * page_size + pg_off;
}

__device__ __forceinline__ void issue_q8_smem_row(int32_t r, int lane, const int8_t* __restrict__ codes,
                                                  const uint16_t* __restrict__ scales, unsigned dst_saddr) {
    const int c = lane & 15;
    const int lane_hi = lane >> 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = 2 * j + lane_hi;
        const int32_t rr = __shfl_sync(0xffffffffu, r, row);
        const bool ok = rr >= 0;
        const unsigned sa = dst_saddr + (unsigned) swz16(row, KROW, c);
        const void* gm = codes + (ok ? (size_t) (unsigned) rr * HD + (size_t) c * 16 : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gm), "r"(ok ? 16 : 0));
    }
    if (lane < 16) {
        const bool ok = r >= 0;
        const unsigned char* sc = reinterpret_cast<const unsigned char*>(scales);
        const unsigned sa = dst_saddr + (unsigned) (TILE * KROW + lane * 8);
        const void* gm = ok ? (const void*) (sc + (size_t) (unsigned) r * 8) : (const void*) sc;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gm), "r"(ok ? 8 : 0));
    }
}

// Unrolled 256-byte row x 16 cells + 16x8B scales via cp.async, with division-free power-of-two page_shift.
__device__ __forceinline__ void issue_q8_smem_fast(int cell, const int32_t* __restrict__ page_table, int n_kv_heads,
                                                   int page_size, int page_shift, int kvh, int lane,
                                                   const int8_t* __restrict__ codes,
                                                   const uint16_t* __restrict__ scales, unsigned dst_saddr) {
    long long r = -1;
    if (cell >= 0) {
        const int pg_idx = page_shift >= 0 ? (cell >> page_shift) : (cell / page_size);
        const int pg_off = page_shift >= 0 ? (cell & (page_size - 1)) : (cell % page_size);
        const long long page = (long long) __ldg(page_table + pg_idx);
        r = (page * n_kv_heads + kvh) * page_size + pg_off;
    }
    const int c = lane & 15;
    const int lane_hi = lane >> 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = 2 * j + lane_hi;
        const long long rr = __shfl_sync(0xffffffffu, r, row);
        const bool ok = rr >= 0;
        const unsigned sa = dst_saddr + (unsigned) swz16(row, KROW, c);
        const void* gm = codes + (ok ? (size_t) rr * HD + (size_t) c * 16 : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gm), "r"(ok ? 16 : 0));
    }
    if (lane < 16) {
        const bool ok = r >= 0;
        const unsigned char* sc = reinterpret_cast<const unsigned char*>(scales);
        const unsigned sa = dst_saddr + (unsigned) (TILE * KROW + lane * 8);
        const void* gm = ok ? (const void*) (sc + r * 8) : (const void*) sc;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gm), "r"(ok ? 8 : 0));
    }
}

__device__ __forceinline__ uint4 lds_u4(unsigned saddr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(saddr));
    return v;
}

__device__ __forceinline__ uint32_t lds_u32(unsigned saddr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}

// Extract half2 (sc[key][g], sc[key+1][g]) from a 16-byte uint4 holding key's 4 halfs in (x,y) and key+1's in (z,w).
__device__ __forceinline__ __half2 unpack_scale_pair(const uint4& v, int g) {
    const uint32_t w0 = (g < 2) ? v.x : v.y;
    const uint32_t w1 = (g < 2) ? v.z : v.w;
    const uint32_t sel = (g & 1) ? 0x7632u : 0x5410u;
    const uint32_t pk = __byte_perm(w0, w1, sel);
    return *reinterpret_cast<const __half2*>(&pk);
}

// =================================================================================================
// Kernel 1: prompt_attn_warp_g8_pipe_kernel (single-query G <= 8 sparse + small-dense-tail)
// Zero-MOV aligned HMMA (ldsm_x4 on zero-padded S.q[16], aligned o[16][2][4] with rows 8..15 zero),
// half softmax/rescale/merge, 2x LDS.128 K & V scales, shift==0 fast path, div-free page_shift.
// =================================================================================================
struct SmemG8Pipe {
    static constexpr int STAGE = HALF_BYTES;           // 4,224 B (codes + scales)
    alignas(16) unsigned char q[16 * QROW];            // 8,192 B (rows 8..15 zero -> zero-MOV ldsm_x4!)
    alignas(16) unsigned char stage[NWARP][2][STAGE];  // 33,792 B (overlays mrg after loop)
    float qmax[NWARP];                                 // 16 B
    float mw[NWARP][8];                                // 128 B
    float lw[NWARP][8];                                // 128 B
    static constexpr int PASSES = 2;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // 144 floats; 4 * 8 * 144 * 4 = 18,432 B <= 33,792 B
    static constexpr int OSTRIDE1 = HD + 8;            // 264 floats; 4 * 8 * 264 * 4 = 33,792 B == sizeof(stage)
};
static_assert(sizeof(SmemG8Pipe) <= 43008, "42.3 KiB dyn SMEM -> 2 CTAs/SM on 99 KiB Blackwell SM");
static_assert(NWARP * 8 * SmemG8Pipe::OSTRIDE1 * 4 <= sizeof(SmemG8Pipe::stage), "1-pass pipe merge fits in stage");

template <int OPT = 0>
__global__ void __launch_bounds__(THREADS, 2)
    prompt_attn_warp_g8_pipe_kernel(const float* __restrict__ q_base, const int8_t* __restrict__ k_q,
                                    const int8_t* __restrict__ v_q, const uint16_t* __restrict__ k_scale,
                                    const uint16_t* __restrict__ v_scale, const int32_t* __restrict__ page_table,
                                    const int32_t* __restrict__ ids_base, const int32_t* __restrict__ steps,
                                    int n_kv_heads, int page_size, int page_shift, float scale_log2,
                                    float* __restrict__ attn_base, int cap, int g_heads) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemG8Pipe& S = *reinterpret_cast<SmemG8Pipe*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * g_heads;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    {
        const float* q = q_base + (size_t) qi * n_head * HD + (size_t) kvh * g_heads * HD;
        float qm = 0.0f;
        for (int i = t; i < g_heads * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (lane == 0) S.qmax[warp] = qm;
        __syncthreads();
        qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        if (t == 0) S.mw[0][0] = ldexpf(scale_log2, qe - 14);
        for (int r = warp; r < 16; r += NWARP) {
            if (r < g_heads) {
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) {
                    const int d = lane + 32 * k, e = q_position(d);
                    const float v = q[(size_t) r * HD + d] * qup;
                    *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
                }
            } else {
                // Zero-fill rows g_heads..15 with 16-byte vectorized stores (1 store/lane = 512 B/row).
                *reinterpret_cast<uint4*>(S.q + r * QROW + lane * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();
    const float qdown = S.mw[0][0];

    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int32_t* ids = ids_base + (size_t) qi * cap;
    const int n_tiles = (n + TILE - 1) / TILE;
    const unsigned q_sa = smem_addr(S.q);
    const unsigned stg_sa = smem_addr(&S.stage[warp][0][0]);
    constexpr unsigned VOFF = (unsigned) SmemG8Pipe::STAGE;
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        return c < n ? __ldg(ids + c) : -1;
    };

    // Keep aligned 4-float HMMA quads so ptxas emits 0 extra MOVs; rows 8..15 ([2],[3]) stay identically 0.
    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, l0 = 0.0f;

    constexpr bool kUseVote = (OPT >= 10);
    constexpr bool kUseRowCache = (OPT == 3 || OPT == 4 || OPT == 11 || OPT == 13);
    constexpr bool kUsePairedWiden = (OPT == 3 || OPT == 11 || OPT == 13);
    constexpr bool kUseFullTile = (OPT == 12 || OPT == 13);
    constexpr bool kUseMerge1 = (OPT >= 10);

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    int32_t next_arg = -1;
    if constexpr (kUseRowCache) {
        if (my_tiles > 0) {
            const int32_t r0 = row_of_cell(cell_of(warp), page_table, n_kv_heads, page_size, page_shift, kvh);
            issue_q8_smem_row(r0, lane, k_q, k_scale, stg_sa);
            cp_async_commit();
            issue_q8_smem_row(r0, lane, v_q, v_scale, stg_sa + VOFF);
            cp_async_commit();
        } else {
            cp_async_commit();
            cp_async_commit();
        }
        next_arg = my_tiles > 1 ? row_of_cell(cell_of(warp + NWARP), page_table, n_kv_heads, page_size, page_shift, kvh) : -1;
    } else {
        int cell_a = my_tiles > 0 ? cell_of(warp) : -1;
        if (my_tiles > 0) issue_q8_smem_fast(cell_a, page_table, n_kv_heads, page_size, page_shift, kvh, lane, k_q, k_scale, stg_sa);
        cp_async_commit();
        if (my_tiles > 0) issue_q8_smem_fast(cell_a, page_table, n_kv_heads, page_size, page_shift, kvh, lane, v_q, v_scale, stg_sa + VOFF);
        cp_async_commit();
        next_arg = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    }

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
    const int key = 2 * lid;
    const __half* ksc = reinterpret_cast<const __half*>(&S.stage[warp][0][TILE * KROW]);
    const __half* vsc = reinterpret_cast<const __half*>(&S.stage[warp][1][TILE * KROW]);
    const uint4* ksc_u4 = reinterpret_cast<const uint4*>(ksc);
    const uint4* vsc_u4 = reinterpret_cast<const uint4*>(vsc);

    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        cp_async_wait1();
        __syncwarp();

        // Vectorized LDS.128 load of all 4 K-scales for both key pairs (nt=0 and nt=1): 2 LDS.128 vs 16 LDS.16!
        const uint4 ksv0 = kUseVote ? lds_u4(stg_sa + (unsigned) (TILE * KROW + lid * 16)) : ksc_u4[lid];
        const uint4 ksv1 = kUseVote ? lds_u4(stg_sa + (unsigned) (TILE * KROW + (lid + 4) * 16)) : ksc_u4[lid + 4];

        float score[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
            if constexpr (OPT == 2) {
                uint32_t rb[2];
                ldsm_x2(rb, stg_sa + (unsigned) swz16(lane & 15, KROW, g * 4));
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t a[4], rb_next[2], b[2];
                    ldsm_x4(a, q_sa + (unsigned) swz16(a_row, QROW, 2 * kb + (a_mat >> 1)));
                    if (kk + 1 < 4) ldsm_x2(rb_next, stg_sa + (unsigned) swz16(lane & 15, KROW, kb + 1));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], a, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], a, b);
                    if (kk + 1 < 4) { rb[0] = rb_next[0]; rb[1] = rb_next[1]; }
                }
            } else if constexpr (kUsePairedWiden) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t a[4], rb[2], b0[2], b1[2];
                    ldsm_x4(a, q_sa + (unsigned) swz16(a_row, QROW, 2 * kb + (a_mat >> 1)));
                    ldsm_x2(rb, stg_sa + (unsigned) swz16(lane & 15, KROW, kb));
                    widen_codes(rb[0], b0[0], b0[1]);
                    widen_codes(rb[1], b1[0], b1[1]);
                    mma16816(acc[0], a, b0);
                    mma16816(acc[1], a, b1);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t a[4], rb[2], b[2];
                    ldsm_x4(a, q_sa + (unsigned) swz16(a_row, QROW, 2 * kb + (a_mat >> 1)));
                    ldsm_x2(rb, stg_sa + (unsigned) swz16(lane & 15, KROW, kb));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], a, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], a, b);
                }
            }
            const __half2 ks0_h2 = unpack_scale_pair(ksv0, g);
            const __half2 ks1_h2 = unpack_scale_pair(ksv1, g);
            score[0][0] = fmaf(__low2float(ks0_h2), acc[0][0], score[0][0]);
            score[0][1] = fmaf(__high2float(ks0_h2), acc[0][1], score[0][1]);
            score[1][0] = fmaf(__low2float(ks1_h2), acc[1][0], score[1][0]);
            score[1][1] = fmaf(__high2float(ks1_h2), acc[1][1], score[1][1]);
        }
        __syncwarp();
        if (j + 1 < my_tiles) {
            if constexpr (kUseRowCache) issue_q8_smem_row(next_arg, lane, k_q, k_scale, stg_sa);
            else issue_q8_smem_fast(next_arg, page_table, n_kv_heads, page_size, page_shift, kvh, lane, k_q, k_scale, stg_sa);
        }
        cp_async_commit();

        // Half softmax & half O rescale (rows 0..7 only -> halves MUFU.EX2 & FMUL vs legacy!).
        float bm0 = -INFINITY;
        float pr[2][2], bl0 = 0.0f;
        float al0;
        if constexpr (kUseFullTile) {
            if (tile * TILE + TILE <= n) {
                score[0][0] *= qdown;
                score[0][1] *= qdown;
                score[1][0] *= qdown;
                score[1][1] *= qdown;
                bm0 = fmaxf(fmaxf(score[0][0], score[0][1]), fmaxf(score[1][0], score[1][1]));
#pragma unroll
                for (int x = 1; x < 4; x <<= 1) bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
                const float nm0 = fmaxf(m0, bm0);
                al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0);
                m0 = nm0;
                pr[0][0] = ex2(score[0][0] - nm0);
                pr[0][1] = ex2(score[0][1] - nm0);
                pr[1][0] = ex2(score[1][0] - nm0);
                pr[1][1] = ex2(score[1][1] - nm0);
                bl0 = (pr[0][0] + pr[0][1]) + (pr[1][0] + pr[1][1]);
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c = tile * TILE + nt * 8 + key;
                    score[nt][0] = c < n ? score[nt][0] * qdown : -INFINITY;
                    score[nt][1] = c + 1 < n ? score[nt][1] * qdown : -INFINITY;
                    bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                }
#pragma unroll
                for (int x = 1; x < 4; x <<= 1) bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
                const float nm0 = fmaxf(m0, bm0);
                al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0);
                m0 = nm0;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    pr[nt][0] = score[nt][0] == -INFINITY ? 0.0f : ex2(score[nt][0] - nm0);
                    pr[nt][1] = score[nt][1] == -INFINITY ? 0.0f : ex2(score[nt][1] - nm0);
                    bl0 += pr[nt][0] + pr[nt][1];
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c = tile * TILE + nt * 8 + key;
                score[nt][0] = c < n ? score[nt][0] * qdown : -INFINITY;
                score[nt][1] = c + 1 < n ? score[nt][1] * qdown : -INFINITY;
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            }
#pragma unroll
            for (int x = 1; x < 4; x <<= 1) bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            const float nm0 = fmaxf(m0, bm0);
            al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0);
            m0 = nm0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                pr[nt][0] = score[nt][0] == -INFINITY ? 0.0f : ex2(score[nt][0] - nm0);
                pr[nt][1] = score[nt][1] == -INFINITY ? 0.0f : ex2(score[nt][1] - nm0);
                bl0 += pr[nt][0] + pr[nt][1];
            }
        }
        l0 = fmaf(l0, al0, bl0);
        const bool need_rescale = kUseVote ? (j > 0 && !__all_sync(0xffffffffu, al0 == 1.0f))
                                           : !__all_sync(0xffffffffu, al0 == 1.0f);
        if (need_rescale) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                }
        }

        cp_async_wait1();
        __syncwarp();
        uint32_t pa[4];
        __half2 down;
        bool fast_scale;
        if constexpr (kUseVote) {
            const uint32_t pair_u = lds_u32(stg_sa + VOFF + (unsigned) (TILE * KROW + lane * 4));
            const bool lane_gt256 = ((pair_u & 0x7fffu) > 0x5c00u) || (((pair_u >> 16) & 0x7fffu) > 0x5c00u);
            fast_scale = !__any_sync(0xffffffffu, lane_gt256);
            if (fast_scale) {
                pa[0] = pack_h2(pr[0][0], pr[0][1]);
                pa[1] = 0u;
                pa[2] = pack_h2(pr[1][0], pr[1][1]);
                pa[3] = 0u;
                down = __float2half2_rn(1.0f);
            } else {
                const __half2 pair = *reinterpret_cast<const __half2*>(&pair_u);
                float vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
                for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
                int shift = 0;
                while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
                const float up = ldexpf(1.0f, shift);
                pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
                pa[1] = 0u;
                pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
                pa[3] = 0u;
                down = __float2half2_rn(ldexpf(1.0f, -shift));
            }
        } else {
            const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
            float vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
            for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
            fast_scale = (vmax <= 256.0f);
            if (fast_scale) {
                pa[0] = pack_h2(pr[0][0], pr[0][1]);
                pa[1] = 0u;
                pa[2] = pack_h2(pr[1][0], pr[1][1]);
                pa[3] = 0u;
                down = __float2half2_rn(1.0f);
            } else {
                int shift = 0;
                while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
                const float up = ldexpf(1.0f, shift);
                pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
                pa[1] = 0u;
                pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
                pa[3] = 0u;
                down = __float2half2_rn(ldexpf(1.0f, -shift));
            }
        }

        // Vectorized LDS.128 load of all 4 V-scales for keys (2*lid, 2*lid+1) and (8+2*lid, 9+2*lid): 2 LDS.128 vs 64 LDS.16!
        const uint4 vsv0 = kUseVote ? lds_u4(stg_sa + VOFF + (unsigned) (TILE * KROW + lid * 16)) : vsc_u4[lid];
        const uint4 vsv1 = kUseVote ? lds_u4(stg_sa + VOFF + (unsigned) (TILE * KROW + (lid + 4) * 16)) : vsc_u4[lid + 4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            __half2 s01 = unpack_scale_pair(vsv0, g);
            __half2 s89 = unpack_scale_pair(vsv1, g);
            if (!fast_scale) {
                s01 = __hmul2(s01, down);
                s89 = __hmul2(s89, down);
            }
            if constexpr (OPT == 2) {
                uint32_t r0[4], r1[4];
                ldsm_x4_t(r0, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, g * 4 + v_mat2));
                ldsm_x4_t(r1, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, g * 4 + 2 + v_mat2));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t e0, o0, e1, o1;
                    decode_v_pair(r0[2 * h], s01, e0, o0);
                    decode_v_pair(r0[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[g * 4 + h][0], pa, be);
                    mma16816(o[g * 4 + h][1], pa, bo);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t e0, o0, e1, o1;
                    decode_v_pair(r1[2 * h], s01, e0, o0);
                    decode_v_pair(r1[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[g * 4 + 2 + h][0], pa, be);
                    mma16816(o[g * 4 + 2 + h][1], pa, bo);
                }
            } else {
#pragma unroll
                for (int p2 = 0; p2 < 2; ++p2) {
                    const int db = g * 4 + p2 * 2;
                    uint32_t r[4];
                    ldsm_x4_t(r, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, db + v_mat2));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t e0, o0, e1, o1;
                        decode_v_pair(r[2 * h], s01, e0, o0);
                        decode_v_pair(r[2 * h + 1], s89, e1, o1);
                        const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                        mma16816(o[db + h][0], pa, be);
                        mma16816(o[db + h][1], pa, bo);
                    }
                }
            }
        }
        __syncwarp();
        if (j + 1 < my_tiles) {
            if constexpr (kUseRowCache) issue_q8_smem_row(next_arg, lane, v_q, v_scale, stg_sa + VOFF);
            else issue_q8_smem_fast(next_arg, page_table, n_kv_heads, page_size, page_shift, kvh, lane, v_q, v_scale, stg_sa + VOFF);
        }
        cp_async_commit();
        if constexpr (kUseRowCache) {
            next_arg = j + 2 < my_tiles ? row_of_cell(cell_of(warp + (j + 2) * NWARP), page_table, n_kv_heads, page_size, page_shift, kvh) : -1;
        } else {
            next_arg = j + 2 < my_tiles ? cell_of(warp + (j + 2) * NWARP) : -1;
        }
    }
    cp_async_wait0();

    if (lid == 0) S.mw[warp][gid] = m0;
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) l0 += __shfl_xor_sync(0xffffffffu, l0, x);
    if (lid == 0) S.lw[warp][gid] = l0;
    __syncthreads();
    float M0 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) M0 = fmaxf(M0, S.mw[w][gid]);
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    float* attn = attn_base + (size_t) qi * n_head * HD + (size_t) kvh * g_heads * HD;
    constexpr int PASSES = kUseMerge1 ? 1 : SmemG8Pipe::PASSES;
    constexpr int OSTRIDE = kUseMerge1 ? SmemG8Pipe::OSTRIDE1 : SmemG8Pipe::OSTRIDE;
    constexpr int PD = HD / PASSES, PB = 16 / PASSES;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int b = pass * PB; b < (pass + 1) * PB; ++b) {
            if (gid < g_heads) {
                float* r0 = mrg + ((size_t) warp * 8 + gid) * OSTRIDE - pass * PD;
                const int d = 16 * b + 4 * lid;
                *reinterpret_cast<float4*>(r0 + d) =
                    make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
            }
        }
        __syncthreads();
        for (int i = t; i < g_heads * PD / 4; i += THREADS) {
            const int r = i / (PD / 4), dl = (i % (PD / 4)) * 4;
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mww = S.mw[w][r];
                L += mww == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mww - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * 8 + r) * OSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            *reinterpret_cast<float4*>(attn + (size_t) r * HD + pass * PD + dl) =
                make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
        }
    }
}

// =================================================================================================
// Kernel 2: prompt_attn_warp_g8_rows2_kernel (2 dense causal queries packed per CTA)
// 100% M=16 TC utilization, 2x fewer K/V loads/dequants/MMAs, reverse CTA order for GB10 48-SM
// causal tail balance, 2x LDS.128 K & V scales, shift==0 fast path + exact 2-pass shift0!=shift1,
// div-free page_shift, 0 spills, 0 B stack, 0 bit diffs vs legacy.
// =================================================================================================
struct SmemG8Rows2 {
    static constexpr int STAGE = HALF_BYTES;          // 4,224 B
    alignas(16) unsigned char q[16 * QROW];           // 8,192 B: rows 0..7 = r0, rows 8..15 = r1
    alignas(16) unsigned char stage[NWARP][2][STAGE]; // 33,792 B
    float qmax[2][NWARP];                             // 32 B
    float qdown[2];                                   // 8 B
    int n_len[2];                                     // 8 B
    float mw[NWARP][16];                              // 256 B
    float lw[NWARP][16];                              // 256 B
    static constexpr int PASSES = 2;
    static constexpr int OSTRIDE = HD / PASSES + 4;   // 132 floats; 4 * 16 * 132 * 4 = 33,792 B == sizeof(stage)
};
static_assert(NWARP * 16 * SmemG8Rows2::OSTRIDE * 4 <= sizeof(SmemG8Rows2::stage), "rows2 merge fits in stage");

template <int OPT = 0>
__global__ void __launch_bounds__(THREADS, 2)
    prompt_attn_warp_g8_rows2_kernel(const float* __restrict__ q_base, const int8_t* __restrict__ k_q,
                                     const int8_t* __restrict__ v_q, const uint16_t* __restrict__ k_scale,
                                     const uint16_t* __restrict__ v_scale, const int32_t* __restrict__ page_table,
                                     const int32_t* __restrict__ steps, int n_kv_heads, int page_size, int page_shift,
                                     float scale_log2, float* __restrict__ attn_base, int n_dense, int g_heads) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemG8Rows2& S = *reinterpret_cast<SmemG8Rows2*>(smem_raw);
    constexpr bool kInterleavedGrid = (OPT == 3 || OPT >= 10);
    constexpr bool kUseVote = (OPT >= 10);
    constexpr bool kUseRowCache = (OPT == 3 || OPT == 4 || OPT >= 10);
    constexpr bool kUsePairedWiden = (OPT == 3 || OPT >= 10);
    constexpr bool kUseFullTile = (OPT == 12 || OPT == 13);

    int pair_idx, kvh;
    if constexpr (kInterleavedGrid) {
        const int rev = (int) gridDim.x - 1 - (int) blockIdx.x;
        pair_idx = rev / n_kv_heads;
        kvh = rev % n_kv_heads;
    } else {
        pair_idx = (int) gridDim.x - 1 - (int) blockIdx.x;
        kvh = (int) blockIdx.y;
    }
    const int r0 = pair_idx * 2, r1 = r0 + 1;
    const bool has_r1 = r1 < n_dense;
    const int n_head = n_kv_heads * g_heads;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    {
        const float* q0 = q_base + (size_t) r0 * n_head * HD + (size_t) kvh * g_heads * HD;
        const float* q1 = has_r1 ? q_base + (size_t) r1 * n_head * HD + (size_t) kvh * g_heads * HD : nullptr;
        float qm0 = 0.0f, qm1 = 0.0f;
        for (int i = t; i < g_heads * HD; i += THREADS) {
            qm0 = fmaxf(qm0, fabsf(q0[i]));
            if (has_r1) qm1 = fmaxf(qm1, fabsf(q1[i]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffffu, qm0, o));
            qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffffu, qm1, o));
        }
        if (lane == 0) {
            S.qmax[0][warp] = qm0;
            S.qmax[1][warp] = qm1;
        }
        if (t == 0) {
            S.n_len[0] = __ldg(steps + (size_t) r0 * kStepCount + kStepWidth);
            S.n_len[1] = has_r1 ? __ldg(steps + (size_t) r1 * kStepCount + kStepWidth) : 0;
        }
        __syncthreads();
        qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
        qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
        int qe0 = 0, qe1 = 0;
        if (qm0 > 0.0f) frexpf(qm0, &qe0);
        if (qm1 > 0.0f) frexpf(qm1, &qe1);
        const float qup0 = ldexpf(1.0f, 14 - qe0);
        const float qup1 = ldexpf(1.0f, 14 - qe1);
        if (t == 0) {
            S.qdown[0] = ldexpf(scale_log2, qe0 - 14);
            S.qdown[1] = ldexpf(scale_log2, qe1 - 14);
        }
        for (int r = warp; r < 16; r += NWARP) {
            const int h = r & 7;
            const bool is_r1 = r >= 8;
            const bool live = h < g_heads && (!is_r1 || has_r1);
            if (live) {
                const float* qp = is_r1 ? q1 : q0;
                const float qup = is_r1 ? qup1 : qup0;
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) {
                    const int d = lane + 32 * k, e = q_position(d);
                    const float v = qp[(size_t) h * HD + d] * qup;
                    *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
                }
            } else {
                *reinterpret_cast<uint4*>(S.q + r * QROW + lane * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    const int n_hi = S.n_len[0] > S.n_len[1] ? S.n_len[0] : S.n_len[1];
    const int n_tiles = (n_hi + TILE - 1) / TILE;
    const unsigned q_sa = smem_addr(S.q);
    const unsigned stg_sa = smem_addr(&S.stage[warp][0][0]);
    constexpr unsigned VOFF = (unsigned) SmemG8Rows2::STAGE;
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        return c < n_hi ? c : -1;
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    int32_t next_arg = -1;
    if constexpr (kUseRowCache) {
        if (my_tiles > 0) {
            const int32_t r0 = row_of_cell(cell_of(warp), page_table, n_kv_heads, page_size, page_shift, kvh);
            issue_q8_smem_row(r0, lane, k_q, k_scale, stg_sa);
            cp_async_commit();
            issue_q8_smem_row(r0, lane, v_q, v_scale, stg_sa + VOFF);
            cp_async_commit();
        } else {
            cp_async_commit();
            cp_async_commit();
        }
        next_arg = my_tiles > 1 ? row_of_cell(cell_of(warp + NWARP), page_table, n_kv_heads, page_size, page_shift, kvh) : -1;
    } else {
        int cell_a = my_tiles > 0 ? cell_of(warp) : -1;
        if (my_tiles > 0) issue_q8_smem_fast(cell_a, page_table, n_kv_heads, page_size, page_shift, kvh, lane, k_q, k_scale, stg_sa);
        cp_async_commit();
        if (my_tiles > 0) issue_q8_smem_fast(cell_a, page_table, n_kv_heads, page_size, page_shift, kvh, lane, v_q, v_scale, stg_sa + VOFF);
        cp_async_commit();
        next_arg = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    }

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
    const __half* ksc = reinterpret_cast<const __half*>(&S.stage[warp][0][TILE * KROW]);
    const __half* vsc = reinterpret_cast<const __half*>(&S.stage[warp][1][TILE * KROW]);
    const uint4* ksc_u4 = reinterpret_cast<const uint4*>(ksc);
    const uint4* vsc_u4 = reinterpret_cast<const uint4*>(vsc);
    const int n0_h = S.n_len[0], n1_h = S.n_len[1];
    const float qdown0_h = S.qdown[0], qdown1_h = S.qdown[1];

    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        cp_async_wait1();
        __syncwarp();

        const uint4 ksv0 = kUseVote ? lds_u4(stg_sa + (unsigned) (TILE * KROW + lid * 16)) : ksc_u4[lid];
        const uint4 ksv1 = kUseVote ? lds_u4(stg_sa + (unsigned) (TILE * KROW + (lid + 4) * 16)) : ksc_u4[lid + 4];
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
            if constexpr (OPT == 2) {
                uint32_t rb[2];
                ldsm_x2(rb, stg_sa + (unsigned) swz16(lane & 15, KROW, g * 4));
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t a[4], rb_next[2], b[2];
                    ldsm_x4(a, q_sa + (unsigned) swz16(a_row, QROW, 2 * kb + (a_mat >> 1)));
                    if (kk + 1 < 4) ldsm_x2(rb_next, stg_sa + (unsigned) swz16(lane & 15, KROW, kb + 1));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], a, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], a, b);
                    if (kk + 1 < 4) { rb[0] = rb_next[0]; rb[1] = rb_next[1]; }
                }
            } else if constexpr (kUsePairedWiden) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t a[4], rb[2], b0[2], b1[2];
                    ldsm_x4(a, q_sa + (unsigned) swz16(a_row, QROW, 2 * kb + (a_mat >> 1)));
                    ldsm_x2(rb, stg_sa + (unsigned) swz16(lane & 15, KROW, kb));
                    widen_codes(rb[0], b0[0], b0[1]);
                    widen_codes(rb[1], b1[0], b1[1]);
                    mma16816(acc[0], a, b0);
                    mma16816(acc[1], a, b1);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t a[4], rb[2], b[2];
                    ldsm_x4(a, q_sa + (unsigned) swz16(a_row, QROW, 2 * kb + (a_mat >> 1)));
                    ldsm_x2(rb, stg_sa + (unsigned) swz16(lane & 15, KROW, kb));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], a, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], a, b);
                }
            }
            const __half2 ks0_h2 = unpack_scale_pair(ksv0, g);
            const __half2 ks1_h2 = unpack_scale_pair(ksv1, g);
            const float k00 = __low2float(ks0_h2), k01 = __high2float(ks0_h2);
            const float k10 = __low2float(ks1_h2), k11 = __high2float(ks1_h2);
            score[0][0] = fmaf(k00, acc[0][0], score[0][0]);
            score[0][1] = fmaf(k01, acc[0][1], score[0][1]);
            score[0][2] = fmaf(k00, acc[0][2], score[0][2]);
            score[0][3] = fmaf(k01, acc[0][3], score[0][3]);
            score[1][0] = fmaf(k10, acc[1][0], score[1][0]);
            score[1][1] = fmaf(k11, acc[1][1], score[1][1]);
            score[1][2] = fmaf(k10, acc[1][2], score[1][2]);
            score[1][3] = fmaf(k11, acc[1][3], score[1][3]);
        }
        __syncwarp();
        if (j + 1 < my_tiles) {
            if constexpr (kUseRowCache) issue_q8_smem_row(next_arg, lane, k_q, k_scale, stg_sa);
            else issue_q8_smem_fast(next_arg, page_table, n_kv_heads, page_size, page_shift, kvh, lane, k_q, k_scale, stg_sa);
        }
        cp_async_commit();

        const int n0 = (OPT >= 1) ? n0_h : S.n_len[0], n1 = (OPT >= 1) ? n1_h : S.n_len[1];
        const float qdown0 = (OPT >= 1) ? qdown0_h : S.qdown[0], qdown1 = (OPT >= 1) ? qdown1_h : S.qdown[1];
        float bm0 = -INFINITY, bm1 = -INFINITY;
        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
        float al0, al1;
        if constexpr (kUseFullTile) {
            const int n_lo = n0 < n1 ? n0 : n1;
            if (tile * TILE + TILE <= n_lo) {
                score[0][0] *= qdown0; score[0][1] *= qdown0;
                score[1][0] *= qdown0; score[1][1] *= qdown0;
                score[0][2] *= qdown1; score[0][3] *= qdown1;
                score[1][2] *= qdown1; score[1][3] *= qdown1;
                bm0 = fmaxf(fmaxf(score[0][0], score[0][1]), fmaxf(score[1][0], score[1][1]));
                bm1 = fmaxf(fmaxf(score[0][2], score[0][3]), fmaxf(score[1][2], score[1][3]));
#pragma unroll
                for (int x = 1; x < 4; x <<= 1) {
                    bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
                    bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
                }
                const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
                al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0);
                al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
                m0 = nm0;
                m1 = nm1;
                pr[0][0] = ex2(score[0][0] - nm0); pr[0][1] = ex2(score[0][1] - nm0);
                pr[1][0] = ex2(score[1][0] - nm0); pr[1][1] = ex2(score[1][1] - nm0);
                pr[0][2] = ex2(score[0][2] - nm1); pr[0][3] = ex2(score[0][3] - nm1);
                pr[1][2] = ex2(score[1][2] - nm1); pr[1][3] = ex2(score[1][3] - nm1);
                bl0 = (pr[0][0] + pr[0][1]) + (pr[1][0] + pr[1][1]);
                bl1 = (pr[0][2] + pr[0][3]) + (pr[1][2] + pr[1][3]);
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c = tile * TILE + nt * 8 + 2 * lid;
                    score[nt][0] = c < n0 ? score[nt][0] * qdown0 : -INFINITY;
                    score[nt][1] = c + 1 < n0 ? score[nt][1] * qdown0 : -INFINITY;
                    score[nt][2] = c < n1 ? score[nt][2] * qdown1 : -INFINITY;
                    score[nt][3] = c + 1 < n1 ? score[nt][3] * qdown1 : -INFINITY;
                    bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                    bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                }
#pragma unroll
                for (int x = 1; x < 4; x <<= 1) {
                    bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
                    bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
                }
                const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
                al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0);
                al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
                m0 = nm0;
                m1 = nm1;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    pr[nt][0] = score[nt][0] == -INFINITY ? 0.0f : ex2(score[nt][0] - nm0);
                    pr[nt][1] = score[nt][1] == -INFINITY ? 0.0f : ex2(score[nt][1] - nm0);
                    pr[nt][2] = score[nt][2] == -INFINITY ? 0.0f : ex2(score[nt][2] - nm1);
                    pr[nt][3] = score[nt][3] == -INFINITY ? 0.0f : ex2(score[nt][3] - nm1);
                    bl0 += pr[nt][0] + pr[nt][1];
                    bl1 += pr[nt][2] + pr[nt][3];
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c = tile * TILE + nt * 8 + 2 * lid;
                score[nt][0] = c < n0 ? score[nt][0] * qdown0 : -INFINITY;
                score[nt][1] = c + 1 < n0 ? score[nt][1] * qdown0 : -INFINITY;
                score[nt][2] = c < n1 ? score[nt][2] * qdown1 : -INFINITY;
                score[nt][3] = c + 1 < n1 ? score[nt][3] * qdown1 : -INFINITY;
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
#pragma unroll
            for (int x = 1; x < 4; x <<= 1) {
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
            }
            const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
            al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0);
            al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
            m0 = nm0;
            m1 = nm1;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                pr[nt][0] = score[nt][0] == -INFINITY ? 0.0f : ex2(score[nt][0] - nm0);
                pr[nt][1] = score[nt][1] == -INFINITY ? 0.0f : ex2(score[nt][1] - nm0);
                pr[nt][2] = score[nt][2] == -INFINITY ? 0.0f : ex2(score[nt][2] - nm1);
                pr[nt][3] = score[nt][3] == -INFINITY ? 0.0f : ex2(score[nt][3] - nm1);
                bl0 += pr[nt][0] + pr[nt][1];
                bl1 += pr[nt][2] + pr[nt][3];
            }
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        const bool need_rescale = kUseVote ? (j > 0 && !__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f))
                                           : !__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f);
        if (need_rescale) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        cp_async_wait1();
        __syncwarp();
        const uint4 vsv0 = kUseVote ? lds_u4(stg_sa + VOFF + (unsigned) (TILE * KROW + lid * 16)) : vsc_u4[lid];
        const uint4 vsv1 = kUseVote ? lds_u4(stg_sa + VOFF + (unsigned) (TILE * KROW + (lid + 4) * 16)) : vsc_u4[lid + 4];
        bool fast_both = false;
        if constexpr (kUseVote) {
            const uint32_t pair_u = lds_u32(stg_sa + VOFF + (unsigned) (TILE * KROW + lane * 4));
            const int cell_of_pair = tile * TILE + (lane >> 1);
            const bool gt256 = ((pair_u & 0x7fffu) > 0x5c00u) || (((pair_u >> 16) & 0x7fffu) > 0x5c00u);
            fast_both = !__any_sync(0xffffffffu, gt256 && (cell_of_pair < n_hi));
        }
        if (kUseVote && fast_both) {
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const __half2 s01 = unpack_scale_pair(vsv0, g);
                const __half2 s89 = unpack_scale_pair(vsv1, g);
#pragma unroll
                for (int p2 = 0; p2 < 2; ++p2) {
                    const int db = g * 4 + p2 * 2;
                    uint32_t r[4];
                    ldsm_x4_t(r, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, db + v_mat2));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t e0, o0, e1, o1;
                        decode_v_pair(r[2 * h], s01, e0, o0);
                        decode_v_pair(r[2 * h + 1], s89, e1, o1);
                        const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                        mma16816(o[db + h][0], pa, be);
                        mma16816(o[db + h][1], pa, bo);
                    }
                }
            }
        } else {
        const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
        const float pmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
        const int cell_of_pair = tile * TILE + (lane >> 1);
        float vmax0 = cell_of_pair < n0 ? pmax : 0.0f;
        float vmax1 = cell_of_pair < n1 ? pmax : 0.0f;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
            vmax0 = fmaxf(vmax0, __shfl_xor_sync(0xffffffffu, vmax0, x));
            vmax1 = fmaxf(vmax1, __shfl_xor_sync(0xffffffffu, vmax1, x));
        }
        int shift0 = 0, shift1 = 0;
        if (vmax0 > 256.0f) {
            while (shift0 < 14 && ldexpf(vmax0, -shift0) > 256.0f) ++shift0;
        }
        if (vmax1 > 256.0f) {
            while (shift1 < 14 && ldexpf(vmax1, -shift1) > 256.0f) ++shift1;
        }

        const int n_pass = (shift0 == shift1) ? 1 : 2;
        for (int sp = 0; sp < n_pass; ++sp) {
            const int sh = (sp == 0) ? shift0 : shift1;
            const bool no_scale = (sh == 0);
            const float up = no_scale ? 1.0f : ldexpf(1.0f, sh);
            const bool do0 = (n_pass == 1 || sp == 0);
            const bool do1 = (n_pass == 1 || sp == 1);
            uint32_t pa[4];
            pa[0] = do0 ? pack_h2(pr[0][0] * up, pr[0][1] * up) : 0u;
            pa[1] = do1 ? pack_h2(pr[0][2] * up, pr[0][3] * up) : 0u;
            pa[2] = do0 ? pack_h2(pr[1][0] * up, pr[1][1] * up) : 0u;
            pa[3] = do1 ? pack_h2(pr[1][2] * up, pr[1][3] * up) : 0u;
            const __half2 down = no_scale ? __float2half2_rn(1.0f) : __float2half2_rn(ldexpf(1.0f, -sh));
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                __half2 s01 = unpack_scale_pair(vsv0, g);
                __half2 s89 = unpack_scale_pair(vsv1, g);
                if (!no_scale) {
                    s01 = __hmul2(s01, down);
                    s89 = __hmul2(s89, down);
                }
                if constexpr (OPT == 2) {
                    uint32_t r0[4], r1[4];
                    ldsm_x4_t(r0, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, g * 4 + v_mat2));
                    ldsm_x4_t(r1, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, g * 4 + 2 + v_mat2));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t e0, o0, e1, o1;
                        decode_v_pair(r0[2 * h], s01, e0, o0);
                        decode_v_pair(r0[2 * h + 1], s89, e1, o1);
                        const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                        mma16816(o[g * 4 + h][0], pa, be);
                        mma16816(o[g * 4 + h][1], pa, bo);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t e0, o0, e1, o1;
                        decode_v_pair(r1[2 * h], s01, e0, o0);
                        decode_v_pair(r1[2 * h + 1], s89, e1, o1);
                        const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                        mma16816(o[g * 4 + 2 + h][0], pa, be);
                        mma16816(o[g * 4 + 2 + h][1], pa, bo);
                    }
                } else {
#pragma unroll
                    for (int p2 = 0; p2 < 2; ++p2) {
                        const int db = g * 4 + p2 * 2;
                        uint32_t r[4];
                        ldsm_x4_t(r, stg_sa + VOFF + (unsigned) swz16(v_row, KROW, db + v_mat2));
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t e0, o0, e1, o1;
                            decode_v_pair(r[2 * h], s01, e0, o0);
                            decode_v_pair(r[2 * h + 1], s89, e1, o1);
                            const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                            mma16816(o[db + h][0], pa, be);
                            mma16816(o[db + h][1], pa, bo);
                        }
                    }
                }
            }
        }
        }
        __syncwarp();
        if (j + 1 < my_tiles) {
            if constexpr (kUseRowCache) issue_q8_smem_row(next_arg, lane, v_q, v_scale, stg_sa + VOFF);
            else issue_q8_smem_fast(next_arg, page_table, n_kv_heads, page_size, page_shift, kvh, lane, v_q, v_scale, stg_sa + VOFF);
        }
        cp_async_commit();
        if constexpr (kUseRowCache) {
            next_arg = j + 2 < my_tiles ? row_of_cell(cell_of(warp + (j + 2) * NWARP), page_table, n_kv_heads, page_size, page_shift, kvh) : -1;
        } else {
            next_arg = j + 2 < my_tiles ? cell_of(warp + (j + 2) * NWARP) : -1;
        }
    }
    cp_async_wait0();

    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0);
    const float f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    float* attn0 = attn_base + (size_t) r0 * n_head * HD + (size_t) kvh * g_heads * HD;
    float* attn1 = has_r1 ? attn_base + (size_t) r1 * n_head * HD + (size_t) kvh * g_heads * HD : nullptr;
    constexpr int PASSES = SmemG8Rows2::PASSES, OSTRIDE = SmemG8Rows2::OSTRIDE, PD = HD / PASSES, PB = 16 / PASSES;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int b = pass * PB; b < (pass + 1) * PB; ++b) {
            const int d = 16 * b + 4 * lid;
            if (gid < g_heads) {
                float* m0p = mrg + ((size_t) warp * 16 + gid) * OSTRIDE - pass * PD;
                *reinterpret_cast<float4*>(m0p + d) =
                    make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                if (has_r1) {
                    float* m1p = mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE - pass * PD;
                    *reinterpret_cast<float4*>(m1p + d) =
                        make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
                }
            }
        }
        __syncthreads();
        for (int i = t; i < 16 * PD / 4; i += THREADS) {
            const int slot = i / (PD / 4), dl = (i % (PD / 4)) * 4;
            const int q_which = slot >> 3, head = slot & 7;
            if (head >= g_heads || (q_which == 1 && !has_r1)) continue;
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][slot]);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mww = S.mw[w][slot];
                L += mww == -INFINITY ? 0.0f : S.lw[w][slot] * ex2(mww - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * 16 + slot) * OSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            float* dst = (q_which == 0 ? attn0 : attn1) + (size_t) head * HD + pass * PD + dl;
            *reinterpret_cast<float4*>(dst) = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
        }
    }
}

int g8_device_sm_count(int dev) {
    static std::atomic<int> cached[64];
    int v = cached[dev].load(std::memory_order_acquire);
    if (v <= 0) {
        int sm = 48;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
            cudaGetLastError();
            sm = 48;
        }
        cached[dev].store(sm, std::memory_order_release);
        v = sm;
    }
    return v;
}

template <typename KernelFn>
bool g8_optin_smem(std::atomic<bool> (&attr)[64], int dev, KernelFn fn, int bytes) {
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

template <int OPT = 0>
bool launch_g8_pipe(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int g_heads, cudaStream_t st) {
    if (n_q <= 0) return true;
    int dev = 0;
    cudaGetDevice(&dev);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int pshift = g8_page_shift((int) s.page_size);
    static std::atomic<bool> attr_pipe[64];
    const int bytes = (int) sizeof(SmemG8Pipe);
    if (!g8_optin_smem(attr_pipe, dev, prompt_attn_warp_g8_pipe_kernel<OPT>, bytes)) return false;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_warp_g8_pipe_kernel<OPT><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools.k_q, pools.v_q, pools.k_scale, pools.v_scale, pools.page_table,
            ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size, pshift, scale_log2,
            attn + q0 * s.n_head * HD, (int) cap, g_heads);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_g8_pipe: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

template <int OPT = 0>
bool launch_g8_rows2(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s,
                     float* attn, int64_t n_dense, int g_heads, cudaStream_t st) {
    if (n_dense <= 0) return true;
    int dev = 0;
    cudaGetDevice(&dev);
    static std::atomic<bool> attr_r2[64];
    const int bytes = (int) sizeof(SmemG8Rows2);
    if (!g8_optin_smem(attr_r2, dev, prompt_attn_warp_g8_rows2_kernel<OPT>, bytes)) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int pshift = g8_page_shift((int) s.page_size);
    constexpr bool kInterleavedGrid = (OPT == 3 || OPT >= 10);
    const int64_t chunk_max = kInterleavedGrid ? (65534 / std::max<int64_t>(1, s.n_head_kv)) & ~1LL : 65534;
    for (int64_t q0 = 0; q0 < n_dense; q0 += chunk_max) {
        const int64_t nb = n_dense - q0 < chunk_max ? n_dense - q0 : chunk_max;
        const unsigned blocks = (unsigned) ((nb + 1) / 2);
        const dim3 grid = kInterleavedGrid ? dim3(blocks * (unsigned) s.n_head_kv, 1u)
                                           : dim3(blocks, (unsigned) s.n_head_kv);
        prompt_attn_warp_g8_rows2_kernel<OPT><<<grid, THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools.k_q, pools.v_q, pools.k_scale, pools.v_scale, pools.page_table,
            steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size, pshift, scale_log2,
            attn + q0 * s.n_head * HD, (int) nb, g_heads);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_g8_rows2: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

template <int R2_OPT, int PIPE_OPT>
bool launch_g8_auto_pair(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int64_t dense_n_q, int g_heads,
                         int sm_count, cudaStream_t st) {
    if (dense_n_q >= sm_count) {
        if (!launch_g8_rows2<R2_OPT>(q, pools, steps, s, attn, dense_n_q, g_heads, st)) return false;
        if (dense_n_q < n_q) {
            return launch_g8_pipe<PIPE_OPT>(q + dense_n_q * s.n_head * HD, pools, ids + dense_n_q * cap,
                                            steps + dense_n_q * kStepCount, cap, s, attn + dense_n_q * s.n_head * HD,
                                            n_q - dense_n_q, g_heads, st);
        }
        return true;
    }
    return launch_g8_pipe<PIPE_OPT>(q, pools, ids, steps, cap, s, attn, n_q, g_heads, st);
}

bool launch_g8_dispatch(int mode, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                        int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int64_t dense_n_q, int g_heads,
                        cudaStream_t st) {
    if (n_q <= 0) return true;
    if (dense_n_q < 0) dense_n_q = 0;
    if (dense_n_q > n_q) dense_n_q = n_q;
    int dev = 0;
    cudaGetDevice(&dev);
    const int sm_count = g8_device_sm_count(dev);

    // mode 1 (auto, default): SM-count-aware interleaved reverse-CTA rows2<10> on dense prefix (n_dense >= sm_count)
    //                         + VOTE.ANY / 1-pass-merge zero-MOV g8_pipe<10> on sparse/tail.
    // mode 2: g8_pipe<10> only.
    // mode 5: force rows2<10> on dense prefix (n_dense >= 2) + g8_pipe<10> on sparse suffix.
    if (mode == 2) return launch_g8_pipe<10>(q, pools, ids, steps, cap, s, attn, n_q, g_heads, st);
    const bool use_rows2 = (mode == 5 && dense_n_q >= 2) || (mode == 1 && dense_n_q >= sm_count);
    if (use_rows2) {
        if (!launch_g8_rows2<10>(q, pools, steps, s, attn, dense_n_q, g_heads, st)) return false;
        if (dense_n_q < n_q) {
            return launch_g8_pipe<10>(q + dense_n_q * s.n_head * HD, pools, ids + dense_n_q * cap,
                                      steps + dense_n_q * kStepCount, cap, s, attn + dense_n_q * s.n_head * HD,
                                      n_q - dense_n_q, g_heads, st);
        }
        return true;
    }
    return launch_g8_pipe<10>(q, pools, ids, steps, cap, s, attn, n_q, g_heads, st);
}
