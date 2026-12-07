// include/basalt/models/qwen4exp/kernels/dense_tc_mtile_plan.hpp - host/device tile, grid, and SMEM planning
// for batched M-tiling (BM=16..64) with <= 49,152 B SMEM (2 CTAs/SM on sm_120) in dense_tc.
#pragma once

#include <algorithm>
#include <cstddef>

#ifdef __CUDACC__
#define BASALT_DTC_HD __host__ __device__
#else
#define BASALT_DTC_HD
#endif

namespace basalt::kernels::dense_tc_mtile {

constexpr int kSmemLimit = 49152;    // <= 48 KiB dynamic SMEM -> 2 CTAs/SM on 101,376 B sm_120
constexpr int kStages = 4;           // 4-stage 512-value chunk pipeline
constexpr int kThreads = 256;        // 8 warps = 2 M-halves x 4 half-super-blocks
constexpr int kTileRows = 16;        // rows per output tile (mma.m16n8)
constexpr int kIq3sGridBytes = 2048; // 512 x uint32_t IQ3_S codebook in SMEM

BASALT_DTC_HD constexpr int sb_bytes(int type) noexcept {
    return type == 8  ? 272 :
           type == 12 ? 144 :
           type == 13 ? 176 :
           type == 14 ? 210 :
           type == 23 ? 136 :
           type == 21 ? 110 :
           type == 11 ? 110 :
           type == 42 ? 72  : 0;
}

// One 512-value chunk (two super-blocks) of a row from the 16-byte aligned unit holding its first byte,
// padded to an odd number of 16-byte units so the 8 rows a fragment load touches hit distinct SMEM banks.
BASALT_DTC_HD constexpr int chunk_row_stride(int sb) noexcept {
    const int r = (2 * sb + 15 + 15) & ~15;
    return ((r / 16) & 1) ? r : r + 16;
}

BASALT_DTC_HD constexpr int slot_bytes(int sb) noexcept {
    return kTileRows * chunk_row_stride(sb);
}

// Reduction buffer: 2 M-halves x 4 hb warps x 16 rows x (8 * g_w) cols x 4 bytes = 4096 * g_w bytes.
BASALT_DTC_HD constexpr int red_bytes(int g_w) noexcept {
    return 2 * 4 * kTileRows * (8 * g_w) * 4;
}

BASALT_DTC_HD constexpr int smem_bytes(int max_sb, int g_w, bool has_iq3s) noexcept {
    return kStages * slot_bytes(max_sb) + red_bytes(g_w) + (has_iq3s ? kIq3sGridBytes : 0);
}

BASALT_DTC_HD constexpr int pair_smem_bytes(int type0, int type1, int g_w) noexcept {
    const int sb0 = sb_bytes(type0), sb1 = sb_bytes(type1);
    const int max_sb = sb0 > sb1 ? sb0 : sb1;
    return smem_bytes(max_sb, g_w, type0 == 21 || type1 == 21);
}

// Maps sequential unit index k in [0, nchunk) to chunk index c in dense_tc_one's NG=6 group order:
// j = 0..min(5, nchunk - 1), and within each j, c = j, j + 6, j + 12, ... < nchunk.
BASALT_DTC_HD inline int one_chunk_of(int k, int nchunk, int* out_j = nullptr) noexcept {
    const int q = nchunk / 6;
    const int rem = nchunk - 6 * q;
    const int cut = rem * (q + 1);
    int j = 0, step = 0;
    if (k < cut) {
        j = k / (q + 1);
        step = k - j * (q + 1);
    } else {
        const int kk = k - cut;
        j = rem + kk / q;
        step = kk - (j - rem) * q;
    }
    if (out_j) *out_j = j;
    return j + 6 * step;
}

struct LaunchPlan {
    int g_w = 0;         // column groups of 8 per M-half: 1 (BM=16), 2 (BM=32), 4 (BM=64); 0 = disabled
    int bm = 0;          // columns per CTA work item (16 * g_w)
    int nm_tiles = 0;    // ceil(ncols / bm)
    int total_work = 0;  // ntiles * nm_tiles
    int smem = 0;        // dynamic SMEM bytes (<= kSmemLimit)
};

// Selects g_w in {1, 2, 4} (BM in {16, 32, 64}) for ncols > 8.
// mode == 0: disabled.
// mode == 1: auto (widest BM <= ceil-bucket(ncols) that fits <= kSmemLimit and keeps total_work >= sm_count).
// mode == 16 / 32 / 64: explicit BM override (clamped down to fit <= kSmemLimit and max_gw).
inline LaunchPlan choose_plan(int max_sb, bool has_iq3s, int ntiles, int ncols, int sm_count, int mode,
                              int max_gw = 4) noexcept {
    if (mode == 0 || ncols <= 8 || ntiles <= 0 || max_sb <= 0) return {};
    auto fits = [&](int gw) { return gw <= max_gw && smem_bytes(max_sb, gw, has_iq3s) <= kSmemLimit; };

    int chosen_gw = 0;
    if (mode == 16 || mode == 32 || mode == 64) {
        int want = mode / 16;
        while (want > 1 && !fits(want)) want >>= 1;
        if (fits(want)) chosen_gw = want;
    } else {
        // Candidate g_w from widest to narrowest that isn't needlessly wider than ncols.
        const int max_useful = ncols > 32 ? 4 : (ncols > 16 ? 2 : 1);
        int best_fill = 0;
        for (int gw : {4, 2, 1}) {
            if (gw > max_useful || !fits(gw)) continue;
            const int bm = 16 * gw;
            const int nm = (ncols + bm - 1) / bm;
            if (ntiles * nm >= sm_count) {
                best_fill = gw;
                break;
            }
        }
        if (best_fill != 0) {
            chosen_gw = best_fill;
        } else {
            // Even BM=16 gives fewer CTAs than SMs (e.g., QSA k/v ntiles=32): pick BM=16 for maximum SM fill.
            chosen_gw = fits(1) ? 1 : 0;
        }
    }
    if (chosen_gw == 0) return {};
    const int bm = 16 * chosen_gw;
    const int nm = (ncols + bm - 1) / bm;
    return LaunchPlan{chosen_gw, bm, nm, ntiles * nm, smem_bytes(max_sb, chosen_gw, has_iq3s)};
}

inline int choose_grid(int total_work, int sm_count, int occ) noexcept {
    if (total_work <= 0) return 0;
    const int eff_occ = occ < 1 ? 1 : occ;
    const int cap = eff_occ * (sm_count > 0 ? sm_count : 1);
    return total_work < cap ? total_work : cap;
}

}  // namespace basalt::kernels::dense_tc_mtile

#undef BASALT_DTC_HD
