// src/models/qwen4exp/kernels/q80_vhead.cu - see include/basalt/models/qwen4exp/kernels/q80_vhead.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q8_0 x q8_1 dot the exact rows repeat.
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"
#include "q80p.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int WARP = 32, WPB = 8;
constexpr int VHIST = 1024;        // bins per column of the block-maximum histogram
constexpr float VBIN = 8.0f;       // bins per logit unit, centred on zero
constexpr int kListCap = 1024;     // rows per block of the exact pass

struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36);

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[8][VHIST];
    float thr[8];
    unsigned done;
    unsigned lcnt[8], ldone;   // q80p_vhead_list's counts and arrivals, cleared by its last block
    unsigned fail;             // the share's input did not come (q80p_vhead_fetch), read by q80p_vhead_list
    unsigned long long best[8]; // --exp q80p_center_seed=1: packed (ordered_f32(cs) << 32) | row_id
};

__device__ __forceinline__ bool f32_finite_bits(float f) {
    return (__float_as_uint(f) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ uint32_t f32_to_ordered(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The split's link (host memory both cards map, q80p_vhead_link_words words): the window's number (written by the
// host), then each card's words, a 64-byte line each, carrying the number of the window they belong to.
constexpr int kLinkSeq = 0;             // the host: this window
constexpr int kLinkIn = 16;             // CUDA0: the window whose input is in the input block
constexpr int kLinkPub = 32;            // CUDA0: the window whose thresholds follow (words 33..40)
constexpr int kLinkDone = 48;           // the peer: the window whose list is in the list block (bit 31: it gave up)
constexpr int kLinkErr = 56;            // CUDA0: the window whose share did not answer
constexpr int kLinkWords = 64;
constexpr unsigned kLinkFail = 0x80000000u;
constexpr unsigned long long kPubWaitNs = 2000000ull;     // a share waits this long for CUDA0's thresholds
constexpr unsigned long long kLinkWaitNs = 200000000ull;  // either card waits this long for the other's input or list
__device__ __forceinline__ unsigned long long dm_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// q80p_vhead_list's host block: the columns' counts, then per column n_out (row, logit bits) pairs
constexpr int kListHead = 16;   // words before the pairs
__host__ __device__ inline size_t list_bytes(int n_out) { return (size_t) kListHead * 4 + (size_t) 8 * n_out * 8; }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// The warp's sums of v[0..M) (M a power of two, 2..16), scattered: lane L ends with the sum of v[(L / (32 / M)) % M].
// Each step trades half of the values with the lane `mask` away and keeps the half its bit selects.
template <int M>
__device__ __forceinline__ float sum_scatter(float (&v)[M], int lane) {
#pragma unroll
    for (int h = M / 2; h >= 1; h /= 2) {
        const int mask = 32 * h / M;
        const bool up = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const float send = up ? v[i] : v[i + h];
            v[i] = (up ? v[i + h] : v[i]) + __shfl_xor_sync(0xffffffff, send, mask);
        }
    }
    float r = v[0];
#pragma unroll
    for (int mask = 16 / M; mask >= 1; mask /= 2) r += __shfl_xor_sync(0xffffffff, r, mask);
    return r;
}

// ---- the layout

// One block of B threads per row: the row is read whole, then written back in the other layout.
template <int B>
__global__ void __launch_bounds__(B) q80p_pack_kernel(uint8_t* __restrict__ w) {
    using P = q80p::Layout<B>;
    uint8_t* row = w + (size_t) blockIdx.x * P::kRowBytes;
    const int b = threadIdx.x;
    const Q80Block* src = reinterpret_cast<const Q80Block*>(row) + b;
    const uint16_t d = *reinterpret_cast<const uint16_t*>(&src->d);
    uint8_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) u[i] = (uint8_t) src->qs[i] ^ 0x80u;
    __syncthreads();
    if constexpr (B == 64) {
        uint32_t hi4[4], lo4[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t h = 0, l = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t a = u[8 * p + j], c = u[8 * p + 4 + j];
                h |= ((a >> 4) | ((c >> 4) << 4)) << (8 * j);
                l |= ((a & 15u) | ((c & 15u) << 4)) << (8 * j);
            }
            hi4[p] = h;
            lo4[p] = l;
        }
        reinterpret_cast<uint16_t*>(row + P::kScales)[b] = d;
        reinterpret_cast<uint4*>(row + P::kHi4)[b] = make_uint4(hi4[0], hi4[1], hi4[2], hi4[3]);
        reinterpret_cast<uint4*>(row + P::kLo4)[b] = make_uint4(lo4[0], lo4[1], lo4[2], lo4[3]);
    } else {
        uint32_t nib[4], top[2], low[2];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t x = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                x |= ((uint32_t) ((u[8 * p + j] >> 2) & 15u) | ((uint32_t) ((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
            nib[p] = x;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t t = 0, l = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t v = u[16 * h + 4 * k + j];
                    t |= (v >> 6) << (8 * j + 2 * k);
                    l |= (v & 3u) << (8 * j + 2 * k);
                }
            top[h] = t;
            low[h] = l;
        }
        reinterpret_cast<uint16_t*>(row + P::kScales)[b] = d;
        reinterpret_cast<uint4*>(row + P::kNib)[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
        reinterpret_cast<uint2*>(row + P::kTop)[b] = make_uint2(top[0], top[1]);
        reinterpret_cast<uint2*>(row + P::kLow)[b] = make_uint2(low[0], low[1]);
    }
}

template <int B>
__global__ void __launch_bounds__(B) q80p_unpack_kernel(uint8_t* __restrict__ w) {
    using P = q80p::Layout<B>;
    uint8_t* row = w + (size_t) blockIdx.x * P::kRowBytes;
    const int b = threadIdx.x;
    int8_t q[32];
    float d;
    P::block_codes(row, b, q, d);
    const uint16_t dh = reinterpret_cast<const uint16_t*>(row + P::kScales)[b];
    __syncthreads();
    Q80Block* dst = reinterpret_cast<Q80Block*>(row) + b;
    *reinterpret_cast<uint16_t*>(&dst->d) = dh;
#pragma unroll
    for (int i = 0; i < 32; ++i) dst->qs[i] = q[i];
}

// ---- exact rows, native_mmvq's arithmetic

// native_mmvq's Q8_0 kernel runs a row on four warps: thread tid takes blocks kbx = tid / 4, += 32, words kqs = 2 (tid
// % 4), kqs + 1.  Lane L stands for its threads L, L + 32, L + 64, L + 96 (virtual threads 0..3: three blocks for 0 and
// 1, two for 2 and 3 when B == 80, or two blocks each when B == 64); their sums are added in the cross-warp order before
// the same xor tree.
template <int B> constexpr int kNch = B == 80 ? 10 : 8;
template <int B>
__device__ __forceinline__ int kb_of(int lane, int c) {
    if constexpr (B == 80) {
        constexpr int off[10] = {0, 32, 64, 8, 40, 72, 16, 48, 24, 56};
        return lane / 4 + off[c];
    } else {
        constexpr int off[8] = {0, 32, 8, 40, 16, 48, 24, 56};
        return lane / 4 + off[c];
    }
}
template <int B>
__device__ __forceinline__ void row_load(const uint8_t* __restrict__ row, int lane,
                                         typename q80p::Layout<B>::Quarter (&r)[kNch<B>]) {
    using P = q80p::Layout<B>;
#pragma unroll
    for (int c = 0; c < kNch<B>; ++c) r[c] = P::template load_quarter<false>(row, kb_of<B>(lane, c), lane % 4);
}
// xe: per column j, q8_1 block b and word pair p, {q[2p], q[2p + 1], the block's scale as float, 0}
template <int B, int NC>
__device__ __forceinline__ void row_dot(const typename q80p::Layout<B>::Quarter (&r)[kNch<B>], const int4* __restrict__ xe,
                                        int lane, float (&out)[NC]) {
    using P = q80p::Layout<B>;
    const int p = lane % 4;
    float s[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int j = 0; j < NC; ++j) s[v][j] = 0.0f;
#pragma unroll
    for (int c = 0; c < kNch<B>; ++c) {
        const int vt = B == 80 ? (c < 3 ? 0 : c < 6 ? 1 : c < 8 ? 2 : 3) : (c >> 1);
        int v0, v1;
        P::codes(r[c], p, v0, v1);
        const int kb = kb_of<B>(lane, c);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int4 e = xe[((size_t) j * B + kb) * 4 + p];
            int sumi = 0;
            sumi = DP4A(v0, e.x, sumi);
            sumi = DP4A(v1, e.y, sumi);
            s[vt][j] += r[c].d * __int_as_float(e.z) * float(sumi);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float t = s[0][j];
#pragma unroll
        for (int v = 1; v < 4; ++v) t += s[v][j];
        out[j] = warp_sum(t);
    }
}

template <int B>
__device__ __forceinline__ void load_xe(const Q81Block* __restrict__ x, int ncols, int4* __restrict__ xe) {
    for (int i = threadIdx.x; i < ncols * B * 4; i += blockDim.x) {
        const Q81Block* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
}

// The exact pass.  Every row and column (k null or 0): one resident wave walks the rows, a warp per row, the next row
// loaded while this one is computed.  Otherwise a slice of rows per block: the (row, column) pairs whose upper bound in
// y reaches the column's threshold, a warp per listed row.
template <int B, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_rows_kernel(const uint8_t* __restrict__ w,
                                                               const Q81Block* __restrict__ x, float* __restrict__ y,
                                                               int n_out, int n_scr, int per_block,
                                                               const int* __restrict__ k,
                                                               const VScratch* __restrict__ vs) {
    using P = q80p::Layout<B>;
    extern __shared__ __align__(16) int4 xe[];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * per_block, r1 = min(n_scr, r0 + per_block);   // the listed rows: the screened ones
    const int keep = k != nullptr ? __ldg(k) : 0;   // set before the launch
    typename P::Quarter cur[kNch<B>];
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        if (row0 < n_out) row_load<B>(w + (size_t) row0 * P::kRowBytes, lane, cur);   // weights: before the wait
        pdl_wait();
        load_xe<B>(x, NC, xe);
        __syncthreads();
        for (int row = row0; row < n_out; row += stride) {
            typename P::Quarter nxt[kNch<B>];
            if (row + stride < n_out) row_load<B>(w + (size_t) (row + stride) * P::kRowBytes, lane, nxt);
            float v[NC];
            row_dot<B, NC>(cur, xe, lane, v);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * n_out + row] = v[j];
#pragma unroll
            for (int c = 0; c < kNch<B>; ++c) cur[c] = nxt[c];
        }
        return;
    }
    pdl_wait();
    load_xe<B>(x, NC, xe);
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * n_out + r0 + i) < thr[j])) m |= 1u << j;   // NaN: scored
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) row_load<B>(w + (size_t) (r0 + (int) (list[warp] & 0xffffu)) * P::kRowBytes, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        typename P::Quarter nxt[kNch<B>];
        if (i + WPB < n) row_load<B>(w + (size_t) (r0 + (int) (list[i + WPB] & 0xffffu)) * P::kRowBytes, lane, nxt);
        float v[NC];
        row_dot<B, NC>(cur, xe, lane, v);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * n_out + r] = v[j];
#pragma unroll
        for (int c = 0; c < kNch<B>; ++c) cur[c] = nxt[c];
    }
}

template <int B>
__device__ __forceinline__ float row_dot_one(const uint8_t* __restrict__ row, const Q81Block* __restrict__ x_col,
                                             int lane) {
    using P = q80p::Layout<B>;
    const int p = lane % 4;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < kNch<B>; ++c) {
        const int vt = B == 80 ? (c < 3 ? 0 : c < 6 ? 1 : c < 8 ? 2 : 3) : (c >> 1);
        const int kb = kb_of<B>(lane, c);
        const typename P::Quarter r = P::template load_quarter<false>(row, kb, p);
        int v0, v1;
        P::codes(r, p, v0, v1);
        const int* q8 = reinterpret_cast<const int*>(x_col[kb].qs) + 2 * p;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&x_col[kb].ds));
        const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
        int sumi = 0;
        sumi = DP4A(v0, __ldg(q8), sumi);
        sumi = DP4A(v1, __ldg(q8 + 1), sumi);
        s[vt] += r.d * dx * float(sumi);
    }
    float t = s[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += s[v];
    return warp_sum(t);
}

// ---- the screen

// Lane L takes blocks L, L + 32 and (L < 16 when B == 80) L + 64 of a row: scales and top 6 bits (B == 80) or top 4 bits (B == 64).
template <int B>
struct ScreenRow {
    static constexpr int kIters = (B + 31) / 32;
    uint4 nib[kIters];
    uint2 top[kIters];
    float d[kIters];
};
template <>
struct ScreenRow<64> {
    static constexpr int kIters = 2;
    uint4 nib[kIters];
    float d[kIters];
};
template <int B>
__device__ __forceinline__ void screen_load(const uint8_t* __restrict__ row, int lane, ScreenRow<B>& r) {
    using P = q80p::Layout<B>;
#pragma unroll
    for (int i = 0; i < ScreenRow<B>::kIters; ++i) {
        const int b = lane + 32 * i;
        if (B % 32 == 0 || b < B) {
            if constexpr (B == 64) {
                r.nib[i] = __ldcs(reinterpret_cast<const uint4*>(row + P::kHi4) + b);
            } else {
                r.nib[i] = __ldcs(reinterpret_cast<const uint4*>(row + P::kNib) + b);
                r.top[i] = __ldcs(reinterpret_cast<const uint2*>(row + P::kTop) + b);
            }
            r.d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row + P::kScales) + b));
        }
    }
}

// Every screened row's upper bound into y (rows [0, n_scr); the entries of the rows past it -inf); each block adds its
// per-column maximum lower bound to the histogram, and the last block turns the histogram into the columns'
// thresholds: the lower edge of the bin holding the K-th largest block maximum, at or below the K-th largest lower bound
// and so at or below the K-th largest exact logit.  Blocks hold disjoint rows, so their maxima are K distinct rows'
// bounds.
// With `pub` (the split's link), the last block also publishes the thresholds there for the window; with `sub` (the
// link, on the share's card), it raises each threshold to the one published for this window, when that comes within
// kPubWaitNs.
template <int B, int NC, bool CENTER_SEED = false>
__global__ void __launch_bounds__(WPB * WARP, (B == 64 || NC < 8) ? 2 : 1) q80p_screen_kernel(const uint8_t* __restrict__ w,
                                                                 const Q81Block* __restrict__ x, float* __restrict__ y,
                                                                 int n_out, int n_scr, const int* __restrict__ k,
                                                                 VScratch* __restrict__ vs, unsigned* pub,
                                                                 const unsigned* sub, const int32_t* __restrict__ seed_tok,
                                                                 int n_seed) {
    using P = q80p::Layout<B>;
    __shared__ __align__(16) int4 sy[NC][2][B];   // a column's codes per block, in two halves
    __shared__ __align__(16) float4 sc[NC][B];    // 6-bit: {4d, -31.625 sum q, 1.5 d sum|q|,0}; 4-bit: {16d, -7.53125 sum q, 7.5 d sum|q|,0}
    __shared__ float wmax[WPB][NC];
    __shared__ float wcmax[WPB][NC];
    __shared__ int wcrow[WPB][NC];
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    ScreenRow<B> cur;
    if (keep != 0 && row0 < n_scr) screen_load<B>(w + (size_t) row0 * P::kRowBytes, lane, cur);   // weights: before the wait
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    if (n_scr < n_out) {     // another card's rows: below every entry of the merged column
        const int nr = n_out - n_scr;
        for (int i = blockIdx.x * blockDim.x + tid; i < NC * nr; i += gridDim.x * blockDim.x)
            y[(size_t) (i / nr) * n_out + n_scr + i % nr] = __int_as_float(0xff800000);
    }
    if (tid < NC) bad[tid] = 0;
    __syncthreads();
    for (int i = tid; i < NC * B; i += blockDim.x) {
        const int j = i / B, b = i % B;
        const Q81Block* blk = x + (size_t) j * B + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0;
        unsigned sabs = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = __ldg(q + t);
            sum = DP4A(v[t], 0x01010101, sum);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v[t]), 0x01010101u, sabs);   // |-128| counts 128
        }
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[j][0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[j][1][b] = make_int4(v[4], v[5], v[6], v[7]);
        if constexpr (B == 64) {
            sc[j][b] = make_float4(16.0f * d, -7.53125f * (float) sum, 7.5f * d * (float) sabs, 0.0f);
        } else {
            sc[j][b] = make_float4(4.0f * d, -31.625f * (float) sum, 1.5f * d * (float) sabs, 0.0f);
        }
        if ((__float_as_uint(d) & 0x7f800000u) == 0x7f800000u) bad[j] = 1;   // not finite (a bit test: fast math)
    }
    __syncthreads();
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    float best_c = __int_as_float(0xff800000);
    int best_r = -1;
    for (int row = row0; row < n_scr; row += stride) {
        const int nrow = row + stride;
        ScreenRow<B> nxt;
        if (nrow < n_scr) screen_load<B>(w + (size_t) nrow * P::kRowBytes, lane, nxt);
        constexpr int P2 = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;   // the columns, padded to a power of two
        float v[2 * P2];   // c of each column, then its half-width
#pragma unroll
        for (int j = 0; j < 2 * P2; ++j) v[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < ScreenRow<B>::kIters; ++i) {
            const int b = lane + 32 * i;
            if (B % 32 == 0 || b < B) {
                const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
                uint32_t h[8];
                if constexpr (B == 64) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) P::hi4_bytes(nb[p], h[2 * p], h[2 * p + 1]);
                } else {
                    const uint32_t tp[2] = {cur.top[i].x, cur.top[i].y};
#pragma unroll
                    for (int p = 0; p < 4; ++p) P::hi6(nb[p], tp[p >> 1], p, h[2 * p], h[2 * p + 1]);
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sy[j][0][b], e = sy[j][1][b];
                    int u = 0;
                    u = DP4A((int) h[0], a.x, u);
                    u = DP4A((int) h[1], a.y, u);
                    u = DP4A((int) h[2], a.z, u);
                    u = DP4A((int) h[3], a.w, u);
                    u = DP4A((int) h[4], e.x, u);
                    u = DP4A((int) h[5], e.y, u);
                    u = DP4A((int) h[6], e.z, u);
                    u = DP4A((int) h[7], e.w, u);
                    const float4 f = sc[j][b];
                    v[j] = fmaf(cur.d[i] * f.x, (float) u + f.y, v[j]);   // (float) u + f.y is exact
                    v[P2 + j] = fmaf(cur.d[i], f.z, v[P2 + j]);
                }
            }
        }
        // lane L holds c of column (L / (16 / P2)) % P2 when L < 16, and lane L + 16 its half-width
        const float cs = sum_scatter<2 * P2>(v, lane);
        const float ws = __shfl_xor_sync(0xffffffff, cs, 16);
        const int col = (lane / (16 / P2)) % P2;
        // the rounding of both sides is far inside the 1/16 margin (see the header)
        const float m = fmaf(ws, 1.0625f, 1e-6f);
        if (lane < 16 && lane % (16 / P2) == 0 && col < NC) {
            y[(size_t) col * n_out + row] = cs + m;
            if constexpr (CENTER_SEED) {
                if (f32_finite_bits(cs) && cs > best_c) { best_c = cs; best_r = row; }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (col == j && lane < 16) lmax[j] = fmaxf(lmax[j], cs - m);
        cur = nxt;
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {   // the lanes holding column j share its maximum
        float m = lmax[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (lane == 0) wmax[warp][j] = m;
    }
    if constexpr (CENTER_SEED) {
        constexpr int P2 = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;
        const int col = (lane / (16 / P2)) % P2;
        if (lane < 16 && lane % (16 / P2) == 0 && col < NC) {
            wcmax[warp][col] = best_c;
            wcrow[warp][col] = best_r;
        }
    }
    __syncthreads();
    if (tid < NC && !bad[tid]) {
        float m = wmax[0][tid];
#pragma unroll
        for (int v = 1; v < WPB; ++v) m = fmaxf(m, wmax[v][tid]);
        if (m > __int_as_float(0xff800000)) {
            m = fminf(fmaxf(m, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[tid][bin], 1u);
        }
        if constexpr (CENTER_SEED) {
            float bc = wcmax[0][tid];
            int br = wcrow[0][tid];
#pragma unroll
            for (int v = 1; v < WPB; ++v) {
                if (wcrow[v][tid] >= 0 && (br < 0 || wcmax[v][tid] > bc)) {
                    bc = wcmax[v][tid];
                    br = wcrow[v][tid];
                }
            }
            if (br >= 0 && f32_finite_bits(bc)) {
                const unsigned long long key = ((unsigned long long) f32_to_ordered(bc) << 32) | (unsigned int) br;
                atomicMax(&vs->best[tid], key);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kQ80pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without finite scales: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        int seeded_tok = -1;
        if (keep == 1 && seed_tok != nullptr && c < n_seed && !bad[c]) {
            const int tok = __ldg(seed_tok + c);
            if (tok >= 0 && tok < n_scr) {
                seeded_tok = tok;
                const float seed_logit = row_dot_one<B>(w + (size_t) tok * P::kRowBytes, x + (size_t) c * B, lane);
                if (lane == 0 && f32_finite_bits(seed_logit)) {
                    const float eps = fmaxf(1e-4f, fabsf(seed_logit) * 1e-5f);
                    vs->thr[c] = fmaxf(vs->thr[c], seed_logit - eps);
                }
            }
        }
        if constexpr (CENTER_SEED) {
            const unsigned long long bk = __shfl_sync(0xffffffffu, lane == 0 ? __ldcg(&vs->best[c]) : 0ull, 0);
            if (lane == 0) vs->best[c] = 0ull;
            if (keep == 1 && !bad[c] && bk != 0ull) {
                const int brow = (int) (bk & 0xffffffffu);
                if (brow >= 0 && brow < n_scr && brow != seeded_tok) {
                    const float cl = row_dot_one<B>(w + (size_t) brow * P::kRowBytes, x + (size_t) c * B, lane);
                    if (lane == 0 && f32_finite_bits(cl)) {
                        const float eps = fmaxf(1e-4f, fabsf(cl) * 1e-5f);
                        vs->thr[c] = fmaxf(vs->thr[c], cl - eps);
                    }
                }
            }
        }
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
    if (pub != nullptr) {   // CUDA0: the thresholds, then the window they belong to
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            volatile unsigned* l = pub;
            for (int c = 0; c < NC; ++c) l[kLinkPub + 1 + c] = __float_as_uint(__ldcg(&vs->thr[c]));
            __threadfence_system();
            l[kLinkPub] = l[kLinkSeq];
            __threadfence_system();
        }
    }
    if (sub != nullptr && tid == 0) {   // the share: CUDA0's thresholds of this window, when they come in time
        __threadfence();
        const volatile unsigned* l = sub;
        const unsigned want = l[kLinkSeq];
        unsigned long long t0 = 0;
        for (unsigned i = 0;; ++i) {
            if (l[kLinkPub] == want) {
                __threadfence_system();
                const uint4* p = reinterpret_cast<const uint4*>(sub + kLinkPub);   // words 32..43
                const uint4 a = __ldcv(p), b = __ldcv(p + 1), c3 = __ldcv(p + 2);
                const unsigned t[8] = {a.y, a.z, a.w, b.x, b.y, b.z, b.w, c3.x};
                for (int c = 0; c < NC; ++c) vs->thr[c] = fmaxf(__ldcg(&vs->thr[c]), __uint_as_float(t[c]));
                break;
            }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kPubWaitNs) break;   // its own thresholds: complete, only wider
            }
            __nanosleep(64);
        }
    }
}

// ---- a share on another card

// the input block: the q8_1 columns, then the list length at the next 16-byte boundary
__host__ __device__ inline size_t input_k_offset(int n_in, int ncols) {
    return ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) + 15) / 16 * 16;
}

// CUDA0: the head's input and its list length into the input block, then the window they belong to.
__global__ void __launch_bounds__(256) q80p_post_kernel(const uint4* __restrict__ x, int n16, const int* __restrict__ k,
                                                        uint4* in, int ko, unsigned* link) {
    for (int i = threadIdx.x; i < n16; i += blockDim.x) in[i] = __ldg(x + i);
    if (threadIdx.x == 0) *(volatile int*) ((uint8_t*) in + ko) = __ldg(k);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* l = link;
        l[kLinkIn] = l[kLinkSeq];
        __threadfence_system();
    }
}

// The share: this window's input from the input block into x and k (its own memory), once CUDA0 posted it; an input
// that does not come in kLinkWaitNs leaves the share's list empty and marked (k 0, fail).
__global__ void __launch_bounds__(256) q80p_fetch_kernel(const uint4* in, int n16, int ko, const unsigned* link,
                                                         uint4* __restrict__ x, int* __restrict__ k,
                                                         VScratch* __restrict__ vs) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const volatile unsigned* l = link;
        const unsigned want = l[kLinkSeq];
        unsigned long long t0 = 0;
        bool got = false;
        for (unsigned i = 0;; ++i) {
            if (l[kLinkIn] == want) { got = true; break; }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kLinkWaitNs) break;
            }
            __nanosleep(32);
        }
        __threadfence_system();
        ok = got;
        if (!got) { *k = 0; vs->fail = 1u; }
    }
    __syncthreads();
    if (!ok) return;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) x[i] = __ldcv(in + i);
    if (threadIdx.x == 0) *k = *(const volatile int*) ((const uint8_t*) in + ko);
}

// Every entry at or above its column's threshold (after the exact pass: the scored rows whose logit reaches it), as
// (row, logit bits) into the host block; the last block writes the counts and the thresholds and clears its counters.
template <int NC>
__global__ void __launch_bounds__(256) q80p_list_kernel(const float* __restrict__ y, int n_out, const int* __restrict__ k,
                                                        VScratch* __restrict__ vs, unsigned* __restrict__ list,
                                                        unsigned* link) {
    __shared__ float thr[NC];
    __shared__ bool last;
    const int keep = __ldg(k);
    if (threadIdx.x < NC) thr[threadIdx.x] = __ldcg(&vs->thr[threadIdx.x]);
    __syncthreads();
    if (keep != 0) {
        uint2* pairs = reinterpret_cast<uint2*>(list + kListHead);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NC * n_out; i += gridDim.x * blockDim.x) {
            const int j = i / n_out;
            const float v = __ldcg(y + i);
            if (!(v < thr[j])) {   // NaN: listed, as the exact pass scores it
                const unsigned p = atomicAdd(&vs->lcnt[j], 1u);
                pairs[(size_t) j * n_out + p] = make_uint2((unsigned) (i - j * n_out), __float_as_uint(v));
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&vs->ldone, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 8) {
        const unsigned c = keep != 0 && threadIdx.x < NC ? __ldcg(&vs->lcnt[threadIdx.x]) : 0u;
        *(volatile unsigned*) (list + threadIdx.x) = c;
        *(volatile unsigned*) (list + 8 + threadIdx.x) = threadIdx.x < NC ? __float_as_uint(thr[threadIdx.x]) : 0u;
        vs->lcnt[threadIdx.x] = 0u;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {   // the list is complete: the window it belongs to
        vs->ldone = 0u;
        volatile unsigned* l = link;
        l[kLinkDone] = l[kLinkSeq] | (vs->fail != 0u ? kLinkFail : 0u);
        vs->fail = 0u;
        __threadfence_system();
    }
}

// The share's listed entries (exact logits) into y at row first + row, once its list of this window is in: a warp a
// column, each lane reading its first pair with the count, so a short list costs one round trip over the link.  A list
// that does not come in kLinkWaitNs (or comes without its input) marks the window in the link's error word.
__global__ void __launch_bounds__(256) q80p_merge_kernel(float* __restrict__ y, int n_out, int first, int ncols,
                                                         int list_rows, const int* __restrict__ k, const unsigned* list,
                                                         unsigned* link) {
    __shared__ int ok;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (__ldg(k) == 0) return;
    if (threadIdx.x == 0) {
        volatile unsigned* l = link;
        const unsigned want = l[kLinkSeq];
        unsigned long long t0 = 0;
        unsigned d = 0;
        for (unsigned i = 0;; ++i) {
            d = l[kLinkDone];
            if ((d & ~kLinkFail) == want) break;
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kLinkWaitNs) { d = kLinkFail; break; }
            }
            __nanosleep(32);
        }
        ok = (d & kLinkFail) == 0u;
        if (!ok) l[kLinkErr] = want;
        __threadfence_system();
    }
    __syncthreads();
    if (!ok || j >= ncols) return;
    const uint2* pairs = reinterpret_cast<const uint2*>(list + kListHead) + (size_t) j * list_rows;
    const unsigned n0 = lane == 0 ? __ldcv(list + j) : 0u;
    const uint2 e0 = lane < list_rows ? __ldcv(pairs + lane) : make_uint2(0u, 0u);
    const unsigned n = __shfl_sync(0xffffffffu, n0, 0);
    if ((unsigned) lane < n) y[(size_t) j * n_out + first + (int) e0.x] = __uint_as_float(e0.y);
    for (unsigned i = 32 + lane; i < n; i += 32) {
        const uint2 e = __ldcv(pairs + i);
        y[(size_t) j * n_out + first + (int) e.x] = __uint_as_float(e.y);
    }
}

// ---- wide M-batched exact pass (n_in 2048, ncols > 8) on int8 tensor cores
//
// Each CTA computes a 32-row x 64-column tile in one pass over the 4+4 bit-plane weights,
// staging 8 Q8_0 blocks (128-byte cache lines of hi4 and lo4, XOR-swizzled to avoid SMEM bank
// conflicts) and 64 columns of Q8_1 activations via double-buffered cp.async, then transposing
// the 32 x 64 tile through SMEM for coalesced output stores.  Each column accumulates four
// independent K-chains (kb % 4) summed as (c0 + c1) + (c2 + c3), invariant across batch widths.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void q80p_mma16832_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ uint32_t q80p_unpack64_word(uint32_t hi4_w, uint32_t lo4_w, bool hi_nib) {
    if (!hi_nib) return (((hi4_w & 0x0F0F0F0Fu) << 4) | (lo4_w & 0x0F0F0F0Fu)) ^ 0x80808080u;
    return ((hi4_w & 0xF0F0F0F0u) | ((lo4_w >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u;
}
__device__ __forceinline__ void q80p_cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void q80p_cp_async16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void q80p_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void q80p_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
#endif

constexpr int kWideNW_R = 2, kWideNW_C = 4, kWideCT = 2, kWideBK = 8, kWideNS = 2;
constexpr int kWideBR = 16 * kWideNW_R;              // 32 rows/CTA
constexpr int kWideBM = 8 * kWideCT * kWideNW_C;     // 64 cols/CTA
constexpr int kWideXStride = kWideBK * 36;           // 288 B (18 x 16 B)
constexpr int kWideWStride = kWideBK * 16;           // 128 B (8 x 16 B, XOR-swizzled)
constexpr int kWideSXBytes = kWideBM * kWideXStride;
constexpr int kWideSWBytes = kWideBR * kWideWStride;
constexpr int kWideSScBytes = kWideBR * kWideBK * 2;
constexpr int kWideStageBytes = kWideSXBytes + 2 * kWideSWBytes + kWideSScBytes;
constexpr int kWideSmemBytes = kWideNS * kWideStageBytes + (kWideBK * kWideBM + kWideBR * kWideBK) * 4;

__device__ __forceinline__ void q80p_mma_wide_stage(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                                    float* __restrict__ y, int n_out, int ncols, int bx, int by,
                                                    int tid, uint8_t* __restrict__ smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using P64 = q80p::Layout<64>;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int rw = wp / kWideNW_C, cw = wp % kWideNW_C;
    const int row0 = bx * kWideBR;
    const int c0 = by * kWideBM;
    constexpr int kSteps = 64 / kWideBK;

    const auto req_w = [&](int st, int slot) {
        uint8_t* sm = smem + slot * kWideStageBytes;
        uint8_t* sm_hi = sm + kWideSXBytes;
        uint8_t* sm_lo = sm_hi + kWideSWBytes;
        uint8_t* sm_sc = sm_lo + kWideSWBytes;
        constexpr int kWChunks = kWideBR * kWideBK;
#pragma unroll
        for (int i = tid; i < kWChunks; i += 256) {
            const int r = i / kWideBK, b = i % kWideBK;
            const int sb = b ^ (r & (kWideBK - 1));
            const uint8_t* wr = w + (size_t) min(row0 + r, n_out - 1) * P64::kRowBytes;
            q80p_cp_async16_cg(sm_hi + r * kWideWStride + sb * 16, wr + P64::kHi4 + (st * kWideBK + b) * 16);
            q80p_cp_async16_cg(sm_lo + r * kWideWStride + sb * 16, wr + P64::kLo4 + (st * kWideBK + b) * 16);
        }
        if (tid < kWideBR) {
            const uint8_t* wr = w + (size_t) min(row0 + tid, n_out - 1) * P64::kRowBytes;
            q80p_cp_async16_ca(sm_sc + tid * 16, wr + P64::kScales + st * 16);
        }
    };
    const auto req_x = [&](int st, int slot) {
        uint8_t* sm = smem + slot * kWideStageBytes;
        constexpr int kXParts = kWideXStride / 16;
        constexpr int kXChunks = kWideBM * kXParts;
#pragma unroll
        for (int i = tid; i < kXChunks; i += 256) {
            const int c = i / kXParts, p = i % kXParts;
            const int gc = min(c0 + c, ncols - 1);
            const uint8_t* xp = reinterpret_cast<const uint8_t*>(x + (size_t) gc * 64 + st * kWideBK);
            q80p_cp_async16_ca(sm + c * kWideXStride + p * 16, xp + p * 16);
        }
    };

    for (int j = 0; j < kWideNS && j < kSteps; ++j) req_w(j, j);
    pdl_wait();
    for (int j = 0; j < kWideNS; ++j) {
        if (j < kSteps) req_x(j, j);
        q80p_cp_commit();
    }

    float* dxf = reinterpret_cast<float*>(smem + kWideNS * kWideStageBytes);
    float* dwf = dxf + kWideBK * kWideBM;

    float acc[4][kWideCT][4] = {};
    const int p_lo = t >> 1;
    const bool hi_nib = (t & 1) != 0;

    for (int st = 0; st < kSteps; ++st) {
        q80p_cp_wait<kWideNS - 1>();
        __syncthreads();
        const uint8_t* sm = smem + (st % kWideNS) * kWideStageBytes;
        const uint8_t* sm_hi = sm + kWideSXBytes;
        const uint8_t* sm_lo = sm_hi + kWideSWBytes;
        const half* sm_sc = reinterpret_cast<const half*>(sm_lo + kWideSWBytes);

        for (int i = tid; i < kWideBM * kWideBK; i += 256) {
            const int c = i / kWideBK, kb = i % kWideBK;
            dxf[kb * kWideBM + c] = __low2float(*reinterpret_cast<const half2*>(sm + c * kWideXStride + kb * 36));
        }
        for (int i = tid; i < kWideBR * kWideBK; i += 256) dwf[i] = __half2float(sm_sc[i]);
        __syncthreads();

        const int ra = rw * 16 + g;
        const int rb = ra + 8;
#pragma unroll
        for (int kb = 0; kb < kWideBK; ++kb) {
            const int sba = kb ^ (ra & (kWideBK - 1));
            const int sbb = kb ^ (rb & (kWideBK - 1));
            const uint32_t ha0 = *reinterpret_cast<const uint32_t*>(sm_hi + ra * kWideWStride + sba * 16 + p_lo * 4);
            const uint32_t la0 = *reinterpret_cast<const uint32_t*>(sm_lo + ra * kWideWStride + sba * 16 + p_lo * 4);
            const uint32_t ha2 = *reinterpret_cast<const uint32_t*>(sm_hi + ra * kWideWStride + sba * 16 + (p_lo + 2) * 4);
            const uint32_t la2 = *reinterpret_cast<const uint32_t*>(sm_lo + ra * kWideWStride + sba * 16 + (p_lo + 2) * 4);
            const uint32_t hb0 = *reinterpret_cast<const uint32_t*>(sm_hi + rb * kWideWStride + sbb * 16 + p_lo * 4);
            const uint32_t lb0 = *reinterpret_cast<const uint32_t*>(sm_lo + rb * kWideWStride + sbb * 16 + p_lo * 4);
            const uint32_t hb2 = *reinterpret_cast<const uint32_t*>(sm_hi + rb * kWideWStride + sbb * 16 + (p_lo + 2) * 4);
            const uint32_t lb2 = *reinterpret_cast<const uint32_t*>(sm_lo + rb * kWideWStride + sbb * 16 + (p_lo + 2) * 4);

            const uint32_t a0 = q80p_unpack64_word(ha0, la0, hi_nib);
            const uint32_t a1 = q80p_unpack64_word(hb0, lb0, hi_nib);
            const uint32_t a2 = q80p_unpack64_word(ha2, la2, hi_nib);
            const uint32_t a3 = q80p_unpack64_word(hb2, lb2, hi_nib);

            const float da = dwf[ra * kWideBK + kb];
            const float db = dwf[rb * kWideBK + kb];
            const int ch = kb & 3;

#pragma unroll
            for (int ct = 0; ct < kWideCT; ++ct) {
                const int cb = (cw * kWideCT + ct) * 8;
                const uint8_t* xg = sm + (cb + g) * kWideXStride + kb * 36 + 4 + 4 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float dx0 = dxf[kb * kWideBM + cb + 2 * t];
                const float dx1 = dxf[kb * kWideBM + cb + 2 * t + 1];
                int d[4];
                q80p_mma16832_s8(d, a0, a1, a2, a3, b0, b1);
                acc[ch][ct][0] = fmaf(da * dx0, float(d[0]), acc[ch][ct][0]);
                acc[ch][ct][1] = fmaf(da * dx1, float(d[1]), acc[ch][ct][1]);
                acc[ch][ct][2] = fmaf(db * dx0, float(d[2]), acc[ch][ct][2]);
                acc[ch][ct][3] = fmaf(db * dx1, float(d[3]), acc[ch][ct][3]);
            }
        }
        __syncthreads();
        if (st + kWideNS < kSteps) {
            req_w(st + kWideNS, st % kWideNS);
            req_x(st + kWideNS, st % kWideNS);
        }
        q80p_cp_commit();
    }

    q80p_cp_wait<0>();
    __syncthreads();
    float* sy = reinterpret_cast<float*>(smem);
    constexpr int kSyStride = kWideBR + 1;
#pragma unroll
    for (int ct = 0; ct < kWideCT; ++ct) {
        const int cb = (cw * kWideCT + ct) * 8;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int lr = rw * 16 + g + 8 * (q >> 1);
            const int lc = cb + 2 * t + (q & 1);
            sy[lc * kSyStride + lr] = (acc[0][ct][q] + acc[1][ct][q]) + (acc[2][ct][q] + acc[3][ct][q]);
        }
    }
    __syncthreads();
    const int nc = min(kWideBM, ncols - c0);
    const int nr = min(kWideBR, n_out - row0);
    for (int idx = tid; idx < nc * kWideBR; idx += 256) {
        const int lc = idx / kWideBR, lr = idx % kWideBR;
        if (lr < nr) y[(size_t) (c0 + lc) * n_out + row0 + lr] = sy[lc * kSyStride + lr];
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

__global__ void __launch_bounds__(256, 1) q80p_mma_wide_kernel(const uint8_t* __restrict__ w,
                                                               const Q81Block* __restrict__ x,
                                                               float* __restrict__ y, int n_out, int ncols) {
    extern __shared__ __align__(128) uint8_t smem[];
    q80p_mma_wide_stage(w, x, y, n_out, ncols, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x, smem);
}

void ensure_wide_smem() {
    static std::atomic<bool> set[64];
    const int dev = opt_in_device("q80p_wide");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(q80p_mma_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              kWideSmemBytes),
                         "q80p_wide");
            set[dev].store(true, std::memory_order_release);
        }
    }
}

// ---- launches

// One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its thresholds,
// do not depend on the window's width), the exact pass's for its own column count.
template <int B, int NC>
void grids(int& screen, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    const int dev = opt_in_device("q80p");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            const bool cs_flag = basalt::core::exp_flag("q80p_center_seed", 1.0) != 0.0;
            if (cs_flag)
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80p_screen_kernel<B, 8, true>, WPB * WARP, 0);
            else
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80p_screen_kernel<B, 8, false>, WPB * WARP, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, q80p_rows_kernel<B, NC>, WPB * WARP,
                                                          (size_t) NC * B * 4 * sizeof(int4));
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
}

template <int B, int NC>
void launch(const void* w, const void* x, float* y, int n_out, int n_scr, const int* k, VScratch* vs, cudaStream_t s,
            unsigned* pub, const unsigned* sub, const int32_t* seed_tok, int n_seed) {
    int screen = 0, grid = 0;
    grids<B, NC>(screen, grid);
    if (k != nullptr) {
        static const bool center_seed = basalt::core::exp_flag("q80p_center_seed", 1.0) != 0.0;
        if (center_seed)
            launch_pdl(q80p_screen_kernel<B, NC, true>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) w,
                       (const Q81Block*) x, y, n_out, n_scr, k, vs, pub, sub, seed_tok, n_seed);
        else
            launch_pdl(q80p_screen_kernel<B, NC, false>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) w,
                       (const Q81Block*) x, y, n_out, n_scr, k, vs, pub, sub, seed_tok, n_seed);
    }
    if ((long long) grid * kListCap < n_out) grid = (n_out + kListCap - 1) / kListCap;
    const int per_block = (n_out + grid - 1) / grid;
    grid = (n_out + per_block - 1) / per_block;
    launch_pdl(q80p_rows_kernel<B, NC>, dim3((unsigned) grid), dim3(WPB * WARP), (size_t) NC * B * 4 * sizeof(int4), s,
               (const uint8_t*) w, (const Q81Block*) x, y, n_out, n_scr, per_block, k, (const VScratch*) vs);
}

template <int B>
void launch_cols(const void* w, const void* x, float* y, int n_out, int n_scr, int ncols, const int* k, VScratch* vs,
                 cudaStream_t s, unsigned* pub, const unsigned* sub, const int32_t* seed_tok, int n_seed) {
    switch (ncols) {
        case 1: launch<B, 1>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        case 2: launch<B, 2>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        case 3: launch<B, 3>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        case 4: launch<B, 4>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        case 5: launch<B, 5>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        case 6: launch<B, 6>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        case 7: launch<B, 7>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
        default: launch<B, 8>(w, x, y, n_out, n_scr, k, vs, s, pub, sub, seed_tok, n_seed); break;
    }
}

template <int NC>
void launch_list(const float* y, int n_out, const int* k, VScratch* vs, unsigned* list, unsigned* link, cudaStream_t s) {
    int sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    q80p_list_kernel<NC><<<(unsigned) std::max(sms, 1), 256, 0, s>>>(y, n_out, k, vs, list, link);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void dispatch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch,
              void* stream, const char* who, int n_scr, unsigned* pub = nullptr, const unsigned* sub = nullptr,
              const int32_t* seed_tok = nullptr, int n_seed = 0) {
    if (!q80p_supported(n_in, ncols) || n_out <= 0 || !w || !x || !y || (k != nullptr && scratch == nullptr) ||
        n_scr <= 0 || n_scr > n_out) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (n_in == 2560) launch_cols<80>(w, x, y, n_out, n_scr, ncols, k, vs, s, pub, sub, seed_tok, n_seed);
    else launch_cols<64>(w, x, y, n_out, n_scr, ncols, k, vs, s, pub, sub, seed_tok, n_seed);
    check(who);
}

}  // namespace

namespace {
std::atomic<bool> g_q80p_2048{false};
}
void q80p_set_2048(bool on) { g_q80p_2048.store(on, std::memory_order_relaxed); }
bool q80p_2048() { return g_q80p_2048.load(std::memory_order_relaxed); }
bool q80p_supported(int n_in, int ncols) {
    return (n_in == 2560 || (n_in == 2048 && q80p_2048())) && ncols >= 1 && ncols <= 8;
}

void q80p_pack(void* rows, int64_t n, void* stream, int n_in) {
    if (n <= 0) return;
    if (n_in == 2560) q80p_pack_kernel<80><<<(unsigned) n, 80, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else if (n_in == 2048) {
        ensure_wide_smem();
        q80p_pack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    } else {
        basalt::log::error("basalt", "q80p_pack: unsupported n_in %d", n_in);
        std::exit(1);
    }
    check("q80p_pack");
}

void q80p_unpack(void* rows, int64_t n, void* stream, int n_in) {
    if (n <= 0) return;
    if (n_in == 2560) q80p_unpack_kernel<80><<<(unsigned) n, 80, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else if (n_in == 2048) q80p_unpack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else {
        basalt::log::error("basalt", "q80p_unpack: unsupported n_in %d", n_in);
        std::exit(1);
    }
    check("q80p_unpack");
}

void q80p_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in == 2048 && ncols > 8 && q80p_2048() && n_out > 0 && weights && x_q8_1 && y) {
        ensure_wide_smem();
        const dim3 grid((unsigned) ((n_out + kWideBR - 1) / kWideBR), (unsigned) ((ncols + kWideBM - 1) / kWideBM));
        launch_pdl(q80p_mma_wide_kernel, grid, dim3(256), (size_t) kWideSmemBytes, (cudaStream_t) stream,
                   (const uint8_t*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols);
        check("q80p_mmvq");
        return;
    }
    // a window of more columns than the kernel takes runs in tiles of 8 (each column its own dots: the head's planes
    // are read once per tile, from L2 where they fit, else memory)
    const size_t xrow = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < (ncols > 8 ? ncols : 1); c0 += 8) {
        if (ncols <= 8) { dispatch(weights, x_q8_1, y, n_in, n_out, ncols, nullptr, nullptr, stream, "q80p_mmvq", n_out); return; }
        dispatch(weights, (const uint8_t*) x_q8_1 + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in, n_out,
                 ncols - c0 < 8 ? ncols - c0 : 8, nullptr, nullptr, stream, "q80p_mmvq", n_out);
    }
}

size_t q80p_vhead_scratch_bytes() { return sizeof(VScratch); }

void q80p_vhead(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k,
                void* scratch, void* stream, int n_screen, unsigned* link_pub, const unsigned* link_sub,
                const int32_t* seed_tok, int n_seed) {
    if (k == nullptr) {
        basalt::log::error("basalt", "q80p_vhead: no list length");
        std::exit(1);
    }
    dispatch(weights, x_q8_1, y, n_in, n_out, ncols, k, scratch, stream, "q80p_vhead", n_screen < 0 ? n_out : n_screen,
             link_pub, link_sub, seed_tok, n_seed);
}

size_t q80p_vhead_list_bytes(int ncols, int n_out) { return ncols >= 1 && ncols <= 8 ? list_bytes(n_out) : 0; }
size_t q80p_vhead_link_bytes() { return (size_t) kLinkWords * 4; }
size_t q80p_vhead_input_bytes(int n_in, int ncols) { return input_k_offset(n_in, ncols) + 16; }

void q80p_vhead_post(const void* x_q8_1, int n_in, int ncols, const int* k, void* input, void* link, void* stream) {
    if (!q80p_supported(n_in, ncols) || !x_q8_1 || !k || !input || !link) {
        basalt::log::error("basalt", "q80p_vhead_post: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int n16 = (int) ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) / 16);
    q80p_post_kernel<<<1, 256, 0, (cudaStream_t) stream>>>((const uint4*) x_q8_1, n16, k, (uint4*) input,
                                                          (int) input_k_offset(n_in, ncols), (unsigned*) link);
    check("q80p_vhead_post");
}

void q80p_vhead_fetch(const void* input, const void* link, void* x_q8_1, int* k, int n_in, int ncols, void* scratch,
                      void* stream) {
    if (!q80p_supported(n_in, ncols) || !input || !link || !x_q8_1 || !k || !scratch) {
        basalt::log::error("basalt", "q80p_vhead_fetch: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int n16 = (int) ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) / 16);
    q80p_fetch_kernel<<<1, 256, 0, (cudaStream_t) stream>>>((const uint4*) input, n16, (int) input_k_offset(n_in, ncols),
                                                           (const unsigned*) link, (uint4*) x_q8_1, k,
                                                           (VScratch*) scratch);
    check("q80p_vhead_fetch");
}

template <int B, int NC>
static void prepare_cols() {
    int screen = 0, rows = 0;
    grids<B, NC>(screen, rows);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_screen_kernel<B, NC, false>);
    cudaFuncGetAttributes(&fa, q80p_screen_kernel<B, NC, true>);
    cudaFuncGetAttributes(&fa, q80p_rows_kernel<B, NC>);
}

template <int B>
static void prepare_b() {
    prepare_cols<B, 1>(); prepare_cols<B, 2>(); prepare_cols<B, 3>(); prepare_cols<B, 4>();
    prepare_cols<B, 5>(); prepare_cols<B, 6>(); prepare_cols<B, 7>(); prepare_cols<B, 8>();
}

void q80p_vhead_prepare() {
    prepare_b<80>();
    prepare_b<64>();
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_list_kernel<1>); cudaFuncGetAttributes(&fa, q80p_list_kernel<2>);
    cudaFuncGetAttributes(&fa, q80p_list_kernel<3>); cudaFuncGetAttributes(&fa, q80p_list_kernel<4>);
    cudaFuncGetAttributes(&fa, q80p_list_kernel<5>); cudaFuncGetAttributes(&fa, q80p_list_kernel<6>);
    cudaFuncGetAttributes(&fa, q80p_list_kernel<7>); cudaFuncGetAttributes(&fa, q80p_list_kernel<8>);
    cudaFuncGetAttributes(&fa, q80p_post_kernel);
    cudaFuncGetAttributes(&fa, q80p_fetch_kernel);
    cudaFuncGetAttributes(&fa, q80p_merge_kernel);
    ensure_wide_smem();
    cudaFuncGetAttributes(&fa, q80p_mma_wide_kernel);
    check("q80p_vhead_prepare");
}

bool q80p_vhead_link_failed(const void* link) {
    const volatile unsigned* l = (const volatile unsigned*) link;
    return l[kLinkErr] != 0u && l[kLinkErr] == l[kLinkSeq];
}

void q80p_vhead_list(const float* y, int n_out, int ncols, const int* k, void* scratch, void* list, void* link,
                     void* stream) {
    if (ncols < 1 || ncols > 8 || n_out <= 0 || !y || !k || !scratch || !list || !link) {
        basalt::log::error("basalt", "q80p_vhead_list: unsupported shape (n_out %d, ncols %d)", n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    unsigned* l = (unsigned*) list;
    switch (ncols) {
        case 1: launch_list<1>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 2: launch_list<2>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 3: launch_list<3>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 4: launch_list<4>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 5: launch_list<5>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 6: launch_list<6>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 7: launch_list<7>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        default: launch_list<8>(y, n_out, k, vs, l, (unsigned*) link, s); break;
    }
    check("q80p_vhead_list");
}

void q80p_vhead_merge(float* y, int n_out, int first, int ncols, int list_rows, const int* k, const void* list,
                      void* link, void* stream) {
    if (ncols < 1 || ncols > 8 || first < 0 || first + list_rows > n_out || !y || !k || !list || !link) {
        basalt::log::error("basalt", "q80p_vhead_merge: unsupported shape (n_out %d, first %d, rows %d, ncols %d)", n_out,
                           first, list_rows, ncols);
        std::exit(1);
    }
    q80p_merge_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(y, n_out, first, ncols, list_rows, k, (const unsigned*) list,
                                                         (unsigned*) link);
    check("q80p_vhead_merge");
}

}  // namespace basalt::kernels
