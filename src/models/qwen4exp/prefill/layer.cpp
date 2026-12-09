#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    const bool bf16_hc = prefill_bf16_hc_on();
    const bool hc_i8 = bf16_hc && prefill_hc_i8_on();
    auto hc_read_ok = [](const core::WeightRef* wn, const core::WeightRef* wi) {
        return wi != nullptr && wn != nullptr && wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr &&
               wi->ne0 == D && wi->ne1 == HC && (((uintptr_t) wi->data & 15) == 0) && (((uintptr_t) wn->data & 15) == 0);
    };
    for (int half = 0; half < 2; ++half) {
        // ---- the hyper-connection read of this half
        // the attention half reads only the BF16 and FP16 images of the mixed rows; the block drafter's taps of layer
        // l - 1 are this layer's block input, so at their layer the fp32 rows too
        int tap = -1;
        for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
            if (owner.df_layers_[k] + 1 == l) tap = (int) k;
        if (hc_ready) {
            hc_ready = false;
            normed = false;
        } else {
            const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
            const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                              su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
            const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                  *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
            if (!wn || !wd || !wu || !wi) return false;
            const bool use_hcread = bf16_hc && hc_read_ok(wn, wi);
            if (use_hcread) {
                if (!normed) {
                    const HcCombine* cb_ptr = have_cb ? &pending_cb : nullptr;
                    int8_t* xq = hc_i8 ? reinterpret_cast<int8_t*>(m.act_i8) : nullptr;
                    float* xs = hc_i8 ? i8::plane_scales(m.act_i8, T, D) : nullptr;
                    hc_read(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs,
                            hc_i8 ? nullptr : m.xn16, xq, xs, T, m.cs, cb_ptr);
                    have_cb = false;
                }
                normed = false;
                if (!(hc_i8 && wd->kind == core::WeightKind::Bf16InF32 && wd->data &&
                      m.gemm.bf16_i8(nullptr, (const uint16_t*) wd->data, m.lo, T, wd->ne1, wd->ne0))) {
                    if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
                }
            } else {
                if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
                normed = false;
                if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
            }
            gr_silu(m.lo, m.lo16, T, m.cs);
            if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
                err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
                return false;
            }
            if (bf16_hc) {
                up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.Rb, m.grs, (const float*) wn->data,
                       half == 0 && tap < 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
            } else {
                up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
                       half == 0 && tap < 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
            }
            if (!use_hcread) {
                if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;
            }
        }
        if (half == 0 && owner.on_tap && l < 64 && ((owner.tap_mask >> l) & 1ull))
            owner.on_tap(l, m.mixed_bf, T, p0, m.cs);
        if (tap >= 0) {   // the chunk's last rows
            const int64_t nt = owner.dflash2_tap_rows(T);
            cudaMemcpy2DAsync(owner.df_taps_ + (size_t) tap * N, (size_t) owner.df_ld_ * sizeof(float),
                              m.mixed + (size_t) (T - nt) * N, (size_t) N * sizeof(float), (size_t) N * sizeof(float),
                              (size_t) nt, cudaMemcpyDeviceToDevice, m.cs);
        }

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's norm when nothing else
        // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
        // control vector)
        const int64_t nl = half == 0 ? l : l + 1;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                          !(half == 1 && basalt::kernels::cvec().covers(l));
        if (bf16_hc) {
            if (have_cb) {
                // Folded MoE combine will execute in next layer's half == 0 hc_read.
                normed = false;
            } else if (fuse) {
                const core::LayerView vn(*m.wt, nl);
                const core::WeightRef* wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                const core::WeightRef* win = need(vn, half == 0 ? "hc_ffn_inject.weight" : "hc_attn_inject.weight", err);
                if (!wnn || !win) return false;
                if (hc_read_ok(wnn, win)) {
                    int8_t* xq = hc_i8 ? reinterpret_cast<int8_t*>(m.act_i8) : nullptr;
                    float* xs = hc_i8 ? i8::plane_scales(m.act_i8, T, D) : nullptr;
                    hc_read(m.Rb, m.bo16, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs,
                            hc_i8 ? nullptr : m.xn16, xq, xs, T, m.cs, nullptr);
                    normed = true;
                } else {
                    gr_write(m.Rb, m.bo16, m.inj, T, m.cs);
                }
            } else {
                gr_write(m.Rb, m.bo16, m.inj, T, m.cs);
            }
            if (half == 1 && basalt::kernels::cvec().covers(l)) {
                r_widen(m.Rb, T * D, m.cs);
                basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                r_narrow(m.Rb, T * D, m.cs);
            }
        } else {
            const core::WeightRef* wnn = nullptr;
            if (fuse) {
                const core::LayerView vn(*m.wt, nl);
                wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                if (!wnn) return false;
            }
            static const bool l2_strip = basalt::core::exp_flag("prefill_l2_strip", 0.0) != 0.0;
            constexpr int64_t kL2StripTc = 128;
            bool did_strip = false;
            if (l2_strip && wnn && T > kL2StripTc) {
                const int nh = half ^ 1;
                const core::LayerView vn(*m.wt, nl);
                const char* npre = nh == 0 ? "hc_attn_" : "hc_ffn_";
                const core::WeightRef* wdn = vn.get((std::string(npre) + "down.weight").c_str());
                const core::WeightRef* wun = vn.get((std::string(npre) + "up.weight").c_str());
                const core::WeightRef* win = vn.get((std::string(npre) + "inject.weight").c_str());
                if (wdn && wun && win &&
                    wdn->kind == core::WeightKind::Bf16InF32 && wdn->data && wdn->ne1 == LR && wdn->ne0 == D &&
                    wun->kind == core::WeightKind::Bf16InF32 && wun->data && wun->ne1 == D && wun->ne0 == LR &&
                    win->kind == core::WeightKind::Bf16InF32 && win->data && win->ne1 == HC && win->ne0 == D) {
                    uint16_t* dq_cur = reinterpret_cast<uint16_t*>(m.gated);
                    uint16_t* dq_end = dq_cur + (size_t) T * D * 2;
                    auto resolve_bf16 = [&](const core::WeightRef* w, int64_t rows, int64_t cols) -> const uint16_t* {
                        const uint16_t* wp = (const uint16_t*) w->data;
                        basalt::kernels::Hc8View hv;
                        if (!basalt::kernels::hc8_view(wp, hv) || !hv.owned) return wp;
                        if (hv.rows != rows || hv.cols != cols) return nullptr;
                        const size_t elems = (size_t) rows * cols;
                        if ((size_t) (dq_end - dq_cur) < elems) return nullptr;
                        uint16_t* dst = dq_cur;
                        dq_cur += elems;
                        basalt::kernels::hc8_dequant_bf16(hv, 0, rows, dst, m.cs);
                        return dst;
                    };
                    const uint16_t* wd_bf = resolve_bf16(wdn, LR, D);
                    const uint16_t* wu_bf = wd_bf ? resolve_bf16(wun, D, LR) : nullptr;
                    const uint16_t* wi_bf = wu_bf ? resolve_bf16(win, HC, D) : nullptr;
                    const auto al = [](const void* ptr, uintptr_t a) { return ((uintptr_t) ptr & (a - 1)) == 0; };
                    if (wd_bf && wu_bf && wi_bf &&
                        al(m.lo16, 16) && al(wu_bf, 16) && al(m.R, 16) && al(m.grs, 16) && al(wnn->data, 16) &&
                        al(m.mixed, 16) && al(m.mixed_bf, 8) && al(m.mixed_h, 8) &&
                        al(m.xn16, 16) && al(wi_bf, 16)) {
                        int ntap = -1;
                        for (size_t k = 0; nh == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
                            if (owner.df_layers_[k] + 1 == nl) ntap = (int) k;
                        float* next_mixed = (nh == 0 && ntap < 0) ? nullptr : m.mixed;
                        for (int64_t t0 = 0; t0 < T; t0 += kL2StripTc) {
                            const int64_t tc = std::min<int64_t>(kL2StripTc, T - t0);
                            float* R_s = m.R + t0 * D;
                            const float* bo_s = m.bo + t0 * N;
                            float* inj_s = m.inj + t0 * HC;
                            gr_write_norm_rs(R_s, bo_s, inj_s, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, tc, m.cs);
                            m.gemm.bf16(m.xn16, wd_bf, m.lo, tc, LR, D);
                            gr_silu(m.lo, m.lo16, tc, m.cs);
                            gr_up_mix_l2(m.lo16, wu_bf, R_s, m.grs, (const float*) wnn->data,
                                         next_mixed ? next_mixed + t0 * N : nullptr, m.mixed_bf + t0 * N, tc, m.cs,
                                         m.mixed_h + t0 * N);
                            gr_inj(m.xn16, wi_bf, inj_s, HC, tc, m.cs);
                        }
                        hc_ready = true;
                        normed = false;
                        did_strip = true;
                    }
                }
            }
            if (!did_strip) {
                if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
            }
            if (half == 1 && basalt::kernels::cvec().covers(l))   // --control-vector-scaled
                basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
        }
    }
    return true;
}

}  // namespace basalt::prefill
