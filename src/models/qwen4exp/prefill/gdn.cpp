#include "run.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    const core::GdnStateLayout layout(g);
    float* packed = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * layout.layer_words();
    float* conv = packed + layout.state_data_words();
    float* state = layout.is_scaled() ? m.gdn_bridge : packed;
    const bool bf16_gdn = prefill_bf16_gdn_on();
    const bool bf16_hc = prefill_bf16_hc_on();
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    if (bf16_gdn) {
        if (!dense_proj(m.gemm, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv16}, {"attn_gate.weight", wg, m.z16}},
                        err, i8::Epilogue::StoreBF16))
            return false;
    } else {
        if (!dense_proj(m.gemm, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                        err, i8::Epilogue::Store))
            return false;
    }
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    if (!bf16_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, m.cs, (int) HV);
    if (layout.dtype == kernels::GdnStateDtype::Fp16Scaled) kernels::gdn_state_unpack_fp16s(packed, state, (int) HV, m.cs);
    else if (layout.dtype == kernels::GdnStateDtype::Fp8Scaled) kernels::gdn_state_unpack_fp8s(packed, state, (int) HV, m.cs);
    const auto bo_epi = bf16_hc ? i8::Epilogue::StoreBF16 : i8::Epilogue::Store;
    void* bo_dst = bf16_hc ? (void*) m.bo16 : (void*) m.bo;
    if (bf16_gdn) {
        const bool direct_i8 = prefill_w8a8_on() && wo->native_data != nullptr &&
                               kernels::dequant_i8_supported(wo->native_type) &&
                               (wo->ne1 % 128) == 0 && (wo->ne0 % 128) == 0 && m.act_i8 != nullptr;
        if (direct_i8) {
            void* plane = m.gemm.i8_plane();
            gdn_recurrence_bf16_fused(state, conv, m.qkv16, (const float*) wc->data, m.gate, m.beta, m.z16,
                                      (const float*) wnm->data, EPS, m.gdn_work, m.y16, T, m.cs, act, nullptr, nullptr,
                                      nullptr, nullptr, (int) HV, static_cast<int8_t*>(plane),
                                      i8::plane_scales(plane, T, ZV));
            if (layout.dtype == kernels::GdnStateDtype::Fp16Scaled) kernels::gdn_state_pack_fp16s(state, packed, (int) HV, m.cs);
            else if (layout.dtype == kernels::GdnStateDtype::Fp8Scaled) kernels::gdn_state_pack_fp8s(state, packed, (int) HV, m.cs);
            if (!dense_proj(m.gemm, v, nullptr, T, {{"ssm_out.weight", wo, bo_dst}}, err, bo_epi)) return false;
        } else {
            gdn_recurrence_bf16_fused(state, conv, m.qkv16, (const float*) wc->data, m.gate, m.beta, m.z16,
                                      (const float*) wnm->data, EPS, m.gdn_work, m.y16, T, m.cs, act, nullptr, nullptr,
                                      m.y_h, nullptr, (int) HV, nullptr, nullptr);
            if (layout.dtype == kernels::GdnStateDtype::Fp16Scaled) kernels::gdn_state_pack_fp16s(state, packed, (int) HV, m.cs);
            else if (layout.dtype == kernels::GdnStateDtype::Fp8Scaled) kernels::gdn_state_pack_fp8s(state, packed, (int) HV, m.cs);
            bf16_to_f16(m.y_h, m.y_h, T * ZV, m.cs);
            if (!dense_proj(m.gemm, v, m.y_h, T, {{"ssm_out.weight", wo, bo_dst}}, err, bo_epi)) return false;
        }
    } else {
        // the conv input is dead after the conv: the recurrence's scratch
        gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.qkv, m.y, m.y_h, T, m.cs,
                       act, nullptr, nullptr, nullptr, (int) HV);
        if (layout.dtype == kernels::GdnStateDtype::Fp16Scaled) kernels::gdn_state_pack_fp16s(state, packed, (int) HV, m.cs);
        else if (layout.dtype == kernels::GdnStateDtype::Fp8Scaled) kernels::gdn_state_pack_fp8s(state, packed, (int) HV, m.cs);
        if (!dense_proj(m.gemm, v, m.y_h, T, {{"ssm_out.weight", wo, bo_dst}}, err, bo_epi)) return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
