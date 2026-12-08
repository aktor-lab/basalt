#include "run.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd) {
    // the shared expert and its scalar gate
    if (prefill_bf16_hc_on()) {
        if (!dense_proj(m.gemm, v, m.mixed_h, T,
                        {{"ffn_gate_shexp.weight", wsg, m.sgate16}, {"ffn_up_shexp.weight", wsu, m.sup16}},
                        err, i8::Epilogue::StoreBF16))
            return false;
        const bool direct_i8 = prefill_w8a8_on() && wsd->native_data != nullptr &&
                               kernels::dequant_i8_supported(wsd->native_type) &&
                               (wsd->ne1 % 128) == 0 && (wsd->ne0 % 128) == 0 && m.act_i8 != nullptr;
        if (direct_i8) {
            swiglu_pair_i8(m.sgate16, m.sup16, m.gemm.i8_plane(), T, m.cs, SFF);
            if (!dense_proj(m.gemm, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared16}},
                            err, i8::Epilogue::StoreBF16))
                return false;
        } else {
            swiglu_pair_f16(m.sgate16, m.sup16, m.sh_h, T, SFF, m.cs);
            if (!dense_proj(m.gemm, v, m.sh_h, T, {{"ffn_down_shexp.weight", wsd, m.shared16}},
                            err, i8::Epilogue::StoreBF16))
                return false;
        }
    } else {
        if (!dense_proj(m.gemm, v, m.mixed_h, T,
                        {{"ffn_gate_shexp.weight", wsg, m.sgate}, {"ffn_up_shexp.weight", wsu, m.sup}},
                        err, i8::Epilogue::Store))
            return false;
        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
        if (!dense_proj(m.gemm, v, m.sh_h, T, {{"ffn_down_shexp.weight", wsd, m.shared}},
                        err, i8::Epilogue::Store))
            return false;
    }
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
