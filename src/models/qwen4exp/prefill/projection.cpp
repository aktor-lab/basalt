#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
template <class RT>
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    const uint16_t* w = T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}
template void up_mix<float>(Gemm&, const uint16_t*, const uint16_t*, float*, const float*, const float*, const float*,
                            float*, uint16_t*, uint16_t*, int64_t, void*);
template void up_mix<uint16_t>(Gemm&, const uint16_t*, const uint16_t*, float*, const uint16_t*, const float*,
                               const float*, float*, uint16_t*, uint16_t*, int64_t, void*);

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool dense_proj(Gemm& gm, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi, int x_type) {
    Gemm::NativeI8Out io[prefill::i8::kMaxSegments];
    int n = 0;
    int64_t K = 0;
    for (const DenseOut& p : outs) {
        if (!p.w->native_data) {
            err = "prefill: " + v.name(p.suffix) + " has no native GGUF blocks (the model pack must carry them)";
            return false;
        }
        if (n == prefill::i8::kMaxSegments || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one dense_proj launch";
            return false;
        }
        K = p.w->ne0;
        io[n++] = {p.w->native_type, p.w->native_data, p.w->ne1, p.Y, p.ldy};
    }
    if (prefill_w8a8_on() && gm.native_i8_multi(X, x_type, T, K, io, n, epi)) return true;
    // Fallback to FP16 dequant + cuBLAS (exact 8c42955e4 path; when StoreBF16 is requested, narrow in place).
    if (X == nullptr) {
        err = "prefill: " + v.name(outs.begin()->suffix) + ": FP16 fallback requires non-null X";
        return false;
    }
    for (const DenseOut& p : outs) {
        if (epi == prefill::i8::Epilogue::StoreBF16) {
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
            const int64_t ld = p.ldy > 0 ? p.ldy : p.w->ne1;
            r_narrow(static_cast<uint16_t*>(p.Y), T * ld, gm.stream());
        } else {
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
        }
    }
    return true;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (the model pack must carry them)"; return false; }
    if (prefill_w8a8_on()) {
        const Gemm::NativeI8Out o{w->native_type, w->native_data, w->ne1, Y, ldy};
        if (gm.native_i8_multi(X, 1, T, w->ne0, &o, 1, prefill::i8::Epilogue::Store)) return true;
    }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace basalt::prefill
