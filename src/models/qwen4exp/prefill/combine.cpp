#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        cudaEventRecord(m.cpu_gev[1], m.cs);   // after the GPU's expert work
        if (!cpu_fut.get()) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = "prefill: a CPU expert has no blob";
            return false;
        }
        cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                        cudaMemcpyHostToDevice, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    if (prefill_bf16_hc_on()) {
        bool can_fold = (l + 1 < LE) && !(l + 1 == 1 && ple_on) && !basalt::kernels::cvec().covers(l);
        if (can_fold) {
            const core::LayerView vn(*m.wt, l + 1);
            const core::WeightRef* wnn = vn.get("hc_attn_norm.weight");
            const core::WeightRef* win = vn.get("hc_attn_inject.weight");
            can_fold = wnn != nullptr && win != nullptr && win->kind == core::WeightKind::Bf16InF32 &&
                       win->data != nullptr && win->ne0 == D && win->ne1 == HC &&
                       (((uintptr_t) win->data & 15) == 0) && (((uintptr_t) wnn->data & 15) == 0);
        }
        if (can_fold) {
            pending_cb = {dm_is_bf16 ? m.Dm16 : nullptr, dm_is_bf16 ? nullptr : m.Dm,
                          m.slot_dev, m.w, m.shared16, m.sg, (int) K};
            have_cb = true;
        } else if (dm_is_bf16) {
            moe_combine16(m.Dm16, m.slot_dev, m.w, m.shared16, m.sg, m.bo16, T, K, m.cs);
        } else {
            moe_combine_bf16(m.Dm, m.slot_dev, m.w, m.shared16, m.sg, m.bo16, T, K, m.cs);
        }
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    }
    return true;
}

}  // namespace basalt::prefill
