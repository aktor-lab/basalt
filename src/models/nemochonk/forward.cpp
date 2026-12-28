// src/models/nemochonk/forward.cpp - End-to-end 40-block NemoChonk trunk (single & batched) + sequential MoE MTP depth-3.
#include "models/nemochonk/forward.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/log.hpp"
#include "models/nemochonk/kernels/dsa_sparse_mqa.hpp"
#include "models/nemochonk/kernels/exl3_linear.hpp"
#include "models/nemochonk/kernels/exl3_lmhead_screen.hpp"
#include "models/nemochonk/kernels/gdp_rank3.hpp"
#include "models/nemochonk/kernels/latent_moe.hpp"
#include "models/nemochonk/kernels/mxfp8_linear.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"
#include "models/nemochonk/kernels/wide_residual.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/vision/encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace basalt::models::nemochonk {
namespace {

constexpr int kTypeBf16 = 30;
constexpr int kTypeMxfp8 = 46;
constexpr size_t kIdxKBytesPerTok = 132;
constexpr size_t kDsaKvBytesPerTok = 528;
constexpr size_t kMtpKvElemsPerTok = 512;  // 256 K + 256 V BF16
constexpr float kDsaAmaxFloor = 1e-4f;

void mtp_confidence_gates(bool compact_gpu, int B, float& p0_thr, float& pcum_thr, float& drop0_thr) {
    if (compact_gpu) {
        if (B >= 12) {
            p0_thr = 0.50f;
            pcum_thr = 0.50f;
            drop0_thr = 0.35f;
        } else if (B >= 6) {
            p0_thr = 0.35f;
            pcum_thr = 0.40f;
            drop0_thr = 0.0f;
        } else if (B >= 2) {
            p0_thr = 0.45f;
            pcum_thr = 0.45f;
            drop0_thr = 0.25f;
        } else {
            p0_thr = 0.20f;
            pcum_thr = 0.20f;
            drop0_thr = 0.0f;
        }
        return;
    }
    if (B >= 6) {
        p0_thr = 0.35f;
        pcum_thr = 0.40f;
        drop0_thr = 0.25f;
    } else if (B >= 2) {
        p0_thr = 0.25f;
        pcum_thr = 0.32f;
        drop0_thr = 0.0f;
    } else {
        p0_thr = 0.30f;
        pcum_thr = 0.35f;
        drop0_thr = 0.25f;
    }
}

int mtp_batch_depth_cap(bool compact_gpu, int B) {
    if (B < 2) return 4;
    if (compact_gpu) {
        // Keep GB10 batched verify windows inside T<=16 single-weight-read fused EXL3 regime.
        return std::min(4, std::max(1, 16 / B - 1));
    }
    // Keep batched verify windows inside the T<=8 tile regime (m8 MoE + fused EXL3 + n8 MXFP8).
    return std::max(1, 8 / B - 1);
}

template <typename T>
bool alloc_dev(T*& ptr, size_t count) {
    if (count == 0) {
        ptr = nullptr;
        return true;
    }
    return cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess;
}

template <typename T>
void free_dev(T*& ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

model::Result cuda_err(const char* what) {
    return {model::Status::Error, std::string("nemochonk: ") + what + ": " + cudaGetErrorString(cudaGetLastError())};
}

const uint8_t** build_all_vram_table(core::ExpertTier* tier, int layer, int n_expert, cudaStream_t stream) {
    if (!tier || n_expert <= 0) return nullptr;
    std::vector<const uint8_t*> ptrs(static_cast<size_t>(n_expert), nullptr);
    for (int e = 0; e < n_expert; ++e) {
        const core::ExpertTier::Source src = tier->locate(layer, e);
        if (src.dev == nullptr) return nullptr;  // At least one expert is offloaded -> use ExpertTier path
        ptrs[static_cast<size_t>(e)] = src.dev;
    }
    const uint8_t** d_tab = nullptr;
    if (cudaMalloc(&d_tab, static_cast<size_t>(n_expert) * sizeof(const uint8_t*)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    cudaMemcpyAsync(d_tab, ptrs.data(), static_cast<size_t>(n_expert) * sizeof(const uint8_t*),
                    cudaMemcpyHostToDevice, stream);
    return d_tab;
}

}  // namespace

NemoChonkForward::NemoChonkForward(const NemoChonkModel& model) : model_(model) {}

NemoChonkForward::~NemoChonkForward() {
    if (stream_) cudaStreamSynchronize(stream_);

    for (auto& kv : trunk_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    trunk_graphs_.clear();
    trunk_graph_seen_.clear();
    for (auto& kv : draft_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    draft_graphs_.clear();
    draft_graph_seen_.clear();
    for (auto& kv : mtp_kv_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    mtp_kv_graphs_.clear();
    mtp_kv_graph_seen_.clear();

    for (const uint8_t** p : d_trunk_expert_tables_) if (p) cudaFree(p);
    if (d_mtp_expert_table_) cudaFree(d_mtp_expert_table_);

    for (float* p : ssm_state_) if (p) cudaFree(p);
    for (__nv_bfloat16* p : conv_state_) if (p) cudaFree(p);
    free_dev(d_gdp_active_slot_);
    for (__nv_bfloat16* p : gdp_conv_w_) if (p) cudaFree(p);
    for (uint8_t* p : dsa_idx_k_cache_) if (p) cudaFree(p);
    for (uint8_t* p : dsa_kv_cache_) if (p) cudaFree(p);

    free_dev(mtp_idx_k_cache_);
    free_dev(mtp_kv_cache_bf16_);

    free_dev(d_tokens_);
    free_dev(d_slots_);
    free_dev(d_seq_lens_);
    free_dev(wide_streams_);
    free_dev(h_mixer_);
    free_dev(h_sc_);
    free_dev(sc_q_fp8_);
    free_dev(sc_qs_swz_);
    free_dev(h_ffn_);
    free_dev(u_mixer_);
    free_dev(u_routed_);
    free_dev(u_shared_);
    free_dev(h_final_);
    free_dev(window_final_h_);
    free_dev(last_trunk_h_);

    free_dev(gdp_in_buf_);
    free_dev(gdp_db_tmp_);
    free_dev(gdp_q_);
    free_dev(gdp_k_);
    free_dev(gdp_v_);
    free_dev(gdp_qkv_);
    free_dev(gdp_qkv_silu_);
    free_dev(gdp_vz_hm_);
    free_dev(gdp_z_);
    free_dev(gdp_decay_);
    free_dev(gdp_beta_);
    free_dev(gdp_out_);
    free_dev(gdp_qk_norm_);
    free_dev(gdp_gates_);
    free_dev(gdp_gated_out_);
    if (gdp_wy_scratch_) {
        cudaFree(gdp_wy_scratch_);
        gdp_wy_scratch_ = nullptr;
    }

    free_dev(d_ssm_snaps_);
    free_dev(d_ssm_states_);
    free_dev(d_conv_snaps_);
    free_dev(d_conv_states_);

    free_dev(dsa_qkv_);
    free_dev(dsa_q_);
    free_dev(dsa_k_);
    free_dev(dsa_v_);
    free_dev(dsa_attn_out_);
    free_dev(idx_q_normed_);
    free_dev(idx_q_);
    free_dev(idx_k_);
    free_dev(idx_w_);
    free_dev(idx_q_fp8_);
    free_dev(idx_w_eff_);
    free_dev(idx_scores_);
    free_dev(idx_topk_);
    if (idx_topk_scratch_) cudaFree(idx_topk_scratch_);
    free_dev(dsa_split_buf_);

    free_dev(dense_mid_);
    free_dev(sh_mid_);
    free_dev(router_logits_);
    free_dev(d_topk_ids_);
    free_dev(d_topk_w_);
    free_dev(h_lat_);
    free_dev(h_lat_f32_);
    free_dev(y_lat_accum_);
    free_dev(w2_partial_scratch_);
    free_dev(y_lat_normed_);
    free_dev(moe_mid_);
    free_dev(d_tile_eid_);
    free_dev(d_tile_start_);
    free_dev(d_tile_cnt_);
    free_dev(d_n_tiles_);
    free_dev(d_exp_start_);
    free_dev(d_exp_cnt_);
    free_dev(d_sorted_tok_);
    free_dev(d_sorted_pair_);
    free_dev(d_sorted_w_);
    free_dev(d_gpu_blobs_);
    free_dev(d_gpu_tok_);
    free_dev(d_gpu_w_);
    free_dev(d_cpu_tok_);
    free_dev(d_cpu_row_);
    free_dev(d_cpu_w_);

    free_dev(act_fp8_);
    free_dev(act_scale_);
    free_dev(mx8_w_bf16_tmp_);
    free_dev(mx8_splitk_buf_);
    free_dev(mx8_tickets_);
    if (exl3_act_scratch_) {
        cudaFree(exl3_act_scratch_);
        exl3_act_scratch_ = nullptr;
    }
    free_dev(exl3_pf_w_fp8_);
    free_dev(exl3_pf_ws_swz_);
    if (lmhead_screen_scratch_) {
        cudaFree(lmhead_screen_scratch_);
        lmhead_screen_scratch_ = nullptr;
    }

    free_dev(d_logits_);
    free_dev(d_logits_full_);
    free_dev(d_local_val_);
    free_dev(d_local_idx_);
    free_dev(d_local_z_);
    free_dev(d_logit_bias_);
    free_dev(d_mask_);
    free_dev(d_resample_pick_);
    free_dev(d_picks_);
    free_dev(d_argmax_val_);
    free_dev(d_argmax_idx_);
    free_dev(d_history_);
    free_dev(mtp_eh_);
    free_dev(mtp_x0_);
    free_dev(mtp_res_);
    free_dev(mtp_h_cur_);
    free_dev(mtp_h_norm_);
    free_dev(mtp_h_f32_);
    free_dev(mtp_act_q8_1_);
    if (screen_scratch_) cudaFree(screen_scratch_);
    free_dev(d_draft_logit_);
    free_dev(d_draft_ids_);
    free_dev(d_draft_conf_);
    free_dev(d_mtp_slots_);
    free_dev(d_mtp_lens_);

    if (h_tokens_) cudaFreeHost(h_tokens_);
    if (h_slots_) cudaFreeHost(h_slots_);
    if (h_lens_) cudaFreeHost(h_lens_);
    if (h_topk_ids_) cudaFreeHost(h_topk_ids_);
    if (h_topk_w_) cudaFreeHost(h_topk_w_);
    if (h_picks_) cudaFreeHost(h_picks_);
    if (h_draft_ids_) cudaFreeHost(h_draft_ids_);
    if (h_draft_conf_) cudaFreeHost(h_draft_conf_);
    if (h_mtp_slots_) cudaFreeHost(h_mtp_slots_);
    if (h_mtp_lens_) cudaFreeHost(h_mtp_lens_);

    for (auto& kv : lt_mx8_plans_) {
        if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
        if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    lt_mx8_plans_.clear();
    if (cublaslt_ws_) {
        cudaFree(cublaslt_ws_);
        cublaslt_ws_ = nullptr;
    }
    if (cublaslt_) cublasLtDestroy(cublaslt_);
    if (cublas_) cublasDestroy(cublas_);
    if (ev_ylat_ready_) cudaEventDestroy(ev_ylat_ready_);
    if (ev_ylat_done_) cudaEventDestroy(ev_ylat_done_);
    if (ev_sh_ready_) cudaEventDestroy(ev_sh_ready_);
    if (ev_sh_done_) cudaEventDestroy(ev_sh_done_);
    if (comm_stream_) cudaStreamDestroy(comm_stream_);
    if (stream_) cudaStreamDestroy(stream_);
}

model::Result NemoChonkForward::init(int64_t max_context) {
    if (initialized_) return {};
    const Geometry& g = model_.geo();
    tp_ = model_.tp();
    gdp_heads_local_ = model_.local_gdp_heads();
    dsa_heads_local_ = model_.local_dsa_heads();
    n_ff_dense_local_ = model_.local_n_ff_dense();
    n_ff_exp_local_ = model_.local_n_ff_exp();
    n_vocab_local_ = model_.local_n_vocab();
    vocab_offset_ = model_.vocab_offset();
    max_context_ = max_context > 0 ? max_context : g.context_length;

    if (cudaSetDevice(model_.device()) != cudaSuccess) return cuda_err("cudaSetDevice");
    {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, model_.device()) == cudaSuccess && sms > 0) {
            compact_gpu_ = (sms < 96);
        }
    }
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) return cuda_err("cudaStreamCreate");
    if (tp_ && tp_->enabled()) {
        if (cudaStreamCreateWithFlags(&comm_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ylat_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ylat_done_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_sh_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_sh_done_, cudaEventDisableTiming) != cudaSuccess) {
            return cuda_err("create TP comm stream/events");
        }
    }
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
        return {model::Status::Error, "nemochonk: failed creating cuBLAS handle"};
    }
    if (cublasLtCreate(&cublaslt_) == CUBLAS_STATUS_SUCCESS) {
        cublaslt_ws_bytes_ = 32u * 1024u * 1024u;
        if (cudaMalloc(&cublaslt_ws_, cublaslt_ws_bytes_) != cudaSuccess) {
            cublaslt_ws_ = nullptr;
            cublaslt_ws_bytes_ = 0;
        }
    }

    n_gdp_ = 0;
    n_dsa_ = 0;
    int n_moe = 0;
    for (const BlockSpec& b : g.blocks) {
        if (b.mixer == MixerKind::Gdp) ++n_gdp_;
        else ++n_dsa_;
        if (b.ffn == FfnKind::Moe) ++n_moe;
    }

    // Build zero-sync GPU expert pointer tables for any 100%-VRAM-resident MoE layers (TP=1 ExpertTier or TP=2 slabs)
    d_trunk_expert_tables_.assign(static_cast<size_t>(n_moe), nullptr);
    if (model_.tp_size() > 1) {
        all_trunk_vram_resident_ = (n_moe > 0);
        for (int m = 0; m < n_moe; ++m) {
            const auto& ptrs = model_.tp_trunk_expert_ptrs(m);
            if (static_cast<int>(ptrs.size()) != g.n_expert) {
                all_trunk_vram_resident_ = false;
                continue;
            }
            const uint8_t** d_tab = nullptr;
            if (cudaMalloc(&d_tab, ptrs.size() * sizeof(const uint8_t*)) != cudaSuccess) {
                return cuda_err("allocate TP trunk expert table");
            }
            cudaMemcpyAsync(d_tab, ptrs.data(), ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream_);
            d_trunk_expert_tables_[static_cast<size_t>(m)] = d_tab;
        }
        const auto& mtp_ptrs = model_.tp_mtp_expert_ptrs();
        if (static_cast<int>(mtp_ptrs.size()) == g.n_expert) {
            if (cudaMalloc(&d_mtp_expert_table_, mtp_ptrs.size() * sizeof(const uint8_t*)) != cudaSuccess) {
                return cuda_err("allocate TP MTP expert table");
            }
            cudaMemcpyAsync(d_mtp_expert_table_, mtp_ptrs.data(), mtp_ptrs.size() * sizeof(const uint8_t*),
                            cudaMemcpyHostToDevice, stream_);
        }
    } else {
        all_trunk_vram_resident_ = (n_moe > 0 && model_.tier() != nullptr);
        if (model_.tier()) {
            for (int m = 0; m < n_moe; ++m) {
                d_trunk_expert_tables_[static_cast<size_t>(m)] =
                    build_all_vram_table(model_.tier(), m, g.n_expert, stream_);
                if (d_trunk_expert_tables_[static_cast<size_t>(m)] == nullptr) {
                    all_trunk_vram_resident_ = false;
                }
            }
        }
        if (model_.draft_tier()) {
            d_mtp_expert_table_ = build_all_vram_table(model_.draft_tier(), 0, g.n_expert, stream_);
        }
    }

    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int n_ff_exp = n_ff_exp_local_;
    const int top_k = g.n_expert_used;
    const int gdp_q_dim = gdp_heads_local_ * g.gdp_k_dim;
    const int gdp_k_dim = gdp_heads_local_ * g.gdp_householder * g.gdp_k_dim;
    const int gdp_v_dim = gdp_heads_local_ * g.gdp_householder * g.gdp_v_dim;
    gdp_d_conv_ = gdp_q_dim + gdp_k_dim + gdp_v_dim;
    gdp_ssm_elems_ = static_cast<size_t>(gdp_heads_local_) * static_cast<size_t>(g.gdp_v_dim) * static_cast<size_t>(g.gdp_k_dim);
    gdp_conv_elems_ = static_cast<size_t>(gdp_d_conv_) * static_cast<size_t>(g.gdp_conv_k - 1);
    gdp_state_bytes_ = static_cast<size_t>(n_gdp_) *
                       (gdp_ssm_elems_ * sizeof(float) + gdp_conv_elems_ * sizeof(__nv_bfloat16));

    // Allocate 32 GDP recurrent states, 4-slot rollback snapshots, and concatenated [16896, 4] conv weights
    ssm_state_.assign(static_cast<size_t>(n_gdp_), nullptr);
    conv_state_.assign(static_cast<size_t>(n_gdp_), nullptr);
    ssm_snap_.assign(static_cast<size_t>(n_gdp_), nullptr);
    conv_snap_.assign(static_cast<size_t>(n_gdp_), nullptr);
    gdp_conv_w_.assign(static_cast<size_t>(n_gdp_), nullptr);

    int gi = 0;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (g.blocks[static_cast<size_t>(b)].mixer != MixerKind::Gdp) continue;
        if (!alloc_dev(ssm_state_[static_cast<size_t>(gi)], gdp_ssm_elems_ * (kGdpRollbackSlots + 1)) ||
            !alloc_dev(conv_state_[static_cast<size_t>(gi)], gdp_conv_elems_ * (kGdpRollbackSlots + 1)) ||
            !alloc_dev(gdp_conv_w_[static_cast<size_t>(gi)], static_cast<size_t>(gdp_d_conv_) * g.gdp_conv_k)) {
            return cuda_err("allocate GDP state/weights");
        }
        ssm_snap_[static_cast<size_t>(gi)] = ssm_state_[static_cast<size_t>(gi)] + gdp_ssm_elems_;
        conv_snap_[static_cast<size_t>(gi)] = conv_state_[static_cast<size_t>(gi)] + gdp_conv_elems_;
        const DevTensor* qw = model_.tensor(b, "gdp_q_conv1d.weight");
        const DevTensor* kw = model_.tensor(b, "gdp_k_conv1d.weight");
        const DevTensor* vw = model_.tensor(b, "gdp_v_conv1d.weight");
        if (!qw || !kw || !vw) {
            return {model::Status::Error, "nemochonk: missing GDP conv1d weights in block " + std::to_string(b)};
        }
        const size_t qb = static_cast<size_t>(gdp_q_dim) * g.gdp_conv_k * sizeof(__nv_bfloat16);
        const size_t kb = static_cast<size_t>(gdp_k_dim) * g.gdp_conv_k * sizeof(__nv_bfloat16);
        const size_t vb = static_cast<size_t>(gdp_v_dim) * g.gdp_conv_k * sizeof(__nv_bfloat16);
        uint8_t* dst = reinterpret_cast<uint8_t*>(gdp_conv_w_[static_cast<size_t>(gi)]);
        cudaMemcpyAsync(dst, qw->ptr, qb, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(dst + qb, kw->ptr, kb, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(dst + qb + kb, vw->ptr, vb, cudaMemcpyDeviceToDevice, stream_);
        ++gi;
    }
    if (n_gdp_ > 0) {
        if (!alloc_dev(d_ssm_snaps_, static_cast<size_t>(n_gdp_)) ||
            !alloc_dev(d_ssm_states_, static_cast<size_t>(n_gdp_)) ||
            !alloc_dev(d_conv_snaps_, static_cast<size_t>(n_gdp_)) ||
            !alloc_dev(d_conv_states_, static_cast<size_t>(n_gdp_)) ||
            !alloc_dev(d_gdp_active_slot_, 1)) {
            return cuda_err("allocate GDP rollback pointer tables");
        }
        cudaMemsetAsync(d_gdp_active_slot_, 0, sizeof(int32_t), stream_);
        cudaMemcpyAsync(d_ssm_snaps_, ssm_snap_.data(), static_cast<size_t>(n_gdp_) * sizeof(const float*),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_ssm_states_, ssm_state_.data(), static_cast<size_t>(n_gdp_) * sizeof(float*),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_conv_snaps_, conv_snap_.data(), static_cast<size_t>(n_gdp_) * sizeof(const __nv_bfloat16*),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_conv_states_, conv_state_.data(), static_cast<size_t>(n_gdp_) * sizeof(__nv_bfloat16*),
                        cudaMemcpyHostToDevice, stream_);
    }

    // Allocate 8 trunk DSA paged caches (132B/tok indexer K + 528B/tok FP8 KV)
    dsa_idx_k_cache_.assign(static_cast<size_t>(n_dsa_), nullptr);
    dsa_kv_cache_.assign(static_cast<size_t>(n_dsa_), nullptr);
    kv_bytes_ = 0;
    for (int d = 0; d < n_dsa_; ++d) {
        const size_t idx_b = static_cast<size_t>(max_context_) * kIdxKBytesPerTok;
        const size_t kv_b = static_cast<size_t>(max_context_) * kDsaKvBytesPerTok;
        if (!alloc_dev(dsa_idx_k_cache_[static_cast<size_t>(d)], idx_b) ||
            !alloc_dev(dsa_kv_cache_[static_cast<size_t>(d)], kv_b)) {
            return cuda_err("allocate DSA KV cache");
        }
        kv_bytes_ += idx_b + kv_b;
    }

    // Optional MTP DSA cache (132B/tok FP8 indexer K + 1024B/tok BF16 KV)
    if (g.has_mtp && model_.config().mtp_depth > 0) {
        const size_t mtp_idx_b = static_cast<size_t>(max_context_) * kIdxKBytesPerTok;
        const size_t mtp_kv_elems = static_cast<size_t>(max_context_) * kMtpKvElemsPerTok;
        if (!alloc_dev(mtp_idx_k_cache_, mtp_idx_b) || !alloc_dev(mtp_kv_cache_bf16_, mtp_kv_elems)) {
            return cuda_err("allocate MTP KV cache");
        }
        kv_bytes_ += mtp_idx_b + mtp_kv_elems * sizeof(__nv_bfloat16);
    }

    // Size prefill chunk dynamically from available VRAM when all trunk experts are resident.
    if (all_trunk_vram_resident_) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b >= (size_t(24) << 30)) prefill_cap_ = kPrefillChunk;
            else if (free_b >= (size_t(16) << 30)) prefill_cap_ = 4096;
            else if (free_b >= (size_t(10) << 30)) prefill_cap_ = 2048;
            else prefill_cap_ = 1024;
        } else {
            prefill_cap_ = 1024;
        }
    } else {
        prefill_cap_ = kOffloadPrefillChunk;
    }
    const int C = prefill_cap_;
    const int W = kMaxWindowTokens;
    moe_cap_ = all_trunk_vram_resident_ ? C : W;
    const int max_tiles = std::max(
        moe_group_max_tiles(moe_cap_, top_k, g.n_expert, kMoePrefillTileM),
        moe_group_max_tiles(W, top_k, g.n_expert, kMoeDecodeTileM));
    const int max_act_k = std::max({n_ff_dense_local_, n_ff_exp, 2 * D, dsa_heads_local_ * g.head_dim});
    const int gdp_in_dim = gdp_d_conv_ + gdp_heads_local_ * g.gdp_v_dim + gdp_heads_local_ + gdp_heads_local_ * g.gdp_householder;
    gdp_in_dim_local_ = gdp_in_dim;
    const size_t max_mx8_elems =
        static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim, 2 * D})) * static_cast<size_t>(D);

    bool ok = true;
    ok &= alloc_dev(d_tokens_, C);
    ok &= alloc_dev(d_slots_, C);
    ok &= alloc_dev(d_seq_lens_, C);
    ok &= alloc_dev(wide_streams_, static_cast<size_t>(C) * g.wide_streams * D);
    ok &= alloc_dev(h_mixer_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(h_sc_, static_cast<size_t>(C) * D);
    const size_t c_pad128 = static_cast<size_t>(((C + 127) / 128) * 128);
    ok &= alloc_dev(sc_q_fp8_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(sc_qs_swz_, c_pad128 * static_cast<size_t>(D / 32));
    ok &= alloc_dev(h_ffn_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(u_mixer_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(u_routed_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(u_shared_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(h_final_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(window_final_h_, static_cast<size_t>(W) * D);
    ok &= alloc_dev(last_trunk_h_, D);
    g_n_embd_ = D;

    bool has_unfused_gdp = false;
    bool has_overlay_gdp = false;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (g.blocks[static_cast<size_t>(b)].mixer != MixerKind::Gdp) continue;
        if (model_.tensor(b, "gdp_qkvz.weight") != nullptr) {
            has_overlay_gdp = true;
        } else if (model_.tensor(b, "gdp_in.weight") == nullptr) {
            has_unfused_gdp = true;
        }
    }
    ok &= alloc_dev(gdp_in_buf_, static_cast<size_t>(C) * gdp_in_dim);
    if (has_overlay_gdp) {
        ok &= alloc_dev(gdp_db_tmp_, static_cast<size_t>(C) * static_cast<size_t>(gdp_heads_local_ * (1 + g.gdp_householder)));
    }
    if (has_unfused_gdp) {
        ok &= alloc_dev(gdp_q_, static_cast<size_t>(C) * gdp_q_dim);
        ok &= alloc_dev(gdp_k_, static_cast<size_t>(C) * gdp_k_dim);
        ok &= alloc_dev(gdp_v_, static_cast<size_t>(C) * gdp_v_dim);
        ok &= alloc_dev(gdp_qkv_, static_cast<size_t>(C) * gdp_d_conv_);
        ok &= alloc_dev(gdp_z_, static_cast<size_t>(C) * gdp_heads_local_ * g.gdp_v_dim);
        ok &= alloc_dev(gdp_decay_, static_cast<size_t>(C) * gdp_heads_local_);
        ok &= alloc_dev(gdp_beta_, static_cast<size_t>(C) * gdp_heads_local_ * g.gdp_householder);
    }
    const int gdp_legacy_cap = has_unfused_gdp ? C : std::max(W, 64);
    ok &= alloc_dev(gdp_qkv_silu_, static_cast<size_t>(gdp_legacy_cap) * gdp_d_conv_);
    ok &= alloc_dev(gdp_vz_hm_, static_cast<size_t>(gdp_legacy_cap) * gdp_heads_local_ * 4 * g.gdp_v_dim);
    ok &= alloc_dev(gdp_out_, static_cast<size_t>(C) * gdp_heads_local_ * g.gdp_v_dim);
    const size_t qk_prefill_f32_equiv = (static_cast<size_t>(gdp_legacy_cap) * gdp_heads_local_ * 4 * g.gdp_k_dim + 1u) / 2u;
    const size_t qk_decode_f32 = static_cast<size_t>(W) * gdp_heads_local_ * 4 * g.gdp_k_dim;
    ok &= alloc_dev(gdp_qk_norm_, std::max(qk_prefill_f32_equiv, qk_decode_f32));
    ok &= alloc_dev(gdp_gates_, static_cast<size_t>(gdp_legacy_cap) * gdp_heads_local_ * 4);
    ok &= alloc_dev(gdp_gated_out_, static_cast<size_t>(C) * gdp_heads_local_ * g.gdp_v_dim);
    const size_t wy_bytes = gdp_wy_scratch_bytes(C, gdp_heads_local_);
    if (wy_bytes > 0) {
        ok &= (cudaMalloc(&gdp_wy_scratch_, wy_bytes) == cudaSuccess);
    }

    ok &= alloc_dev(dsa_qkv_, static_cast<size_t>(C) * (dsa_heads_local_ + 2) * g.head_dim);
    ok &= alloc_dev(dsa_q_, static_cast<size_t>(C) * dsa_heads_local_ * g.head_dim);
    ok &= alloc_dev(dsa_k_, static_cast<size_t>(C) * g.head_dim);
    ok &= alloc_dev(dsa_v_, static_cast<size_t>(C) * g.head_dim);
    ok &= alloc_dev(dsa_attn_out_, static_cast<size_t>(C) * dsa_heads_local_ * g.head_dim);
    ok &= alloc_dev(idx_q_normed_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(idx_q_, static_cast<size_t>(C) * g.dsa_heads * g.dsa_dim);
    ok &= alloc_dev(idx_k_, static_cast<size_t>(C) * g.dsa_dim);
    ok &= alloc_dev(idx_w_, static_cast<size_t>(C) * g.dsa_heads);
    ok &= alloc_dev(idx_q_fp8_, static_cast<size_t>(C) * g.dsa_heads * g.dsa_dim);
    ok &= alloc_dev(idx_w_eff_, static_cast<size_t>(C) * g.dsa_heads);
    ok &= alloc_dev(idx_scores_, static_cast<size_t>(kDsaPrefillSubChunk) * static_cast<size_t>(max_context_));
    ok &= alloc_dev(idx_topk_, static_cast<size_t>(C) * static_cast<size_t>(g.dsa_topk));
    if (cudaMalloc(&idx_topk_scratch_, kDsaTopkScratchBytes) != cudaSuccess) {
        ok = false;
    } else {
        cudaMemsetAsync(idx_topk_scratch_, 0, kDsaTopkScratchBytes, stream_);
    }
    const size_t split_slots = std::max(static_cast<size_t>(W) * static_cast<size_t>(kDsaSplitK), static_cast<size_t>(512));
    ok &= alloc_dev(dsa_split_buf_, split_slots * static_cast<size_t>(dsa_heads_local_) *
                                        static_cast<size_t>(kDsaSplitRowFloats));

    ok &= alloc_dev(dense_mid_, static_cast<size_t>(C) * n_ff_dense_local_);
    ok &= alloc_dev(sh_mid_, static_cast<size_t>(C) * n_ff_exp);
    ok &= alloc_dev(router_logits_, static_cast<size_t>(moe_cap_) * g.n_expert);
    ok &= alloc_dev(d_topk_ids_, static_cast<size_t>(moe_cap_) * top_k);
    ok &= alloc_dev(d_topk_w_, static_cast<size_t>(moe_cap_) * top_k);
    ok &= alloc_dev(h_lat_, static_cast<size_t>(moe_cap_) * n_lat);
    ok &= alloc_dev(h_lat_f32_, static_cast<size_t>(W) * n_lat);
    ok &= alloc_dev(y_lat_accum_, static_cast<size_t>(moe_cap_) * n_lat);
    ok &= alloc_dev(w2_partial_scratch_, static_cast<size_t>(W) * static_cast<size_t>(top_k) * static_cast<size_t>(n_lat));
    ok &= alloc_dev(y_lat_normed_, static_cast<size_t>(moe_cap_) * n_lat);
    const size_t moe_bf16_elems = static_cast<size_t>(W) * top_k * n_ff_exp;
    const size_t moe_prefill_det_bytes =
        (n_ff_exp == 4096) ? static_cast<size_t>(moe_cap_) * top_k * static_cast<size_t>(n_lat) * sizeof(__nv_bfloat16) : 0u;
    const size_t moe_fp8_bytes =
        static_cast<size_t>(moe_cap_) * top_k * (static_cast<size_t>(n_ff_exp) + static_cast<size_t>(n_ff_exp / 32)) +
        static_cast<size_t>(moe_cap_) * (static_cast<size_t>(n_lat) + static_cast<size_t>(n_lat / 32)) +
        moe_prefill_det_bytes + 1024u;
    const size_t moe_mid_elems = all_trunk_vram_resident_
        ? std::max(moe_bf16_elems, (moe_fp8_bytes + sizeof(__nv_bfloat16) - 1u) / sizeof(__nv_bfloat16))
        : static_cast<size_t>(moe_cap_) * top_k * n_ff_exp;
    ok &= alloc_dev(moe_mid_, moe_mid_elems);
    ok &= alloc_dev(d_tile_eid_, max_tiles);
    ok &= alloc_dev(d_tile_start_, max_tiles);
    ok &= alloc_dev(d_tile_cnt_, max_tiles);
    ok &= alloc_dev(d_n_tiles_, 1);
    ok &= alloc_dev(d_exp_start_, g.n_expert);
    ok &= alloc_dev(d_exp_cnt_, g.n_expert);
    ok &= alloc_dev(d_sorted_tok_, static_cast<size_t>(moe_cap_) * top_k);
    ok &= alloc_dev(d_sorted_pair_, static_cast<size_t>(moe_cap_) * top_k);
    ok &= alloc_dev(d_sorted_w_, static_cast<size_t>(moe_cap_) * top_k);
    ok &= alloc_dev(d_gpu_blobs_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_gpu_tok_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_gpu_w_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_cpu_tok_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_cpu_row_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_cpu_w_, static_cast<size_t>(W) * top_k);

    ok &= alloc_dev(act_fp8_, static_cast<size_t>(W) * max_act_k);
    ok &= alloc_dev(act_scale_, static_cast<size_t>(W) * (max_act_k / 32));
    ok &= alloc_dev(mx8_w_bf16_tmp_, max_mx8_elems);
    ok &= alloc_dev(mx8_splitk_buf_, static_cast<size_t>(8) * static_cast<size_t>(W) * static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim, D})));
    ok &= alloc_dev(mx8_tickets_, 4096);
    if (ok) ok &= (cudaMemset(mx8_tickets_, 0, 4096 * sizeof(int32_t)) == cudaSuccess);
    if (model_.has_trunk_overlay()) {
        const size_t exl3_act_b = exl3_dense_act_scratch_bytes(W, max_act_k);
        ok &= (cudaMalloc(&exl3_act_scratch_, exl3_act_b) == cudaSuccess);
        exl3_pf_w_cap_ = max_mx8_elems;
        const size_t max_n_pad = static_cast<size_t>(((std::max({n_ff_dense_local_, gdp_in_dim, 2 * D}) + 127) / 128) * 128);
        exl3_pf_ws_cap_ = max_n_pad * static_cast<size_t>(std::max(D, max_act_k) / 32);
        ok &= alloc_dev(exl3_pf_w_fp8_, exl3_pf_w_cap_);
        ok &= alloc_dev(exl3_pf_ws_swz_, exl3_pf_ws_cap_);
    }

    ok &= alloc_dev(d_logits_, static_cast<size_t>(W) * static_cast<size_t>(n_vocab_local_));
    ok &= alloc_dev(d_local_val_, W);
    ok &= alloc_dev(d_local_idx_, W);
    ok &= alloc_dev(d_local_z_, W);
    ok &= alloc_dev(d_picks_, W);
    ok &= alloc_dev(d_argmax_val_, W * static_cast<size_t>(kArgmaxSplits));
    ok &= alloc_dev(d_argmax_idx_, W * static_cast<size_t>(kArgmaxSplits));
    ok &= alloc_dev(mtp_eh_, static_cast<size_t>(kDsaPrefillSubChunk) * 2 * D);
    ok &= alloc_dev(mtp_x0_, static_cast<size_t>(kDsaPrefillSubChunk) * D);
    ok &= alloc_dev(mtp_res_, static_cast<size_t>(W) * D);
    ok &= alloc_dev(mtp_h_cur_, static_cast<size_t>(kMaxBatchSlots) * D);
    ok &= alloc_dev(mtp_h_norm_, static_cast<size_t>(kMaxBatchSlots) * D);
    ok &= alloc_dev(mtp_h_f32_, static_cast<size_t>(kMaxBatchSlots) * D);
    ok &= alloc_dev(mtp_act_q8_1_, static_cast<size_t>(kMaxBatchSlots) * static_cast<size_t>(D / 32) * 36u);
    ok &= alloc_dev(d_draft_logit_, kMaxBatchSlots);
    ok &= alloc_dev(d_draft_ids_, 5 * kMaxBatchSlots);
    ok &= alloc_dev(d_draft_conf_, 4 * kMaxBatchSlots);
    ok &= alloc_dev(d_mtp_slots_, 4 * kMaxBatchSlots);
    ok &= alloc_dev(d_mtp_lens_, 4 * kMaxBatchSlots);
    if (model_.draft_head_screen() != nullptr) {
        const size_t sb = static_cast<size_t>(kMaxBatchSlots) * kernels::q80_screen_scratch_bytes(n_vocab_local_);
        ok &= (cudaMalloc(&screen_scratch_, sb) == cudaSuccess);
    }

    ok &= (cudaHostAlloc(&h_tokens_, static_cast<size_t>(C) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_slots_, static_cast<size_t>(C) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_lens_, static_cast<size_t>(C) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_topk_ids_, static_cast<size_t>(W) * top_k * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_topk_w_, static_cast<size_t>(W) * top_k * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_picks_, static_cast<size_t>(W) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_draft_ids_, 5 * kMaxBatchSlots * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_draft_conf_, 4 * kMaxBatchSlots * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_mtp_slots_, 4 * kMaxBatchSlots * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_mtp_lens_, 4 * kMaxBatchSlots * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    if (!ok) return cuda_err("allocate NemoChonkForward scratch buffers");

    reset();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("init sync");
    observed_tier_epoch_ = model_.tier_epoch();
    initialized_ = true;
    return {};
}

model::Result NemoChonkForward::sync_expert_tables() {
    const uint64_t cur_epoch = model_.tier_epoch();
    if (observed_tier_epoch_ == cur_epoch) return {};
    if (model_.tp_size() > 1) {
        observed_tier_epoch_ = cur_epoch;
        return {};
    }

    if (stream_) cudaStreamSynchronize(stream_);
    for (auto& kv : trunk_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    trunk_graphs_.clear();
    trunk_graph_seen_.clear();

    for (const uint8_t**& p : d_trunk_expert_tables_) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    }

    const Geometry& g = model_.geo();
    const int n_moe = static_cast<int>(d_trunk_expert_tables_.size());
    int n_resident_layers = 0;
    all_trunk_vram_resident_ = (n_moe > 0 && model_.tier() != nullptr);
    if (model_.tier()) {
        for (int m = 0; m < n_moe; ++m) {
            d_trunk_expert_tables_[static_cast<size_t>(m)] =
                build_all_vram_table(model_.tier(), m, g.n_expert, stream_);
            if (d_trunk_expert_tables_[static_cast<size_t>(m)] != nullptr) {
                ++n_resident_layers;
            } else {
                all_trunk_vram_resident_ = false;
            }
        }
    }
    if (stream_) cudaStreamSynchronize(stream_);
    observed_tier_epoch_ = cur_epoch;
    basalt::log::info("nemochonk",
                      "rebuilt expert tables for tier_epoch=%llu (%d/%d layers VRAM-resident, trunk graphs invalidated)",
                      static_cast<unsigned long long>(cur_epoch), n_resident_layers, n_moe);
    return {};
}

void NemoChonkForward::sync_gdp_slot0(NemoChonkForward* target) const {
    if (!target || target->gdp_active_slot_ == 0 || n_gdp_ <= 0) return;
    const int accept_idx = target->gdp_active_slot_ - 1;
    if (target->d_ssm_snaps_ != nullptr && ((gdp_ssm_elems_ & 3u) == 0u) && ((gdp_conv_elems_ & 3u) == 0u)) {
        launch_gdp_rollback_all(
            target->d_ssm_snaps_, target->d_ssm_states_,
            target->d_conv_snaps_, target->d_conv_states_,
            n_gdp_, accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
    } else {
        for (int gi = 0; gi < n_gdp_; ++gi) {
            launch_gdp_rollback(
                target->ssm_snap_[static_cast<size_t>(gi)], target->ssm_state_[static_cast<size_t>(gi)],
                target->conv_snap_[static_cast<size_t>(gi)], target->conv_state_[static_cast<size_t>(gi)],
                accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
        }
    }
    target->gdp_active_slot_ = 0;
    if (target->d_gdp_active_slot_ != nullptr) {
        cudaMemsetAsync(target->d_gdp_active_slot_, 0, sizeof(int32_t), stream_);
    }
}

void NemoChonkForward::reset_on(NemoChonkForward* target) {
    if (!target) return;
    for (int gi = 0; gi < n_gdp_; ++gi) {
        cudaMemsetAsync(target->ssm_state_[static_cast<size_t>(gi)], 0, gdp_ssm_elems_ * sizeof(float), stream_);
        cudaMemsetAsync(target->conv_state_[static_cast<size_t>(gi)], 0, gdp_conv_elems_ * sizeof(__nv_bfloat16), stream_);
    }
    target->gdp_active_slot_ = 0;
    target->last_window_used_ring_ = false;
    if (target->d_gdp_active_slot_ != nullptr) {
        cudaMemsetAsync(target->d_gdp_active_slot_, 0, sizeof(int32_t), stream_);
    }
    target->committed_pos_ = 0;
    target->mtp_kv_pos_ = 0;
    target->has_prev_h_ = false;
    target->last_draft_valid_ = false;
    target->last_draft_pos_ = -1;
    target->last_draft_token_ = -1;
    target->last_window_n_ = 0;
    target->last_logit_rows_ = 0;
    target->last_window_pos_ = 0;
    target->last_window_has_snaps_ = false;
    target->last_window_tokens_.clear();
}

void NemoChonkForward::reset() {
    reset_on(this);
}

model::Result NemoChonkForward::linear_bf16_or_mxfp8(const DevTensor* w, const __nv_bfloat16* x, __nv_bfloat16* y,
                                                     int T, int N, int K, float clamp_relu2_scale,
                                                     bool prequant_x,
                                                     const uint8_t* ext_x_fp8,
                                                     const uint8_t* ext_xs_swz,
                                                     int ld_y) {
    if (!w || !w->ptr) return {model::Status::Error, "nemochonk: missing linear weight tensor"};
    if (activation_tap_ != nullptr && x != nullptr && !prequant_x) {
        (*activation_tap_)(w->name, x, T, K, stream_);
    }
    if (kernels::cpu::exl3_supported(w->type)) {
        const int k2 = kernels::cpu::exl3_k2(w->type);
        const int out_ld = ld_y > 0 ? ld_y : N;
        if (T <= 32) {
            launch_exl3_dense_linear_bf16(
                x, w->ptr, y, k2, T, N, K, out_ld, clamp_relu2_scale,
                exl3_act_scratch_, mx8_splitk_buf_, mx8_tickets_, stream_);
            return {};
        }
        // Blackwell MXFP8 Tensor Core prefill for EXL3 weights (2x BF16 TC throughput on sm_120a/sm_121a).
        {
            const size_t n_pad = static_cast<size_t>(((N + 127) / 128) * 128);
            const size_t m_pad = static_cast<size_t>(((T + 127) / 128) * 128);
            const size_t ks_pad = static_cast<size_t>(K / 32);
            const size_t x_fp8_b = static_cast<size_t>(T) * static_cast<size_t>(K);
            const size_t off_xs = (x_fp8_b + 255u) & ~static_cast<size_t>(255u);
            const size_t xs_b = m_pad * ks_pad;
            const size_t ws_b = n_pad * ks_pad;
            const size_t mx8_tmp_cap = static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim_local_, 2 * model_.geo().n_embd})) *
                                       static_cast<size_t>(model_.geo().n_embd) * sizeof(__nv_bfloat16);
            const int ld_pad = out_ld - N;
            const bool can_exl3_mx8 = (k2 == 8 && out_ld >= N && (out_ld % 16) == 0 &&
                                       (clamp_relu2_scale <= 0.0f || out_ld == N) &&
                                       T < 65536 && N < 65536 && K < 65536 && ld_pad < 65536 &&
                                       cublaslt_ != nullptr && cublaslt_ws_ != nullptr &&
                                       (K % 128) == 0 && N >= 128 && (N % 128) == 0 &&
                                       exl3_pf_w_fp8_ != nullptr && exl3_pf_ws_swz_ != nullptr &&
                                       static_cast<size_t>(N) * static_cast<size_t>(K) <= exl3_pf_w_cap_ &&
                                       ws_b <= exl3_pf_ws_cap_ && (off_xs + xs_b) <= mx8_tmp_cap);
            if (can_exl3_mx8) {
                uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
                uint8_t* d_x_fp8 = tmp_base;
                uint8_t* d_xs_swz = tmp_base + off_xs;
                const uint8_t* b_fp8 = (prequant_x && ext_x_fp8 != nullptr) ? ext_x_fp8 : d_x_fp8;
                const uint8_t* b_xs_swz = (prequant_x && ext_xs_swz != nullptr) ? ext_xs_swz : d_xs_swz;
                uint8_t* d_w_fp8 = exl3_pf_w_fp8_;
                uint8_t* d_ws_swz = exl3_pf_ws_swz_;

                const uint64_t pkey = (static_cast<uint64_t>(ld_pad) << 48) |
                                      (static_cast<uint64_t>(T) << 32) |
                                      (static_cast<uint64_t>(N) << 16) |
                                      static_cast<uint64_t>(K);
                auto it = lt_mx8_plans_.find(pkey);
                if (it == lt_mx8_plans_.end()) {
                    LtMx8Plan plan{};
                    bool pok = (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
                    if (pok) {
                        const cublasOperation_t opT = CUBLAS_OP_T;
                        const cublasOperation_t opN = CUBLAS_OP_N;
                        const int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                        pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_ws_swz, sizeof(d_ws_swz)) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_xs_swz, sizeof(b_xs_swz)) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, K, T, K) == CUBLAS_STATUS_SUCCESS);
                        pok &= (cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, N, T, out_ld) == CUBLAS_STATUS_SUCCESS);
                    }
                    if (pok) {
                        cublasLtMatmulPreference_t pref = nullptr;
                        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                 &cublaslt_ws_bytes_, sizeof(cublaslt_ws_bytes_));
                            cublasLtMatmulHeuristicResult_t hr[16] = {};
                            int got = 0;
                            if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, plan.desc, plan.lA, plan.lB, plan.lC, plan.lC,
                                                               pref, 16, hr, &got) == CUBLAS_STATUS_SUCCESS && got > 0) {
                                plan.algo = hr[0].algo;
                                plan.valid = true;
                                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                                const bool not_capturing =
                                    (cudaStreamIsCapturing(stream_, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
                                if (got > 1 && not_capturing) {
                                    launch_exl3_dequant_to_mxfp8_swizzled(w->ptr, d_w_fp8, d_ws_swz, N, K, stream_);
                                    if (!prequant_x) {
                                        launch_mxfp8_quant_act_swizzled(x, d_x_fp8, d_xs_swz, T, K, stream_);
                                    }
                                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                                    if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                                        const float alpha_t = 1.0f, beta_t = 0.0f;
                                        float best_ms = 1e30f;
                                        for (int ai = 0; ai < got; ++ai) {
                                            if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_t,
                                                               d_w_fp8, plan.lA, b_fp8, plan.lB,
                                                               &beta_t, y, plan.lC, y, plan.lC,
                                                               &hr[ai].algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_) !=
                                                CUBLAS_STATUS_SUCCESS) {
                                                continue;
                                            }
                                            cudaEventRecord(e0, stream_);
                                            const cublasStatus_t st1 = cublasLtMatmul(
                                                cublaslt_, plan.desc, &alpha_t,
                                                d_w_fp8, plan.lA, b_fp8, plan.lB,
                                                &beta_t, y, plan.lC, y, plan.lC,
                                                &hr[ai].algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_);
                                            const cublasStatus_t st2 = cublasLtMatmul(
                                                cublaslt_, plan.desc, &alpha_t,
                                                d_w_fp8, plan.lA, b_fp8, plan.lB,
                                                &beta_t, y, plan.lC, y, plan.lC,
                                                &hr[ai].algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_);
                                            cudaEventRecord(e1, stream_);
                                            if (st1 == CUBLAS_STATUS_SUCCESS && st2 == CUBLAS_STATUS_SUCCESS &&
                                                cudaEventSynchronize(e1) == cudaSuccess) {
                                                float ms = 0.0f;
                                                if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                                                    best_ms = ms;
                                                    plan.algo = hr[ai].algo;
                                                }
                                            }
                                        }
                                    }
                                    if (e0) cudaEventDestroy(e0);
                                    if (e1) cudaEventDestroy(e1);
                                }
                            }
                            cublasLtMatmulPreferenceDestroy(pref);
                        }
                    }
                    if (!plan.valid) {
                        if (plan.lA) { cublasLtMatrixLayoutDestroy(plan.lA); plan.lA = nullptr; }
                        if (plan.lB) { cublasLtMatrixLayoutDestroy(plan.lB); plan.lB = nullptr; }
                        if (plan.lC) { cublasLtMatrixLayoutDestroy(plan.lC); plan.lC = nullptr; }
                        if (plan.desc) { cublasLtMatmulDescDestroy(plan.desc); plan.desc = nullptr; }
                    }
                    if (lt_mx8_plans_.size() >= 256) {
                        cudaStreamSynchronize(stream_);
                        for (auto& kv : lt_mx8_plans_) {
                            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
                            if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
                            if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
                            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
                        }
                        lt_mx8_plans_.clear();
                    }
                    it = lt_mx8_plans_.emplace(pkey, plan).first;
                }
                if (it->second.valid) {
                    launch_exl3_dequant_to_mxfp8_swizzled(w->ptr, d_w_fp8, d_ws_swz, N, K, stream_);
                    if (!prequant_x) {
                        launch_mxfp8_quant_act_swizzled(x, d_x_fp8, d_xs_swz, T, K, stream_);
                    }
                    cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                   &d_ws_swz, sizeof(d_ws_swz));
                    cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                   &b_xs_swz, sizeof(b_xs_swz));
                    const float alpha = 1.0f, beta = 0.0f;
                    const cublasStatus_t st = cublasLtMatmul(
                        cublaslt_, it->second.desc, &alpha,
                        d_w_fp8, it->second.lA,
                        b_fp8, it->second.lB,
                        &beta, y, it->second.lC, y, it->second.lC,
                        &it->second.algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        if (clamp_relu2_scale > 0.0f) {
                            launch_clamped_relu2(y, y, static_cast<int64_t>(T) * N, clamp_relu2_scale,
                                                 /*round_before_sq=*/false, stream_);
                        }
                        return {};
                    }
                }
            }
        }
        launch_exl3_dequant_to_bf16(w->ptr, mx8_w_bf16_tmp_, k2, N, K, stream_);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            mx8_w_bf16_tmp_, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta, y, CUDA_R_16BF, out_ld,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            const cudaError_t ce = cudaStreamSynchronize(stream_);
            return {model::Status::Error,
                    "nemochonk: cuBLAS GEMM failed (st=" + std::to_string(static_cast<int>(st)) +
                        ", cuda=" + cudaGetErrorString(ce) + ") on EXL3 weight " + w->name};
        }
        if (clamp_relu2_scale > 0.0f) {
            launch_clamped_relu2(y, y, static_cast<int64_t>(T) * N, clamp_relu2_scale, /*round_before_sq=*/false, stream_);
        }
        return {};
    }
    if (w->type == kTypeMxfp8) {
        const bool unify_t1_with_mtp = (model_.config().mtp_depth > 0 && !(tp_ != nullptr && tp_->enabled()));
        if (!unify_t1_with_mtp && T == 1 && (K % 128) == 0 && ((reinterpret_cast<uintptr_t>(w->ptr) & 31u) == 0u)) {
            launch_mxfp8_planar_fused_t1_bf16(
                x, static_cast<const uint8_t*>(w->ptr), y, N, K, clamp_relu2_scale, stream_);
            return {};
        }
        if (!unify_t1_with_mtp && T >= 2 && T <= 4 && (K % 128) == 0 &&
            ((reinterpret_cast<uintptr_t>(w->ptr) & 31u) == 0u) &&
            (compact_gpu_ && K <= 4096)) {
            launch_mxfp8_planar_fused_t4_bf16(
                x, static_cast<const uint8_t*>(w->ptr), y, T, N, K, clamp_relu2_scale, stream_);
            return {};
        }
        if (T <= 32) {
            launch_mxfp8_planar_mma_bf16(
                x, static_cast<const uint8_t*>(w->ptr), y, T, N, K, clamp_relu2_scale,
                reinterpret_cast<uint32_t*>(act_fp8_), reinterpret_cast<uint32_t*>(act_scale_),
                mx8_splitk_buf_, mx8_tickets_, stream_);
            return {};
        }
        const size_t n_pad = static_cast<size_t>(((N + 127) / 128) * 128);
        const size_t m_pad = static_cast<size_t>(((T + 127) / 128) * 128);
        const size_t ks_pad = static_cast<size_t>(K / 32);
        const size_t x_fp8_b = static_cast<size_t>(T) * static_cast<size_t>(K);
        const size_t off_xs = (x_fp8_b + 255u) & ~static_cast<size_t>(255u);
        const size_t xs_b = m_pad * ks_pad;
        const size_t off_ws = (off_xs + xs_b + 255u) & ~static_cast<size_t>(255u);
        const size_t ws_b = n_pad * ks_pad;
        const size_t mx8_tmp_cap = static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim_local_, 2 * model_.geo().n_embd})) *
                                   static_cast<size_t>(model_.geo().n_embd) * sizeof(__nv_bfloat16);

        if (cublaslt_ != nullptr && cublaslt_ws_ != nullptr &&
            (K % 128) == 0 && N >= 128 && (N % 16) == 0 && (off_ws + ws_b) <= mx8_tmp_cap) {
            uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
            uint8_t* d_x_fp8 = tmp_base;
            uint8_t* d_xs_swz = tmp_base + off_xs;
            uint8_t* d_ws_swz = tmp_base + off_ws;
            const uint8_t* b_fp8 = (prequant_x && ext_x_fp8 != nullptr) ? ext_x_fp8 : d_x_fp8;
            const uint8_t* b_xs_swz = (prequant_x && ext_xs_swz != nullptr) ? ext_xs_swz : d_xs_swz;
            const uint8_t* w_planar = static_cast<const uint8_t*>(w->ptr);
            const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * static_cast<size_t>(K);

            const uint64_t pkey = (static_cast<uint64_t>(T) << 32) |
                                  (static_cast<uint64_t>(N) << 16) |
                                  static_cast<uint64_t>(K);
            auto it = lt_mx8_plans_.find(pkey);
            if (it == lt_mx8_plans_.end()) {
                LtMx8Plan plan{};
                bool pok = (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
                if (pok) {
                    const cublasOperation_t opT = CUBLAS_OP_T;
                    const cublasOperation_t opN = CUBLAS_OP_N;
                    const int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                    pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_ws_swz, sizeof(d_ws_swz)) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_xs_swz, sizeof(b_xs_swz)) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, K, T, K) == CUBLAS_STATUS_SUCCESS);
                    pok &= (cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, N, T, N) == CUBLAS_STATUS_SUCCESS);
                }
                if (pok) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                             &cublaslt_ws_bytes_, sizeof(cublaslt_ws_bytes_));
                        cublasLtMatmulHeuristicResult_t hr[16] = {};
                        int got = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, plan.desc, plan.lA, plan.lB, plan.lC, plan.lC,
                                                           pref, 16, hr, &got) == CUBLAS_STATUS_SUCCESS && got > 0) {
                            plan.algo = hr[0].algo;
                            plan.valid = true;
                            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                            const bool not_capturing =
                                (cudaStreamIsCapturing(stream_, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
                            if (got > 1 && not_capturing) {
                                if (!prequant_x) {
                                    launch_mxfp8_quant_act_swizzled(x, d_x_fp8, d_xs_swz, T, K, stream_);
                                }
                                launch_mxfp8_swizzle_scales(w_scales, d_ws_swz, N, K, stream_);
                                cudaEvent_t e0 = nullptr, e1 = nullptr;
                                if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                                    const float alpha_t = 1.0f, beta_t = 0.0f;
                                    float best_ms = 1e30f;
                                    for (int ai = 0; ai < got; ++ai) {
                                        if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_t,
                                                           w_planar, plan.lA, b_fp8, plan.lB,
                                                           &beta_t, y, plan.lC, y, plan.lC,
                                                           &hr[ai].algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_) !=
                                            CUBLAS_STATUS_SUCCESS) {
                                            continue;
                                        }
                                        cudaEventRecord(e0, stream_);
                                        const cublasStatus_t st1 = cublasLtMatmul(
                                            cublaslt_, plan.desc, &alpha_t,
                                            w_planar, plan.lA, b_fp8, plan.lB,
                                            &beta_t, y, plan.lC, y, plan.lC,
                                            &hr[ai].algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_);
                                        const cublasStatus_t st2 = cublasLtMatmul(
                                            cublaslt_, plan.desc, &alpha_t,
                                            w_planar, plan.lA, b_fp8, plan.lB,
                                            &beta_t, y, plan.lC, y, plan.lC,
                                            &hr[ai].algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_);
                                        cudaEventRecord(e1, stream_);
                                        if (st1 == CUBLAS_STATUS_SUCCESS && st2 == CUBLAS_STATUS_SUCCESS &&
                                            cudaEventSynchronize(e1) == cudaSuccess) {
                                            float ms = 0.0f;
                                            if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                                                best_ms = ms;
                                                plan.algo = hr[ai].algo;
                                            }
                                        }
                                    }
                                }
                                if (e0) cudaEventDestroy(e0);
                                if (e1) cudaEventDestroy(e1);
                            }
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
                if (!plan.valid) {
                    if (plan.lA) { cublasLtMatrixLayoutDestroy(plan.lA); plan.lA = nullptr; }
                    if (plan.lB) { cublasLtMatrixLayoutDestroy(plan.lB); plan.lB = nullptr; }
                    if (plan.lC) { cublasLtMatrixLayoutDestroy(plan.lC); plan.lC = nullptr; }
                    if (plan.desc) { cublasLtMatmulDescDestroy(plan.desc); plan.desc = nullptr; }
                }
                it = lt_mx8_plans_.emplace(pkey, plan).first;
            }

            if (it->second.valid) {
                if (!prequant_x) {
                    launch_mxfp8_quant_act_swizzled(x, d_x_fp8, d_xs_swz, T, K, stream_);
                }
                launch_mxfp8_swizzle_scales(w_scales, d_ws_swz, N, K, stream_);
                cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                               &d_ws_swz, sizeof(d_ws_swz));
                cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                               &b_xs_swz, sizeof(b_xs_swz));
                const float alpha = 1.0f, beta = 0.0f;
                const cublasStatus_t st = cublasLtMatmul(
                    cublaslt_, it->second.desc, &alpha,
                    w_planar, it->second.lA,
                    b_fp8, it->second.lB,
                    &beta, y, it->second.lC, y, it->second.lC,
                    &it->second.algo, cublaslt_ws_, cublaslt_ws_bytes_, stream_);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    if (clamp_relu2_scale > 0.0f) {
                        launch_clamped_relu2(y, y, static_cast<int64_t>(T) * N, clamp_relu2_scale,
                                             /*round_before_sq=*/false, stream_);
                    }
                    return {};
                }
            }
        }

        launch_mxfp8_planar_dequant_to_bf16(static_cast<const uint8_t*>(w->ptr), mx8_w_bf16_tmp_, N, K, stream_);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            mx8_w_bf16_tmp_, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta, y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            const cudaError_t ce = cudaStreamSynchronize(stream_);
            return {model::Status::Error,
                    "nemochonk: cuBLAS GEMM failed (st=" + std::to_string(static_cast<int>(st)) +
                        ", cuda=" + cudaGetErrorString(ce) + ") on MXFP8 weight " + w->name};
        }
        if (clamp_relu2_scale > 0.0f) {
            launch_clamped_relu2(y, y, static_cast<int64_t>(T) * N, clamp_relu2_scale, /*round_before_sq=*/false, stream_);
        }
        return {};
    }
    if (w->type == kTypeBf16) {
        if (T <= 8 && (K % 256 == 0)) {
            launch_bf16_gemv_bf16(x, static_cast<const __nv_bfloat16*>(w->ptr), y, T, N, K, clamp_relu2_scale, stream_);
            return {};
        }
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            w->ptr, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta, y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            const cudaError_t ce = cudaStreamSynchronize(stream_);
            return {model::Status::Error,
                    "nemochonk: cuBLAS GEMM failed (st=" + std::to_string(static_cast<int>(st)) +
                        ", cuda=" + cudaGetErrorString(ce) + ") on BF16 weight " + w->name};
        }
        if (clamp_relu2_scale > 0.0f) {
            launch_clamped_relu2(y, y, static_cast<int64_t>(T) * N, clamp_relu2_scale, /*round_before_sq=*/false, stream_);
        }
        return {};
    }
    return {model::Status::Error, "nemochonk: unsupported weight type " + std::to_string(w->type) + " for " + w->name};
}

model::Result NemoChonkForward::linear_ffn_pair_mxfp8(const DevTensor* w1, const DevTensor* w2,
                                                      const __nv_bfloat16* x, __nv_bfloat16* mid, __nv_bfloat16* y,
                                                      int T, int N_mid, int K, float clamp_relu2_scale,
                                                      bool prequant_x) {
    constexpr int lt_cutoff = 32;
    const size_t m_pad = static_cast<size_t>(((T + 127) / 128) * 128);
    const size_t n_pad = static_cast<size_t>(((K + 127) / 128) * 128);
    const size_t mid_fp8_b = static_cast<size_t>(T) * static_cast<size_t>(N_mid);
    const size_t off_xs = (mid_fp8_b + 255u) & ~static_cast<size_t>(255u);
    const size_t xs_b = m_pad * static_cast<size_t>(N_mid / 32);
    const size_t off_ws = (off_xs + xs_b + 255u) & ~static_cast<size_t>(255u);
    const size_t ws_b = n_pad * static_cast<size_t>(N_mid / 32);
    const size_t mx8_tmp_cap = static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim_local_, 2 * model_.geo().n_embd})) *
                               static_cast<size_t>(model_.geo().n_embd) * sizeof(__nv_bfloat16);
    auto is_lt_w = [&](const DevTensor* wt) -> bool {
        return wt != nullptr &&
               (wt->type == kTypeMxfp8 ||
                (kernels::cpu::exl3_supported(wt->type) && kernels::cpu::exl3_k2(wt->type) == 8 &&
                 exl3_pf_w_fp8_ != nullptr && exl3_pf_ws_swz_ != nullptr));
    };
    const bool can_fuse =
        activation_tap_ == nullptr &&
        is_lt_w(w1) && is_lt_w(w2) &&
        T > lt_cutoff && clamp_relu2_scale > 0.0f &&
        cublaslt_ != nullptr && cublaslt_ws_ != nullptr &&
        (K % 128) == 0 && (N_mid % 128) == 0 && K >= 128 && N_mid >= 128 &&
        (off_ws + ws_b) <= mx8_tmp_cap;
    if (can_fuse) {
        if (auto r = linear_bf16_or_mxfp8(w1, x, mid, T, N_mid, K, /*clamp_relu2_scale=*/0.0f, prequant_x); !r.ok()) {
            return r;
        }
        uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
        launch_mxfp8_clamped_relu2_quant_swizzled(
            mid, tmp_base, tmp_base + off_xs, T, N_mid, clamp_relu2_scale, stream_);
        return linear_bf16_or_mxfp8(w2, mid, y, T, K, N_mid, /*clamp_relu2_scale=*/0.0f, /*prequant_x=*/true);
    }
    if (auto r = linear_bf16_or_mxfp8(w1, x, mid, T, N_mid, K, clamp_relu2_scale, prequant_x); !r.ok()) return r;
    return linear_bf16_or_mxfp8(w2, mid, y, T, K, N_mid);
}

model::Result NemoChonkForward::linear_bf16_to_f32(const DevTensor* w, const __nv_bfloat16* x, float* y_f32,
                                                   int T, int N, int K) {
    if (!w || !w->ptr) return {model::Status::Error, "nemochonk: missing BF16->FP32 linear weight"};
    if (activation_tap_ != nullptr && x != nullptr) {
        (*activation_tap_)(w->name, x, T, K, stream_);
    }
    if (kernels::cpu::exl3_supported(w->type)) {
        const int k2 = kernels::cpu::exl3_k2(w->type);
        launch_exl3_dense_linear_f32(
            x, w->ptr, y_f32, k2, T, N, K, exl3_act_scratch_, mx8_splitk_buf_, mx8_tickets_, stream_);
        return {};
    }
    if (w->type == kTypeMxfp8 && (K % 128 == 0)) {
        if (T > 32 && N <= 4096 && mx8_w_bf16_tmp_ != nullptr) {
            launch_mxfp8_planar_dequant_to_bf16(static_cast<const uint8_t*>(w->ptr), mx8_w_bf16_tmp_, N, K, stream_);
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t st = cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                mx8_w_bf16_tmp_, CUDA_R_16BF, K,
                x, CUDA_R_16BF, K,
                &beta, y_f32, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) return {model::Status::Error, "nemochonk: cuBLAS FP32 GEMM failed on " + w->name};
            return {};
        }
        launch_mxfp8_planar_w8a16_f32(x, static_cast<const uint8_t*>(w->ptr), y_f32, T, N, K, stream_);
        return {};
    }
    if (T <= 8 && (K % 256 == 0)) {
        launch_bf16_gemv_f32(x, static_cast<const __nv_bfloat16*>(w->ptr), y_f32, T, N, K, stream_);
        return {};
    }
    if (T > 16 && T <= kMaxWindowTokens && N >= 65536 && (K % 128 == 0)) {
        launch_bf16_mma_f32(x, static_cast<const __nv_bfloat16*>(w->ptr), y_f32, T, N, K, stream_);
        return {};
    }
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
        w->ptr, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta, y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return {model::Status::Error, "nemochonk: cuBLAS FP32 GEMM failed on " + w->name};
    return {};
}

model::Result NemoChonkForward::run_dsa_layer_batch(const std::string& prefix, int dsa_idx, bool is_mtp,
                                                    const std::vector<BatchSlice>& slices,
                                                    const __nv_bfloat16* h_in, __nv_bfloat16* u_out, int T_total,
                                                    int override_max_seq,
                                                    const int32_t* dev_slots, const int32_t* dev_lens,
                                                    bool prequant_h_in) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };

    // Batched Q/K/V + indexer projections read all DSA weights ONCE across every session in the batch!
    const int q_dim = dsa_heads_local_ * g.head_dim;
    const __nv_bfloat16* q_ptr = dsa_q_;
    const __nv_bfloat16* k_ptr = dsa_k_;
    const __nv_bfloat16* v_ptr = dsa_v_;
    int q_stride = q_dim;
    int kv_stride = g.head_dim;

    if (u_out == nullptr) {
        if (const DevTensor* kv_w = Tget("attn_kv.weight")) {
            if (auto r = linear_bf16_or_mxfp8(kv_w, h_in, dsa_qkv_, T_total, 2 * g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
            k_ptr = dsa_qkv_;
            v_ptr = dsa_qkv_ + g.head_dim;
            kv_stride = 2 * g.head_dim;
        } else if (const DevTensor* qkv_w = Tget("attn_qkv.weight")) {
            if (auto r = linear_bf16_or_mxfp8(qkv_w, h_in, dsa_qkv_, T_total, q_dim + 2 * g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
            k_ptr = dsa_qkv_ + q_dim;
            v_ptr = dsa_qkv_ + q_dim + g.head_dim;
            kv_stride = q_dim + 2 * g.head_dim;
        } else {
            if (auto r = linear_bf16_or_mxfp8(Tget("attn_k.weight"), h_in, dsa_k_, T_total, g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("attn_v.weight"), h_in, dsa_v_, T_total, g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
        }
    } else if (const DevTensor* qkv_w = Tget("attn_qkv.weight")) {
        if (auto r = linear_bf16_or_mxfp8(qkv_w, h_in, dsa_qkv_, T_total, q_dim + 2 * g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
        q_ptr = dsa_qkv_;
        k_ptr = dsa_qkv_ + q_dim;
        v_ptr = dsa_qkv_ + q_dim + g.head_dim;
        q_stride = q_dim + 2 * g.head_dim;
        kv_stride = q_dim + 2 * g.head_dim;
    } else {
        if (auto r = linear_bf16_or_mxfp8(Tget("attn_q.weight"), h_in, dsa_q_, T_total, q_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
        if (auto r = linear_bf16_or_mxfp8(Tget("attn_k.weight"), h_in, dsa_k_, T_total, g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
        if (auto r = linear_bf16_or_mxfp8(Tget("attn_v.weight"), h_in, dsa_v_, T_total, g.head_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
    }

    const DevTensor* iq_w = Tget("idx_q_norm.weight");
    const DevTensor* iq_b = Tget("idx_q_norm.bias");
    const DevTensor* ik_w = Tget("idx_k_norm.weight");
    const DevTensor* ik_b = Tget("idx_k_norm.bias");
    if (!iq_w || !iq_b || !ik_w || !ik_b) return {model::Status::Error, "nemochonk: missing DSA indexer norms in " + prefix};

    if (auto r = linear_bf16_or_mxfp8(Tget("idx_wk.weight"), h_in, idx_k_, T_total, g.dsa_dim, D, 0.0f, prequant_h_in); !r.ok()) return r;
    if (u_out != nullptr) {
        if (auto r = linear_bf16_or_mxfp8(Tget("idx_weights_proj.weight"), h_in, idx_w_, T_total, g.dsa_heads, D, 0.0f, prequant_h_in); !r.ok()) return r;
        const DevTensor* w_iqb = Tget("idx_wq_b.weight");
        const int iq_n = g.dsa_heads * g.dsa_dim;
        const size_t iq_n_pad = static_cast<size_t>(((iq_n + 127) / 128) * 128);
        const size_t iq_m_pad = static_cast<size_t>(((T_total + 127) / 128) * 128);
        const size_t iq_off_xs = (static_cast<size_t>(T_total) * static_cast<size_t>(D) + 255u) & ~static_cast<size_t>(255u);
        const size_t iq_off_ws = (iq_off_xs + iq_m_pad * static_cast<size_t>(D / 32) + 255u) & ~static_cast<size_t>(255u);
        const size_t iq_ws_b = iq_n_pad * static_cast<size_t>(D / 32);
        const size_t iq_tmp_cap = static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim_local_, 2 * D})) *
                                  static_cast<size_t>(D) * sizeof(__nv_bfloat16);
        const bool iq_is_exl3_k8 = (w_iqb != nullptr && kernels::cpu::exl3_supported(w_iqb->type) &&
                                    kernels::cpu::exl3_k2(w_iqb->type) == 8 && (iq_n % 128) == 0 &&
                                    exl3_pf_w_fp8_ != nullptr && exl3_pf_ws_swz_ != nullptr);
        const bool fuse_iq_ln = (activation_tap_ == nullptr && T_total > 32 && D == 3072 && cublaslt_ != nullptr &&
                                 cublaslt_ws_ != nullptr && w_iqb != nullptr &&
                                 (w_iqb->type == kTypeMxfp8 || iq_is_exl3_k8) &&
                                 iq_n >= 128 && (iq_n % 16) == 0 && (iq_off_ws + iq_ws_b) <= iq_tmp_cap);
        if (fuse_iq_ln) {
            uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
            launch_layernorm_quant_swz(
                h_in, static_cast<const float*>(iq_w->ptr), static_cast<const float*>(iq_b->ptr),
                tmp_base, tmp_base + iq_off_xs, T_total, D, g.dsa_norm_eps, stream_);
            if (auto r = linear_bf16_or_mxfp8(w_iqb, idx_q_normed_, idx_q_, T_total, iq_n, D, 0.0f, /*prequant_x=*/true); !r.ok()) return r;
        } else {
            launch_layernorm_bf16(h_in, static_cast<const float*>(iq_w->ptr), static_cast<const float*>(iq_b->ptr),
                                  idx_q_normed_, T_total, D, g.dsa_norm_eps, stream_);
            if (auto r = linear_bf16_or_mxfp8(w_iqb, idx_q_normed_, idx_q_, T_total, iq_n, D); !r.ok()) return r;
        }
    }

    // Upload slots/lens only when not already GPU-staged (trunk uploads before block 0; draft_batch pre-stages on GPU).
    const int32_t* slots_ptr = dev_slots ? dev_slots : d_slots_;
    const int32_t* lens_ptr = dev_lens ? dev_lens : d_seq_lens_;
    int row_off = 0;
    if (is_mtp && dev_slots == nullptr) {
        for (const BatchSlice& sl : slices) {
            for (int t = 0; t < sl.n_tokens; ++t) {
                h_slots_[row_off + t] = static_cast<int32_t>(sl.pos + t);
                h_lens_[row_off + t] = static_cast<int32_t>(sl.pos + t + 1);
            }
            row_off += sl.n_tokens;
        }
        cudaMemcpyAsync(d_slots_, h_slots_, static_cast<size_t>(T_total) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_seq_lens_, h_lens_, static_cast<size_t>(T_total) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    // Multi-session batched fast path (c=2..8 decode/verify): single batched launch per stage across all sessions.
    if (slices.size() > 1 && slices.size() <= static_cast<size_t>(kMaxBatchSlots) && T_total <= kMaxWindowTokens) {
        DsaBatchCaches dc{};
        MtpKvBatchCaches mc{};
        dc.n_sessions = static_cast<int>(slices.size());
        mc.n_sessions = dc.n_sessions;
        int acc_rows = 0;
        int max_seq_batch = (override_max_seq > 0) ? override_max_seq : 1;
        for (size_t si = 0; si < slices.size(); ++si) {
            acc_rows += slices[si].n_tokens;
            NemoChonkForward* own = slices[si].owner;
            dc.idx_k[si] = is_mtp ? own->mtp_idx_k_cache_ : own->dsa_idx_k_cache_[static_cast<size_t>(dsa_idx)];
            dc.kv[si] = is_mtp ? nullptr : own->dsa_kv_cache_[static_cast<size_t>(dsa_idx)];
            dc.row_end[si] = acc_rows;
            mc.kv[si] = is_mtp ? own->mtp_kv_cache_bf16_ : nullptr;
            mc.row_end[si] = acc_rows;
            if (override_max_seq <= 0) {
                max_seq_batch = std::max(max_seq_batch, static_cast<int>(slices[si].pos + slices[si].n_tokens));
            }
        }
        if (is_mtp) {
            launch_dsa_kv_write_bf16_batch(k_ptr, v_ptr, slots_ptr, mc, T_total, stream_, kv_stride);
            launch_dsa_indexer_prep_cache_batch(
                u_out ? idx_q_ : nullptr, idx_k_, u_out ? idx_w_ : nullptr,
                static_cast<const float*>(ik_w->ptr), static_cast<const float*>(ik_b->ptr),
                slots_ptr, idx_q_fp8_, idx_w_eff_, dc, T_total, g.dsa_norm_eps, kDsaAmaxFloor, stream_);
        } else {
            launch_dsa_kv_and_indexer_prep_528_batch(
                k_ptr, v_ptr, kv_stride,
                u_out ? idx_q_ : nullptr, idx_k_, u_out ? idx_w_ : nullptr,
                static_cast<const float*>(ik_w->ptr), static_cast<const float*>(ik_b->ptr),
                slots_ptr, idx_q_fp8_, idx_w_eff_, dc, T_total, g.dsa_norm_eps, kDsaAmaxFloor, stream_);
        }

        if (u_out != nullptr) {
            if (max_seq_batch > g.dsa_topk) {
                launch_dsa_indexer_score_batch(idx_q_fp8_, idx_w_eff_, dc, lens_ptr, idx_scores_, T_total, max_seq_batch, stream_);
            }
            launch_dsa_indexer_topk(idx_scores_, lens_ptr, idx_topk_, T_total, max_seq_batch, g.dsa_topk, stream_);
            if (is_mtp) {
                launch_dsa_sparse_mqa_attn_bf16_batch(
                    q_ptr, mc, idx_topk_, dsa_attn_out_, T_total, g.dsa_topk, stream_, dsa_split_buf_, dsa_heads_local_, q_stride);
            } else {
                launch_dsa_sparse_mqa_attn_batch(
                    q_ptr, dc, idx_topk_, dsa_attn_out_, T_total, g.dsa_topk, stream_, dsa_split_buf_, dsa_heads_local_, q_stride);
            }
        }
        if (u_out == nullptr) return {};
        if (auto r = linear_bf16_or_mxfp8(Tget("attn_output.weight"), dsa_attn_out_, u_out, T_total, D, dsa_heads_local_ * g.head_dim); !r.ok()) return r;
        if (tp_ && tp_->enabled()) {
            std::string terr;
            if (!tp_->allreduce_sum_bf16(u_out, static_cast<size_t>(T_total) * D, stream_, &terr)) {
                return {model::Status::Error, terr};
            }
        }
        return {};
    }

    // Solo / prefill path: per-session cache write + sparse indexer + sparse MQA attention
    row_off = 0;
    for (const BatchSlice& sl : slices) {
        const int Ts = sl.n_tokens;
        NemoChonkForward* own = sl.owner;
        uint8_t* idx_k_cache = is_mtp ? own->mtp_idx_k_cache_ : own->dsa_idx_k_cache_[static_cast<size_t>(dsa_idx)];
        if (is_mtp) {
            launch_dsa_kv_write_bf16(
                k_ptr + static_cast<size_t>(row_off) * kv_stride,
                v_ptr + static_cast<size_t>(row_off) * kv_stride,
                slots_ptr + row_off, own->mtp_kv_cache_bf16_, Ts, stream_, kv_stride);
            launch_dsa_indexer_prep_cache(
                u_out ? (idx_q_ + static_cast<size_t>(row_off) * (g.dsa_heads * g.dsa_dim)) : nullptr,
                idx_k_ + static_cast<size_t>(row_off) * g.dsa_dim,
                u_out ? (idx_w_ + static_cast<size_t>(row_off) * g.dsa_heads) : nullptr,
                static_cast<const float*>(ik_w->ptr), static_cast<const float*>(ik_b->ptr),
                slots_ptr + row_off,
                idx_q_fp8_ + static_cast<size_t>(row_off) * (g.dsa_heads * g.dsa_dim),
                idx_w_eff_ + static_cast<size_t>(row_off) * g.dsa_heads,
                idx_k_cache, Ts, g.dsa_norm_eps, kDsaAmaxFloor, stream_);
        } else {
            launch_dsa_kv_and_indexer_prep_528(
                k_ptr + static_cast<size_t>(row_off) * kv_stride,
                v_ptr + static_cast<size_t>(row_off) * kv_stride,
                kv_stride,
                u_out ? (idx_q_ + static_cast<size_t>(row_off) * (g.dsa_heads * g.dsa_dim)) : nullptr,
                idx_k_ + static_cast<size_t>(row_off) * g.dsa_dim,
                u_out ? (idx_w_ + static_cast<size_t>(row_off) * g.dsa_heads) : nullptr,
                static_cast<const float*>(ik_w->ptr), static_cast<const float*>(ik_b->ptr),
                slots_ptr + row_off,
                own->dsa_kv_cache_[static_cast<size_t>(dsa_idx)],
                idx_q_fp8_ + static_cast<size_t>(row_off) * (g.dsa_heads * g.dsa_dim),
                idx_w_eff_ + static_cast<size_t>(row_off) * g.dsa_heads,
                idx_k_cache, Ts, g.dsa_norm_eps, kDsaAmaxFloor, stream_);
        }

        if (u_out != nullptr) {
            for (int sub = 0; sub < Ts; sub += kDsaPrefillSubChunk) {
                const int sub_n = std::min(kDsaPrefillSubChunk, Ts - sub);
                const int max_seq = (override_max_seq > 0) ? override_max_seq : static_cast<int>(sl.pos + sub + sub_n);
                if (max_seq > g.dsa_topk) {
                    launch_dsa_indexer_score(
                        idx_q_fp8_ + static_cast<size_t>(row_off + sub) * (g.dsa_heads * g.dsa_dim),
                        idx_w_eff_ + static_cast<size_t>(row_off + sub) * g.dsa_heads,
                        idx_k_cache, lens_ptr + row_off + sub, idx_scores_, sub_n, max_seq, stream_,
                        /*unify_t1=*/model_.config().mtp_depth > 0);
                }
                launch_dsa_indexer_topk(
                    idx_scores_, lens_ptr + row_off + sub,
                    idx_topk_ + static_cast<size_t>(row_off + sub) * g.dsa_topk, sub_n, max_seq, g.dsa_topk, stream_,
                    idx_topk_scratch_);
            }

            if (is_mtp) {
                launch_dsa_sparse_mqa_attn_bf16(
                    q_ptr + static_cast<size_t>(row_off) * q_stride,
                    own->mtp_kv_cache_bf16_,
                    idx_topk_ + static_cast<size_t>(row_off) * g.dsa_topk,
                    dsa_attn_out_ + static_cast<size_t>(row_off) * q_dim,
                    Ts, g.dsa_topk, stream_, dsa_split_buf_, dsa_heads_local_, q_stride);
            } else {
                launch_dsa_sparse_mqa_attn(
                    q_ptr + static_cast<size_t>(row_off) * q_stride,
                    own->dsa_kv_cache_[static_cast<size_t>(dsa_idx)],
                    idx_topk_ + static_cast<size_t>(row_off) * g.dsa_topk,
                    dsa_attn_out_ + static_cast<size_t>(row_off) * q_dim,
                    Ts, g.dsa_topk, stream_, dsa_split_buf_, dsa_heads_local_, q_stride, compact_gpu_);
            }
        }
        row_off += Ts;
    }

    if (u_out == nullptr) return {};
    if (auto r = linear_bf16_or_mxfp8(Tget("attn_output.weight"), dsa_attn_out_, u_out, T_total, D, dsa_heads_local_ * g.head_dim); !r.ok()) return r;
    if (tp_ && tp_->enabled()) {
        std::string terr;
        if (!tp_->allreduce_sum_bf16(u_out, static_cast<size_t>(T_total) * D, stream_, &terr)) {
            return {model::Status::Error, terr};
        }
    }
    return {};
}

model::Result NemoChonkForward::start_moe_routed(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                                 const uint8_t* const* d_expert_table,
                                                 const __nv_bfloat16* h_sc, int T, MoeDispatch& d,
                                                 bool prequant_h_sc) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int top_k = g.n_expert_used;
    auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };

    d = MoeDispatch{};
    d.launched = true;
    d.moe_idx = moe_idx;
    d.tier = tier;
    d.d_expert_table = d_expert_table;

    // 1. Score-space NORMALIZED_SIGMOID + router_biases routing
    if (auto r = linear_bf16_to_f32(Tget("ffn_gate_inp.weight"), h_sc, router_logits_, T, g.n_expert, D); !r.ok()) return r;
    const DevTensor* bias_t = Tget("exp_probs_b.bias");
    if (!bias_t || !bias_t->ptr) return {model::Status::Error, "nemochonk: missing router_biases in " + prefix};
    launch_latent_moe_router_topk(
        router_logits_, static_cast<const float*>(bias_t->ptr),
        d_topk_ids_, d_topk_w_, T, g.n_expert, top_k, g.routed_scale, stream_);

    // 2. Latent down-projection [T, 3072] -> [T, 768] BF16
    if (auto r = linear_bf16_or_mxfp8(Tget("ffn_routed_down.weight"), h_sc, h_lat_, T, n_lat, D,
                                       0.0f, prequant_h_sc,
                                       prequant_h_sc ? sc_q_fp8_ : nullptr,
                                       prequant_h_sc ? sc_qs_swz_ : nullptr); !r.ok()) return r;

    // FAST ZERO-SYNC PATH: 100% of this layer's experts are resident in VRAM!
    // Zero D2H, zero cudaStreamSynchronize, zero host lookup, zero H2D!
    if (d_expert_table != nullptr) {
        d.all_vram_fast = true;
        resident_lookups_ += static_cast<int64_t>(T) * top_k;
        return {};
    }

    // 4-TIER OFFLOAD PATH: stage h_lat -> pinned host, lookup in ExpertTier, launch async CPU pool behind mixer!
    launch_bf16_to_f32(h_lat_, h_lat_f32_, static_cast<int64_t>(T) * n_lat, stream_);
    const size_t tk_n = static_cast<size_t>(T) * static_cast<size_t>(top_k);
    cudaMemcpyAsync(h_topk_ids_, d_topk_ids_, tk_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_topk_w_, d_topk_w_, tk_n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(model_.host_act(), h_lat_f32_, static_cast<size_t>(T) * n_lat * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("sync router/latent D2H");

    std::vector<int32_t> uniq_ids;
    std::unordered_map<int32_t, int> id_to_u;
    std::vector<std::vector<int>> u_entries;
    for (int e = 0; e < static_cast<int>(tk_n); ++e) {
        const int32_t eid = h_topk_ids_[e];
        auto it = id_to_u.find(eid);
        if (it == id_to_u.end()) {
            const int u = static_cast<int>(uniq_ids.size());
            id_to_u.emplace(eid, u);
            uniq_ids.push_back(eid);
            u_entries.emplace_back(1, e);
        } else {
            u_entries[static_cast<size_t>(it->second)].push_back(e);
        }
    }

    std::vector<int> row_starts(uniq_ids.size() + 1, 0);
    std::vector<int> row_tok;
    std::vector<int> row_out;
    row_tok.reserve(tk_n);
    row_out.reserve(tk_n);
    for (size_t u = 0; u < uniq_ids.size(); ++u) {
        row_starts[u] = static_cast<int>(row_tok.size());
        for (int entry : u_entries[u]) {
            row_tok.push_back(entry / top_k);
            row_out.push_back(entry);
        }
    }
    row_starts[uniq_ids.size()] = static_cast<int>(row_tok.size());

    std::string err;
    if (!tier->lookup(moe_idx, uniq_ids.data(), static_cast<int>(uniq_ids.size()), d.lk, err)) {
        return {model::Status::Error, "nemochonk: ExpertTier lookup: " + err};
    }
    tier->fetch_rows(moe_idx, d.lk, row_starts.data());

    d.h_gpu_blobs.clear();
    d.h_gpu_tok.clear();
    d.h_gpu_w.clear();
    d.h_cpu_tok.clear();
    d.h_cpu_row.clear();
    d.h_cpu_w.clear();
    bool has_reading = false;
    for (int u = 0; u < d.lk.k; ++u) {
        if (d.lk.dropped[u]) continue;
        if (d.lk.reading[u]) has_reading = true;
        for (int j = row_starts[static_cast<size_t>(u)]; j < row_starts[static_cast<size_t>(u) + 1]; ++j) {
            const int entry = row_out[static_cast<size_t>(j)];
            const int tok = row_tok[static_cast<size_t>(j)];
            const float w = h_topk_w_[entry];
            if (d.lk.dev[u] != nullptr) {
                d.h_gpu_blobs.push_back(d.lk.dev[u]);
                d.h_gpu_tok.push_back(tok);
                d.h_gpu_w.push_back(w);
            } else {
                d.h_cpu_tok.push_back(tok);
                d.h_cpu_row.push_back(entry);
                d.h_cpu_w.push_back(w);
            }
        }
    }
    d.n_gpu = static_cast<int>(d.h_gpu_blobs.size());
    d.n_cpu = static_cast<int>(d.h_cpu_tok.size());

    tier->start_cpu_rows(moe_idx, model_.host_act(), d.lk, row_starts.data(), row_tok.data(), row_out.data(),
                         model_.host_rows(), /*reading=*/false);
    if (has_reading) {
        tier->finish_cpu();
        if (!tier->await_reads(err)) return {model::Status::Error, "nemochonk: ExpertTier await_reads: " + err};
        tier->start_cpu_rows(moe_idx, model_.host_act(), d.lk, row_starts.data(), row_tok.data(), row_out.data(),
                             model_.host_rows(), /*reading=*/true);
    }
    return {};
}

model::Result NemoChonkForward::finish_moe_routed(const std::string& prefix, const __nv_bfloat16* h_ffn,
                                                  __nv_bfloat16* u_routed, __nv_bfloat16* u_shared,
                                                  int T, MoeDispatch& d) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int n_ff_exp = n_ff_exp_local_;
    const int top_k = g.n_expert_used;
    const size_t w2_offset = static_cast<size_t>(n_ff_exp) * static_cast<size_t>(n_lat / 32) * 17u;
    const bool tp_on = (tp_ != nullptr && tp_->enabled());
    auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };

    const DevTensor* w_up = Tget("ffn_routed_up.weight");
    const bool use_det_w2_outer = !tp_on && T <= kMaxWindowTokens && n_ff_exp == 4096 && n_lat == 768 &&
                                  w2_partial_scratch_ != nullptr;
    const bool use_det_w2_prefill_outer = !tp_on && T > kMaxWindowTokens && n_ff_exp == 4096 && n_lat == 768;
    // Keep trunk T=1 aligned with T=2..8 MMA when MTP is active so dynamic DraftPolicy window sizing
    // never perturbs trunk logits; keep the B=1 MTP drafter (mtp.0.) on exact W4A16 for full draft accuracy.
    const bool is_mtp_layer = (prefix.size() >= 4 && prefix[0] == 'm' && prefix[1] == 't' && prefix[2] == 'p');
    const bool unify_t1_with_mtp = (model_.config().mtp_depth > 0 && !tp_on && !is_mtp_layer && use_det_w2_outer);
    const bool use_t1_indexed_moe = (T == 1) && !unify_t1_with_mtp;
    const bool fuse_rmsnorm_det_outer = use_det_w2_outer && use_t1_indexed_moe && top_k == 10 &&
                                        w_up && w_up->ptr && w_up->type == kTypeMxfp8 &&
                                        ((reinterpret_cast<uintptr_t>(w_up->ptr) & 31u) == 0u);
    const bool fuse_det_rmsnorm_only = use_det_w2_outer && !fuse_rmsnorm_det_outer && n_lat == 768 &&
                                       activation_tap_ == nullptr;

    auto run_routed_experts = [&]() -> model::Result {
        const bool use_det_w2 = d.all_vram_fast && use_det_w2_outer;
        const bool use_det_w2_prefill = d.all_vram_fast && use_det_w2_prefill_outer;
        const bool fuse_rmsnorm_det = use_det_w2 && fuse_rmsnorm_det_outer;
        const bool skip_det_reduce = fuse_rmsnorm_det || (use_det_w2 && fuse_det_rmsnorm_only);
        if (!use_det_w2 && !use_det_w2_prefill) {
            cudaMemsetAsync(y_lat_accum_, 0, static_cast<size_t>(T) * n_lat * sizeof(float), stream_);
        }
        if (d.all_vram_fast) {
            if (use_t1_indexed_moe) {
                launch_mxfp4_nongated_w1_indexed(
                    d.d_expert_table, d_topk_ids_, h_lat_, moe_mid_, 1, top_k, n_lat, n_ff_exp, g.clamped_relu2_limit, stream_);
                if (use_det_w2) {
                    launch_mxfp4_nongated_w2_indexed_det(
                        d.d_expert_table, w2_offset, d_topk_ids_, d_topk_w_, moe_mid_, w2_partial_scratch_, 1, top_k, n_lat, n_ff_exp, stream_);
                    if (!skip_det_reduce) {
                        launch_mxfp4_reduce_pairs_det(w2_partial_scratch_, y_lat_accum_, 1, top_k, n_lat, stream_);
                    }
                } else {
                    launch_mxfp4_nongated_w2_indexed(
                        d.d_expert_table, w2_offset, d_topk_ids_, d_topk_w_, moe_mid_, y_lat_accum_, 1, top_k, n_lat, n_ff_exp, stream_);
                }
            } else {
                const int tile_m = (T <= kMaxWindowTokens) ? kMoeDecodeTileM : ((n_ff_exp == 4096) ? 256 : kMoePrefillTileM);
                const int max_tiles = moe_group_max_tiles(T, top_k, g.n_expert, tile_m);
                const bool use_ws = (tile_m >= kMoePrefillTileM);
                launch_latent_moe_group_tiles(
                    d_topk_ids_, d_topk_w_, T, top_k, g.n_expert, tile_m,
                    d_tile_eid_, d_tile_start_, d_tile_cnt_, d_n_tiles_,
                    d_sorted_tok_, d_sorted_pair_, d_sorted_w_, stream_,
                    use_ws ? d_exp_start_ : nullptr, use_ws ? d_exp_cnt_ : nullptr);
                launch_mxfp4_grouped_native_pair(
                    d.d_expert_table, w2_offset, d_tile_eid_, d_tile_start_, d_tile_cnt_, d_n_tiles_,
                    d_sorted_tok_, d_sorted_pair_, d_sorted_w_, h_lat_, moe_mid_, y_lat_accum_,
                    T, top_k, max_tiles, tile_m, n_lat, n_ff_exp, g.clamped_relu2_limit, stream_,
                    use_ws ? d_exp_start_ : nullptr, use_ws ? d_exp_cnt_ : nullptr, g.n_expert,
                    use_det_w2 ? w2_partial_scratch_ : nullptr,
                    !skip_det_reduce);
            }
        } else {
            if (d.n_gpu > 0) {
                d.tier->await_fetch(stream_);
                cudaMemcpyAsync(d_gpu_blobs_, d.h_gpu_blobs.data(), static_cast<size_t>(d.n_gpu) * sizeof(const uint8_t*),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_gpu_tok_, d.h_gpu_tok.data(), static_cast<size_t>(d.n_gpu) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_gpu_w_, d.h_gpu_w.data(), static_cast<size_t>(d.n_gpu) * sizeof(float),
                                cudaMemcpyHostToDevice, stream_);

                launch_mxfp4_nongated_w1_clamped_relu2(
                    d_gpu_blobs_, d_gpu_tok_, h_lat_, moe_mid_, d.n_gpu, n_lat, n_ff_exp, g.clamped_relu2_limit, stream_);
                launch_mxfp4_nongated_w2_accum(
                    d_gpu_blobs_, w2_offset, d_gpu_tok_, d_gpu_w_, moe_mid_, y_lat_accum_, d.n_gpu, n_lat, n_ff_exp, stream_);
                d.tier->release_fetch(stream_);
            }

            d.tier->finish_cpu();
            if (d.n_cpu > 0) {
                cudaMemcpyAsync(d_cpu_tok_, d.h_cpu_tok.data(), static_cast<size_t>(d.n_cpu) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_cpu_row_, d.h_cpu_row.data(), static_cast<size_t>(d.n_cpu) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_cpu_w_, d.h_cpu_w.data(), static_cast<size_t>(d.n_cpu) * sizeof(float),
                                cudaMemcpyHostToDevice, stream_);
                launch_cpu_rows_weighted_accum(
                    model_.host_rows_dev(), d_cpu_tok_, d_cpu_row_, d_cpu_w_, y_lat_accum_, d.n_cpu, n_lat, stream_);
            }

            d.tier->promote(d.moe_idx, d.lk);
            d.tier->mark_gap(stream_);
            d.tier->pump(-1, 2);
        }
        return {};
    };

    const DevTensor* lnorm = Tget("ffn_latent_norm.weight");
    if (!lnorm || !lnorm->ptr) return {model::Status::Error, "nemochonk: missing ffn_latent_norm in " + prefix};

    if (tp_on) {
        // TP=2 overlapped MoE schedule:
        //  1. Run intra-expert sharded MXFP4 W1+W2 -> partial y_lat_accum [T, 768] FP32 (3 KiB/tok).
        //  2. Launch AllReduce(y_lat_accum) on dedicated comm_stream_ overlapped behind shared expert (w1/w2_shexp).
        //  3. Launch AllReduce(u_shared) on comm_stream_ overlapped behind latent_rmsnorm + ffn_routed_up.
        if (auto r = run_routed_experts(); !r.ok()) return r;
        const bool async_ov = tp_->supports_async_stream() && comm_stream_ != nullptr;
        std::string terr;
        if (async_ov) {
            cudaEventRecord(ev_ylat_ready_, stream_);
            cudaStreamWaitEvent(comm_stream_, ev_ylat_ready_, 0);
            if (!tp_->allreduce_sum_f32(y_lat_accum_, static_cast<size_t>(T) * n_lat, comm_stream_, &terr)) {
                return {model::Status::Error, terr};
            }
            cudaEventRecord(ev_ylat_done_, comm_stream_);

            if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w1_shexp.weight"), h_ffn, sh_mid_, T, n_ff_exp, D, g.clamped_relu2_limit); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w2_shexp.weight"), sh_mid_, u_shared, T, D, n_ff_exp); !r.ok()) return r;

            cudaEventRecord(ev_sh_ready_, stream_);
            cudaStreamWaitEvent(comm_stream_, ev_sh_ready_, 0);
            if (!tp_->allreduce_sum_bf16(u_shared, static_cast<size_t>(T) * D, comm_stream_, &terr)) {
                return {model::Status::Error, terr};
            }
            cudaEventRecord(ev_sh_done_, comm_stream_);

            cudaStreamWaitEvent(stream_, ev_ylat_done_, 0);
            const DevTensor* w_up = Tget("ffn_routed_up.weight");
            if (T <= 4 && n_lat == 768 && w_up && w_up->ptr && w_up->type == kTypeMxfp8 &&
                ((reinterpret_cast<uintptr_t>(w_up->ptr) & 31u) == 0u)) {
                launch_mxfp8_planar_fused_rmsnorm_bf16(
                    y_lat_accum_, static_cast<const float*>(lnorm->ptr),
                    static_cast<const uint8_t*>(w_up->ptr), u_routed, T, D, n_lat, g.norm_eps, stream_);
            } else {
                launch_latent_rmsnorm(y_lat_accum_, static_cast<const float*>(lnorm->ptr), y_lat_normed_, T, n_lat, g.norm_eps, stream_);
                if (auto r = linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat); !r.ok()) return r;
            }
            cudaStreamWaitEvent(stream_, ev_sh_done_, 0);
            return {};
        } else {
            if (!tp_->allreduce_sum_f32(y_lat_accum_, static_cast<size_t>(T) * n_lat, stream_, &terr)) {
                return {model::Status::Error, terr};
            }
            if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w1_shexp.weight"), h_ffn, sh_mid_, T, n_ff_exp, D, g.clamped_relu2_limit); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w2_shexp.weight"), sh_mid_, u_shared, T, D, n_ff_exp); !r.ok()) return r;
            if (!tp_->allreduce_sum_bf16(u_shared, static_cast<size_t>(T) * D, stream_, &terr)) {
                return {model::Status::Error, terr};
            }
            const DevTensor* w_up = Tget("ffn_routed_up.weight");
            if (T <= 4 && n_lat == 768 && w_up && w_up->ptr && w_up->type == kTypeMxfp8 &&
                ((reinterpret_cast<uintptr_t>(w_up->ptr) & 31u) == 0u)) {
                launch_mxfp8_planar_fused_rmsnorm_bf16(
                    y_lat_accum_, static_cast<const float*>(lnorm->ptr),
                    static_cast<const uint8_t*>(w_up->ptr), u_routed, T, D, n_lat, g.norm_eps, stream_);
                return {};
            }
            launch_latent_rmsnorm(y_lat_accum_, static_cast<const float*>(lnorm->ptr), y_lat_normed_, T, n_lat, g.norm_eps, stream_);
            return linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat);
        }
    }

    // TP=1 path
    if (auto r = linear_ffn_pair_mxfp8(Tget("ffn_w1_shexp.weight"), Tget("ffn_w2_shexp.weight"),
                                       h_ffn, sh_mid_, u_shared, T, n_ff_exp, D, g.clamped_relu2_limit); !r.ok()) return r;
    if (auto r = run_routed_experts(); !r.ok()) return r;
    const bool fuse_rmsnorm_det = d.all_vram_fast && fuse_rmsnorm_det_outer;
    if (activation_tap_ == nullptr && !(d.all_vram_fast && fuse_det_rmsnorm_only) &&
        T <= 4 && n_lat == 768 && w_up && w_up->ptr && w_up->type == kTypeMxfp8 &&
        ((reinterpret_cast<uintptr_t>(w_up->ptr) & 31u) == 0u)) {
        launch_mxfp8_planar_fused_rmsnorm_bf16(
            fuse_rmsnorm_det ? w2_partial_scratch_ : y_lat_accum_,
            static_cast<const float*>(lnorm->ptr),
            static_cast<const uint8_t*>(w_up->ptr), u_routed, T, D, n_lat, g.norm_eps, stream_,
            fuse_rmsnorm_det ? top_k : 0);
        return {};
    }
    if (d.all_vram_fast && fuse_det_rmsnorm_only) {
        launch_mxfp4_reduce_pairs_rmsnorm_det(
            w2_partial_scratch_, static_cast<const float*>(lnorm->ptr),
            y_lat_normed_, T, top_k, n_lat, g.norm_eps, stream_);
        return linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat);
    }
    const size_t lat_n_pad = static_cast<size_t>(((D + 127) / 128) * 128);
    const size_t lat_m_pad = static_cast<size_t>(((T + 127) / 128) * 128);
    const size_t lat_off_xs = (static_cast<size_t>(T) * static_cast<size_t>(n_lat) + 255u) & ~static_cast<size_t>(255u);
    const size_t lat_off_ws = (lat_off_xs + lat_m_pad * static_cast<size_t>(n_lat / 32) + 255u) & ~static_cast<size_t>(255u);
    const size_t lat_ws_b = lat_n_pad * static_cast<size_t>(n_lat / 32);
    const size_t lat_tmp_cap = static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim_local_, 2 * D})) *
                               static_cast<size_t>(D) * sizeof(__nv_bfloat16);
    const bool w_up_lt = (w_up != nullptr &&
                          (w_up->type == kTypeMxfp8 ||
                           (kernels::cpu::exl3_supported(w_up->type) && kernels::cpu::exl3_k2(w_up->type) == 8 &&
                            (D % 128) == 0 && exl3_pf_w_fp8_ != nullptr && exl3_pf_ws_swz_ != nullptr)));
    if (activation_tap_ == nullptr && T > 32 && n_lat == 768 && cublaslt_ != nullptr && cublaslt_ws_ != nullptr &&
        w_up_lt && (lat_off_ws + lat_ws_b) <= lat_tmp_cap) {
        uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
        launch_latent_rmsnorm_quant_swz(y_lat_accum_, static_cast<const float*>(lnorm->ptr),
                                        tmp_base, tmp_base + lat_off_xs, T, n_lat, g.norm_eps, stream_);
        return linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat, 0.0f, /*prequant_x=*/true);
    }
    launch_latent_rmsnorm(y_lat_accum_, static_cast<const float*>(lnorm->ptr), y_lat_normed_, T, n_lat, g.norm_eps, stream_);
    return linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat);
}

model::Result NemoChonkForward::run_moe_chunked(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                                const uint8_t* const* d_expert_table,
                                                const __nv_bfloat16* h_sc, const __nv_bfloat16* h_ffn,
                                                __nv_bfloat16* u_routed, __nv_bfloat16* u_shared, int T,
                                                bool prequant_h_ffn, bool prequant_h_sc) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int n_ff_exp = n_ff_exp_local_;
    const int top_k = g.n_expert_used;
    const bool tp_on = (tp_ != nullptr && tp_->enabled());
    if (prequant_h_ffn && d_expert_table != nullptr && !tp_on && T <= moe_cap_) {
        auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };
        if (auto r = linear_ffn_pair_mxfp8(Tget("ffn_w1_shexp.weight"), Tget("ffn_w2_shexp.weight"),
                                           h_ffn, sh_mid_, u_shared, T, n_ff_exp, D, g.clamped_relu2_limit,
                                           /*prequant_x=*/true); !r.ok()) {
            return r;
        }
        MoeDispatch d;
        if (auto r = start_moe_routed(prefix, moe_idx, tier, d_expert_table, h_sc, T, d, prequant_h_sc); !r.ok()) return r;
        const size_t w2_offset = static_cast<size_t>(n_ff_exp) * static_cast<size_t>(n_lat / 32) * 17u;
        const bool use_det_w2 = T <= kMaxWindowTokens && n_ff_exp == 4096 && n_lat == 768 && w2_partial_scratch_ != nullptr;
        const bool use_det_w2_prefill = T > kMaxWindowTokens && n_ff_exp == 4096 && n_lat == 768;
        if (!use_det_w2 && !use_det_w2_prefill) {
            cudaMemsetAsync(y_lat_accum_, 0, static_cast<size_t>(T) * n_lat * sizeof(float), stream_);
        }
        const bool is_mtp_layer = (prefix.size() >= 4 && prefix[0] == 'm' && prefix[1] == 't' && prefix[2] == 'p');
        if (T == 1 && !(model_.config().mtp_depth > 0 && !is_mtp_layer && use_det_w2)) {
            launch_mxfp4_nongated_w1_indexed(
                d.d_expert_table, d_topk_ids_, h_lat_, moe_mid_, 1, top_k, n_lat, n_ff_exp, g.clamped_relu2_limit, stream_);
            if (use_det_w2) {
                launch_mxfp4_nongated_w2_indexed_det(
                    d.d_expert_table, w2_offset, d_topk_ids_, d_topk_w_, moe_mid_, w2_partial_scratch_, 1, top_k, n_lat, n_ff_exp, stream_);
                launch_mxfp4_reduce_pairs_det(w2_partial_scratch_, y_lat_accum_, 1, top_k, n_lat, stream_);
            } else {
                launch_mxfp4_nongated_w2_indexed(
                    d.d_expert_table, w2_offset, d_topk_ids_, d_topk_w_, moe_mid_, y_lat_accum_, 1, top_k, n_lat, n_ff_exp, stream_);
            }
        } else {
            const int tile_m = (T <= kMaxWindowTokens) ? kMoeDecodeTileM : ((n_ff_exp == 4096) ? 256 : kMoePrefillTileM);
            const int max_tiles = moe_group_max_tiles(T, top_k, g.n_expert, tile_m);
            const bool use_ws = (tile_m >= kMoePrefillTileM);
            launch_latent_moe_group_tiles(
                d_topk_ids_, d_topk_w_, T, top_k, g.n_expert, tile_m,
                d_tile_eid_, d_tile_start_, d_tile_cnt_, d_n_tiles_,
                d_sorted_tok_, d_sorted_pair_, d_sorted_w_, stream_,
                use_ws ? d_exp_start_ : nullptr, use_ws ? d_exp_cnt_ : nullptr);
            launch_mxfp4_grouped_native_pair(
                d.d_expert_table, w2_offset, d_tile_eid_, d_tile_start_, d_tile_cnt_, d_n_tiles_,
                d_sorted_tok_, d_sorted_pair_, d_sorted_w_, h_lat_, moe_mid_, y_lat_accum_,
                T, top_k, max_tiles, tile_m, n_lat, n_ff_exp, g.clamped_relu2_limit, stream_,
                use_ws ? d_exp_start_ : nullptr, use_ws ? d_exp_cnt_ : nullptr, g.n_expert,
                use_det_w2 ? w2_partial_scratch_ : nullptr);
        }
        const DevTensor* lnorm = Tget("ffn_latent_norm.weight");
        if (!lnorm || !lnorm->ptr) return {model::Status::Error, "nemochonk: missing ffn_latent_norm in " + prefix};
        const DevTensor* w_up = Tget("ffn_routed_up.weight");
        const size_t lat_n_pad = static_cast<size_t>(((D + 127) / 128) * 128);
        const size_t lat_m_pad = static_cast<size_t>(((T + 127) / 128) * 128);
        const size_t lat_off_xs = (static_cast<size_t>(T) * static_cast<size_t>(n_lat) + 255u) & ~static_cast<size_t>(255u);
        const size_t lat_off_ws = (lat_off_xs + lat_m_pad * static_cast<size_t>(n_lat / 32) + 255u) & ~static_cast<size_t>(255u);
        const size_t lat_ws_b = lat_n_pad * static_cast<size_t>(n_lat / 32);
        const size_t lat_tmp_cap = static_cast<size_t>(std::max({n_ff_dense_local_, gdp_in_dim_local_, 2 * D})) *
                                   static_cast<size_t>(D) * sizeof(__nv_bfloat16);
        if (T > 32 && n_lat == 768 && cublaslt_ != nullptr && cublaslt_ws_ != nullptr &&
            w_up != nullptr && w_up->type == kTypeMxfp8 && (lat_off_ws + lat_ws_b) <= lat_tmp_cap) {
            uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
            launch_latent_rmsnorm_quant_swz(y_lat_accum_, static_cast<const float*>(lnorm->ptr),
                                            tmp_base, tmp_base + lat_off_xs, T, n_lat, g.norm_eps, stream_);
            return linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat, 0.0f, /*prequant_x=*/true);
        }
        launch_latent_rmsnorm(y_lat_accum_, static_cast<const float*>(lnorm->ptr), y_lat_normed_, T, n_lat, g.norm_eps, stream_);
        return linear_bf16_or_mxfp8(w_up, y_lat_normed_, u_routed, T, D, n_lat);
    }
    const int step = (d_expert_table != nullptr) ? moe_cap_ : kMaxWindowTokens;
    for (int off = 0; off < T; off += step) {
        const int cur = std::min(step, T - off);
        MoeDispatch d;
        if (auto r = start_moe_routed(prefix, moe_idx, tier, d_expert_table,
                                      h_sc + static_cast<size_t>(off) * D, cur, d); !r.ok()) return r;
        if (auto r = finish_moe_routed(prefix, h_ffn + static_cast<size_t>(off) * D,
                                       u_routed + static_cast<size_t>(off) * D,
                                       u_shared + static_cast<size_t>(off) * D, cur, d); !r.ok()) return r;
    }
    return {};
}

model::Result NemoChonkForward::advance_mtp_kv_target(NemoChonkForward* target,
                                                      const int32_t* next_tokens, const __nv_bfloat16* h_prev,
                                                      int count, int64_t start_mtp_pos) {
    if (count <= 0 || !model_.geo().has_mtp || model_.config().mtp_depth <= 0) return {};
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const DevTensor* emb = model_.tensor("token_embd.weight");
    const DevTensor* ne = model_.tensor("mtp.norm_e.weight");
    const DevTensor* nh = model_.tensor("mtp.norm_h.weight");
    const DevTensor* lin = model_.tensor("mtp.linear.weight");
    const DevTensor* an = model_.tensor("mtp.0.attn_norm.weight");
    if (!emb || !ne || !nh || !lin || !an) return {};

    if (count <= kGdpRollbackSlots && d_mtp_expert_table_ != nullptr && (!tp_ || tp_->supports_cuda_graph())) {
        std::memcpy(h_tokens_, next_tokens, static_cast<size_t>(count) * sizeof(int32_t));
        for (int t = 0; t < count; ++t) {
            h_slots_[t] = static_cast<int32_t>(start_mtp_pos + t);
            h_lens_[t] = static_cast<int32_t>(start_mtp_pos + t + 1);
        }
        cudaMemcpyAsync(d_tokens_, h_tokens_, static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_slots_, h_slots_, static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_seq_lens_, h_lens_, static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        auto emit_mtp_kv = [&]() -> model::Result {
            launch_mtp_megatron_concat_norm(
                d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr),
                h_prev, static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
                mtp_eh_, count, D, g.norm_eps, stream_);
            if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, count, D, 2 * D); !r.ok()) return r;
            launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_, count, D, g.norm_eps, stream_);
            std::vector<BatchSlice> single = {{target, next_tokens, count, start_mtp_pos, false}};
            return run_dsa_layer_batch("mtp.0.", 0, /*is_mtp=*/true, single, h_mixer_, nullptr, count,
                                       /*override_max_seq=*/0, d_slots_, d_seq_lens_);
        };

        uint64_t gkey = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { gkey ^= v; gkey *= 1099511628211ull; };
        mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(target)));
        mix(static_cast<uint64_t>(count));
        mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_prev)));

        auto git = mtp_kv_graphs_.find(gkey);
        if (git != mtp_kv_graphs_.end() && git->second != nullptr) {
            if (cudaGraphLaunch(git->second, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch mtp_kv");
        } else if (++mtp_kv_graph_seen_[gkey] >= 2) {
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                model::Result r = emit_mtp_kv();
                cudaGraph_t graph = nullptr;
                const cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
                if (r.ok() && end_err == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr) {
                        mtp_kv_graphs_[gkey] = exec;
                        cudaGraphDestroy(graph);
                        if (cudaGraphLaunch(exec, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch mtp_kv first");
                    } else {
                        cudaGraphDestroy(graph);
                        if (auto r2 = emit_mtp_kv(); !r2.ok()) return r2;
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    cudaGetLastError();
                    if (!r.ok()) return r;
                    if (auto r2 = emit_mtp_kv(); !r2.ok()) return r2;
                }
            } else {
                if (auto r = emit_mtp_kv(); !r.ok()) return r;
            }
        } else {
            if (auto r = emit_mtp_kv(); !r.ok()) return r;
        }
        target->mtp_kv_pos_ = start_mtp_pos + count;
        return {};
    }

    for (int off = 0; off < count; off += kDsaPrefillSubChunk) {
        const int cur = std::min(kDsaPrefillSubChunk, count - off);
        std::memcpy(h_tokens_, next_tokens + off, static_cast<size_t>(cur) * sizeof(int32_t));
        cudaMemcpyAsync(d_tokens_, h_tokens_, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        launch_mtp_megatron_concat_norm(
            d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr),
            h_prev + static_cast<size_t>(off) * D,
            static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
            mtp_eh_, cur, D, g.norm_eps, stream_);
        if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, cur, D, 2 * D); !r.ok()) return r;
        launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_, cur, D, g.norm_eps, stream_);
        std::vector<BatchSlice> single = {{target, next_tokens + off, cur, start_mtp_pos + off, false}};
        if (auto r = run_dsa_layer_batch("mtp.0.", 0, /*is_mtp=*/true, single, h_mixer_, nullptr, cur); !r.ok()) return r;
    }
    target->mtp_kv_pos_ = start_mtp_pos + count;
    return {};
}

model::Result NemoChonkForward::advance_mtp_kv_embeddings(const float* d_emb_rows, const __nv_bfloat16* h_prev,
                                                          int count, int64_t start_mtp_pos) {
    if (count <= 0 || !model_.geo().has_mtp || model_.config().mtp_depth <= 0) return {};
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const DevTensor* ne = model_.tensor("mtp.norm_e.weight");
    const DevTensor* nh = model_.tensor("mtp.norm_h.weight");
    const DevTensor* lin = model_.tensor("mtp.linear.weight");
    const DevTensor* an = model_.tensor("mtp.0.attn_norm.weight");
    if (!ne || !nh || !lin || !an) return {};

    for (int off = 0; off < count; off += kDsaPrefillSubChunk) {
        const int cur = std::min(kDsaPrefillSubChunk, count - off);
        launch_mtp_megatron_concat_norm_rows_f32(
            d_emb_rows + static_cast<size_t>(off) * D,
            h_prev + static_cast<size_t>(off) * D,
            static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
            mtp_eh_, cur, D, g.norm_eps, stream_);
        if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, cur, D, 2 * D); !r.ok()) return r;
        launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_, cur, D, g.norm_eps, stream_);
        std::vector<BatchSlice> single = {{this, nullptr, cur, start_mtp_pos + off, false}};
        if (auto r = run_dsa_layer_batch("mtp.0.", 0, /*is_mtp=*/true, single, h_mixer_, nullptr, cur); !r.ok()) {
            return r;
        }
    }
    mtp_kv_pos_ = start_mtp_pos + count;
    return {};
}

model::Result NemoChonkForward::run_mtp_teacher_forced(const int32_t* next_tokens, const __nv_bfloat16* h_prev,
                                                       int count, int64_t start_mtp_pos) {
    if (count <= 0 || !model_.geo().has_mtp || model_.config().mtp_depth <= 0) return {};
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const DevTensor* emb = model_.tensor("token_embd.weight");
    const DevTensor* ne = model_.tensor("mtp.norm_e.weight");
    const DevTensor* nh = model_.tensor("mtp.norm_h.weight");
    const DevTensor* lin = model_.tensor("mtp.linear.weight");
    const DevTensor* an = model_.tensor("mtp.0.attn_norm.weight");
    const DevTensor* ffn_n = model_.tensor("mtp.0.ffn_norm.weight");
    const DevTensor* sc_n = model_.tensor("mtp.0.sc_norm.weight");
    if (!emb || !ne || !nh || !lin || !an || !ffn_n || !sc_n) {
        return {model::Status::Error, "nemochonk: incomplete MTP tensors for teacher-forced pass"};
    }

    for (int off = 0; off < count; off += kDsaPrefillSubChunk) {
        const int cur = std::min(kDsaPrefillSubChunk, count - off);
        std::memcpy(h_tokens_, next_tokens + off, static_cast<size_t>(cur) * sizeof(int32_t));
        cudaMemcpyAsync(d_tokens_, h_tokens_, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        launch_mtp_megatron_concat_norm(
            d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr),
            h_prev + static_cast<size_t>(off) * D,
            static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
            mtp_eh_, cur, D, g.norm_eps, stream_);
        if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, cur, D, 2 * D); !r.ok()) return r;
        launch_dual_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_,
                                 static_cast<const float*>(sc_n->ptr), h_sc_, cur, D, g.norm_eps, stream_);
        std::vector<BatchSlice> single = {{this, next_tokens + off, cur, start_mtp_pos + off, false}};
        if (auto r = run_dsa_layer_batch("mtp.0.", 0, /*is_mtp=*/true, single, h_mixer_, u_mixer_, cur); !r.ok()) return r;
        launch_bf16_add_rmsnorm(mtp_x0_, u_mixer_, mtp_res_, static_cast<const float*>(ffn_n->ptr), h_ffn_,
                                cur, D, g.norm_eps, stream_);
        if (model_.draft_tier() != nullptr || d_mtp_expert_table_ != nullptr) {
            if (auto r = run_moe_chunked("mtp.0.", 0, model_.draft_tier(), d_mtp_expert_table_,
                                         h_sc_, h_ffn_, u_routed_, u_shared_, cur); !r.ok()) return r;
        }
    }
    mtp_kv_pos_ = start_mtp_pos + count;
    return {};
}

model::Result NemoChonkForward::run_trunk(const int32_t* tokens, int n_tokens, int64_t pos,
                                          bool compute_logits, bool save_gdp_snapshots,
                                          bool screen_greedy) {
    std::vector<BatchSlice> single = {{this, tokens, n_tokens, pos, save_gdp_snapshots}};
    return run_trunk_batch(single, compute_logits, screen_greedy);
}

model::Result NemoChonkForward::run_trunk_embeddings(const float* rows, int n_rows, int64_t pos) {
    if (!initialized_) return {model::Status::Error, "nemochonk: forward not initialized"};
    if (n_rows <= 0) return {};
    if (!rows || pos < 0) return {model::Status::Error, "nemochonk: invalid image embedding prefill request"};
    if (pos + n_rows > max_context_) return {model::Status::Refused, "nemochonk: context limit exceeded"};
    if (auto r = sync_expert_tables(); !r.ok()) return r;

    if (pos == 0) {
        reset_on(this);
    } else if (last_window_n_ > 0) {
        const int auto_kept = static_cast<int>(pos - last_window_pos_);
        if (auto_kept >= 1 && auto_kept <= last_window_n_) {
            if (auto r = commit_window_on(this, auto_kept); !r.ok()) return r;
        }
    }

    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int chunk_cap = std::min(prefill_cap_, n_rows);
    float* d_emb_rows = nullptr;
    if (cudaMalloc(&d_emb_rows, static_cast<size_t>(chunk_cap) * static_cast<size_t>(D) * sizeof(float)) !=
        cudaSuccess) {
        cudaGetLastError();
        return {model::Status::Error, "nemochonk: out of VRAM staging image embedding rows"};
    }
    struct DevGuard {
        float* ptr;
        ~DevGuard() {
            if (ptr) cudaFree(ptr);
        }
    } emb_guard{d_emb_rows};

    for (int done = 0; done < n_rows; done += chunk_cap) {
        const int cur = std::min(chunk_cap, n_rows - done);
        const int64_t chunk_pos = pos + done;
        last_window_logit_off_ = 0;
        last_batch_total_rows_ = cur;
        for (int t = 0; t < cur; ++t) {
            h_slots_[t] = static_cast<int32_t>(chunk_pos + t);
            h_lens_[t] = static_cast<int32_t>(chunk_pos + t + 1);
        }
        if (model_.tier() && !all_trunk_vram_resident_) model_.tier()->begin_token(cur);

        cudaMemcpyAsync(d_emb_rows, rows + static_cast<size_t>(done) * D,
                        static_cast<size_t>(cur) * static_cast<size_t>(D) * sizeof(float),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_slots_, h_slots_, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream_);
        cudaMemcpyAsync(d_seq_lens_, h_lens_, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream_);

        sync_gdp_slot0(this);

        std::vector<BatchSlice> single = {{this, nullptr, cur, chunk_pos, false}};
        if (auto r = emit_trunk_kernels(single, cur, /*compute_logits=*/false, /*screen_greedy=*/false,
                                        /*seq_bucket=*/0, d_emb_rows);
            !r.ok()) {
            return r;
        }

        if (g.has_mtp && model_.config().mtp_depth > 0) {
            if (has_prev_h_ && chunk_pos > 0) {
                if (auto r = advance_mtp_kv_embeddings(d_emb_rows, last_trunk_h_, 1, chunk_pos - 1); !r.ok()) {
                    return r;
                }
            }
            if (cur > 1) {
                if (auto r = advance_mtp_kv_embeddings(d_emb_rows + D, h_final_, cur - 1, chunk_pos); !r.ok()) {
                    return r;
                }
            }
            cudaMemcpyAsync(last_trunk_h_, h_final_ + static_cast<size_t>(cur - 1) * D,
                            static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            has_prev_h_ = true;
            last_draft_valid_ = false;
        }
        committed_pos_ = chunk_pos + cur;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("run_trunk_embeddings sync");
    }
    return {};
}

model::Result NemoChonkForward::emit_trunk_kernels(const std::vector<BatchSlice>& slices, int n_tokens,
                                                   bool compute_logits, bool screen_greedy, int seq_bucket,
                                                   const float* d_embed_rows) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int gdp_q_dim = gdp_heads_local_ * g.gdp_k_dim;
    const int gdp_k_dim = gdp_heads_local_ * g.gdp_householder * g.gdp_k_dim;
    const int gdp_v_dim = gdp_heads_local_ * g.gdp_householder * g.gdp_v_dim;
    const bool use_overlap = model_.config().shortcut_moe_overlap && n_tokens <= kMaxWindowTokens &&
                             (model_.tier() != nullptr || all_trunk_vram_resident_);
    constexpr int lt_cutoff = 32;
    const size_t wr_off_xs = (static_cast<size_t>(n_tokens) * static_cast<size_t>(D) + 255u) & ~static_cast<size_t>(255u);
    const bool can_lt_swz = (activation_tap_ == nullptr && n_tokens > lt_cutoff && !use_overlap && cublaslt_ != nullptr &&
                             cublaslt_ws_ != nullptr && D == 3072);
    uint8_t* wr_q_fp8 = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
    uint8_t* wr_qs_swz = wr_q_fp8 + wr_off_xs;

    // 1. 3-stream wide_residual tile (d_tokens_ or d_embed_rows, d_slots_, d_seq_lens_ already uploaded!)
    if (d_embed_rows != nullptr) {
        launch_embed_rows_f32_tile_wide(d_embed_rows, wide_streams_, n_tokens, D, g.wide_streams, stream_);
    } else {
        const DevTensor* emb = model_.tensor("token_embd.weight");
        if (!emb || !emb->ptr) return {model::Status::Error, "nemochonk: missing token_embd.weight"};
        launch_embed_tile_wide(d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr), wide_streams_, n_tokens, D,
                               g.wide_streams, stream_);
    }

    // 2. All 40 logical hybrid blocks (shared weights read ONCE; FFN write fused into next block's dual read!)
    const __nv_bfloat16* pend_u = nullptr;
    const __nv_bfloat16* pend_extra = nullptr;
    const float* pend_wl = nullptr;
    const float* pend_ret = nullptr;

    int gi = 0;
    int di = 0;
    for (int b = 0; b < g.n_blocks; ++b) {
        const BlockSpec& bs = g.blocks[static_cast<size_t>(b)];
        const std::string pfx = "blk." + std::to_string(b) + ".";
        auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(pfx + suf); };

        // Step A: Fused (pending previous block write) + dual read (mixer input + optional shortcut_moe_pos1 input)
        const DevTensor* arl = Tget("wr_attn.read_logit");
        const DevTensor* anw = Tget("attn_norm.weight");
        const DevTensor* srl = (bs.ffn == FfnKind::Moe) ? Tget("wr_sc.read_logit") : nullptr;
        const DevTensor* snw = (bs.ffn == FfnKind::Moe) ? Tget("sc_norm.weight") : nullptr;
        auto is_lt_w = [&](const DevTensor* wt) -> bool {
            return wt != nullptr &&
                   (wt->type == kTypeMxfp8 ||
                    (kernels::cpu::exl3_supported(wt->type) && kernels::cpu::exl3_k2(wt->type) == 8 &&
                     exl3_pf_w_fp8_ != nullptr && exl3_pf_ws_swz_ != nullptr));
        };
        const DevTensor* gdp_fused_w = (bs.mixer == MixerKind::Gdp) ? Tget("gdp_in.weight") : nullptr;
        const DevTensor* gdp_ov_qkvz_w = (bs.mixer == MixerKind::Gdp) ? Tget("gdp_qkvz.weight") : nullptr;
        const DevTensor* gdp_ov_db_w = (bs.mixer == MixerKind::Gdp) ? Tget("gdp_db.weight") : nullptr;
        const bool gdp_use_ov = (gdp_ov_qkvz_w != nullptr && gdp_ov_db_w != nullptr);
        const DevTensor* dsa_q_w = (bs.mixer == MixerKind::Dsa)
            ? (Tget("attn_qkv.weight") ? Tget("attn_qkv.weight") : Tget("attn_q.weight"))
            : nullptr;
        const bool tp_on_blk = (tp_ != nullptr && tp_->enabled());
        const bool prequant_mixer =
            can_lt_swz && ((bs.mixer == MixerKind::Gdp && ((gdp_use_ov && is_lt_w(gdp_ov_qkvz_w)) ||
                                                           (!gdp_use_ov && is_lt_w(gdp_fused_w)))) ||
                           (bs.mixer == MixerKind::Dsa && is_lt_w(dsa_q_w)));
        const DevTensor* rdown_w = (bs.ffn == FfnKind::Moe) ? Tget("ffn_routed_down.weight") : nullptr;
        const bool prequant_sc =
            prequant_mixer && bs.ffn == FfnKind::Moe && !tp_on_blk && n_tokens <= moe_cap_ &&
            srl != nullptr && snw != nullptr && sc_q_fp8_ != nullptr && sc_qs_swz_ != nullptr &&
            is_lt_w(rdown_w) &&
            d_trunk_expert_tables_[static_cast<size_t>(model_.moe_tier_index(b))] != nullptr;
        if (prequant_mixer) {
            launch_wide_residual_write_dual_read_swz(
                wide_streams_, pend_u, pend_extra, pend_wl, pend_ret, g.max_forget,
                static_cast<const float*>(arl->ptr), static_cast<const float*>(anw->ptr),
                (bs.mixer == MixerKind::Gdp && !gdp_use_ov) ? nullptr : h_mixer_,
                wr_q_fp8, wr_qs_swz,
                srl ? static_cast<const float*>(srl->ptr) : nullptr,
                snw ? static_cast<const float*>(snw->ptr) : nullptr,
                srl ? h_sc_ : nullptr,
                n_tokens, D, g.norm_eps, stream_,
                prequant_sc ? sc_q_fp8_ : nullptr,
                prequant_sc ? sc_qs_swz_ : nullptr);
        } else {
            launch_wide_residual_write_dual_read(
                wide_streams_, pend_u, pend_extra, pend_wl, pend_ret, g.max_forget,
                static_cast<const float*>(arl->ptr), static_cast<const float*>(anw->ptr), h_mixer_,
                nullptr, nullptr,
                srl ? static_cast<const float*>(srl->ptr) : nullptr,
                snw ? static_cast<const float*>(snw->ptr) : nullptr,
                srl ? h_sc_ : nullptr,
                n_tokens, D, g.norm_eps, stream_);
        }
        pend_u = nullptr;
        pend_extra = nullptr;
        pend_wl = nullptr;
        pend_ret = nullptr;

        // Step B: Async shortcut_moe_pos1 early dispatch BEFORE GPU mixer (overlaps CPU offload; zero-sync when 100% VRAM)
        MoeDispatch moe_disp;
        if (bs.ffn == FfnKind::Moe && use_overlap) {
            const int moe_idx = model_.moe_tier_index(b);
            const uint8_t* const* d_tab = d_trunk_expert_tables_[static_cast<size_t>(moe_idx)];
            if (auto r = start_moe_routed(pfx, moe_idx, model_.tier(), d_tab, h_sc_, n_tokens, moe_disp); !r.ok()) return r;
        }

        // Step C: Mixer (GDP rank-3 or DSA sparse MQA)
        if (bs.mixer == MixerKind::Gdp) {
            const int z_dim = gdp_heads_local_ * g.gdp_v_dim;
            const int dec_dim = gdp_heads_local_;
            const int beta_dim = gdp_heads_local_ * g.gdp_householder;
            const int gdp_in_dim = gdp_d_conv_ + z_dim + dec_dim + beta_dim;
            const DevTensor* fused_in = Tget("gdp_in.weight");
            const DevTensor* ov_qkvz = Tget("gdp_qkvz.weight");
            const DevTensor* ov_db = Tget("gdp_db.weight");

            const float* a_log_p = static_cast<const float*>(Tget("gdp_a_log")->ptr);
            const float* dt_b_p = static_cast<const float*>(Tget("gdp_dt_bias")->ptr);
            const float* onw_p = static_cast<const float*>(Tget("gdp_o_norm.weight")->ptr);

            const DevTensor* gdp_o_w = Tget("gdp_o.weight");
            bool prequant_gdp_o = false;
            if (fused_in != nullptr || (ov_qkvz != nullptr && ov_db != nullptr)) {
                bool batch_small = (slices.size() > 1 && slices.size() <= static_cast<size_t>(kMaxBatchSlots));
                bool all_slices_le8 = true;
                for (size_t si = 0; si < slices.size(); ++si) {
                    if (slices[si].n_tokens <= 0 || slices[si].n_tokens > kGdpRollbackSlots) {
                        batch_small = false;
                    }
                    if (slices[si].n_tokens > 8) {
                        all_slices_le8 = false;
                    }
                }
                const bool want_prequant_gdp_o =
                    (!batch_small && slices.size() == 1 && can_lt_swz && is_lt_w(gdp_o_w) &&
                     (gdp_heads_local_ & 1) == 0 && (z_dim % 128) == 0);
                const int db_dim = dec_dim + beta_dim;
                const __nv_bfloat16* gdp_db_direct = nullptr;
                if (ov_qkvz != nullptr && ov_db != nullptr) {
                    const int qkvz_dim = gdp_d_conv_ + z_dim;
                    if (auto r = linear_bf16_or_mxfp8(ov_qkvz, h_mixer_, gdp_in_buf_, n_tokens, qkvz_dim, D,
                                                       0.0f, prequant_mixer, nullptr, nullptr, gdp_in_dim); !r.ok()) return r;
                    if (n_tokens == 1) {
                        if (auto r = linear_bf16_or_mxfp8(ov_db, h_mixer_, gdp_in_buf_ + qkvz_dim, 1, db_dim, D); !r.ok()) return r;
                    } else {
                        if (auto r = linear_bf16_or_mxfp8(ov_db, h_mixer_, gdp_db_tmp_, n_tokens, db_dim, D); !r.ok()) return r;
                        if (batch_small || (all_slices_le8 && !want_prequant_gdp_o)) {
                            gdp_db_direct = gdp_db_tmp_;
                        } else {
                            launch_copy_strided_cols_bf16(gdp_db_tmp_, gdp_in_buf_, n_tokens, db_dim, gdp_in_dim, qkvz_dim, stream_);
                        }
                    }
                } else {
                    // Single fused [gdp_in_dim, 3072] MXFP8/BF16 projection + batched GDP (handles uniform and non-uniform 1..4 tok/slot across c=2..16).
                    if (auto r = linear_bf16_or_mxfp8(fused_in, h_mixer_, gdp_in_buf_, n_tokens, gdp_in_dim, D, 0.0f, prequant_mixer); !r.ok()) return r;
                }
                if (batch_small) {
                    GdpBatchSlots bslots{};
                    int row_off = 0;
                    for (size_t si = 0; si < slices.size(); ++si) {
                        NemoChonkForward* own = slices[si].owner;
                        const int Ts = slices[si].n_tokens;
                        const bool snaps = slices[si].save_gdp_snapshots && Ts <= kGdpRollbackSlots;
                        bslots.s[si].ssm_state = own->ssm_state_[static_cast<size_t>(gi)];
                        bslots.s[si].ssm_snapshots = snaps ? own->ssm_snap_[static_cast<size_t>(gi)] : nullptr;
                        bslots.s[si].conv_state = own->conv_state_[static_cast<size_t>(gi)];
                        bslots.s[si].conv_snapshots = snaps ? own->conv_snap_[static_cast<size_t>(gi)] : nullptr;
                        bslots.s[si].row_off = row_off;
                        bslots.s[si].n_tok = Ts;
                        row_off += Ts;
                    }
                    launch_gdp_rank3_fast_batch(
                        gdp_in_buf_, gdp_in_dim, gdp_conv_w_[static_cast<size_t>(gi)],
                        a_log_p, dt_b_p, onw_p, bslots, static_cast<int>(slices.size()), row_off,
                        gdp_qkv_silu_, gdp_qk_norm_, gdp_gates_, gdp_gated_out_, gdp_out_,
                        gdp_heads_local_, gdp_d_conv_, g.norm_eps, stream_, gdp_db_direct);
                } else {
                    uint32_t* go_fp8_u32 = nullptr;
                    uint8_t* go_xs_swz = nullptr;
                    if (want_prequant_gdp_o) {
                        uint8_t* tmp_base = reinterpret_cast<uint8_t*>(mx8_w_bf16_tmp_);
                        const size_t x_b = static_cast<size_t>(n_tokens) * static_cast<size_t>(z_dim);
                        const size_t off_xs = (x_b + 255u) & ~static_cast<size_t>(255u);
                        go_fp8_u32 = reinterpret_cast<uint32_t*>(tmp_base);
                        go_xs_swz = tmp_base + off_xs;
                        prequant_gdp_o = true;
                    }
                    int row_off = 0;
                    for (const BatchSlice& sl : slices) {
                        const int Ts = sl.n_tokens;
                        if (Ts <= 0) continue;
                        NemoChonkForward* own = sl.owner;
                        const bool snaps = sl.save_gdp_snapshots && Ts <= kGdpRollbackSlots;
                        const bool use_ring = (!(tp_ != nullptr && tp_->enabled()) && all_trunk_vram_resident_ &&
                                               snaps && slices.size() == 1 && Ts <= 8 &&
                                               own->d_gdp_active_slot_ != nullptr);
                        launch_gdp_rank3_fast(
                            gdp_in_buf_ + static_cast<size_t>(row_off) * gdp_in_dim,
                            gdp_in_dim,
                            gdp_conv_w_[static_cast<size_t>(gi)],
                            own->conv_state_[static_cast<size_t>(gi)],
                            snaps ? own->conv_snap_[static_cast<size_t>(gi)] : nullptr,
                            a_log_p, dt_b_p, onw_p,
                            own->ssm_state_[static_cast<size_t>(gi)],
                            snaps ? own->ssm_snap_[static_cast<size_t>(gi)] : nullptr,
                            gdp_qkv_silu_ + static_cast<size_t>(row_off) * gdp_d_conv_,
                            gdp_vz_hm_ + static_cast<size_t>(row_off) * (gdp_heads_local_ * 4 * g.gdp_v_dim),
                            gdp_qk_norm_ + static_cast<size_t>(row_off) * (gdp_heads_local_ * 4 * g.gdp_k_dim),
                            gdp_gates_ + static_cast<size_t>(row_off) * (gdp_heads_local_ * 4),
                            gdp_gated_out_ + static_cast<size_t>(row_off) * z_dim,
                            gdp_out_ + static_cast<size_t>(row_off) * z_dim,
                            Ts, gdp_heads_local_, gdp_d_conv_, g.norm_eps, stream_,
                            gdp_wy_scratch_, go_fp8_u32, go_xs_swz,
                            use_ring ? own->d_gdp_active_slot_ : nullptr,
                            use_ring ? static_cast<int>(gdp_ssm_elems_) : 0,
                            use_ring ? static_cast<int>(gdp_conv_elems_) : 0,
                            use_ring ? (kGdpRollbackSlots + 1) : 0,
                            gdp_db_direct ? (gdp_db_direct + static_cast<size_t>(row_off) * db_dim) : nullptr);
                        row_off += Ts;
                    }
                }
            } else {
                const __nv_bfloat16* qkv_in = gdp_qkv_;
                const __nv_bfloat16* z_in = gdp_z_;
                const __nv_bfloat16* dec_in = gdp_decay_;
                const __nv_bfloat16* beta_in = gdp_beta_;
                if (n_tokens == 1) {
                    if (auto r = linear_bf16_or_mxfp8(Tget("gdp_q.weight"), h_mixer_, gdp_qkv_, 1, gdp_q_dim, D); !r.ok()) return r;
                    if (auto r = linear_bf16_or_mxfp8(Tget("gdp_k.weight"), h_mixer_, gdp_qkv_ + gdp_q_dim, 1, gdp_k_dim, D); !r.ok()) return r;
                    if (auto r = linear_bf16_or_mxfp8(Tget("gdp_v.weight"), h_mixer_, gdp_qkv_ + gdp_q_dim + gdp_k_dim, 1, gdp_v_dim, D); !r.ok()) return r;
                } else {
                    if (auto r = linear_bf16_or_mxfp8(Tget("gdp_q.weight"), h_mixer_, gdp_q_, n_tokens, gdp_q_dim, D); !r.ok()) return r;
                    if (auto r = linear_bf16_or_mxfp8(Tget("gdp_k.weight"), h_mixer_, gdp_k_, n_tokens, gdp_k_dim, D); !r.ok()) return r;
                    if (auto r = linear_bf16_or_mxfp8(Tget("gdp_v.weight"), h_mixer_, gdp_v_, n_tokens, gdp_v_dim, D); !r.ok()) return r;
                    const size_t dpitch = static_cast<size_t>(gdp_d_conv_) * sizeof(__nv_bfloat16);
                    cudaMemcpy2DAsync(gdp_qkv_, dpitch, gdp_q_, gdp_q_dim * sizeof(__nv_bfloat16),
                                      gdp_q_dim * sizeof(__nv_bfloat16), n_tokens, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpy2DAsync(gdp_qkv_ + gdp_q_dim, dpitch, gdp_k_, gdp_k_dim * sizeof(__nv_bfloat16),
                                      gdp_k_dim * sizeof(__nv_bfloat16), n_tokens, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpy2DAsync(gdp_qkv_ + gdp_q_dim + gdp_k_dim, dpitch, gdp_v_, gdp_v_dim * sizeof(__nv_bfloat16),
                                      gdp_v_dim * sizeof(__nv_bfloat16), n_tokens, cudaMemcpyDeviceToDevice, stream_);
                }
                if (auto r = linear_bf16_or_mxfp8(Tget("gdp_gate.weight"), h_mixer_, gdp_z_, n_tokens, z_dim, D); !r.ok()) return r;
                if (auto r = linear_bf16_or_mxfp8(Tget("gdp_decay.weight"), h_mixer_, gdp_decay_, n_tokens, dec_dim, D); !r.ok()) return r;
                if (auto r = linear_bf16_or_mxfp8(Tget("gdp_beta.weight"), h_mixer_, gdp_beta_, n_tokens, beta_dim, D); !r.ok()) return r;

                int row_off = 0;
                for (const BatchSlice& sl : slices) {
                    const int Ts = sl.n_tokens;
                    if (Ts <= 0) continue;
                    NemoChonkForward* own = sl.owner;
                    const bool snaps = sl.save_gdp_snapshots && Ts <= kGdpRollbackSlots;
                    launch_gdp_conv1d_silu(
                        qkv_in + static_cast<size_t>(row_off) * gdp_d_conv_,
                        gdp_conv_w_[static_cast<size_t>(gi)],
                        own->conv_state_[static_cast<size_t>(gi)],
                        snaps ? own->conv_snap_[static_cast<size_t>(gi)] : nullptr,
                        gdp_qkv_silu_ + static_cast<size_t>(row_off) * gdp_d_conv_,
                        Ts, gdp_d_conv_, stream_);
                    launch_gdp_rank3_step(
                        gdp_qkv_silu_ + static_cast<size_t>(row_off) * gdp_d_conv_,
                        z_in + static_cast<size_t>(row_off) * z_dim,
                        dec_in + static_cast<size_t>(row_off) * dec_dim,
                        beta_in + static_cast<size_t>(row_off) * beta_dim,
                        a_log_p, dt_b_p, onw_p,
                        own->ssm_state_[static_cast<size_t>(gi)],
                        snaps ? own->ssm_snap_[static_cast<size_t>(gi)] : nullptr,
                        gdp_out_ + static_cast<size_t>(row_off) * z_dim,
                        Ts, gdp_heads_local_, g.norm_eps, stream_);
                    row_off += Ts;
                }
            }

            if (auto r = linear_bf16_or_mxfp8(gdp_o_w, gdp_out_, u_mixer_, n_tokens, D, z_dim, 0.0f, prequant_gdp_o);
                !r.ok()) {
                return r;
            }
            if (tp_ && tp_->enabled()) {
                std::string terr;
                if (!tp_->allreduce_sum_bf16(u_mixer_, static_cast<size_t>(n_tokens) * D, stream_, &terr)) {
                    return {model::Status::Error, terr};
                }
            }
            ++gi;
        } else {
            if (auto r = run_dsa_layer_batch(pfx, di, /*is_mtp=*/false, slices, h_mixer_, u_mixer_, n_tokens, seq_bucket,
                                             nullptr, nullptr, prequant_mixer); !r.ok()) return r;
            ++di;
        }

        // Step D: Write mixer update + fused FFN read (or defer mixer write into next block's read if ffn==None!)
        const DevTensor* awl = Tget("wr_attn.write_logit");
        const DevTensor* aret = Tget("wr_attn.retention_logit");
        if (bs.ffn == FfnKind::None) {
            pend_u = u_mixer_;
            pend_extra = nullptr;
            pend_wl = static_cast<const float*>(awl->ptr);
            pend_ret = static_cast<const float*>(aret->ptr);
            continue;
        }

        const DevTensor* frl = Tget("wr_ffn.read_logit");
        const DevTensor* fnw = Tget("ffn_norm.weight");
        const bool tp_on = (tp_ != nullptr && tp_->enabled());
        bool prequant_ffn = false;
        if (can_lt_swz) {
            if (bs.ffn == FfnKind::Dense) {
                const DevTensor* w1 = Tget("ffn_w1.weight");
                prequant_ffn = is_lt_w(w1);
            } else if (bs.ffn == FfnKind::Moe && !moe_disp.launched && !tp_on && n_tokens <= moe_cap_) {
                const int moe_idx = model_.moe_tier_index(b);
                const DevTensor* w1 = Tget("ffn_w1_shexp.weight");
                prequant_ffn = (d_trunk_expert_tables_[static_cast<size_t>(moe_idx)] != nullptr &&
                                is_lt_w(w1));
            }
        }
        if (prequant_ffn) {
            launch_wide_residual_write_dual_read_swz(
                wide_streams_, u_mixer_, nullptr,
                static_cast<const float*>(awl->ptr), static_cast<const float*>(aret->ptr), g.max_forget,
                static_cast<const float*>(frl->ptr), static_cast<const float*>(fnw->ptr), nullptr,
                wr_q_fp8, wr_qs_swz, nullptr, nullptr, nullptr,
                n_tokens, D, g.norm_eps, stream_);
        } else {
            launch_wide_residual_write_dual_read(
                wide_streams_, u_mixer_, nullptr,
                static_cast<const float*>(awl->ptr), static_cast<const float*>(aret->ptr), g.max_forget,
                static_cast<const float*>(frl->ptr), static_cast<const float*>(fnw->ptr), h_ffn_,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                n_tokens, D, g.norm_eps, stream_);
        }

        // Step E: Dense FFN or Latent Shortcut MoE (defer FFN write into next block's dual read!)
        const DevTensor* fwl = Tget("wr_ffn.write_logit");
        const DevTensor* fret = Tget("wr_ffn.retention_logit");
        if (bs.ffn == FfnKind::Dense) {
            if (auto r = linear_ffn_pair_mxfp8(Tget("ffn_w1.weight"), Tget("ffn_w2.weight"),
                                               h_ffn_, dense_mid_, u_routed_, n_tokens, n_ff_dense_local_, D,
                                               g.clamped_relu2_limit, prequant_ffn); !r.ok()) return r;
            if (tp_ && tp_->enabled()) {
                std::string terr;
                if (!tp_->allreduce_sum_bf16(u_routed_, static_cast<size_t>(n_tokens) * D, stream_, &terr)) {
                    return {model::Status::Error, terr};
                }
            }
            pend_u = u_routed_;
            pend_extra = nullptr;
            pend_wl = static_cast<const float*>(fwl->ptr);
            pend_ret = static_cast<const float*>(fret->ptr);
        } else {
            const int moe_idx = model_.moe_tier_index(b);
            const uint8_t* const* d_tab = d_trunk_expert_tables_[static_cast<size_t>(moe_idx)];
            if (moe_disp.launched) {
                if (auto r = finish_moe_routed(pfx, h_ffn_, u_routed_, u_shared_, n_tokens, moe_disp); !r.ok()) return r;
            } else {
                if (auto r = run_moe_chunked(pfx, moe_idx, model_.tier(), d_tab, h_sc_, h_ffn_, u_routed_, u_shared_, n_tokens, prequant_ffn, prequant_sc); !r.ok()) return r;
            }
            pend_u = u_routed_;
            pend_extra = u_shared_;
            pend_wl = static_cast<const float*>(fwl->ptr);
            pend_ret = static_cast<const float*>(fret->ptr);
        }
    }

    // 3. Fused final block write + final 3-stream readout + RMSNorm -> h_final_ [n_tokens, D]
    const DevTensor* ro_l = model_.tensor("wide_readout.read_logit");
    const DevTensor* out_n = model_.tensor("output_norm.weight");
    launch_wide_residual_write_dual_read(
        wide_streams_, pend_u, pend_extra, pend_wl, pend_ret, g.max_forget,
        static_cast<const float*>(ro_l->ptr), static_cast<const float*>(out_n->ptr), h_final_,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        n_tokens, D, g.norm_eps, stream_, /*skip_stream_store=*/true);

    if (compute_logits) {
        const DevTensor* out_w = model_.tensor("output.weight");
        const bool use_2stage =
            screen_greedy && activation_tap_ == nullptr &&
            n_tokens <= kExl3LmHeadScreenMaxTokens &&
            model_.target_head_screen() != nullptr && lmhead_screen_scratch_ != nullptr &&
            exl3_act_scratch_ != nullptr && out_w != nullptr && out_w->ptr != nullptr &&
            kernels::cpu::exl3_supported(out_w->type) && !(tp_ != nullptr && tp_->enabled());
        if (use_2stage) {
            const int k2 = kernels::cpu::exl3_k2(out_w->type);
            launch_exl3_lmhead_screen_argmax(
                h_final_, out_w->ptr, model_.target_head_screen(), d_picks_,
                k2, n_tokens, n_vocab_local_, D, kExl3LmHeadScreenTopBlocks,
                exl3_act_scratch_, lmhead_screen_scratch_, stream_);
        } else {
            if (auto r = linear_bf16_to_f32(out_w, h_final_, d_logits_, n_tokens, n_vocab_local_, D); !r.ok()) return r;
        }
        if (g.has_mtp && model_.config().mtp_depth > 0) {
            int row_off = 0;
            for (const BatchSlice& sl : slices) {
                if (sl.n_tokens <= 0) continue;
                cudaMemcpyAsync(sl.owner->window_final_h_, h_final_ + static_cast<size_t>(row_off) * D,
                                static_cast<size_t>(sl.n_tokens) * D * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
                row_off += sl.n_tokens;
            }
        }
    }
    return {};
}

model::Result NemoChonkForward::run_trunk_batch(const std::vector<BatchSlice>& slices, bool compute_logits,
                                                bool screen_greedy) {
    if (!initialized_) return {model::Status::Error, "nemochonk: forward not initialized"};
    if (slices.empty()) return {};
    if (auto r = sync_expert_tables(); !r.ok()) return r;
    for (const BatchSlice& sl : slices) {
        if (sl.owner && sl.owner != this) {
            if (auto r = sl.owner->sync_expert_tables(); !r.ok()) return r;
        }
    }

    const bool tp_on_batch = (tp_ != nullptr && tp_->enabled());
    const bool want_pad = (!tp_on_batch && compute_logits && all_trunk_vram_resident_ &&
                           slices.size() >= 2 && slices.size() <= static_cast<size_t>(kMaxBatchSlots));
    int orig_n_tokens = 0;
    int max_slot_n = 0;
    int min_slot_n = kMaxWindowTokens;
    bool pad_ok = want_pad;
    for (const BatchSlice& sl : slices) {
        if (sl.n_tokens <= 0) continue;
        orig_n_tokens += sl.n_tokens;
        max_slot_n = std::max(max_slot_n, sl.n_tokens);
        min_slot_n = std::min(min_slot_n, sl.n_tokens);
    }
    int pad_n = max_slot_n;
    if (pad_ok) {
        const int B_sl = static_cast<int>(slices.size());
        // Pad mixed-length batch slots to uniform width so CUDA Graph keys collapse to one graph per width,
        // without crossing the T<=8 tile boundary when unpadded total rows already fit within 8.
        if (max_slot_n < 2 || min_slot_n >= max_slot_n || max_slot_n > kGdpRollbackSlots ||
            B_sl * pad_n > kMaxWindowTokens || (orig_n_tokens <= 8 && B_sl * pad_n > 8)) {
            pad_ok = false;
        } else {
            for (const BatchSlice& sl : slices) {
                if (sl.n_tokens <= 0 || sl.pos + pad_n > max_context_) {
                    pad_ok = false;
                    break;
                }
            }
        }
    }

    std::vector<BatchSlice> padded_slices;
    int32_t pad_tok_buf[kMaxBatchSlots][kGdpRollbackSlots] = {};
    const std::vector<BatchSlice>* active_slices = &slices;
    if (pad_ok) {
        padded_slices = slices;
        for (size_t si = 0; si < padded_slices.size(); ++si) {
            const int orig_t = slices[si].n_tokens;
            for (int t = 0; t < orig_t; ++t) pad_tok_buf[si][t] = slices[si].tokens[t];
            for (int t = orig_t; t < pad_n; ++t) pad_tok_buf[si][t] = slices[si].tokens[orig_t - 1];
            padded_slices[si].tokens = pad_tok_buf[si];
            padded_slices[si].n_tokens = pad_n;
            padded_slices[si].save_gdp_snapshots = true;
        }
        active_slices = &padded_slices;
    }

    int n_tokens = 0;
    for (size_t si = 0; si < active_slices->size(); ++si) {
        const BatchSlice& sl = (*active_slices)[si];
        if (sl.n_tokens <= 0) continue;
        if (sl.pos + sl.n_tokens > max_context_) return {model::Status::Refused, "nemochonk: context limit exceeded"};
        if (sl.pos == 0) {
            reset_on(sl.owner);
        } else if (sl.owner->last_window_n_ > 0) {
            const int auto_kept = static_cast<int>(sl.pos - sl.owner->last_window_pos_);
            if (auto_kept >= 1 && auto_kept <= sl.owner->last_window_n_) {
                if (auto r = commit_window_on(sl.owner, auto_kept); !r.ok()) return r;
            }
        }
        sl.owner->last_window_logit_off_ = n_tokens;
        std::memcpy(h_tokens_ + n_tokens, sl.tokens, static_cast<size_t>(sl.n_tokens) * sizeof(int32_t));
        for (int t = 0; t < sl.n_tokens; ++t) {
            h_slots_[n_tokens + t] = static_cast<int32_t>(sl.pos + t);
            h_lens_[n_tokens + t] = static_cast<int32_t>(sl.pos + t + 1);
        }
        n_tokens += sl.n_tokens;
    }
    last_batch_total_rows_ = n_tokens;
    if (n_tokens <= 0) return {};
    if (n_tokens > prefill_cap_) return {model::Status::Error, "nemochonk: batch exceeds prefill_cap"};
    if (compute_logits && n_tokens > kMaxWindowTokens) {
        return {model::Status::Error, "nemochonk: compute_logits requires n_tokens <= kMaxWindowTokens"};
    }

    if (model_.tier() && !all_trunk_vram_resident_) model_.tier()->begin_token(n_tokens);

    // Upload tokens, KV slots, and seq_lens ONCE before the 40-block trunk (outside any CUDA Graph!)
    cudaMemcpyAsync(d_tokens_, h_tokens_, static_cast<size_t>(n_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_slots_, h_slots_, static_cast<size_t>(n_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_seq_lens_, h_lens_, static_cast<size_t>(n_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    const Geometry& g = model_.geo();
    const int D = g.n_embd;

    // Ensure GDP ring slot 0 is materialized before any non-ring path (prefill, batch, TP=2, non-snapshot T=1).
    for (const BatchSlice& sl : *active_slices) {
        if (sl.n_tokens <= 0 || !sl.owner) continue;
        const bool ring_ok = (!tp_on_batch && all_trunk_vram_resident_ && active_slices->size() == 1 &&
                              sl.save_gdp_snapshots && sl.n_tokens <= kGdpRollbackSlots &&
                              sl.n_tokens <= 8 && sl.owner->d_gdp_active_slot_ != nullptr);
        if (!ring_ok) {
            sync_gdp_slot0(sl.owner);
        }
    }

    const DevTensor* out_w_chk = model_.tensor("output.weight");
    const bool want_2stage_screen =
        compute_logits && screen_greedy && activation_tap_ == nullptr && !tp_on_batch &&
        n_tokens <= kExl3LmHeadScreenMaxTokens &&
        model_.target_head_screen() != nullptr && exl3_act_scratch_ != nullptr &&
        out_w_chk != nullptr && out_w_chk->ptr != nullptr &&
        kernels::cpu::exl3_supported(out_w_chk->type);
    if (want_2stage_screen && lmhead_screen_scratch_ == nullptr) {
        const size_t lm_sb = exl3_lmhead_screen_scratch_bytes(kExl3LmHeadScreenMaxTokens, n_vocab_local_, D);
        if (cudaMalloc(&lmhead_screen_scratch_, lm_sb) != cudaSuccess) {
            lmhead_screen_scratch_ = nullptr;
        }
    }
    const bool use_2stage_screen = want_2stage_screen && lmhead_screen_scratch_ != nullptr;
    last_logits_screened_ = use_2stage_screen;
    screened_rows_materialized_ = 0;

    // 100%-VRAM-resident CUDA Graph capture/replay (supports BOTH c=1 solo AND c=4 batched decode!)
    last_window_cold_ = false;
    last_window_capture_ms_ = 0.0;
    const bool can_graph = (compute_logits && all_trunk_vram_resident_ &&
                            n_tokens <= kMaxWindowTokens && !active_slices->empty() &&
                            (!tp_ || tp_->supports_cuda_graph()));
    if (can_graph) {
        int max_seq_end = 0;
        for (const BatchSlice& sl : *active_slices) {
            if (sl.n_tokens <= 0) continue;
            max_seq_end = std::max(max_seq_end, static_cast<int>(sl.pos + sl.n_tokens));
        }
        const int seq_bucket = std::min<int>(static_cast<int>(max_context_), ((max_seq_end + 4095) / 4096) * 4096);

        uint64_t gkey = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { gkey ^= v; gkey *= 1099511628211ull; };
        mix(static_cast<uint64_t>(active_slices->size()));
        mix(static_cast<uint64_t>(n_tokens));
        mix(static_cast<uint64_t>(seq_bucket));
        mix(static_cast<uint64_t>(use_2stage_screen ? 1 : 0));
        for (const BatchSlice& sl : *active_slices) {
            const bool snaps = sl.save_gdp_snapshots && sl.n_tokens <= kGdpRollbackSlots;
            mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sl.owner)));
            mix(static_cast<uint64_t>(sl.n_tokens));
            mix(static_cast<uint64_t>(snaps ? 1 : 0));
        }

        auto git = trunk_graphs_.find(gkey);
        const bool uniform_slots = (min_slot_n == max_slot_n) || pad_ok;
        const int capture_after = (active_slices->size() > 1 && n_tokens > static_cast<int>(active_slices->size()) && !uniform_slots) ? 4 : 2;
        if (git != trunk_graphs_.end() && git->second != nullptr) {
            if (cudaGraphLaunch(git->second, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch trunk");
            resident_lookups_ += static_cast<int64_t>(d_trunk_expert_tables_.size()) * n_tokens * g.n_expert_used;
        } else if (++trunk_graph_seen_[gkey] >= capture_after) {
            last_window_cold_ = true;
            const auto cap_t0 = std::chrono::steady_clock::now();
            // Capture on 2nd call for this key (after 1st call warmed cuBLAS plans & workspaces!)
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                model::Result r = emit_trunk_kernels(*active_slices, n_tokens, /*compute_logits=*/true, use_2stage_screen, seq_bucket);
                cudaGraph_t graph = nullptr;
                const cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
                if (r.ok() && end_err == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr) {
                        trunk_graphs_[gkey] = exec;
                        cudaGraphDestroy(graph);
                        last_window_capture_ms_ =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
                        if (cudaGraphLaunch(exec, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch first");
                    } else {
                        cudaGraphDestroy(graph);
                        if (auto r2 = emit_trunk_kernels(*active_slices, n_tokens, /*compute_logits=*/true, use_2stage_screen, seq_bucket); !r2.ok()) return r2;
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    cudaGetLastError();
                    if (!r.ok()) return r;
                    if (auto r2 = emit_trunk_kernels(*active_slices, n_tokens, /*compute_logits=*/true, use_2stage_screen, seq_bucket); !r2.ok()) return r2;
                }
            } else {
                if (auto r = emit_trunk_kernels(*active_slices, n_tokens, /*compute_logits=*/true, use_2stage_screen, seq_bucket); !r.ok()) return r;
            }
        } else {
            last_window_cold_ = true;
            if (auto r = emit_trunk_kernels(*active_slices, n_tokens, /*compute_logits=*/true, use_2stage_screen, seq_bucket); !r.ok()) return r;
        }

        for (size_t si = 0; si < active_slices->size(); ++si) {
            const BatchSlice& sl = (*active_slices)[si];
            if (sl.n_tokens <= 0) continue;
            NemoChonkForward* own = sl.owner;
            own->last_window_n_ = sl.n_tokens;
            own->last_logit_rows_ = sl.n_tokens;
            own->last_window_pos_ = sl.pos;
            own->last_exec_fwd_ = this;
            own->last_window_has_snaps_ = sl.save_gdp_snapshots && sl.n_tokens <= kGdpRollbackSlots;
            own->last_window_used_ring_ = (!tp_on_batch && all_trunk_vram_resident_ && active_slices->size() == 1 &&
                                           own->last_window_has_snaps_ && sl.n_tokens <= 8 &&
                                           own->d_gdp_active_slot_ != nullptr);
            own->last_window_tokens_.assign(sl.tokens, sl.tokens + sl.n_tokens);
        }
        return {};
    }

    if (auto r = emit_trunk_kernels(*active_slices, n_tokens, compute_logits, use_2stage_screen, /*seq_bucket=*/0); !r.ok()) return r;

    if (compute_logits) {
        for (const BatchSlice& sl : *active_slices) {
            if (sl.n_tokens <= 0) continue;
            NemoChonkForward* own = sl.owner;
            own->last_window_n_ = sl.n_tokens;
            own->last_logit_rows_ = sl.n_tokens;
            own->last_window_pos_ = sl.pos;
            own->last_exec_fwd_ = this;
            own->last_window_has_snaps_ = sl.save_gdp_snapshots && sl.n_tokens <= kGdpRollbackSlots;
            own->last_window_used_ring_ = (!tp_on_batch && all_trunk_vram_resident_ && active_slices->size() == 1 &&
                                           own->last_window_has_snaps_ && sl.n_tokens <= 8 &&
                                           own->d_gdp_active_slot_ != nullptr);
            own->last_window_tokens_.assign(sl.tokens, sl.tokens + sl.n_tokens);
        }
        return {};
    }

    // Prefill chunk (single session): advance MTP KV incrementally & sync
    const BatchSlice& sl = slices[0];
    if (sl.owner) sl.owner->last_logit_rows_ = 0;
    if (g.has_mtp && model_.config().mtp_depth > 0) {
        if (has_prev_h_ && sl.pos > 0) {
            if (auto r = advance_mtp_kv(sl.tokens, last_trunk_h_, 1, sl.pos - 1); !r.ok()) return r;
        }
        if (sl.n_tokens > 1) {
            if (auto r = advance_mtp_kv(sl.tokens + 1, h_final_, sl.n_tokens - 1, sl.pos); !r.ok()) return r;
        }
        cudaMemcpyAsync(last_trunk_h_, h_final_ + static_cast<size_t>(sl.n_tokens - 1) * D,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        has_prev_h_ = true;
        last_draft_valid_ = false;
    }
    committed_pos_ = sl.pos + sl.n_tokens;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("run_trunk prefill sync");
    return {};
}

model::Result NemoChonkForward::sample_slice(const model::DecodeRequest& r, int row_offset, NemoChonkForward* target_owner) {
    const int T = r.n_tokens;
    const int n_vocab = model_.geo().n_vocab;
    const bool tp_on = (tp_ != nullptr && tp_->enabled());
    if (target_owner != nullptr) {
        target_owner->last_sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        target_owner->last_sampling_.logit_bias = nullptr;
        if (r.history != nullptr && r.history_len > 0 && T > 0) {
            const size_t need = static_cast<size_t>(T) * static_cast<size_t>(r.history_len);
            target_owner->last_history_.assign(r.history, r.history + need);
            target_owner->last_history_len_ = r.history_len;
        } else {
            target_owner->last_history_.clear();
            target_owner->last_history_len_ = 0;
        }
    }
    const float* slice_logits = d_logits_ + static_cast<size_t>(row_offset) * n_vocab_local_;
    int32_t* slice_picks = d_picks_ + row_offset;
    const bool has_bias = (target_owner != nullptr && target_owner->logit_bias_on_ && target_owner->d_logit_bias_ != nullptr);
    const bool greedy = (r.sampling == nullptr || r.sampling->greedy || r.sampling->temperature <= 0.0f);
    const bool fast_greedy = greedy && !has_bias &&
                             (r.sampling == nullptr || (r.sampling->logit_bias == nullptr && r.sampling->penalty_last_n <= 0));

    if (tp_on && fast_greedy && r.logits == nullptr) {
        // Vocab-sharded greedy decode: 8-byte (max_val, argmax_idx) AllReduce per token!
        launch_argmax_val_idx_f32(slice_logits, d_local_val_, d_local_idx_, T, n_vocab_local_, vocab_offset_, stream_);
        std::string terr;
        if (!tp_->allreduce_argmax_f32(d_local_val_, d_local_idx_, T, stream_, &terr)) {
            return {model::Status::Error, terr};
        }
        cudaMemcpyAsync(slice_picks, d_local_idx_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_);
    } else if (tp_on) {
        if (!d_logits_full_ && !alloc_dev(d_logits_full_, static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(n_vocab))) {
            return cuda_err("allocate TP full logits scratch");
        }
        float* full_slice = d_logits_full_ + static_cast<size_t>(row_offset) * n_vocab;
        std::string terr;
        for (int t = 0; t < T; ++t) {
            if (!tp_->allgather_f32(slice_logits + static_cast<size_t>(t) * n_vocab_local_,
                                    full_slice + static_cast<size_t>(t) * n_vocab,
                                    static_cast<size_t>(n_vocab_local_), stream_, &terr)) {
                return {model::Status::Error, terr};
            }
        }
        if (fast_greedy) {
            launch_argmax_f32(full_slice, slice_picks, T, n_vocab, stream_, d_argmax_val_, d_argmax_idx_);
        } else {
            const int* d_hist = nullptr;
            if (r.history != nullptr && r.history_len > 0) {
                const size_t need = static_cast<size_t>(T) * static_cast<size_t>(r.history_len);
                if (need > d_history_cap_) {
                    free_dev(d_history_);
                    if (!alloc_dev(d_history_, need)) return cuda_err("allocate sampler history");
                    d_history_cap_ = need;
                }
                cudaMemcpyAsync(d_history_, r.history, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                d_hist = d_history_;
            }
            kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
            if (has_bias && sp.logit_bias == nullptr) sp.logit_bias = target_owner->d_logit_bias_;
            kernels::sample_tokens(full_slice, T, n_vocab, d_hist, r.history_len, sp, slice_picks, stream_);
        }
        if (r.logits != nullptr) {
            cudaMemcpyAsync(r.logits, full_slice + static_cast<size_t>(T - 1) * n_vocab,
                            static_cast<size_t>(n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        }
    } else {
        if (fast_greedy && r.logits == nullptr && last_logits_screened_) {
            // d_picks_ already holds exact 2-stage screened argmax from the trunk CUDA Graph!
        } else if (fast_greedy) {
            launch_argmax_f32(slice_logits, slice_picks, T, n_vocab, stream_, d_argmax_val_, d_argmax_idx_);
        } else {
            const int* d_hist = nullptr;
            if (r.history != nullptr && r.history_len > 0) {
                const size_t need = static_cast<size_t>(T) * static_cast<size_t>(r.history_len);
                if (need > d_history_cap_) {
                    free_dev(d_history_);
                    if (!alloc_dev(d_history_, need)) return cuda_err("allocate sampler history");
                    d_history_cap_ = need;
                }
                cudaMemcpyAsync(d_history_, r.history, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                d_hist = d_history_;
            }
            kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
            if (has_bias && sp.logit_bias == nullptr) sp.logit_bias = target_owner->d_logit_bias_;
            kernels::sample_tokens(slice_logits, T, n_vocab, d_hist, r.history_len, sp, slice_picks, stream_);
        }
        if (r.logits != nullptr) {
            cudaMemcpyAsync(r.logits, slice_logits + static_cast<size_t>(T - 1) * n_vocab,
                            static_cast<size_t>(n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        }
    }

    cudaMemcpyAsync(h_picks_ + row_offset, slice_picks, static_cast<size_t>(T) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("sample_slice sync");

    if (r.row_tokens != nullptr) {
        for (int t = 0; t < T; ++t) r.row_tokens[t] = h_picks_[row_offset + t];
    }
    if (r.next_token != nullptr) {
        *r.next_token = h_picks_[row_offset + T - 1];
    }
    if (T == 1 && target_owner != nullptr) {
        return commit_window_on(target_owner, 1);
    }
    return {};
}

model::Result NemoChonkForward::sample_batch(NemoChonkForward* const* owners, const model::DecodeRequest* reqs, int n) {
    const int n_vocab = model_.geo().n_vocab;
    const bool tp_on = (tp_ != nullptr && tp_->enabled());

    int total_T = 0;
    bool all_fast_greedy = true;
    for (int i = 0; i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        const int T = r.n_tokens;
        if (T <= 0) continue;
        NemoChonkForward* own = owners[i];
        if (own != nullptr) {
            own->last_sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
            own->last_sampling_.logit_bias = nullptr;
            if (r.history != nullptr && r.history_len > 0) {
                const size_t need = static_cast<size_t>(T) * static_cast<size_t>(r.history_len);
                own->last_history_.assign(r.history, r.history + need);
                own->last_history_len_ = r.history_len;
            } else {
                own->last_history_.clear();
                own->last_history_len_ = 0;
            }
        }
        const bool has_bias = (own != nullptr && own->logit_bias_on_ && own->d_logit_bias_ != nullptr);
        const bool greedy = (r.sampling == nullptr || r.sampling->greedy || r.sampling->temperature <= 0.0f);
        const bool fg = greedy && !has_bias && r.logits == nullptr &&
                        (r.sampling == nullptr || (r.sampling->logit_bias == nullptr && r.sampling->penalty_last_n <= 0));
        if (!fg) all_fast_greedy = false;
        total_T += T;
    }
    if (total_T <= 0) return {};

    const int batch_rows = (last_batch_total_rows_ > total_T && last_batch_total_rows_ <= kMaxWindowTokens)
                               ? last_batch_total_rows_
                               : total_T;
    if (tp_on && all_fast_greedy) {
        // Batched vocab-sharded greedy argmax: SINGLE 8-byte*total_T AllReduce across all slots!
        launch_argmax_val_idx_f32(d_logits_, d_local_val_, d_local_idx_, batch_rows, n_vocab_local_, vocab_offset_, stream_);
        std::string terr;
        if (!tp_->allreduce_argmax_f32(d_local_val_, d_local_idx_, batch_rows, stream_, &terr)) {
            return {model::Status::Error, terr};
        }
        cudaMemcpyAsync(d_picks_, d_local_idx_, static_cast<size_t>(batch_rows) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_);
    } else if (!tp_on && all_fast_greedy) {
        if (!last_logits_screened_) {
            launch_argmax_f32(d_logits_, d_picks_, batch_rows, n_vocab, stream_, d_argmax_val_, d_argmax_idx_);
        }
    } else {
        if (tp_on && !d_logits_full_ &&
            !alloc_dev(d_logits_full_, static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(n_vocab))) {
            return cuda_err("allocate TP full logits scratch");
        }
        int running_off = 0;
        for (int i = 0; i < n; ++i) {
            const model::DecodeRequest& r = reqs[i];
            const int T = r.n_tokens;
            if (T <= 0) continue;
            NemoChonkForward* own = owners[i];
            const int row_off = (own != nullptr && own->last_window_logit_off_ >= 0) ? own->last_window_logit_off_ : running_off;
            const float* slice_logits = nullptr;
            if (tp_on) {
                float* full_slice = d_logits_full_ + static_cast<size_t>(row_off) * n_vocab;
                std::string terr;
                for (int t = 0; t < T; ++t) {
                    if (!tp_->allgather_f32(d_logits_ + static_cast<size_t>(row_off + t) * n_vocab_local_,
                                            full_slice + static_cast<size_t>(t) * n_vocab,
                                            static_cast<size_t>(n_vocab_local_), stream_, &terr)) {
                        return {model::Status::Error, terr};
                    }
                }
                slice_logits = full_slice;
            } else {
                slice_logits = d_logits_ + static_cast<size_t>(row_off) * n_vocab;
            }
            int32_t* slice_picks = d_picks_ + row_off;
            const bool has_bias = (own != nullptr && own->logit_bias_on_ && own->d_logit_bias_ != nullptr);
            const bool greedy = (r.sampling == nullptr || r.sampling->greedy || r.sampling->temperature <= 0.0f);

            if (greedy && !has_bias && (r.sampling == nullptr || (r.sampling->logit_bias == nullptr && r.sampling->penalty_last_n <= 0))) {
                launch_argmax_f32(slice_logits, slice_picks, T, n_vocab, stream_, d_argmax_val_, d_argmax_idx_);
            } else {
                const int* d_hist = nullptr;
                if (r.history != nullptr && r.history_len > 0) {
                    const size_t need = static_cast<size_t>(T) * static_cast<size_t>(r.history_len);
                    if (need > d_history_cap_) {
                        free_dev(d_history_);
                        if (!alloc_dev(d_history_, need)) return cuda_err("allocate sampler history");
                        d_history_cap_ = need;
                    }
                    cudaMemcpyAsync(d_history_, r.history, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                    d_hist = d_history_;
                }
                kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
                if (has_bias && sp.logit_bias == nullptr) sp.logit_bias = own->d_logit_bias_;
                kernels::sample_tokens(slice_logits, T, n_vocab, d_hist, r.history_len, sp, slice_picks, stream_);
            }
            if (r.logits != nullptr) {
                cudaMemcpyAsync(r.logits, slice_logits + static_cast<size_t>(T - 1) * n_vocab,
                                static_cast<size_t>(n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
            }
            running_off += T;
        }
    }
    cudaMemcpyAsync(h_picks_, d_picks_, static_cast<size_t>(batch_rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("sample_batch sync");

    int running_off = 0;
    for (int i = 0; i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        const int T = r.n_tokens;
        if (T <= 0) continue;
        NemoChonkForward* own = owners[i];
        const int row_off = (own != nullptr && own->last_window_logit_off_ >= 0) ? own->last_window_logit_off_ : running_off;
        if (r.row_tokens != nullptr) {
            for (int t = 0; t < T; ++t) r.row_tokens[t] = h_picks_[row_off + t];
        }
        if (r.next_token != nullptr) {
            *r.next_token = h_picks_[row_off + T - 1];
        }
        if (T == 1 && owners[i] != nullptr) {
            if (auto res = commit_window_on(owners[i], 1); !res.ok()) return res;
        }
        running_off += T;
    }
    return {};
}

model::Result NemoChonkForward::commit_window_on(NemoChonkForward* target, int kept) {
    if (!target || target->last_window_n_ <= 0) return {};
    const int k = std::clamp(kept, 1, target->last_window_n_);
    const int accept_idx = k - 1;
    const int D = model_.geo().n_embd;

    if (target->last_window_used_ring_) {
        target->gdp_active_slot_ = (target->gdp_active_slot_ + k) % (kGdpRollbackSlots + 1);
        cudaMemcpyAsync(target->d_gdp_active_slot_, &target->gdp_active_slot_, sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        target->last_window_used_ring_ = false;
    } else if (target->last_window_has_snaps_ && k < target->last_window_n_) {
        if (target->d_ssm_snaps_ != nullptr && ((gdp_ssm_elems_ & 3u) == 0u) && ((gdp_conv_elems_ & 3u) == 0u)) {
            launch_gdp_rollback_all(
                target->d_ssm_snaps_, target->d_ssm_states_,
                target->d_conv_snaps_, target->d_conv_states_,
                n_gdp_, accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
        } else {
            for (int gi = 0; gi < n_gdp_; ++gi) {
                launch_gdp_rollback(
                    target->ssm_snap_[static_cast<size_t>(gi)], target->ssm_state_[static_cast<size_t>(gi)],
                    target->conv_snap_[static_cast<size_t>(gi)], target->conv_state_[static_cast<size_t>(gi)],
                    accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
            }
        }
    }

    if (model_.geo().has_mtp && model_.config().mtp_depth > 0) {
        const bool prev_already_cached =
            target->last_draft_valid_ &&
            target->last_draft_pos_ == (target->last_window_pos_ - 1) &&
            !target->last_window_tokens_.empty() &&
            target->last_window_tokens_[0] == target->last_draft_token_;
        const bool need_prev = target->has_prev_h_ && target->last_window_pos_ > 0 && !prev_already_cached;
        if (need_prev && k > 1) {
            // Merge both MTP KV updates (prev token + k-1 window tokens) into ONE weight pass!
            cudaMemcpyAsync(mtp_res_, target->last_trunk_h_,
                            static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(mtp_res_ + D, target->window_final_h_,
                            static_cast<size_t>(k - 1) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            if (auto r = advance_mtp_kv_target(target, target->last_window_tokens_.data(), mtp_res_, k,
                                               target->last_window_pos_ - 1); !r.ok()) return r;
        } else if (need_prev) {
            if (auto r = advance_mtp_kv_target(target, target->last_window_tokens_.data(), target->last_trunk_h_, 1,
                                               target->last_window_pos_ - 1); !r.ok()) return r;
        } else if (k > 1) {
            if (auto r = advance_mtp_kv_target(target, target->last_window_tokens_.data() + 1, target->window_final_h_,
                                               k - 1, target->last_window_pos_); !r.ok()) return r;
        } else if (prev_already_cached) {
            target->mtp_kv_pos_ = target->last_window_pos_;
        }
        cudaMemcpyAsync(target->last_trunk_h_, target->window_final_h_ + static_cast<size_t>(accept_idx) * D,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        target->has_prev_h_ = true;
        target->last_draft_valid_ = false;
    }
    target->committed_pos_ = target->last_window_pos_ + k;
    target->last_window_n_ = 0;
    return {};
}

model::Result NemoChonkForward::commit_window_batch(NemoChonkForward* const* targets, const int* kept, int n) {
    if (n <= 0) return {};
    if (n == 1) return commit_window_on(targets[0], kept[0]);

    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const bool has_mtp = (g.has_mtp && model_.config().mtp_depth > 0);
    const DevTensor* emb = has_mtp ? model_.tensor("token_embd.weight") : nullptr;
    const DevTensor* ne = has_mtp ? model_.tensor("mtp.norm_e.weight") : nullptr;
    const DevTensor* nh = has_mtp ? model_.tensor("mtp.norm_h.weight") : nullptr;
    const DevTensor* lin = has_mtp ? model_.tensor("mtp.linear.weight") : nullptr;
    const DevTensor* an = has_mtp ? model_.tensor("mtp.0.attn_norm.weight") : nullptr;
    const bool do_mtp = has_mtp && emb && ne && nh && lin && an;

    std::vector<BatchSlice> mtp_slices;
    mtp_slices.reserve(static_cast<size_t>(n));
    int total_mtp = 0;

    for (int i = 0; i < n; ++i) {
        NemoChonkForward* target = targets[i];
        if (!target || target->last_window_n_ <= 0) continue;
        const int k = std::clamp(kept[i], 1, target->last_window_n_);
        const int accept_idx = k - 1;

        if (target->last_window_used_ring_) {
            target->gdp_active_slot_ = (target->gdp_active_slot_ + k) % (kGdpRollbackSlots + 1);
            cudaMemcpyAsync(target->d_gdp_active_slot_, &target->gdp_active_slot_, sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
            target->last_window_used_ring_ = false;
        } else if (target->last_window_has_snaps_ && k < target->last_window_n_) {
            if (target->d_ssm_snaps_ != nullptr && ((gdp_ssm_elems_ & 3u) == 0u) && ((gdp_conv_elems_ & 3u) == 0u)) {
                launch_gdp_rollback_all(
                    target->d_ssm_snaps_, target->d_ssm_states_,
                    target->d_conv_snaps_, target->d_conv_states_,
                    n_gdp_, accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
            } else {
                for (int gi = 0; gi < n_gdp_; ++gi) {
                    launch_gdp_rollback(
                        target->ssm_snap_[static_cast<size_t>(gi)], target->ssm_state_[static_cast<size_t>(gi)],
                        target->conv_snap_[static_cast<size_t>(gi)], target->conv_state_[static_cast<size_t>(gi)],
                        accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
                }
            }
        }

        if (do_mtp) {
            const bool prev_already_cached =
                target->last_draft_valid_ &&
                target->last_draft_pos_ == (target->last_window_pos_ - 1) &&
                !target->last_window_tokens_.empty() &&
                target->last_window_tokens_[0] == target->last_draft_token_;
            const bool need_prev = target->has_prev_h_ && target->last_window_pos_ > 0 && !prev_already_cached;
            int cnt = 0;
            int64_t start_pos = 0;
            const int32_t* tok_src = nullptr;
            if (need_prev && k > 1) {
                cnt = k;
                start_pos = target->last_window_pos_ - 1;
                tok_src = target->last_window_tokens_.data();
                cudaMemcpyAsync(mtp_res_ + static_cast<size_t>(total_mtp) * D, target->last_trunk_h_,
                                static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(mtp_res_ + static_cast<size_t>(total_mtp + 1) * D, target->window_final_h_,
                                static_cast<size_t>(k - 1) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            } else if (need_prev) {
                cnt = 1;
                start_pos = target->last_window_pos_ - 1;
                tok_src = target->last_window_tokens_.data();
                cudaMemcpyAsync(mtp_res_ + static_cast<size_t>(total_mtp) * D, target->last_trunk_h_,
                                static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            } else if (k > 1) {
                cnt = k - 1;
                start_pos = target->last_window_pos_;
                tok_src = target->last_window_tokens_.data() + 1;
                cudaMemcpyAsync(mtp_res_ + static_cast<size_t>(total_mtp) * D, target->window_final_h_,
                                static_cast<size_t>(k - 1) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            } else if (prev_already_cached) {
                target->mtp_kv_pos_ = target->last_window_pos_;
            }
            if (cnt > 0 && total_mtp + cnt <= kMaxWindowTokens) {
                std::memcpy(h_tokens_ + total_mtp, tok_src, static_cast<size_t>(cnt) * sizeof(int32_t));
                mtp_slices.push_back({target, tok_src, cnt, start_pos, false});
                total_mtp += cnt;
                target->mtp_kv_pos_ = start_pos + cnt;
            }
            cudaMemcpyAsync(target->last_trunk_h_, target->window_final_h_ + static_cast<size_t>(accept_idx) * D,
                            static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            target->has_prev_h_ = true;
            target->last_draft_valid_ = false;
        }
        target->committed_pos_ = target->last_window_pos_ + k;
        target->last_window_n_ = 0;
    }

    if (do_mtp && total_mtp > 0) {
        cudaMemcpyAsync(d_tokens_, h_tokens_, static_cast<size_t>(total_mtp) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        launch_mtp_megatron_concat_norm(
            d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr), mtp_res_,
            static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
            mtp_eh_, total_mtp, D, g.norm_eps, stream_);
        if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, total_mtp, D, 2 * D); !r.ok()) return r;
        launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_, total_mtp, D, g.norm_eps, stream_);
        if (auto r = run_dsa_layer_batch("mtp.0.", 0, /*is_mtp=*/true, mtp_slices, h_mixer_, nullptr, total_mtp); !r.ok()) {
            return r;
        }
    }
    return {};
}

model::Result NemoChonkForward::set_logit_bias(const float* bias) {
    logit_bias_on_ = (bias != nullptr);
    if (!logit_bias_on_) return {};
    const size_t n_vocab = static_cast<size_t>(model_.geo().n_vocab);
    if (!d_logit_bias_ && !alloc_dev(d_logit_bias_, n_vocab)) {
        return cuda_err("allocate logit bias");
    }
    if (cudaMemcpyAsync(d_logit_bias_, bias, n_vocab * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        return cuda_err("upload logit bias");
    }
    return {};
}

model::Result NemoChonkForward::copy_logits(int row, float* out) const {
    if (!initialized_ || !out) return {model::Status::Error, "nemochonk: invalid copy_logits call"};
    if (last_logit_rows_ <= 0 || row < 0 || row >= last_logit_rows_) {
        return {model::Status::Refused, "nemochonk: logit row out of range"};
    }
    const size_t n_vocab = static_cast<size_t>(model_.geo().n_vocab);
    const NemoChonkForward* exec = (last_exec_fwd_ != nullptr) ? last_exec_fwd_ : this;
    const int global_row = (last_exec_fwd_ != nullptr && last_exec_fwd_ != this)
                               ? (last_window_logit_off_ + row)
                               : row;
    if (global_row < 0 || global_row >= kMaxWindowTokens) {
        return {model::Status::Refused, "nemochonk: logit row out of range"};
    }
    const float* src = exec->d_logits_ + static_cast<size_t>(global_row) * static_cast<size_t>(exec->n_vocab_local_);
    const uint64_t row_bit = (global_row < 64) ? (1ull << static_cast<unsigned>(global_row)) : 0ull;
    if (exec->last_logits_screened_ && (row_bit == 0ull || (exec->screened_rows_materialized_ & row_bit) == 0ull)) {
        // Lazy exact full-vocab fallback when grammar redraw or logprobs/PPL requests logits after a screened greedy pass.
        const DevTensor* out_w = model_.tensor("output.weight");
        const int D = model_.geo().n_embd;
        auto* mut_exec = const_cast<NemoChonkForward*>(exec);
        float* dst_row = mut_exec->d_logits_ + static_cast<size_t>(global_row) * static_cast<size_t>(exec->n_vocab_local_);
        if (auto r = mut_exec->linear_bf16_to_f32(
                out_w, exec->h_final_ + static_cast<size_t>(global_row) * D, dst_row, 1, exec->n_vocab_local_, D);
            !r.ok()) {
            return r;
        }
        exec->screened_rows_materialized_ |= row_bit;
        src = dst_row;
    }
    if (tp_ && tp_->enabled()) {
        if (!d_logits_full_ && !alloc_dev(d_logits_full_, static_cast<size_t>(kMaxWindowTokens) * n_vocab)) {
            return cuda_err("allocate TP full logits scratch");
        }
        float* dst = d_logits_full_ + static_cast<size_t>(global_row) * n_vocab;
        std::string terr;
        if (!tp_->allgather_f32(src, dst, static_cast<size_t>(n_vocab_local_), exec->stream_, &terr)) {
            return {model::Status::Error, terr};
        }
        src = dst;
    }
    if (cudaMemcpyAsync(out, src, n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, exec->stream_) != cudaSuccess ||
        cudaStreamSynchronize(exec->stream_) != cudaSuccess) {
        return cuda_err("copy_logits");
    }
    return {};
}

model::Result NemoChonkForward::resample_row(int row, const float* bias, int32_t& token) {
    if (!initialized_ || !bias) return {model::Status::Error, "nemochonk: invalid resample_row call"};
    if (last_logit_rows_ <= 0) {
        return {model::Status::Error, "nemochonk: resample_row: no window has run"};
    }
    if (row < 0 || row >= last_logit_rows_) {
        return {model::Status::Error, "nemochonk: resample_row: row " + std::to_string(row) +
                                          " outside last window (" + std::to_string(last_logit_rows_) + " rows)"};
    }
    NemoChonkForward* exec = (last_exec_fwd_ != nullptr) ? last_exec_fwd_ : this;
    const int global_row = (last_exec_fwd_ != nullptr && last_exec_fwd_ != this)
                               ? (last_window_logit_off_ + row)
                               : row;
    if (global_row < 0 || global_row >= kMaxWindowTokens) {
        return {model::Status::Error, "nemochonk: resample_row: batch row out of range"};
    }
    const int n_vocab = model_.geo().n_vocab;
    const size_t vocab_bytes = static_cast<size_t>(n_vocab) * sizeof(float);
    const float* src = exec->d_logits_ + static_cast<size_t>(global_row) * static_cast<size_t>(exec->n_vocab_local_);
    const uint64_t row_bit = (global_row < 64) ? (1ull << static_cast<unsigned>(global_row)) : 0ull;
    if (exec->last_logits_screened_ && (row_bit == 0ull || (exec->screened_rows_materialized_ & row_bit) == 0ull)) {
        const DevTensor* out_w = model_.tensor("output.weight");
        const int D = model_.geo().n_embd;
        float* dst_row = exec->d_logits_ + static_cast<size_t>(global_row) * static_cast<size_t>(exec->n_vocab_local_);
        if (auto r = exec->linear_bf16_to_f32(
                out_w, exec->h_final_ + static_cast<size_t>(global_row) * D, dst_row, 1, exec->n_vocab_local_, D);
            !r.ok()) {
            return r;
        }
        exec->screened_rows_materialized_ |= row_bit;
        src = dst_row;
    }
    if (tp_ && tp_->enabled()) {
        if (!exec->d_logits_full_ &&
            !alloc_dev(exec->d_logits_full_, static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(n_vocab))) {
            return cuda_err("resample_row allocate TP full logits scratch");
        }
        float* dst = exec->d_logits_full_ + static_cast<size_t>(global_row) * static_cast<size_t>(n_vocab);
        std::string terr;
        if (!tp_->allgather_f32(src, dst, static_cast<size_t>(exec->n_vocab_local_), exec->stream_, &terr)) {
            return {model::Status::Error, terr};
        }
        src = dst;
    }
    if (!exec->d_mask_ && !alloc_dev(exec->d_mask_, static_cast<size_t>(n_vocab))) {
        return cuda_err("resample_row allocate grammar mask");
    }
    if (!exec->d_resample_pick_ && !alloc_dev(exec->d_resample_pick_, 1)) {
        return cuda_err("resample_row allocate pick buffer");
    }
    if (cudaMemcpyAsync(exec->d_mask_, bias, vocab_bytes, cudaMemcpyHostToDevice, exec->stream_) != cudaSuccess) {
        return cuda_err("resample_row upload grammar mask");
    }
    kernels::SamplerParams sp = last_sampling_;
    sp.logit_bias = exec->d_mask_;
    sp.counter = last_sampling_.counter + static_cast<uint64_t>(row) + (++resample_draws_) * 1024ull;
    const int* d_hist = nullptr;
    int hist_len = 0;
    if (sp.penalty_last_n > 0 && last_history_len_ > 0 &&
        last_history_.size() >= static_cast<size_t>(row + 1) * static_cast<size_t>(last_history_len_)) {
        const size_t need = static_cast<size_t>(last_history_len_);
        if (need > exec->d_history_cap_) {
            free_dev(exec->d_history_);
            if (!alloc_dev(exec->d_history_, need)) return cuda_err("resample_row allocate history");
            exec->d_history_cap_ = need;
        }
        const int32_t* h_row = last_history_.data() + static_cast<size_t>(row) * need;
        if (cudaMemcpyAsync(exec->d_history_, h_row, need * sizeof(int32_t), cudaMemcpyHostToDevice, exec->stream_) !=
            cudaSuccess) {
            return cuda_err("resample_row upload history");
        }
        d_hist = exec->d_history_;
        hist_len = last_history_len_;
    } else {
        sp.penalty_last_n = 0;
    }
    kernels::sample_tokens(src, 1, n_vocab, d_hist, hist_len, sp, exec->d_resample_pick_, exec->stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&got, exec->d_resample_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, exec->stream_) !=
            cudaSuccess ||
        cudaStreamSynchronize(exec->stream_) != cudaSuccess) {
        return cuda_err("resample_row masked draw");
    }
    token = got;
    return {};
}

model::Result NemoChonkForward::emit_draft_batch_step(const std::vector<BatchSlice>& bs, int B, int step,
                                                      int seq_bucket) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const DevTensor* emb = model_.tensor("token_embd.weight");
    const DevTensor* ne = model_.tensor("mtp.norm_e.weight");
    const DevTensor* nh = model_.tensor("mtp.norm_h.weight");
    const DevTensor* lin = model_.tensor("mtp.linear.weight");
    const DevTensor* fn = model_.tensor("mtp.norm.weight");
    const DevTensor* an = model_.tensor("mtp.0.attn_norm.weight");
    const DevTensor* ffn_n = model_.tensor("mtp.0.ffn_norm.weight");
    const DevTensor* sc_n = model_.tensor("mtp.0.sc_norm.weight");
    const DevTensor* out_w = model_.tensor("output.weight");
    if (!emb || !ne || !nh || !lin || !fn || !an || !ffn_n || !sc_n || !out_w) {
        return {model::Status::Error, "nemochonk: incomplete MTP tensors"};
    }

    const bool use_q80_screen =
        (model_.config().draft_lm_head == DraftLmHeadMode::Q80Screen &&
         model_.draft_head_screen() != nullptr && model_.draft_head_q80() != nullptr);
    const bool mtp_overlap = model_.config().shortcut_moe_overlap &&
                             (model_.draft_tier() != nullptr || d_mtp_expert_table_ != nullptr);

    if (model_.draft_tier() && d_mtp_expert_table_ == nullptr) model_.draft_tier()->begin_token(B);

    const int32_t* step_in_ids = d_draft_ids_ + step * B;
    int32_t* step_out_ids = d_draft_ids_ + (step + 1) * B;
    float* step_out_conf = d_draft_conf_ + step * B;
    const int32_t* step_slots = d_mtp_slots_ + step * B;
    const int32_t* step_lens = d_mtp_lens_ + step * B;

    launch_mtp_megatron_concat_norm(
        step_in_ids, static_cast<const __nv_bfloat16*>(emb->ptr), mtp_h_cur_,
        static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
        mtp_eh_, B, D, g.norm_eps, stream_);
    if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, B, D, 2 * D); !r.ok()) return r;

    launch_dual_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_,
                             static_cast<const float*>(sc_n->ptr), h_sc_, B, D, g.norm_eps, stream_);

    MoeDispatch md;
    if (mtp_overlap) {
        if (auto r = start_moe_routed("mtp.0.", 0, model_.draft_tier(), d_mtp_expert_table_, h_sc_, B, md); !r.ok()) return r;
    }

    if (auto r = run_dsa_layer_batch("mtp.0.", 0, /*is_mtp=*/true, bs, h_mixer_, u_mixer_, B,
                                     seq_bucket, step_slots, step_lens); !r.ok()) {
        return r;
    }

    launch_bf16_add_rmsnorm(mtp_x0_, u_mixer_, mtp_res_, static_cast<const float*>(ffn_n->ptr), h_ffn_,
                            B, D, g.norm_eps, stream_);
    if (md.launched) {
        if (auto r = finish_moe_routed("mtp.0.", h_ffn_, u_routed_, u_shared_, B, md); !r.ok()) return r;
    } else if (model_.draft_tier() != nullptr || d_mtp_expert_table_ != nullptr) {
        if (auto r = run_moe_chunked("mtp.0.", 0, model_.draft_tier(), d_mtp_expert_table_,
                                     h_sc_, h_ffn_, u_routed_, u_shared_, B); !r.ok()) return r;
    }

    launch_bf16_add3_rmsnorm(mtp_res_, u_routed_, u_shared_, mtp_h_cur_,
                             static_cast<const float*>(fn->ptr), mtp_h_norm_,
                             use_q80_screen ? mtp_h_f32_ : nullptr, B, D, g.norm_eps, stream_);

    const bool tp_on = (tp_ != nullptr && tp_->enabled());
    if (use_q80_screen) {
        kernels::native_quantize_q8_1(mtp_h_f32_, mtp_act_q8_1_, D, B, stream_);
        if (tp_on) {
            kernels::q80_screen_top1_batch(
                model_.draft_head_screen(), model_.draft_head_q80(), mtp_act_q8_1_,
                D, n_vocab_local_, B, screen_scratch_, d_local_idx_, stream_,
                d_local_val_, d_local_z_);
            std::string terr;
            if (!tp_->allreduce_argmax_softmax_f32(d_local_val_, d_local_idx_, d_local_z_, vocab_offset_,
                                                   /*z_is_prob=*/true, step_out_ids, step_out_conf, B, stream_, &terr)) {
                return {model::Status::Error, terr};
            }
        } else {
            const int draft_v = (model_.draft_head_vocab() > 0) ? model_.draft_head_vocab() : g.n_vocab;
            kernels::q80_screen_top1_batch(
                model_.draft_head_screen(), model_.draft_head_q80(), mtp_act_q8_1_,
                D, draft_v, B, screen_scratch_, step_out_ids, stream_,
                d_draft_logit_, step_out_conf);
        }
    } else {
        if (auto r = linear_bf16_to_f32(out_w, mtp_h_norm_, d_logits_, B, n_vocab_local_, D); !r.ok()) return r;
        if (tp_on) {
            launch_argmax_softmax_partial_f32(d_logits_, d_local_val_, d_local_idx_, d_local_z_, B, n_vocab_local_, stream_);
            std::string terr;
            if (!tp_->allreduce_argmax_softmax_f32(d_local_val_, d_local_idx_, d_local_z_, vocab_offset_,
                                                   /*z_is_prob=*/false, step_out_ids, step_out_conf, B, stream_, &terr)) {
                return {model::Status::Error, terr};
            }
        } else {
            launch_argmax_softmax_f32(d_logits_, step_out_ids, step_out_conf, B, g.n_vocab, stream_);
        }
    }
    return {};
}

model::Result NemoChonkForward::emit_draft_batch_kernels(NemoChonkForward* const* peers, int B, int max_d,
                                                         int seq_bucket) {
    const int D = model_.geo().n_embd;
    for (int i = 0; i < B; ++i) {
        cudaMemcpyAsync(mtp_h_cur_ + static_cast<size_t>(i) * D, peers[i]->last_trunk_h_,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
    }
    std::vector<BatchSlice> bs(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) bs[static_cast<size_t>(i)] = {peers[i], nullptr, 1, 0, false};
    for (int step = 0; step < max_d; ++step) {
        if (auto r = emit_draft_batch_step(bs, B, step, seq_bucket); !r.ok()) return r;
    }
    return {};
}

bool NemoChonkForward::capture_cond_draft_graph(NemoChonkForward* const* peers, int B, int max_d, int seq_bucket,
                                                cudaGraphExec_t& out_exec) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    out_exec = nullptr;
    if (B <= 0 || B > kMaxBatchSlots || max_d < 2 || max_d > 4) return false;
    const int D = model_.geo().n_embd;
    std::vector<BatchSlice> bs(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) bs[static_cast<size_t>(i)] = {peers[i], nullptr, 1, 0, false};

    cudaGraph_t top = nullptr;
    cudaGraphConditionalHandle h[4] = {};
    unsigned long long hv[4] = {};
    bool ok = (cudaGraphCreate(&top, 0) == cudaSuccess);
    for (int j = 1; ok && j < max_d; ++j) {
        ok = (cudaGraphConditionalHandleCreate(&h[j], top, 0, cudaGraphCondAssignDefault) == cudaSuccess);
        hv[j] = static_cast<unsigned long long>(h[j]);
    }
    float p0_thr = 0.0f, pcum_thr = 0.0f, drop0_thr = 0.0f;
    mtp_confidence_gates(compact_gpu_, B, p0_thr, pcum_thr, drop0_thr);

    // Step 0 runs unconditionally, then gates step 1 on per-slot p0 >= p0_thr.
    cudaGraphNode_t prev = nullptr;
    if (ok) ok = (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    if (ok) {
        for (int i = 0; i < B; ++i) {
            cudaMemcpyAsync(mtp_h_cur_ + static_cast<size_t>(i) * D, peers[i]->last_trunk_h_,
                            static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        }
        model::Result r = emit_draft_batch_step(bs, B, 0, seq_bucket);
        bool cond_ok = r.ok() && launch_mtp_draft_cond(d_draft_conf_, d_mtp_slots_, B, 0, max_d, p0_thr, hv[1], stream_, drop0_thr);
        cudaGraph_t g0 = nullptr;
        const bool ended = (cudaStreamEndCapture(stream_, &g0) == cudaSuccess);
        ok = cond_ok && ended && g0 != nullptr &&
             (cudaGraphAddChildGraphNode(&prev, top, nullptr, 0, g0) == cudaSuccess);
        if (g0) cudaGraphDestroy(g0);
    }
    // Conditional IF nodes for steps 1..max_d-1 (gates step j+1 on cumulative p0*...*pj >= pcum_thr).
    for (int j = 1; ok && j < max_d; ++j) {
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h[j];
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        ok = (cudaGraphAddNode(&node, top, &prev, nullptr, 1, &np) == cudaSuccess);
        if (!ok) break;
        cudaGraph_t body = np.conditional.phGraph_out[0];
        ok = (cudaStreamBeginCaptureToGraph(stream_, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) ==
              cudaSuccess);
        if (!ok) break;
        model::Result r = emit_draft_batch_step(bs, B, j, seq_bucket);
        bool cond_ok = r.ok();
        if (cond_ok && j + 1 < max_d) {
            cond_ok = launch_mtp_draft_cond(d_draft_conf_, d_mtp_slots_, B, j, max_d, pcum_thr, hv[j + 1], stream_);
        }
        cudaGraph_t captured = nullptr;
        ok = (cudaStreamEndCapture(stream_, &captured) == cudaSuccess) && cond_ok;
        prev = node;
    }
    if (ok) ok = (cudaGraphInstantiateWithFlags(&out_exec, top, 0) == cudaSuccess && out_exec != nullptr);
    if (top) cudaGraphDestroy(top);
    if (!ok) {
        cudaGetLastError();
        if (out_exec) {
            cudaGraphExecDestroy(out_exec);
            out_exec = nullptr;
        }
        return false;
    }
    return true;
#else
    (void) peers; (void) B; (void) max_d; (void) seq_bucket; out_exec = nullptr;
    return false;
#endif
}

model::Result NemoChonkForward::draft_batch(NemoChonkForward* const* peers, const int32_t* anchors,
                                            const int64_t* pos, const int* max_n, int count,
                                            std::vector<int32_t>* out_ids, std::vector<float>* out_conf) {
    for (int i = 0; i < count; ++i) {
        out_ids[i].clear();
        out_conf[i].clear();
    }
    const Geometry& g = model_.geo();
    if (!g.has_mtp || model_.config().mtp_depth <= 0 || count <= 0) return {};

    double hit_rate = 1.0;
    if (model_.tier()) {
        const int64_t total_l = model_.tier()->lookups() + resident_lookups_;
        const int64_t total_h = model_.tier()->hits() + resident_lookups_;
        if (total_l > 0) hit_rate = static_cast<double>(total_h) / static_cast<double>(total_l);
    }
    const int policy_depth = adaptive_mtp_depth(model_.config().mtp_depth, hit_rate, model_.config().mtp_adaptive);
    if (policy_depth <= 0) return {};

    // Process up to kMaxBatchSlots (8) slots per batched MTP pass.
    for (int base = 0; base < count; base += kMaxBatchSlots) {
        const int B = std::min(kMaxBatchSlots, count - base);
        NemoChonkForward* sub_peers[kMaxBatchSlots] = {};
        int eff_d[kMaxBatchSlots] = {};
        int max_d = 0;
        int max_seq_end = 1;

        for (int i = 0; i < B; ++i) {
            NemoChonkForward* p = peers[base + i];
            sub_peers[i] = p;
            if (!p) continue;
            if (p->last_window_n_ > 0) {
                const int auto_kept = static_cast<int>(pos[base + i] - p->last_window_pos_);
                if (auto_kept >= 1 && auto_kept <= p->last_window_n_) {
                    if (auto r = commit_window_on(p, auto_kept); !r.ok()) return r;
                }
            }
            if (!p->has_prev_h_ || max_n[base + i] <= 0) continue;
            const int64_t mtp_pos0 = (pos[base + i] > 0) ? (pos[base + i] - 1) : 0;
            const int batch_cap_d = mtp_batch_depth_cap(compact_gpu_, B);
            int d = std::min({max_n[base + i], policy_depth, batch_cap_d, 4});
            if (mtp_pos0 + d > max_context_) d = static_cast<int>(std::max<int64_t>(0, max_context_ - mtp_pos0));
            eff_d[i] = d;
            if (d > max_d) max_d = d;
            if (d > 0) {
                max_seq_end = std::max(max_seq_end, static_cast<int>(mtp_pos0 + d));
            }
        }
        if (max_d <= 0) continue;

        // Stage initial anchors + all step slots/lens on GPU ONCE before the CUDA-graphed draft loop!
        for (int i = 0; i < B; ++i) {
            h_draft_ids_[i] = anchors[base + i];
            const int64_t mtp_pos0 = (pos[base + i] > 0) ? (pos[base + i] - 1) : 0;
            for (int step = 0; step < max_d; ++step) {
                if (step < eff_d[i]) {
                    h_mtp_slots_[step * B + i] = static_cast<int32_t>(mtp_pos0 + step);
                    h_mtp_lens_[step * B + i] = static_cast<int32_t>(mtp_pos0 + step + 1);
                } else {
                    h_mtp_slots_[step * B + i] = -1;
                    h_mtp_lens_[step * B + i] = 1;
                }
            }
        }
        cudaMemcpyAsync(d_draft_ids_, h_draft_ids_, static_cast<size_t>(B) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_slots_, h_mtp_slots_, static_cast<size_t>(max_d * B) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_lens_, h_mtp_lens_, static_cast<size_t>(max_d * B) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);

        const int seq_bucket = std::min<int>(static_cast<int>(max_context_), ((max_seq_end + 4095) / 4096) * 4096);
        const bool can_graph = (d_mtp_expert_table_ != nullptr && (!tp_ || tp_->supports_cuda_graph()));

        if (can_graph) {
            uint64_t gkey = 14695981039346656037ull;
            auto mix = [&](uint64_t v) { gkey ^= v; gkey *= 1099511628211ull; };
            mix(static_cast<uint64_t>(B));
            mix(static_cast<uint64_t>(max_d));
            mix(static_cast<uint64_t>(seq_bucket));
            mix(static_cast<uint64_t>(model_.config().draft_lm_head == DraftLmHeadMode::Q80Screen ? 1 : 0));
            for (int i = 0; i < B; ++i) mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sub_peers[i])));

            auto git = draft_graphs_.find(gkey);
            if (git != draft_graphs_.end() && git->second != nullptr) {
                if (cudaGraphLaunch(git->second, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch draft");
            } else if (++draft_graph_seen_[gkey] >= 2) {
                cudaGraphExec_t cond_exec = nullptr;
                if (max_d >= 2 && capture_cond_draft_graph(sub_peers, B, max_d, seq_bucket, cond_exec)) {
                    draft_graphs_[gkey] = cond_exec;
                    if (cudaGraphLaunch(cond_exec, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch cond draft");
                } else if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    model::Result r = emit_draft_batch_kernels(sub_peers, B, max_d, seq_bucket);
                    cudaGraph_t graph = nullptr;
                    const cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
                    if (r.ok() && end_err == cudaSuccess && graph != nullptr) {
                        cudaGraphExec_t exec = nullptr;
                        if (cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr) {
                            draft_graphs_[gkey] = exec;
                            cudaGraphDestroy(graph);
                            if (cudaGraphLaunch(exec, stream_) != cudaSuccess) return cuda_err("cudaGraphLaunch draft first");
                        } else {
                            cudaGraphDestroy(graph);
                            if (auto r2 = emit_draft_batch_kernels(sub_peers, B, max_d, seq_bucket); !r2.ok()) return r2;
                        }
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        cudaGetLastError();
                        if (!r.ok()) return r;
                        if (auto r2 = emit_draft_batch_kernels(sub_peers, B, max_d, seq_bucket); !r2.ok()) return r2;
                    }
                } else {
                    if (auto r = emit_draft_batch_kernels(sub_peers, B, max_d, seq_bucket); !r.ok()) return r;
                }
            } else {
                if (auto r = emit_draft_batch_kernels(sub_peers, B, max_d, seq_bucket); !r.ok()) return r;
            }
        } else {
            if (auto r = emit_draft_batch_kernels(sub_peers, B, max_d, seq_bucket); !r.ok()) return r;
        }

        // Single D2H + sync for ALL steps & ALL slots (run host emit hook overlapped behind GPU draft!)
        cudaMemcpyAsync(h_draft_ids_, d_draft_ids_ + B, static_cast<size_t>(max_d * B) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(h_draft_conf_, d_draft_conf_, static_cast<size_t>(max_d * B) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_);
        if (count == 1 && draft_launch_hook_ != nullptr && *draft_launch_hook_) {
            (*draft_launch_hook_)();
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("MTP draft_batch sync");

        float b_p0_thr = 0.0f, b_pcum_thr = 0.0f, b_drop0_thr = 0.0f;
        mtp_confidence_gates(compact_gpu_, B, b_p0_thr, b_pcum_thr, b_drop0_thr);
        const bool filter_host = (B >= 2) || (b_drop0_thr > 0.0f);

        for (int i = 0; i < B; ++i) {
            if (sub_peers[i] != nullptr && eff_d[i] > 0 && pos[base + i] > 0) {
                sub_peers[i]->last_draft_valid_ = true;
                sub_peers[i]->last_draft_pos_ = pos[base + i] - 1;
                sub_peers[i]->last_draft_token_ = anchors[base + i];
            }
            out_ids[base + i].reserve(static_cast<size_t>(eff_d[i]));
            out_conf[base + i].reserve(static_cast<size_t>(eff_d[i]));
            float cum_p = 1.0f;
            float p0_val = 0.0f;
            for (int step = 0; step < eff_d[i]; ++step) {
                const float raw_p = h_draft_conf_[step * B + i];
                if (raw_p < 0.0f) break;  // Skipped by Blackwell conditional IF graph
                const float p = std::clamp(raw_p, 0.0f, 1.0f);
                const float prev_cum = cum_p;
                cum_p *= p;
                if (step == 0) p0_val = p;
                if (filter_host) {
                    if (step == 0 && b_drop0_thr > 0.0f && p < b_drop0_thr) break;
                    if (step == 1 && p0_val < b_p0_thr) break;
                    if (step >= 2 && prev_cum < b_pcum_thr) break;
                }
                out_ids[base + i].push_back(h_draft_ids_[step * B + i]);
                out_conf[base + i].push_back(p);
            }
        }
    }
    return {};
}

model::Result NemoChonkForward::draft(int32_t anchor, int64_t pos, int max_n,
                                      std::vector<int32_t>& out_ids, std::vector<float>& out_conf) {
    NemoChonkForward* self = this;
    return draft_batch(&self, &anchor, &pos, &max_n, 1, &out_ids, &out_conf);
}

bool NemoChonkForward::sync_lead_stream() const {
    if (last_exec_fwd_ == nullptr || last_exec_fwd_ == this) return true;
    return cudaStreamSynchronize(last_exec_fwd_->stream_) == cudaSuccess;
}

model::Result NemoChonkForward::fill_running_state(core::RunningState& s) const {
    // before sync_gdp_slot0's rollback on stream_, and the engine's copies there
    if (!sync_lead_stream()) return cuda_err("running state: batch stream sync");
    sync_gdp_slot0(const_cast<NemoChonkForward*>(this));
    s = core::RunningState{};
    s.stream = stream_;
    s.regions.reserve(static_cast<size_t>(n_gdp_) * 2 + 1);
    for (int gi = 0; gi < n_gdp_; ++gi) {
        s.regions.push_back({ssm_state_[static_cast<size_t>(gi)], gdp_ssm_elems_ * sizeof(float)});
        s.regions.push_back({conv_state_[static_cast<size_t>(gi)], gdp_conv_elems_ * sizeof(__nv_bfloat16)});
    }
    // MTP continuity (running_extra_bytes): whether last_trunk_h_ holds the last committed token's row, and the row
    s.head.assign(1, has_prev_h_ ? 1 : 0);
    if (last_trunk_h_ != nullptr) s.regions.push_back({last_trunk_h_, static_cast<size_t>(g_n_embd_) * sizeof(__nv_bfloat16)});
    return {};
}

// ---- conversation parking (see forward.hpp)
namespace {
constexpr int kParkFormat = 0x4E43;   // "NC": NemoChonk's own cell layout (indexer K in k, KV in v)
struct ParkLayer {
    uint8_t* k;
    size_t k_row;
    uint8_t* v;
    size_t v_row;
};
}  // namespace

static std::vector<ParkLayer> park_layers(const std::vector<uint8_t*>& idx, const std::vector<uint8_t*>& kv,
                                          uint8_t* mtp_idx, void* mtp_kv) {
    std::vector<ParkLayer> out;
    for (size_t d = 0; d < idx.size() && d < kv.size(); ++d) out.push_back({idx[d], kIdxKBytesPerTok, kv[d], kDsaKvBytesPerTok});
    if (mtp_idx != nullptr && mtp_kv != nullptr)
        out.push_back({mtp_idx, kIdxKBytesPerTok, static_cast<uint8_t*>(mtp_kv), kMtpKvElemsPerTok * sizeof(__nv_bfloat16)});
    return out;
}

size_t NemoChonkForward::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    // no more than the caches hold (save_cells refuses a position past them), so the sum cannot overflow.  Not SIZE_MAX:
    // the callers add the running state's bytes to it
    const size_t cells = static_cast<size_t>(std::min(positions, max_context_));
    size_t n = 0;
    for (const ParkLayer& l : park_layers(dsa_idx_k_cache_, dsa_kv_cache_, mtp_idx_k_cache_, mtp_kv_cache_bf16_))
        n += (l.k_row + l.v_row) * cells;
    return n;
}

bool NemoChonkForward::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, std::string& err) const {
    kv.clear();
    if (!initialized_) { err = "nemochonk: forward not initialized"; return false; }
    if (positions < 0 || positions > max_context_) { err = "nemochonk: positions past the context"; return false; }
    if (!sync_lead_stream() || cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "nemochonk: stream sync before saving cells failed";
        return false;
    }
    for (const ParkLayer& l : park_layers(dsa_idx_k_cache_, dsa_kv_cache_, mtp_idx_k_cache_, mtp_kv_cache_bf16_)) {
        core::ConversationKv c;
        c.format = kParkFormat;
        c.page_size = 1;
        c.cells = positions;
        c.heads = 1;
        c.head_dim = static_cast<int64_t>(l.v_row);
        c.k.resize_for_overwrite(static_cast<size_t>(positions) * l.k_row);
        c.v.resize_for_overwrite(static_cast<size_t>(positions) * l.v_row);
        const auto down = [&](uint8_t* dev, size_t row, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, dev, at, n, row, 0, true);
            });
        };
        if (!down(l.k, l.k_row, c.k) || !down(l.v, l.v_row, c.v)) {
            kv.clear();
            err = "nemochonk: reading a cache back failed";
            return false;
        }
        kv.push_back(std::move(c));
    }
    return true;
}

bool NemoChonkForward::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions, std::string& err) {
    if (!initialized_) { err = "nemochonk: forward not initialized"; return false; }
    if (positions < 0 || positions > max_context_) { err = "nemochonk: positions past the context"; return false; }
    const std::vector<ParkLayer> layers = park_layers(dsa_idx_k_cache_, dsa_kv_cache_, mtp_idx_k_cache_, mtp_kv_cache_bf16_);
    if (kv.size() != layers.size()) { err = "nemochonk: a parked conversation has other caches"; return false; }
    // every layer is checked before the first copy: a bad one leaves the caches as they are
    const auto holds = [](const core::ConversationBuffer& b, int64_t cells, size_t row) {   // exactly `cells` rows
        return b.size() % row == 0 && b.size() / row == static_cast<size_t>(cells);
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        const ParkLayer& l = layers[i];
        const core::ConversationKv& c = kv[i];
        if (c.format != kParkFormat || c.page_size != 1 || c.heads != 1 || c.head_dim != static_cast<int64_t>(l.v_row) ||
            c.cells < positions || !holds(c.k, c.cells, l.k_row) || !holds(c.v, c.cells, l.v_row) ||
            !c.k_scale.empty() || !c.v_scale.empty() || !c.pooled.empty()) {
            err = "nemochonk: a parked conversation has other caches";
            return false;
        }
    }
    if (!sync_lead_stream() || cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "nemochonk: stream sync before restoring cells failed";
        return false;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const ParkLayer& l = layers[i];
        const core::ConversationKv& c = kv[i];
        const size_t kb = static_cast<size_t>(positions) * l.k_row, vb = static_cast<size_t>(positions) * l.v_row;
        const auto up = [&](uint8_t* dev, size_t row, const core::ConversationBuffer& from, size_t bytes) {
            return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), dev, at, n, row, 0, false);
            });
        };
        if (!up(l.k, l.k_row, c.k, kb) || !up(l.v, l.v_row, c.v, vb)) { err = "nemochonk: writing a cache back failed"; return false; }
    }
    return true;
}

}  // namespace basalt::models::nemochonk
