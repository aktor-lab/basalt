// src/models/nemochonk/forward.hpp - End-to-end 40-block NemoChonk trunk + sequential MoE MTP depth-3 GPU forward engine.
//
// Supports single-session and multi-session batched decode (`run_trunk_batch`, reading all 7.89 GB active weights ONCE
// across up to 4 concurrent slots), zero-sync 100%-VRAM-resident MoE dispatch, 4-tier ExpertTier + shortcut_moe_pos1
// async CPU offload, 4-slot GDP rollback, and --prefix-cache GDP device regions.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/model/adapter.hpp"
#include "models/nemochonk/model.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::nemochonk {

inline constexpr int kPrefillChunk = 8192;
inline constexpr int kOffloadPrefillChunk = 64;
inline constexpr int kDsaPrefillSubChunk = 64;
inline constexpr int kGdpRollbackSlots = 8;

class NemoChonkForward {
public:
    struct BatchSlice {
        NemoChonkForward* owner = nullptr;
        const int32_t* tokens = nullptr;
        int n_tokens = 0;
        int64_t pos = 0;
        bool save_gdp_snapshots = false;
    };

    explicit NemoChonkForward(const NemoChonkModel& model);
    ~NemoChonkForward();

    NemoChonkForward(const NemoChonkForward&) = delete;
    NemoChonkForward& operator=(const NemoChonkForward&) = delete;

    model::Result init(int64_t max_context);
    void reset();
    void reset_on(NemoChonkForward* target);
    void sync_gdp_slot0(NemoChonkForward* target) const;

    /// Rebuild cached GPU expert pointer tables and invalidate trunk CUDA Graphs if model_.tier_epoch() changed.
    model::Result sync_expert_tables();

    /// Run 40-block trunk over one or more sessions' slices as a single batched weight pass.
    model::Result run_trunk_batch(const std::vector<BatchSlice>& slices, bool compute_logits,
                                  bool screen_greedy = false);

    /// Convenience single-session trunk forward.
    model::Result run_trunk(const int32_t* tokens, int n_tokens, int64_t pos,
                            bool compute_logits, bool save_gdp_snapshots,
                            bool screen_greedy = false);

    /// Prefill [n_rows, n_embd] FP32 image embeddings directly into wide_streams_ and advance MTP KV.
    model::Result run_trunk_embeddings(const float* rows, int n_rows, int64_t pos);

    /// Commit `kept` rows (`1..last_window_n_`) of `target`'s last decode window on `this->stream_`:
    /// rolls back all 32 GDP states to slot `kept-1`, updates MTP DSA KV cache in one merged call,
    /// and latches `target->last_trunk_h_` for `draft_begin`/`draft_batch`.
    model::Result commit_window_on(NemoChonkForward* target, int kept);

    /// Batched commit across `n` sessions: reads MTP linear + DSA KV projections ONCE across all sessions.
    model::Result commit_window_batch(NemoChonkForward* const* targets, const int* kept, int n);

    /// Convenience single-session commit on `this->stream_`.
    model::Result commit_window(int kept) { return commit_window_on(this, kept); }

    /// Sample or greedy-pick tokens from `d_logits_[row_offset .. row_offset + r.n_tokens)`.
    model::Result sample_slice(const model::DecodeRequest& r, int row_offset, NemoChonkForward* target_owner);

    /// Sample all `n` batch slices with a SINGLE GPU->host synchronization.
    model::Result sample_batch(NemoChonkForward* const* owners, const model::DecodeRequest* reqs, int n);

    /// Sample single-session decode request (row_offset = 0, target_owner = this).
    model::Result sample_window(const model::DecodeRequest& r) { return sample_slice(r, 0, this); }

    /// Set or clear per-token logit bias (`bias == nullptr` clears).
    model::Result set_logit_bias(const float* bias);
    bool has_logit_bias() const { return logit_bias_on_ && d_logit_bias_ != nullptr; }
    model::Result copy_logits(int row, float* out) const;
    model::Result resample_row(int row, const float* bias, int32_t& token);

    /// Run sequential MoE MTP (`mtp_layers.0`) up to `max_n` drafts (zero-sync CUDA-Graphed when VRAM-resident,
    /// returning real calibrated softmax confidences).
    model::Result draft(int32_t anchor, int64_t pos, int max_n,
                        std::vector<int32_t>& out_ids, std::vector<float>& out_conf);

    /// Batched sequential MoE MTP across `count` concurrent sessions (reads `mtp.0` weights ONCE per step across all slots,
    /// CUDA-Graphed with zero inter-step host syncs when VRAM-resident).
    model::Result draft_batch(NemoChonkForward* const* peers, const int32_t* anchors, const int64_t* pos,
                              const int* max_n, int count,
                              std::vector<int32_t>* out_ids, std::vector<float>* out_conf);

    /// Expose all 32 GDP SSM + 32 GDP conv1d device buffers for `--prefix-cache` checkpoints.
    model::Result fill_running_state(core::RunningState& s) const;

    size_t kv_bytes() const { return kv_bytes_; }
    size_t gdp_state_bytes() const { return gdp_state_bytes_; }
    int prefill_chunk_cap() const { return prefill_cap_; }
    int64_t committed_pos() const { return committed_pos_; }
    int64_t resident_lookups() const { return resident_lookups_; }
    bool last_window_cold() const { return last_window_cold_; }
    double last_window_capture_ms() const { return last_window_capture_ms_; }
    void set_draft_launch_hook(const std::function<void()>* hook) { draft_launch_hook_ = hook; }
    using ActivationTap = std::function<void(const std::string& weight_name, const __nv_bfloat16* x, int T, int K, cudaStream_t stream)>;
    void set_activation_tap(const ActivationTap* tap) { activation_tap_ = tap; }
    const __nv_bfloat16* final_hidden() const { return h_final_; }
    cudaStream_t stream() const { return stream_; }
    cublasHandle_t cublas() const { return cublas_; }
    /// Teacher-forced chunked MTP pass over prefilled (next_tokens, h_prev) for calibration/verification.
    model::Result run_mtp_teacher_forced(const int32_t* next_tokens, const __nv_bfloat16* h_prev,
                                         int count, int64_t start_mtp_pos);
    /// Conversation parking: the DSA caches' first `positions` cells, one ConversationKv per layer (the 8 trunk layers,
    /// then the MTP layer when it has a cache): k = indexer keys, v = the layer's KV. Synchronous.
    size_t cells_bytes(int64_t positions) const;
    bool save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, std::string& err) const;
    bool restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions, std::string& err);

    void set_committed_pos(int64_t pos) {
        committed_pos_ = pos;
        mtp_kv_pos_ = pos > 0 ? pos - 1 : 0;
        has_prev_h_ = false;
        last_draft_valid_ = false;   // drafts of whatever the session held before
        last_window_n_ = 0;
        last_logit_rows_ = 0;
    }
    /// The running state's head (has_prev_h_) and extra region (last_trunk_h_) beside the GDP state: MTP continuity.
    size_t running_extra_bytes() const { return 1 + (last_trunk_h_ != nullptr ? static_cast<size_t>(g_n_embd_) * 2 : 0); }
    void restore_prev_h(bool valid) { has_prev_h_ = valid && last_trunk_h_ != nullptr && committed_pos_ > 0; }

private:
    model::Result linear_bf16_or_mxfp8(const DevTensor* w, const __nv_bfloat16* x, __nv_bfloat16* y,
                                       int T, int N, int K, float clamp_relu2_scale = 0.0f,
                                       bool prequant_x = false,
                                       const uint8_t* ext_x_fp8 = nullptr,
                                       const uint8_t* ext_xs_swz = nullptr,
                                       int ld_y = 0);
    model::Result linear_ffn_pair_mxfp8(const DevTensor* w1, const DevTensor* w2,
                                        const __nv_bfloat16* x, __nv_bfloat16* mid, __nv_bfloat16* y,
                                        int T, int N_mid, int K, float clamp_relu2_scale,
                                        bool prequant_x = false);
    model::Result linear_bf16_to_f32(const DevTensor* w, const __nv_bfloat16* x, float* y_f32,
                                     int T, int N, int K);
    model::Result run_dsa_layer_batch(const std::string& prefix, int dsa_idx, bool is_mtp,
                                      const std::vector<BatchSlice>& slices,
                                      const __nv_bfloat16* h_in, __nv_bfloat16* u_out, int T_total,
                                      int override_max_seq = 0,
                                      const int32_t* dev_slots = nullptr, const int32_t* dev_lens = nullptr,
                                      bool prequant_h_in = false);
    model::Result emit_trunk_kernels(const std::vector<BatchSlice>& slices, int n_tokens,
                                     bool compute_logits, bool screen_greedy, int seq_bucket,
                                     const float* d_embed_rows = nullptr);
    model::Result emit_draft_batch_step(const std::vector<BatchSlice>& bs, int B, int step, int seq_bucket);
    model::Result emit_draft_batch_kernels(NemoChonkForward* const* peers, int B, int max_d, int seq_bucket);
    bool capture_cond_draft_graph(NemoChonkForward* const* peers, int B, int max_d, int seq_bucket, cudaGraphExec_t& out_exec);

    struct MoeDispatch {
        bool launched = false;
        bool all_vram_fast = false;
        int moe_idx = -1;
        core::ExpertTier* tier = nullptr;
        const uint8_t* const* d_expert_table = nullptr;
        core::ExpertTier::Lookup lk;
        int n_gpu = 0;
        int n_cpu = 0;
        std::vector<const uint8_t*> h_gpu_blobs;
        std::vector<int32_t> h_gpu_tok;
        std::vector<float> h_gpu_w;
        std::vector<int32_t> h_cpu_tok;
        std::vector<int32_t> h_cpu_row;
        std::vector<float> h_cpu_w;
    };

    model::Result start_moe_routed(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                   const uint8_t* const* d_expert_table,
                                   const __nv_bfloat16* h_sc, int T, MoeDispatch& d,
                                   bool prequant_h_sc = false);
    model::Result finish_moe_routed(const std::string& prefix, const __nv_bfloat16* h_ffn,
                                    __nv_bfloat16* u_routed, __nv_bfloat16* u_shared,
                                    int T, MoeDispatch& d);
    model::Result run_moe_chunked(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                  const uint8_t* const* d_expert_table,
                                  const __nv_bfloat16* h_sc, const __nv_bfloat16* h_ffn,
                                  __nv_bfloat16* u_routed, __nv_bfloat16* u_shared, int T,
                                  bool prequant_h_ffn = false,
                                  bool prequant_h_sc = false);
    model::Result advance_mtp_kv_target(NemoChonkForward* target, const int32_t* next_tokens,
                                        const __nv_bfloat16* h_prev, int count, int64_t start_mtp_pos);
    model::Result advance_mtp_kv(const int32_t* next_tokens, const __nv_bfloat16* h_prev,
                                 int count, int64_t start_mtp_pos) {
        return advance_mtp_kv_target(this, next_tokens, h_prev, count, start_mtp_pos);
    }
    model::Result advance_mtp_kv_embeddings(const float* d_emb_rows, const __nv_bfloat16* h_prev,
                                            int count, int64_t start_mtp_pos);

    const NemoChonkModel& model_;
    core::TpComm* tp_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaStream_t comm_stream_ = nullptr;
    cudaEvent_t ev_ylat_ready_ = nullptr;
    cudaEvent_t ev_ylat_done_ = nullptr;
    cudaEvent_t ev_sh_ready_ = nullptr;
    cudaEvent_t ev_sh_done_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublaslt_ = nullptr;
    void* cublaslt_ws_ = nullptr;
    size_t cublaslt_ws_bytes_ = 0;

    struct LtMx8Plan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lB = nullptr;
        cublasLtMatrixLayout_t lC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    std::unordered_map<uint64_t, LtMx8Plan> lt_mx8_plans_;
    int64_t max_context_ = 0;
    bool initialized_ = false;

    int n_gdp_ = 0;
    int n_dsa_ = 0;
    int gdp_heads_local_ = 0;
    int dsa_heads_local_ = 0;
    int n_ff_dense_local_ = 0;
    int n_ff_exp_local_ = 0;
    int n_vocab_local_ = 0;
    int vocab_offset_ = 0;
    int gdp_in_dim_local_ = 0;
    int prefill_cap_ = kOffloadPrefillChunk;
    int moe_cap_ = kMaxWindowTokens;
    int gdp_d_conv_ = 0;
    size_t gdp_ssm_elems_ = 0;
    size_t gdp_conv_elems_ = 0;
    size_t gdp_state_bytes_ = 0;
    size_t kv_bytes_ = 0;
    int64_t resident_lookups_ = 0;

    // Zero-sync 100%-VRAM-resident per-layer device expert pointer tables ([512] pointers, null if layer offloads)
    std::vector<const uint8_t**> d_trunk_expert_tables_;
    const uint8_t** d_mtp_expert_table_ = nullptr;
    bool all_trunk_vram_resident_ = false;
    uint64_t observed_tier_epoch_ = 0;
    std::unordered_map<uint64_t, cudaGraphExec_t> trunk_graphs_;
    std::unordered_map<uint64_t, int> trunk_graph_seen_;
    std::unordered_map<uint64_t, cudaGraphExec_t> draft_graphs_;
    std::unordered_map<uint64_t, int> draft_graph_seen_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_kv_graphs_;
    std::unordered_map<uint64_t, int> mtp_kv_graph_seen_;

    // 32 GDP recurrent states + concatenated [16896, 4] conv weights + 4-slot MTP rollback snapshots
    std::vector<float*> ssm_state_;
    std::vector<__nv_bfloat16*> conv_state_;
    std::vector<float*> ssm_snap_;
    std::vector<__nv_bfloat16*> conv_snap_;
    std::vector<__nv_bfloat16*> gdp_conv_w_;
    const float** d_ssm_snaps_ = nullptr;
    float** d_ssm_states_ = nullptr;
    const __nv_bfloat16** d_conv_snaps_ = nullptr;
    __nv_bfloat16** d_conv_states_ = nullptr;
    int32_t gdp_active_slot_ = 0;
    int32_t* d_gdp_active_slot_ = nullptr;
    bool last_window_used_ring_ = false;
    bool compact_gpu_ = false;

    // 8 trunk DSA paged caches (132B/tok indexer K + 528B/tok FP8 KV)
    std::vector<uint8_t*> dsa_idx_k_cache_;
    std::vector<uint8_t*> dsa_kv_cache_;

    // 1 MTP DSA cache (132B/tok indexer K + 1024B/tok BF16 KV)
    uint8_t* mtp_idx_k_cache_ = nullptr;
    __nv_bfloat16* mtp_kv_cache_bf16_ = nullptr;

    // Trunk activation & scratch buffers (sized for up to kPrefillChunk tokens)
    int32_t* d_tokens_ = nullptr;
    int32_t* d_slots_ = nullptr;
    int32_t* d_seq_lens_ = nullptr;
    __nv_bfloat16* wide_streams_ = nullptr;   // [kPrefillChunk, 3 * D]
    __nv_bfloat16* h_mixer_ = nullptr;        // [kPrefillChunk, D]
    __nv_bfloat16* h_sc_ = nullptr;           // [kPrefillChunk, D]
    uint8_t* sc_q_fp8_ = nullptr;             // [kPrefillChunk, D] pre-quantized h_sc E4M3
    uint8_t* sc_qs_swz_ = nullptr;            // [pad128(kPrefillChunk), D/32] swizzled UE8M0 scales for h_sc
    __nv_bfloat16* h_ffn_ = nullptr;          // [kPrefillChunk, D]
    __nv_bfloat16* u_mixer_ = nullptr;        // [kPrefillChunk, D]
    __nv_bfloat16* u_routed_ = nullptr;       // [kPrefillChunk, D]
    __nv_bfloat16* u_shared_ = nullptr;       // [kPrefillChunk, D]
    __nv_bfloat16* h_final_ = nullptr;        // [kPrefillChunk, D]
    __nv_bfloat16* window_final_h_ = nullptr; // [kMaxWindowTokens, D]
    __nv_bfloat16* last_trunk_h_ = nullptr;   // [1, D]
    int64_t g_n_embd_ = 0;
    /// Waits for the lead session's stream when this session's last window ran in another session's batch: the commit's
    /// GDP rollback, last_trunk_h_ copy and MTP KV writes are on that stream, not on stream_.  False on a device error.
    bool sync_lead_stream() const;

    // GDP scratch
    __nv_bfloat16* gdp_in_buf_ = nullptr;     // [kPrefillChunk, 18528] fused [q|k|v|z|decay|beta]
    __nv_bfloat16* gdp_db_tmp_ = nullptr;     // [kPrefillChunk, 96] overlay [decay|beta] staging
    __nv_bfloat16* gdp_q_ = nullptr;          // [kPrefillChunk, 3072] (fallback if unfused)
    __nv_bfloat16* gdp_k_ = nullptr;          // [kPrefillChunk, 9216]
    __nv_bfloat16* gdp_v_ = nullptr;          // [kPrefillChunk, 4608]
    __nv_bfloat16* gdp_qkv_ = nullptr;        // [kPrefillChunk, 16896]
    __nv_bfloat16* gdp_qkv_silu_ = nullptr;   // [kPrefillChunk, 16896]
    __nv_bfloat16* gdp_vz_hm_ = nullptr;      // [kPrefillChunk, 24 * 4 * 64] head-major V/Z staging for T > 4
    __nv_bfloat16* gdp_z_ = nullptr;          // [kPrefillChunk, 1536]
    __nv_bfloat16* gdp_decay_ = nullptr;      // [kPrefillChunk, 24]
    __nv_bfloat16* gdp_beta_ = nullptr;       // [kPrefillChunk, 72]
    __nv_bfloat16* gdp_out_ = nullptr;        // [kPrefillChunk, 1536]
    float* gdp_qk_norm_ = nullptr;            // [kPrefillChunk, 24 * 4 * 128] FP32
    float* gdp_gates_ = nullptr;              // [kPrefillChunk, 24 * 4] FP32
    float* gdp_gated_out_ = nullptr;          // [kPrefillChunk, 24 * 64] FP32
    void* gdp_wy_scratch_ = nullptr;          // Chunkwise WY Tensor Core GDP prefill scratch

    // DSA scratch
    __nv_bfloat16* dsa_qkv_ = nullptr;        // [kPrefillChunk, dsa_heads_local * head_dim + 2 * head_dim]
    __nv_bfloat16* dsa_q_ = nullptr;          // [kPrefillChunk, 4096]
    __nv_bfloat16* dsa_k_ = nullptr;          // [kPrefillChunk, 256]
    __nv_bfloat16* dsa_v_ = nullptr;          // [kPrefillChunk, 256]
    __nv_bfloat16* dsa_attn_out_ = nullptr;   // [kPrefillChunk, 4096]
    __nv_bfloat16* idx_q_normed_ = nullptr;   // [kPrefillChunk, D]
    __nv_bfloat16* idx_q_ = nullptr;          // [kPrefillChunk, 512]
    __nv_bfloat16* idx_k_ = nullptr;          // [kPrefillChunk, 128]
    __nv_bfloat16* idx_w_ = nullptr;          // [kPrefillChunk, 4]
    uint8_t* idx_q_fp8_ = nullptr;            // [kPrefillChunk, 512]
    float* idx_w_eff_ = nullptr;              // [kPrefillChunk, 4]
    float* idx_scores_ = nullptr;             // [kPrefillChunk, max_context]
    int32_t* idx_topk_ = nullptr;             // [kPrefillChunk, dsa_topk]
    void* idx_topk_scratch_ = nullptr;        // [kDsaTopkScratchBytes] parallel multi-CTA radix top-K scratch
    float* dsa_split_buf_ = nullptr;          // Split-K FlashDecoding scratch

    // Dense FFN & MoE scratch
    __nv_bfloat16* dense_mid_ = nullptr;      // [kPrefillChunk, 12288]
    __nv_bfloat16* sh_mid_ = nullptr;         // [kPrefillChunk, 4096]
    float* router_logits_ = nullptr;          // [kMaxWindowTokens, 512]
    int32_t* d_topk_ids_ = nullptr;           // [kMaxWindowTokens, top_k]
    float* d_topk_w_ = nullptr;               // [kMaxWindowTokens, top_k]
    __nv_bfloat16* h_lat_ = nullptr;          // [kMaxWindowTokens, 768]
    float* h_lat_f32_ = nullptr;              // [kMaxWindowTokens, 768]
    float* y_lat_accum_ = nullptr;            // [kMaxWindowTokens, 768]
    float* w2_partial_scratch_ = nullptr;     // [kMaxWindowTokens * top_k, 768] deterministic zero-atomicAdd W2 buffer
    __nv_bfloat16* y_lat_normed_ = nullptr;   // [kMaxWindowTokens, 768]
    __nv_bfloat16* moe_mid_ = nullptr;        // [moe_cap_ * top_k, 4096]
    int32_t* d_tile_eid_ = nullptr;           // [max_tiles] grouped MXFP4 MMA tile planner
    int32_t* d_tile_start_ = nullptr;
    int32_t* d_tile_cnt_ = nullptr;
    int32_t* d_n_tiles_ = nullptr;
    int32_t* d_exp_start_ = nullptr;          // [n_expert] per-expert sorted spans
    int32_t* d_exp_cnt_ = nullptr;
    int32_t* d_sorted_tok_ = nullptr;         // [moe_cap_ * top_k]
    int32_t* d_sorted_pair_ = nullptr;
    float* d_sorted_w_ = nullptr;
    const uint8_t** d_gpu_blobs_ = nullptr;   // [kMaxWindowTokens * top_k]
    int32_t* d_gpu_tok_ = nullptr;            // [kMaxWindowTokens * top_k]
    float* d_gpu_w_ = nullptr;                // [kMaxWindowTokens * top_k]
    int32_t* d_cpu_tok_ = nullptr;            // [kMaxWindowTokens * top_k]
    int32_t* d_cpu_row_ = nullptr;            // [kMaxWindowTokens * top_k]
    float* d_cpu_w_ = nullptr;                // [kMaxWindowTokens * top_k]

    // MXFP8 activation quant + prefill weight dequant scratch
    uint8_t* act_fp8_ = nullptr;              // [kMaxWindowTokens, max_act_k]
    uint8_t* act_scale_ = nullptr;            // [kMaxWindowTokens, max_act_k/32]
    __nv_bfloat16* mx8_w_bf16_tmp_ = nullptr; // [12288 * 3072] BF16 (prefill only)
    float* mx8_splitk_buf_ = nullptr;         // [8, kMaxWindowTokens, 18528] FP32 Split-K scratch
    int32_t* mx8_tickets_ = nullptr;          // [4096] zero-initialized ticketed Split-K counters
    void* exl3_act_scratch_ = nullptr;        // split-FP16 activation scratch for calibrated EXL3 overlay
    uint8_t* exl3_pf_w_fp8_ = nullptr;        // [max_mx8_elems] FP8 E4M3 weight for EXL3 cuBLASLt prefill
    uint8_t* exl3_pf_ws_swz_ = nullptr;       // swizzled UE8M0 scales for exl3_pf_w_fp8_
    size_t exl3_pf_w_cap_ = 0;
    size_t exl3_pf_ws_cap_ = 0;
    void* lmhead_screen_scratch_ = nullptr;   // 2-stage EXL3 target lm_head screen workspace

    // Logits, sampling & MTP draft scratch
    float* d_logits_ = nullptr;               // [kMaxWindowTokens, n_vocab_local_]
    mutable float* d_logits_full_ = nullptr;  // lazily allocated [kMaxWindowTokens, n_vocab] for TP full-vocab ops
    float* d_local_val_ = nullptr;            // [kMaxWindowTokens] TP local argmax values
    int32_t* d_local_idx_ = nullptr;          // [kMaxWindowTokens] TP local argmax indices
    float* d_local_z_ = nullptr;              // [kMaxWindowTokens] TP local softmax partition / prob
    float* d_logit_bias_ = nullptr;           // [n_vocab] optional request logit bias
    bool logit_bias_on_ = false;
    mutable float* d_mask_ = nullptr;         // [n_vocab] grammar redraw mask (never overwrites d_logit_bias_)
    mutable int32_t* d_resample_pick_ = nullptr;  // [1] dedicated output for resample_row
    int32_t* d_picks_ = nullptr;              // [kMaxWindowTokens]
    float* d_argmax_val_ = nullptr;           // [kMaxWindowTokens * kArgmaxSplits]
    int32_t* d_argmax_idx_ = nullptr;         // [kMaxWindowTokens * kArgmaxSplits]
    int32_t* d_history_ = nullptr;
    size_t d_history_cap_ = 0;
    __nv_bfloat16* mtp_eh_ = nullptr;         // [kPrefillChunk, 2 * D]
    __nv_bfloat16* mtp_x0_ = nullptr;         // [kPrefillChunk, D]
    __nv_bfloat16* mtp_res_ = nullptr;        // [kMaxWindowTokens, D]
    __nv_bfloat16* mtp_h_cur_ = nullptr;      // [4, D]
    __nv_bfloat16* mtp_h_norm_ = nullptr;     // [4, D]
    float* mtp_h_f32_ = nullptr;              // [4, D]
    uint8_t* mtp_act_q8_1_ = nullptr;         // [4, D/32 * 36]
    void* screen_scratch_ = nullptr;          // q80_screen_scratch_bytes(n_vocab)
    float* d_draft_logit_ = nullptr;          // [1]
    int32_t* d_draft_ids_ = nullptr;          // [5 * 4]
    float* d_draft_conf_ = nullptr;           // [4 * 4]
    int32_t* d_mtp_slots_ = nullptr;          // [4 * 4]
    int32_t* d_mtp_lens_ = nullptr;           // [4 * 4]

    // Pinned host staging (zero pageable H2D/D2H syncs!)
    int32_t* h_tokens_ = nullptr;
    int32_t* h_slots_ = nullptr;
    int32_t* h_lens_ = nullptr;
    int32_t* h_topk_ids_ = nullptr;
    float* h_topk_w_ = nullptr;
    int32_t* h_picks_ = nullptr;
    int32_t* h_draft_ids_ = nullptr;          // [5 * 4]
    float* h_draft_conf_ = nullptr;           // [4 * 4]
    int32_t* h_mtp_slots_ = nullptr;          // [4 * 4]
    int32_t* h_mtp_lens_ = nullptr;           // [4 * 4]

    // Bookkeeping for rollback & MTP synchronization
    const std::function<void()>* draft_launch_hook_ = nullptr;
    const ActivationTap* activation_tap_ = nullptr;
    int64_t committed_pos_ = 0;
    int64_t mtp_kv_pos_ = 0;
    bool has_prev_h_ = false;
    bool last_draft_valid_ = false;
    int64_t last_draft_pos_ = -1;
    int32_t last_draft_token_ = -1;
    int last_window_n_ = 0;
    int last_logit_rows_ = 0;                 // rows with valid logits in last_exec_fwd_ (kept after T==1 auto-commit)
    int last_window_logit_off_ = 0;
    int last_batch_total_rows_ = 0;
    bool last_logits_screened_ = false;
    mutable uint64_t screened_rows_materialized_ = 0;
    NemoChonkForward* last_exec_fwd_ = nullptr;
    kernels::SamplerParams last_sampling_{};
    std::vector<int32_t> last_history_;
    int last_history_len_ = 0;
    uint64_t resample_draws_ = 0;
    int64_t last_window_pos_ = 0;
    bool last_window_has_snaps_ = false;
    bool last_window_cold_ = false;
    double last_window_capture_ms_ = 0.0;
    std::vector<int32_t> last_window_tokens_;
};

}  // namespace basalt::models::nemochonk
