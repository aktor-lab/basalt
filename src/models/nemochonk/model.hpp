// src/models/nemochonk/model.hpp - Loaded NemoChonk model: GPU weights, 4-tier ExpertTier (trunk + MTP),
// draft-only Q8_0 screen lm_head, and dynamic Pixtral vision staging.
#pragma once

#include "basalt/core/tp_comm.hpp"
#include "basalt/model/adapter.hpp"
#include "models/nemochonk/options.hpp"
#include "models/nemochonk/pack.hpp"
#include "models/nemochonk/tp_plan.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
struct ExpertTierSpec;
}  // namespace basalt::core

namespace basalt::models::nemochonk {

inline constexpr int kMaxBatchSlots = 16;
inline constexpr int kMaxWindowTokens = 64;

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

class NemoChonkModel final : public model::LoadedModel {
public:
    explicit NemoChonkModel(NemoChonkOptions cfg = {});
    ~NemoChonkModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_context_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const NemoChonkOptions& config() const { return cfg_; }
    int device() const { return device_; }
    int read_fd() const { return read_fd_; }

    /// Tensor-Parallel geometry & communicator accessors (tp_size == 1 when single-rank).
    core::TpComm* tp() const { return tp_.get(); }
    int tp_size() const { return tp_ ? tp_->world_size() : 1; }
    int tp_rank() const { return tp_ ? tp_->rank() : 0; }
    int local_gdp_heads() const { return pack_.geo.gdp_heads / tp_size(); }
    int local_dsa_heads() const { return pack_.geo.n_heads / tp_size(); }
    int local_n_ff_dense() const { return pack_.geo.n_ff_dense / tp_size(); }
    int local_n_ff_exp() const { return pack_.geo.n_ff_exp / tp_size(); }
    int local_n_vocab() const { return pack_.geo.n_vocab / tp_size(); }
    int vocab_offset() const { return tp_rank() * local_n_vocab(); }

    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int block, const char* suffix) const {
        return tensor("blk." + std::to_string(block) + "." + suffix);
    }

    core::ExpertTier* tier() const { return tier_.get(); }
    core::ExpertTier* draft_tier() const { return draft_tier_.get(); }
    int moe_tier_index(int block) const;
    /// Monotonic epoch incremented on every ExpertTier shrink, lend, lend_all, reclaim, or grow.
    uint64_t tier_epoch() const { return tier_epoch_.load(std::memory_order_acquire); }
    uint64_t bump_tier_epoch() const { return tier_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1; }

    /// TP=2 resident sharded expert pointer tables ([n_expert] device pointers per layer; empty when tp_size == 1).
    const std::vector<const uint8_t*>& tp_trunk_expert_ptrs(int moe_idx) const;
    const std::vector<const uint8_t*>& tp_mtp_expert_ptrs() const { return tp_mtp_expert_ptrs_; }
    uint64_t tp_expert_bytes() const { return tp_expert_total_bytes_; }
    int64_t tp_expert_slots() const { return tp_expert_total_slots_; }

    float* host_rows() const { return h_rows_; }
    float* host_rows_dev() const { return h_rows_dev_; }
    float* host_act() const { return h_act_; }

    /// Draft-only Q8_0 screening lm_head buffers (null when --draft-lm-head bf16 or no MTP).
    const void* draft_head_q80() const { return draft_head_q80_; }
    const void* draft_head_screen() const { return draft_head_screen_; }
    int draft_head_vocab() const { return draft_head_vocab_; }
    /// Lossless 2-stage 1-bit coarse screen for EXL3 target output.weight (108 MiB; null if non-EXL3 or TP>1).
    const void* target_head_screen() const { return target_head_screen_; }
    bool has_trunk_overlay() const { return has_trunk_overlay_; }

private:
    struct PendingColSlice {
        std::string name;
        uint64_t file_off = 0;
        uint64_t full_bytes = 0;
        uint64_t n_rows = 0;
        uint64_t full_row_bytes = 0;
        uint64_t shard_col_byte_off = 0;
        uint64_t shard_row_bytes = 0;
        void* dev_ptr = nullptr;
    };

    bool open_tiers(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err);
    bool load_col_sliced_tensors(std::string& err);
    bool load_tp_experts(std::string& err);
    bool build_draft_q80_screen(std::string& err);
    bool apply_trunk_overlay(std::string& err);
    bool fuse_gdp_inputs(std::string& err);
    bool repack_mxfp8_planar(std::string& err);
    bool fuse_dsa_qkv(std::string& err);
    bool pack_output_and_bf16_planar(std::string& err);

    NemoChonkOptions cfg_;
    std::shared_ptr<core::TpComm> tp_;
    Pack pack_;
    model::ModelDesc desc_;
    int64_t max_context_ = 0;
    int device_ = 0;
    int read_fd_ = -1;

    std::map<std::string, DevTensor> dev_;
    std::vector<PendingColSlice> pending_col_slices_;
    std::vector<int> block_to_moe_idx_;  ///< logical block [0..39] -> dense MoE tier index [0..27] or -1

    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<core::ExpertTier> draft_tier_;
    mutable std::atomic<uint64_t> tier_epoch_{0};

    // TP=2 sharded 100%-VRAM-resident MXFP4 expert slabs (n_ff_exp / tp_size per rank)
    std::vector<uint8_t*> tp_trunk_slabs_;
    std::vector<std::vector<const uint8_t*>> tp_trunk_expert_ptrs_;
    uint8_t* tp_mtp_slab_ = nullptr;
    std::vector<const uint8_t*> tp_mtp_expert_ptrs_;
    uint64_t tp_expert_total_bytes_ = 0;
    int64_t tp_expert_total_slots_ = 0;

    float* h_rows_ = nullptr;      ///< mapped pinned CPU expert output rows [kMaxWindowTokens * top_k * n_latent]
    float* h_rows_dev_ = nullptr;  ///< device-mapped alias of h_rows_
    float* h_act_ = nullptr;       ///< pinned host activation staging [kMaxWindowTokens * n_latent]

    void* draft_head_q80_ = nullptr;
    void* draft_head_screen_ = nullptr;
    int draft_head_vocab_ = 0;
    void* target_head_screen_ = nullptr;
    bool has_trunk_overlay_ = false;
};

}  // namespace basalt::models::nemochonk
