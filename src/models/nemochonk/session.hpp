// src/models/nemochonk/session.hpp - Per-conversation NemoChonk session: 40-block trunk, 4-slot GDP rollback,
// sequential MoE MTP depth-3 drafting, --prefix-cache GDP checkpoints, and adaptive VRAM hit-rate gate.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemochonk/model.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::models::nemochonk {

class NemoChonkForward;
class PixtralEncoder;

class NemoChonkSession final : public model::ModelSession {
public:
    explicit NemoChonkSession(const NemoChonkModel& model);
    ~NemoChonkSession() override;

    model::Result init_device(int64_t max_context);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;
    int batch_rows() const override { return kMaxWindowTokens; }
    model::Result decode_batch(ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) override;
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;

    int max_window() const override;
    bool window_cold() const override;
    double window_capture_ms() const override;
    bool copy_drafts() const override { return true; }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                              const int* n, int count) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override;
    model::Result set_logit_bias(const float* bias) override;
    bool slot_logit_bias() const override { return true; }
    model::Result copy_logits(int row, float* out) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;

    /// Prefix-cache checkpoint support (GDP recurrent SSM + conv1d states across 32 M layers).
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;

    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    int64_t kv_bytes() const override;

    /// Live adaptive MTP depth given current VRAM expert cache hit rate.
    int effective_mtp_depth(double vram_hit_rate) const;

    std::string info_words() const override;

private:
    const NemoChonkModel& model_;
    std::unique_ptr<NemoChonkForward> fwd_;
    std::unique_ptr<PixtralEncoder> vis_;
    bool vis_shrunk_ = false;
    bool vis_lent_ = false;
    int64_t current_pos_ = 0;
    size_t gdp_state_bytes_ = 0;
    std::vector<int32_t> pending_draft_ids_;
    std::vector<float> pending_draft_conf_;
};

}  // namespace basalt::models::nemochonk
