// src/models/nemochonk/session.cpp - NemoChonk session runtime: trunk forward, 4-slot GDP rollback, MTP drafting, checkpoints.
#include "models/nemochonk/session.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/nemochonk/forward.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/vision/encoder.hpp"
#include "models/nemochonk/vision/plan.hpp"

#include <algorithm>
#include <sstream>

namespace basalt::models::nemochonk {

NemoChonkSession::NemoChonkSession(const NemoChonkModel& model) : model_(model) {
    const Geometry& g = model_.geo();
    int n_gdp = 0;
    for (const BlockSpec& b : g.blocks) {
        if (b.mixer == MixerKind::Gdp) ++n_gdp;
    }
    const size_t local_gdp_h = static_cast<size_t>(model_.local_gdp_heads());
    const size_t ssm_per_layer =
        local_gdp_h * static_cast<size_t>(g.gdp_v_dim) * static_cast<size_t>(g.gdp_k_dim) *
        sizeof(float);
    const size_t d_conv = local_gdp_h *
                          (static_cast<size_t>(g.gdp_k_dim) +
                           static_cast<size_t>(g.gdp_householder) *
                               (static_cast<size_t>(g.gdp_k_dim) + static_cast<size_t>(g.gdp_v_dim)));
    const size_t conv_per_layer = d_conv * static_cast<size_t>(g.gdp_conv_k - 1) * sizeof(uint16_t);
    gdp_state_bytes_ = static_cast<size_t>(n_gdp) * (ssm_per_layer + conv_per_layer);
}

NemoChonkSession::~NemoChonkSession() { images_done(); }

model::Result NemoChonkSession::init_device(int64_t max_context) {
    fwd_ = std::make_unique<NemoChonkForward>(model_);
    return fwd_->init(max_context);
}

int NemoChonkSession::max_window() const {
    const int d = model_.config().mtp_depth;
    if (d <= 0) return 1;
    if (model_.config().suffix_draft > 0) {
        return kGdpRollbackSlots;
    }
    return 1 + d;
}

bool NemoChonkSession::window_cold() const {
    return fwd_ ? fwd_->last_window_cold() : false;
}

double NemoChonkSession::window_capture_ms() const {
    return fwd_ ? fwd_->last_window_capture_ms() : 0.0;
}

int NemoChonkSession::effective_mtp_depth(double vram_hit_rate) const {
    return adaptive_mtp_depth(model_.config().mtp_depth, vram_hit_rate, model_.config().mtp_adaptive);
}

size_t NemoChonkSession::running_bytes() const {
    return model_.config().prefix_cache ? gdp_state_bytes_ + (fwd_ ? fwd_->running_extra_bytes() : 0) : 0;
}

model::Result NemoChonkSession::running_state(int64_t pos, bool save, core::RunningState& s) {
    (void) save;
    if (!model_.config().prefix_cache) {
        return {model::Status::NotImplemented, "nemochonk: --prefix-cache is disabled"};
    }
    if (pos < 0 || pos > current_pos_) {
        return {model::Status::Refused, "nemochonk: checkpoint position out of bounds"};
    }
    if (fwd_) {
        return fwd_->fill_running_state(s);
    } else {
        s = core::RunningState{};
    }
    return {};
}

model::Result NemoChonkSession::running_restored(int64_t pos, const uint8_t* head) {
    current_pos_ = pos;
    if (fwd_) {
        fwd_->set_committed_pos(pos);
        fwd_->restore_prev_h(head != nullptr && head[0] != 0);
    }
    return {};
}

size_t NemoChonkSession::cells_bytes(int64_t positions) const {
    return fwd_ && model_.config().prefix_cache ? fwd_->cells_bytes(positions) : 0;
}

// The cells of a conversation that leaves the session (parked to RAM or disk, or a preempted slot). Its running state is
// running_state's; together they let it come back without reading the prompt again.
model::Result NemoChonkSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!model_.config().prefix_cache) return {model::Status::NotImplemented, "nemochonk: --prefix-cache is disabled"};
    if (!fwd_) return {model::Status::Error, "nemochonk: session device state not initialized"};
    if (positions > current_pos_) return {model::Status::Refused, "nemochonk: cells past the session's position"};
    if (positions != current_pos_)
        basalt::log::warn("nemochonk", "save_cells at %lld while the session is at %lld", (long long) positions,
                          (long long) current_pos_);
    std::string e;
    if (!fwd_->save_cells(kv, positions, e)) return {model::Status::Error, e};
    return {};
}

// The engine then restores the running state (running_state at `positions`, then running_restored), so the session's
// position moves to `positions` first: running_state refuses a position past it.
model::Result NemoChonkSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!model_.config().prefix_cache) return {model::Status::NotImplemented, "nemochonk: --prefix-cache is disabled"};
    if (!fwd_) return {model::Status::Error, "nemochonk: session device state not initialized"};
    std::string e;
    if (!fwd_->restore_cells(kv, positions, e)) return {model::Status::Error, e};
    current_pos_ = positions;
    fwd_->set_committed_pos(positions);
    return {};
}

model::Result NemoChonkSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (!fwd_) {
        return {model::Status::Error, "nemochonk: session device state not initialized"};
    }
    if (r.pos == 0) current_pos_ = 0;
    const bool save_snaps = r.n_tokens > 1 && r.n_tokens <= kGdpRollbackSlots;
    const bool greedy = (r.sampling == nullptr || r.sampling->greedy || r.sampling->temperature <= 0.0f);
    const bool screen_greedy = greedy && !fwd_->has_logit_bias() && r.logits == nullptr &&
                               (r.sampling == nullptr || (r.sampling->logit_bias == nullptr && r.sampling->penalty_last_n <= 0)) &&
                               model_.target_head_screen() != nullptr && model_.tp_size() == 1;
    if (model::Result res = fwd_->run_trunk(r.tokens, r.n_tokens, r.pos, /*compute_logits=*/true, save_snaps, screen_greedy); !res.ok()) {
        return res;
    }
    if (model::Result res = fwd_->sample_window(r); !res.ok()) {
        return res;
    }
    current_pos_ = r.pos + r.n_tokens;
    return {};
}

model::Result NemoChonkSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (!fwd_) {
        return {model::Status::Error, "nemochonk: session device state not initialized"};
    }
    if (r.pos == 0) current_pos_ = 0;

    int done = 0;
    const int chunk_cap = fwd_->prefill_chunk_cap();
    while (done < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int cur = std::min(chunk_cap, r.n_tokens - done);
        if (model::Result res = fwd_->run_trunk(r.tokens + done, cur, r.pos + done,
                                                /*compute_logits=*/false, /*save_gdp_snapshots=*/false);
            !res.ok()) {
            return res;
        }
        done += cur;
        current_pos_ = r.pos + done;
        if (r.progress) r.progress(done);
    }
    return {};
}

model::Result NemoChonkSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                             model::ImageGrid& grid) {
    if (model_.config().vision_mode == VisionMode::Off) {
        return {model::Status::NotImplemented, "nemochonk: started without --vision"};
    }
    if (!fwd_) {
        return {model::Status::Error, "nemochonk: session device state not initialized"};
    }
    if (!data || bytes == 0) {
        return {model::Status::Error, "nemochonk: empty image data"};
    }

    const core::OnDevice on(model_.device());
    std::string err;
    basalt::vision::Image img;
    if (!basalt::vision::decode_image(data, bytes, img, err)) {
        return {model::Status::Error, "nemochonk: " + err};
    }
    VisionPlan plan;
    if (!plan_image(img.w, img.h, plan, err)) {
        return {model::Status::Error, "nemochonk: " + err};
    }

    core::ExpertTier* tier = model_.tier();
    const auto above_floor = [&] {
        if (!tier) return true;
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
        return free_b >= tier->free_floor();
    };
    const auto free_bytes_now = [&]() -> size_t {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return 0;
        return free_b;
    };
    const auto make_room = [&](int step, size_t need_bytes) -> bool {
        if (!tier) return false;
        // Synchronize all device work (including sibling --parallel sessions) before mutating shared ExpertTier.
        cudaDeviceSynchronize();
        if (step == 0) {
            tier->shrink();
            vis_shrunk_ = true;
            const uint64_t ep = model_.bump_tier_epoch();
            basalt::log::info("nemochonk", "vision make_room step=0 (shrink) tier_epoch=%llu",
                              static_cast<unsigned long long>(ep));
            return true;
        }
        if (step == 1) {
            const bool partial = tier->partial_lend() && tier->lend(need_bytes);
            if (!partial) tier->lend_all();
            vis_shrunk_ = true;
            vis_lent_ = true;
            const uint64_t ep = model_.bump_tier_epoch();
            basalt::log::info("nemochonk", "vision make_room step=1 (%s, need=%llu MiB) tier_epoch=%llu",
                              partial ? "lend" : "lend_all",
                              static_cast<unsigned long long>(need_bytes >> 20),
                              static_cast<unsigned long long>(ep));
            return true;
        }
        return false;
    };

    if (!vis_) {
        const size_t weight_b = static_cast<size_t>(model_.pack().vision_range.bytes);
        const size_t floor_b = tier ? static_cast<size_t>(tier->free_floor()) : 0u;
        const size_t need_init = weight_b + floor_b;
        // Pre-check free VRAM before streaming 3.11 GiB from disk to avoid redundant disk reads on above_floor() miss.
        if (tier) {
            const size_t est_work = static_cast<size_t>(512ull << 20);
            if (free_bytes_now() < need_init) {
                make_room(0, weight_b + est_work);
            }
            if (free_bytes_now() < need_init) {
                make_room(1, weight_b + est_work);
            }
        }
        auto enc = std::make_unique<PixtralEncoder>();
        bool loaded = enc->init(model_.pack(), model_.read_fd(), fwd_->cublas(), err) && above_floor();
        for (int step = vis_lent_ ? 2 : (vis_shrunk_ ? 1 : 0); !loaded && step < 2; ++step) {
            enc->release();
            if (!make_room(step, weight_b + (512ull << 20))) break;
            err.clear();
            loaded = enc->init(model_.pack(), model_.read_fd(), fwd_->cublas(), err) && above_floor();
        }
        if (!loaded) {
            if (err.empty()) err = "not enough free device memory for Pixtral vision weights above VRAM reserve";
            enc->release();
            images_done();
            return {model::Status::Error, "nemochonk: " + err};
        }
        vis_ = std::move(enc);
    }

    bool reserved = vis_->reserve(plan, err) && above_floor();
    for (int step = vis_lent_ ? 2 : (vis_shrunk_ ? 1 : 0); !reserved && step < 2; ++step) {
        if (!make_room(step, vis_->work_bytes(plan))) break;
        err.clear();
        reserved = vis_->reserve(plan, err) && above_floor();
    }
    if (!reserved) {
        if (err.empty()) err = "not enough free device memory for Pixtral vision work buffers above VRAM reserve";
        images_done();
        return {model::Status::Error, "nemochonk: " + err};
    }

    std::vector<float> patches;
    image_patches(img, plan, patches);
    const DevTensor* emb = model_.tensor("token_embd.weight");
    if (!emb || !emb->ptr || emb->type != 30 || emb->shape.size() < 2 ||
        emb->shape[0] != static_cast<uint64_t>(model_.geo().n_embd) ||
        emb->shape[1] <= static_cast<uint64_t>(kVisionImageEndTokenId)) {
        images_done();
        return {model::Status::Error, "nemochonk: invalid or missing BF16 token_embd.weight"};
    }
    // Synchronize the session's non-blocking stream before borrowing fwd_->cublas() on stream 0.
    cudaStreamSynchronize(fwd_->stream());
    if (!vis_->encode(patches, plan, static_cast<const __nv_bfloat16*>(emb->ptr), rows, err)) {
        images_done();
        return {model::Status::Error, "nemochonk: " + err};
    }
    n_rows = plan.n_tokens();
    grid = {plan.mw + 1, plan.mh};
    if (n_rows <= 0 || rows.size() != static_cast<size_t>(n_rows) * static_cast<size_t>(model_.geo().n_embd)) {
        images_done();
        return {model::Status::Error, "nemochonk: Pixtral encoder returned unexpected embedding shape"};
    }
    return {};
}

void NemoChonkSession::images_done() {
    if (!vis_ && !vis_shrunk_) return;
    const core::OnDevice on(model_.device());
    cudaDeviceSynchronize();
    vis_.reset();
    if (vis_shrunk_) {
        std::string e;
        if (core::ExpertTier* tier = model_.tier()) {
            bool reclaimed = true;
            if (vis_lent_) {
                reclaimed = tier->reclaim(e, /*restore=*/true);
                if (!reclaimed) {
                    basalt::log::warn("basalt nemochonk", "VRAM expert tier stays closed after images: %s", e.c_str());
                }
            }
            tier->grow();
            const uint64_t ep = model_.bump_tier_epoch();
            basalt::log::info("nemochonk", "vision images_done restored=%d (lent=%d) tier_epoch=%llu",
                              reclaimed ? 1 : 0, vis_lent_ ? 1 : 0, static_cast<unsigned long long>(ep));
        }
        vis_shrunk_ = false;
        vis_lent_ = false;
    }
}

model::Result NemoChonkSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (n_rows <= 0) return {};
    if (!fwd_) {
        return {model::Status::Error, "nemochonk: session device state not initialized"};
    }
    if (pos == 0) current_pos_ = 0;
    if (model::Result res = fwd_->run_trunk_embeddings(rows, n_rows, pos); !res.ok()) {
        return res;
    }
    current_pos_ = pos + n_rows;
    return {};
}

model::Result NemoChonkSession::decode_batch(ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) {
    if (n <= 0) return {};
    if (n == 1) return sessions[0]->decode_window(reqs[0]);
    if (!fwd_) return {model::Status::Error, "nemochonk: session device state not initialized"};

    std::vector<NemoChonkForward::BatchSlice> slices;
    slices.reserve(static_cast<size_t>(n));
    bool all_fast_greedy = (model_.target_head_screen() != nullptr && model_.tp_size() == 1);
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<NemoChonkSession*>(sessions[i]);
        if (!s || !s->fwd_) return {model::Status::Error, "nemochonk: invalid session in decode_batch"};
        if (reqs[i].n_tokens <= 0) continue;
        if (reqs[i].pos == 0) s->current_pos_ = 0;
        const bool snaps = reqs[i].n_tokens > 1 && reqs[i].n_tokens <= kGdpRollbackSlots;
        const bool greedy = (reqs[i].sampling == nullptr || reqs[i].sampling->greedy || reqs[i].sampling->temperature <= 0.0f);
        const bool fg = greedy && !s->fwd_->has_logit_bias() && reqs[i].logits == nullptr &&
                        (reqs[i].sampling == nullptr || (reqs[i].sampling->logit_bias == nullptr && reqs[i].sampling->penalty_last_n <= 0));
        if (!fg) all_fast_greedy = false;
        slices.push_back({s->fwd_.get(), reqs[i].tokens, reqs[i].n_tokens, reqs[i].pos, snaps});
    }
    if (slices.empty()) return {};

    if (model::Result res = fwd_->run_trunk_batch(slices, /*compute_logits=*/true, all_fast_greedy); !res.ok()) return res;

    std::vector<NemoChonkForward*> owners;
    owners.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<NemoChonkSession*>(sessions[i]);
        owners.push_back(s ? s->fwd_.get() : nullptr);
    }
    if (model::Result res = fwd_->sample_batch(owners.data(), reqs, n); !res.ok()) return res;
    for (int i = 0; i < n; ++i) {
        if (reqs[i].n_tokens <= 0) continue;
        auto* s = dynamic_cast<NemoChonkSession*>(sessions[i]);
        s->current_pos_ = reqs[i].pos + reqs[i].n_tokens;
    }
    return {};
}

model::Result NemoChonkSession::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    if (n <= 0) return {};
    auto* lead = dynamic_cast<NemoChonkSession*>(sessions[0]);
    NemoChonkForward* exec_fwd = (lead && lead->fwd_) ? lead->fwd_.get() : fwd_.get();
    if (!exec_fwd) return {};
    std::vector<NemoChonkForward*> targets(static_cast<size_t>(n), nullptr);
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<NemoChonkSession*>(sessions[i]);
        targets[static_cast<size_t>(i)] = (s && s->fwd_) ? s->fwd_.get() : nullptr;
    }
    if (model::Result res = exec_fwd->commit_window_batch(targets.data(), kept, n); !res.ok()) return res;
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<NemoChonkSession*>(sessions[i]);
        if (s && s->fwd_) s->current_pos_ = s->fwd_->committed_pos();
    }
    return {};
}

model::Result NemoChonkSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    pending_draft_ids_.clear();
    pending_draft_conf_.clear();
    if (!fwd_ || model_.config().mtp_depth <= 0 || !model_.geo().has_mtp) return {};
    return fwd_->draft(anchor, pos, n, pending_draft_ids_, pending_draft_conf_);
}

model::Result NemoChonkSession::draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                            const int* n, int count) {
    if (count <= 0) return {};
    if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    if (!fwd_ || model_.config().mtp_depth <= 0 || !model_.geo().has_mtp) {
        for (int i = 0; i < count; ++i) {
            if (auto* s = dynamic_cast<NemoChonkSession*>(peers[i])) {
                s->pending_draft_ids_.clear();
                s->pending_draft_conf_.clear();
            }
        }
        return {};
    }
    std::vector<NemoChonkSession*> ss(static_cast<size_t>(count));
    std::vector<NemoChonkForward*> fwds(static_cast<size_t>(count));
    std::vector<std::vector<int32_t>> out_ids(static_cast<size_t>(count));
    std::vector<std::vector<float>> out_conf(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        ss[static_cast<size_t>(i)] = dynamic_cast<NemoChonkSession*>(peers[i]);
        if (!ss[static_cast<size_t>(i)] || !ss[static_cast<size_t>(i)]->fwd_) {
            return {model::Status::Error, "nemochonk: invalid session in draft_batch"};
        }
        fwds[static_cast<size_t>(i)] = ss[static_cast<size_t>(i)]->fwd_.get();
    }
    if (model::Result res = fwd_->draft_batch(fwds.data(), anchors, pos, n, count, out_ids.data(), out_conf.data());
        !res.ok()) {
        return res;
    }
    for (int i = 0; i < count; ++i) {
        ss[static_cast<size_t>(i)]->pending_draft_ids_ = std::move(out_ids[static_cast<size_t>(i)]);
        ss[static_cast<size_t>(i)]->pending_draft_conf_ = std::move(out_conf[static_cast<size_t>(i)]);
    }
    return {};
}

model::Result NemoChonkSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    const int avail = std::min(max_n, static_cast<int>(pending_draft_ids_.size()));
    n = 0;
    for (int j = 0; j < avail; ++j) {
        if (need && !need(pending_draft_conf_.data(), j, avail)) break;
        ids[n] = pending_draft_ids_[static_cast<size_t>(j)];
        if (conf) conf[n] = pending_draft_conf_[static_cast<size_t>(j)];
        ++n;
    }
    return {};
}

void NemoChonkSession::set_draft_launch_hook(const std::function<void()>* hook) {
    if (fwd_) fwd_->set_draft_launch_hook(hook);
}

model::Result NemoChonkSession::set_logit_bias(const float* bias) {
    if (!fwd_) {
        if (bias == nullptr) return {};
        return {model::Status::Error, "nemochonk: session device state not initialized"};
    }
    return fwd_->set_logit_bias(bias);
}

model::Result NemoChonkSession::copy_logits(int row, float* out) {
    if (!fwd_) return {model::Status::Error, "nemochonk: session device state not initialized"};
    return fwd_->copy_logits(row, out);
}

model::Result NemoChonkSession::resample_row(int row, const float* bias, int32_t& token) {
    if (!fwd_) return {model::Status::Error, "nemochonk: session device state not initialized"};
    return fwd_->resample_row(row, bias, token);
}

model::ModelSession::ExpertCounts NemoChonkSession::expert_counts() const {
    ExpertCounts c;
    if (const core::ExpertTier* t = model_.tier()) {
        c.hits = t->hits();
        c.lookups = t->lookups();
        c.offloaded = t->offloaded();
        c.files = t->file_lookups();
    }
    if (fwd_) {
        c.hits += fwd_->resident_lookups();
        c.lookups += fwd_->resident_lookups();
    }
    return c;
}

std::vector<model::ModelSession::CardExperts> NemoChonkSession::experts_by_card() const {
    std::vector<CardExperts> out;
    if (const core::ExpertTier* t = model_.tier()) {
        for (const core::ExpertTier::CardSlots& cs : t->slots_by_card()) {
            out.push_back({cs.device, cs.slots, cs.bytes});
        }
    } else if (model_.tp_size() > 1 && model_.tp_expert_slots() > 0) {
        out.push_back({model_.device(), model_.tp_expert_slots(), static_cast<int64_t>(model_.tp_expert_bytes())});
    }
    return out;
}

int64_t NemoChonkSession::kv_bytes() const {
    return fwd_ ? static_cast<int64_t>(fwd_->kv_bytes()) : -1;
}

std::string NemoChonkSession::info_words() const {
    const char* vis = model_.config().vision_mode == VisionMode::Dynamic ? "dynamic" : "off";
    const char* head = model_.config().draft_lm_head == DraftLmHeadMode::Q80Screen ? "q80-screen" : "bf16";
    std::ostringstream os;
    os << "arch=nemochonk"
       << " " << (model_.tp() ? model_.tp()->summary() : std::string("tp=1"))
       << " mtp_depth=" << model_.config().mtp_depth
       << " mtp_adaptive=" << (model_.config().mtp_adaptive ? 1 : 0)
       << " draft_head=" << head
       << " shortcut_overlap=" << (model_.config().shortcut_moe_overlap ? 1 : 0)
       << " vision=" << vis
       << " prefix_cache=" << (model_.config().prefix_cache ? 1 : 0);
    return os.str();
}

}  // namespace basalt::models::nemochonk
