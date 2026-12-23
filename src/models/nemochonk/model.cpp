// src/models/nemochonk/model.cpp - NemoChonk model plan/attach: LoadPlan GPU weight placement,
// 4-tier ExpertTier (VRAM LRU + pinned RAM + CPU MXFP4 pool), draft Q8_0 screen head, and dynamic Pixtral vision.
#include "models/nemochonk/model.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/nemochonk/kernels/exl3_linear.hpp"
#include "models/nemochonk/kernels/exl3_lmhead_screen.hpp"
#include "models/nemochonk/kernels/mxfp8_linear.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"
#include "models/nemochonk/overlay.hpp"
#include "models/nemochonk/session.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace basalt::models::nemochonk {
namespace {

constexpr uint64_t kModuleRoom = 256ull << 20;
constexpr uint64_t kScratchRoom = 512ull << 20;
constexpr uint64_t kExpertLendSeg = 256ull << 20;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

}  // namespace

NemoChonkModel::NemoChonkModel(NemoChonkOptions cfg) : cfg_(std::move(cfg)) {}

NemoChonkModel::~NemoChonkModel() {
    tier_.reset();
    draft_tier_.reset();
    for (uint8_t* p : tp_trunk_slabs_) {
        if (p) cudaFree(p);
    }
    tp_trunk_slabs_.clear();
    if (tp_mtp_slab_) {
        cudaFree(tp_mtp_slab_);
        tp_mtp_slab_ = nullptr;
    }
    for (auto& [_, t] : dev_) {
        if (t.ptr) cudaFree(t.ptr);
    }
    if (draft_head_q80_) cudaFree(draft_head_q80_);
    if (draft_head_screen_) cudaFree(draft_head_screen_);
    if (target_head_screen_) cudaFree(target_head_screen_);
    if (h_rows_) cudaFreeHost(h_rows_);
    if (h_act_) cudaFreeHost(h_act_);
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

const std::vector<const uint8_t*>& NemoChonkModel::tp_trunk_expert_ptrs(int moe_idx) const {
    static const std::vector<const uint8_t*> kEmpty;
    if (moe_idx < 0 || moe_idx >= static_cast<int>(tp_trunk_expert_ptrs_.size())) return kEmpty;
    return tp_trunk_expert_ptrs_[static_cast<size_t>(moe_idx)];
}

const DevTensor* NemoChonkModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

int NemoChonkModel::moe_tier_index(int block) const {
    if (block < 0 || block >= static_cast<int>(block_to_moe_idx_.size())) return -1;
    return block_to_moe_idx_[static_cast<size_t>(block)];
}

model::PeerHooks* NemoChonkModel::peer() const { return tier_.get(); }

bool NemoChonkModel::open_tiers(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    block_to_moe_idx_.assign(static_cast<size_t>(g.n_blocks), -1);

    std::vector<core::ExpertTierSpec::Layer> layers;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (!pack_.has_experts(b)) continue;
        const ExpertLayerInfo& ei = pack_.experts[static_cast<size_t>(b)];
        block_to_moe_idx_[static_cast<size_t>(b)] = static_cast<int>(layers.size());
        core::ExpertTierSpec::Layer l;
        l.gu_type = ei.gu_type;
        l.d_type = ei.d_type;
        l.offset = ei.offset;
        l.blob_bytes = ei.blob_bytes;
        l.non_gated = ei.non_gated;
        l.clamped_relu2_limit = g.clamped_relu2_limit;
        layers.push_back(l);
    }
    if (layers.empty()) return true;

    const size_t rows_elems =
        static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(g.n_expert_used) * static_cast<size_t>(g.n_latent);
    if (cudaHostAlloc(&h_rows_, rows_elems * sizeof(float), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&h_rows_dev_, h_rows_, 0) != cudaSuccess) {
        err = "nemochonk: failed to allocate mapped host_rows for CPU expert offload";
        return false;
    }
    const size_t act_elems = static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(g.n_latent);
    if (cudaHostAlloc(&h_act_, act_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "nemochonk: failed to allocate pinned host_act buffer";
        return false;
    }

    core::ExpertTierSpec spec;
    spec.area = "basalt nemochonk";
    spec.name = "nemochonk";
    spec.n_layers = static_cast<int>(layers.size());
    spec.n_expert = g.n_expert;
    spec.top_k = g.n_expert_used;
    spec.n_embd = g.n_latent;
    spec.n_ff = g.n_ff_exp;
    spec.layers = std::move(layers);
    spec.path = pack_.file.path();
    spec.fd = read_fd_;
    spec.range = pack_.experts_range;
    spec.gpus = req.gpus;
    spec.diag_tier_ram = req.diag_tier_ram;
    spec.diag_tier_vram = req.diag_tier_vram;
    spec.diag_tier_frozen = req.diag_tier_frozen;
    spec.vram_reserve_mib = req.vram_reserve_mib;
    spec.peer_reserve_mib = req.peer_reserve_mib;
    spec.expert_cache = req.expert_cache;
    spec.resident_budget = req.resident_budget;
    spec.pool_workers = req.pool_workers;
    spec.pool_affinity = req.pool_affinity;
    spec.pool_affinity_given = req.pool_affinity_given;
    spec.expert_profile = req.expert_profile;
    spec.claims_per_row = kClaimsPerRow;
    spec.victim_half_life = kVictimHalfLife;
    spec.admit_margin = kAdmitMargin;
    // Keep text-only (--vision off) placement unchanged. Under --vision dynamic on discrete GPUs, allow segmented
    // copy lending so tight-VRAM cards can lend base expert slots during image encoding and restore them in
    // images_done(). On integrated/unified-memory GPUs, host RAM and GPU memory share one physical pool, so keep a
    // single expert copy unless the caller explicitly passed --resident-budget-gib (or --diag-tier-ram).
    const bool integrated_gpu = core::current_device_integrated();
    const bool explicit_ram_budget = (req.resident_budget > 0 || req.diag_tier_ram >= 0);
    spec.keep_homes = resolve_keep_homes(cfg_.vision_mode, integrated_gpu, explicit_ram_budget);
    spec.lend_segment = kExpertLendSeg;
    if (cfg_.vision_mode == VisionMode::Dynamic && integrated_gpu && !explicit_ram_budget) {
        basalt::log::info("nemochonk",
                          "integrated unified-memory GPU: --vision dynamic keeps single-copy experts "
                          "(pass --resident-budget-gib to override)");
    }

    tier_ = std::make_unique<core::ExpertTier>(std::move(spec));
    core::ExpertTier::Reserve res;
    res.copies = kScratchRoom;
    res.homes = kScratchRoom;
    res.beside_homes = kScratchRoom;
    res.modules = kModuleRoom;
    if (!tier_->open(res, h_rows_, reads, err)) return false;

    // Optional MTP drafter expert tier (`mtp/experts`, 1 layer x 512 non-gated MXFP4 experts)
    if (g.has_mtp && cfg_.mtp_depth > 0 && pack_.mtp_experts.blob_bytes > 0) {
        core::ExpertTierSpec dspec;
        dspec.area = "basalt nemochonk-mtp";
        dspec.name = "nemochonk-mtp";
        dspec.n_layers = 1;
        dspec.n_expert = g.n_expert;
        dspec.top_k = g.n_expert_used;
        dspec.n_embd = g.n_latent;
        dspec.n_ff = g.n_ff_exp;
        core::ExpertTierSpec::Layer dl;
        dl.gu_type = pack_.mtp_experts.gu_type;
        dl.d_type = pack_.mtp_experts.d_type;
        dl.offset = pack_.mtp_experts.offset;
        dl.blob_bytes = pack_.mtp_experts.blob_bytes;
        dl.non_gated = pack_.mtp_experts.non_gated;
        dl.clamped_relu2_limit = g.clamped_relu2_limit;
        dspec.layers.push_back(dl);
        dspec.path = pack_.file.path();
        dspec.fd = read_fd_;
        dspec.range = pack_.mtp_experts_range;
        dspec.gpus = req.gpus;
        dspec.vram_reserve_mib = req.vram_reserve_mib;
        dspec.pool_workers = req.pool_workers;
        dspec.pool_affinity = req.pool_affinity;
        dspec.pool_affinity_given = req.pool_affinity_given;
        dspec.claims_per_row = kClaimsPerRow;
        dspec.victim_half_life = kVictimHalfLife;
        dspec.admit_margin = kAdmitMargin;
        dspec.keep_homes = true;

        draft_tier_ = std::make_unique<core::ExpertTier>(std::move(dspec));
        if (!draft_tier_->open(res, h_rows_, reads, err)) return false;
    }
    return true;
}

bool NemoChonkModel::build_draft_q80_screen(std::string& err) {
    if (cfg_.draft_lm_head != DraftLmHeadMode::Q80Screen || !pack_.geo.has_mtp || cfg_.mtp_depth <= 0) {
        return true;
    }
    const DevTensor* out_w = tensor("output.weight");
    if (!out_w || !out_w->ptr) return true;
    const int n_in = pack_.geo.n_embd;
    int64_t n_vocab = static_cast<int64_t>(local_n_vocab());
    if (tp_size() == 1 && n_vocab > 98304) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_) == cudaSuccess && sms > 0 && sms < 96) {
            n_vocab = 98304;
        } else if (n_vocab > 131072) {
            // Core BPE prose + code tokens fit in the lower 131,072 entries; capping halves draft screen bandwidth
            // while target verification stays exact over the full vocabulary.
            n_vocab = 131072;
        }
    }
    draft_head_vocab_ = static_cast<int>(n_vocab);
    if (!kernels::q80_screen_supported(n_in)) {
        basalt::log::warn("nemochonk", "q80-screen unsupported for n_embd=%d; falling back to BF16 draft lm_head", n_in);
        cfg_.draft_lm_head = DraftLmHeadMode::Bf16;
        return true;
    }
    const size_t q80_bytes = static_cast<size_t>(n_vocab) * static_cast<size_t>(n_in / 32) * 34u;
    const size_t scr_bytes = kernels::q80_screen_bytes(n_in, n_vocab);
    if (cudaMalloc(&draft_head_q80_, q80_bytes) != cudaSuccess ||
        cudaMalloc(&draft_head_screen_, scr_bytes) != cudaSuccess) {
        if (draft_head_q80_) { cudaFree(draft_head_q80_); draft_head_q80_ = nullptr; }
        if (draft_head_screen_) { cudaFree(draft_head_screen_); draft_head_screen_ = nullptr; }
        basalt::log::warn("nemochonk", "insufficient VRAM for draft q80-screen head (%.1f MiB); using BF16 draft head",
                          static_cast<double>(q80_bytes + scr_bytes) / (1024.0 * 1024.0));
        cfg_.draft_lm_head = DraftLmHeadMode::Bf16;
        return true;
    }
    launch_bf16_to_q8_0_rows(static_cast<const __nv_bfloat16*>(out_w->ptr),
                             static_cast<uint8_t*>(draft_head_q80_), n_vocab, n_in, nullptr);
    kernels::q80_screen_pack(draft_head_q80_, n_in, n_vocab, draft_head_screen_, nullptr);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = "nemochonk: failed building draft q80-screen lm_head";
        return false;
    }
    basalt::log::info("nemochonk", "packed draft-only Q8_0 screening lm_head (%.1f MiB; verify remains exact BF16->FP32)",
                      static_cast<double>(q80_bytes + scr_bytes) / (1024.0 * 1024.0));
    return true;
}

model::Result NemoChonkModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) sessions;
    if (req.paths.empty()) {
        return {model::Status::Error, "nemochonk: no model pack path provided"};
    }
    std::string err;
    if (!open_pack(req.paths[0], pack_, err)) {
        return {model::Status::Error, "nemochonk: " + err};
    }
    if (req.spec == 1) {
        cfg_.mtp_depth = 0;
    } else if (req.spec > 1) {
        cfg_.mtp_depth = std::min(3, req.spec - 1);
    }
    if (req.vision || cfg_.vision_mode == VisionMode::Dynamic) {
        if (pack_.vision_range.empty() || pack_.vision_range.bytes == 0 || pack_.vision_tensors.empty()) {
            return {model::Status::Error, "nemochonk: --vision requested but pack has no vision/pixtral section"};
        }
        cfg_.vision_mode = VisionMode::Dynamic;
    } else {
        cfg_.vision_mode = VisionMode::Off;
    }
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;

    tp_ = req.tp ? req.tp : core::TpComm::single();
    const int tp_ws = tp_size();
    const int tp_r = tp_rank();

    const Geometry& g = pack_.geo;
    if (tp_ws > 1) {
        if ((g.gdp_heads % tp_ws) != 0 || (g.n_heads % tp_ws) != 0 || (g.n_ff_dense % tp_ws) != 0 ||
            (g.n_ff_exp % tp_ws) != 0 || (g.n_vocab % tp_ws) != 0 || ((g.n_ff_exp / tp_ws) % 128) != 0 ||
            ((g.n_ff_dense / tp_ws) % 128) != 0) {
            return {model::Status::Error, "nemochonk: model geometry is not cleanly divisible by --tp " + std::to_string(tp_ws)};
        }
    }
    desc_.arch = kArch;
    desc_.n_layers = g.n_blocks;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_expert_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    max_context_ = req.max_context > 0 ? req.max_context : g.context_length;

    read_fd_ = platform::open_fd_utf8(req.paths[0]);
    if (read_fd_ < 0) {
        return {model::Status::Error, "nemochonk: cannot open pack " + req.paths[0]};
    }
    const int file_id = reads.file_fd(read_fd_);

    // Queue every non-routed trunk + MTP tensor to GPU VRAM via Basalt's LoadPlan (sharded on load when tp_ws > 1).
    uint64_t dense_bytes = 0;
    pending_col_slices_.clear();
    for (const auto& [name, tr] : pack_.tensors) {
        if (name.rfind("mtp.", 0) == 0 && cfg_.mtp_depth <= 0) continue;
        const TensorShardSpec sp = plan_tensor_shard(name, tr.shape, tp_r, tp_ws);

        DevTensor dt;
        dt.name = name;
        dt.type = tr.type;
        dt.shape = tr.shape;
        uint64_t load_off = tr.offset;
        uint64_t load_bytes = tr.bytes;

        if (sp.kind == ShardKind::RowSlice) {
            uint64_t row_bytes = 0, blk_e = 0, blk_b = 0;
            if (!tensor_row_layout(tr.type, tr.shape[0], row_bytes, blk_e, blk_b)) {
                return {model::Status::Error, "nemochonk: unsupported row-slice dtype for " + name};
            }
            dt.shape[1] = sp.count;
            load_off = tr.offset + sp.offset * row_bytes;
            load_bytes = sp.count * row_bytes;
            dt.bytes = load_bytes;
            if (cudaMalloc(&dt.ptr, dt.bytes) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: out of VRAM allocating " + name};
            }
            core::LoadItem it;
            it.file = file_id;
            it.off = load_off;
            it.bytes = load_bytes;
            it.dev = dt.ptr;
            it.device = device_;
            it.conv = core::Conv::Copy;
            reads.add(it);
        } else if (sp.kind == ShardKind::Vec1DSlice) {
            uint64_t elem_row = 0, blk_e = 0, blk_b = 0;
            if (!tensor_row_layout(tr.type, 1, elem_row, blk_e, blk_b)) {
                return {model::Status::Error, "nemochonk: unsupported 1D-slice dtype for " + name};
            }
            dt.shape[0] = sp.count;
            load_off = tr.offset + sp.offset * blk_b;
            load_bytes = sp.count * blk_b;
            dt.bytes = load_bytes;
            if (cudaMalloc(&dt.ptr, dt.bytes) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: out of VRAM allocating " + name};
            }
            core::LoadItem it;
            it.file = file_id;
            it.off = load_off;
            it.bytes = load_bytes;
            it.dev = dt.ptr;
            it.device = device_;
            it.conv = core::Conv::Copy;
            reads.add(it);
        } else if (sp.kind == ShardKind::ColSlice) {
            uint64_t full_row_b = 0, blk_e = 0, blk_b = 0;
            if (!tensor_row_layout(tr.type, tr.shape[0], full_row_b, blk_e, blk_b) ||
                (sp.offset % blk_e) != 0 || (sp.count % blk_e) != 0) {
                return {model::Status::Error, "nemochonk: unsupported col-slice alignment for " + name};
            }
            const uint64_t n_rows = tr.shape[1];
            const uint64_t shard_col_off = (sp.offset / blk_e) * blk_b;
            const uint64_t shard_row_b = (sp.count / blk_e) * blk_b;
            dt.shape[0] = sp.count;
            dt.bytes = n_rows * shard_row_b;
            if (cudaMalloc(&dt.ptr, dt.bytes) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: out of VRAM allocating " + name};
            }
            pending_col_slices_.push_back({name, tr.offset, tr.bytes, n_rows, full_row_b, shard_col_off, shard_row_b, dt.ptr});
        } else {
            dt.bytes = tr.bytes;
            if (cudaMalloc(&dt.ptr, dt.bytes) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: out of VRAM allocating " + name};
            }
            core::LoadItem it;
            it.file = file_id;
            it.off = tr.offset;
            it.bytes = tr.bytes;
            it.dev = dt.ptr;
            it.device = device_;
            it.conv = core::Conv::Copy;
            reads.add(it);
        }
        dense_bytes += dt.bytes;
        dev_.emplace(name, std::move(dt));
    }

    // TP=1: open 4-tier ExpertTier unchanged; TP>1: map MoE blocks and load sharded resident MXFP4 slabs in attach().
    if (tp_ws == 1) {
        if (!open_tiers(req, reads, err)) {
            return {model::Status::Error, err};
        }
    } else {
        block_to_moe_idx_.assign(static_cast<size_t>(g.n_blocks), -1);
        int moe_i = 0;
        for (int b = 0; b < g.n_blocks; ++b) {
            if (pack_.has_experts(b)) block_to_moe_idx_[static_cast<size_t>(b)] = moe_i++;
        }
    }

    const char* vis_label = cfg_.vision_mode == VisionMode::Dynamic ? "dynamic" : "off";
    const char* head_label = cfg_.draft_lm_head == DraftLmHeadMode::Q80Screen ? "q80-screen" : "bf16";
    basalt::log::info("nemochonk",
                      "planned %d blocks (%s), %zu non-routed tensors (%.2f GiB), mtp_depth=%d adaptive=%d draft_head=%s "
                      "shortcut_overlap=%d vision=%s prefix_cache=%d",
                      g.n_blocks, tp_->summary().c_str(), dev_.size(),
                      static_cast<double>(dense_bytes) / (1024.0 * 1024.0 * 1024.0),
                      cfg_.mtp_depth, cfg_.mtp_adaptive ? 1 : 0, head_label,
                      cfg_.shortcut_moe_overlap ? 1 : 0, vis_label, cfg_.prefix_cache ? 1 : 0);
    return {};
}

bool NemoChonkModel::apply_trunk_overlay(std::string& err) {
    if (cfg_.trunk_overlay.empty()) return true;
    if (tp_size() > 1) {
        err = "nemochonk: --trunk-overlay is currently supported for single-GPU (tp=1) only";
        return false;
    }

    TrunkOverlay ov;
    if (!open_trunk_overlay(cfg_.trunk_overlay, ov, err)) {
        err = "nemochonk: " + err;
        return false;
    }
    const int ov_fd = platform::open_fd_utf8(cfg_.trunk_overlay);
    if (ov_fd < 0) {
        err = "nemochonk: cannot open trunk overlay '" + cfg_.trunk_overlay + "'";
        return false;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() {
            if (fd >= 0) platform::close_fd(fd);
        }
    } guard{ov_fd};

    uint64_t max_k2_8_trellis = 0;
    for (const auto& t : ov.tensors) {
        if (t.k2 == 8 && t.trellis_bytes > max_k2_8_trellis) max_k2_8_trellis = t.trellis_bytes;
    }
    void* repack_tmp = nullptr;
    if (max_k2_8_trellis > 0 && cudaMalloc(&repack_tmp, max_k2_8_trellis) != cudaSuccess) {
        err = "nemochonk: out of VRAM allocating EXL3 repack scratch";
        return false;
    }
    struct CudaPtrGuard {
        void* ptr;
        ~CudaPtrGuard() {
            if (ptr) cudaFree(ptr);
        }
    } repack_guard{repack_tmp};

    auto upload_exl3 = [&](const OverlayTensor& t, void*& dev_ptr_out, uint64_t& bytes_out) -> bool {
        std::vector<uint8_t> host_buf;
        if (!read_overlay_tensor_host(ov_fd, t, host_buf, err)) {
            err = "nemochonk: " + err;
            return false;
        }
        const Exl3DevLayout L = exl3_dev_layout(t.k2, t.n_in, t.n_out);
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, L.total_bytes) != cudaSuccess) {
            err = "nemochonk: out of VRAM allocating overlay tensor " + t.name;
            return false;
        }
        if (cudaMemcpy(ptr, host_buf.data(), static_cast<size_t>(L.total_bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            err = "nemochonk: H2D failed for overlay tensor " + t.name;
            return false;
        }
        if (t.k2 == 8) {
            launch_exl3_k2_8_repack_v8(
                static_cast<const uint32_t*>(ptr),
                static_cast<uint32_t*>(repack_tmp),
                static_cast<int>(t.n_out), static_cast<int>(t.n_in), nullptr);
            cudaMemcpy(ptr, repack_tmp, static_cast<size_t>(L.trellis_bytes), cudaMemcpyDeviceToDevice);
        }
        dev_ptr_out = ptr;
        bytes_out = L.total_bytes;
        return true;
    };

    auto ends_with = [](const std::string& s, const char* suf) -> bool {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };

    int applied = 0;
    uint64_t overlay_dev_bytes = 0;
    int head_k2 = 0;

    for (const auto& t : ov.tensors) {
        if (t.name.rfind("mtp.", 0) == 0 && cfg_.mtp_depth <= 0) continue;

        if (ends_with(t.name, ".gdp_qkvz.weight")) {
            const std::string pfx = t.name.substr(0, t.name.size() - std::strlen("gdp_qkvz.weight"));
            static const char* kQkvz[4] = {"gdp_q.weight", "gdp_k.weight", "gdp_v.weight", "gdp_gate.weight"};
            uint64_t sum_rows = 0;
            for (const char* suf : kQkvz) {
                const DevTensor* p = tensor(pfx + suf);
                if (!p || !p->ptr || p->shape.size() < 2 || p->shape[0] != t.n_in) {
                    err = "nemochonk: overlay " + t.name + " mismatches base tensor " + pfx + suf;
                    return false;
                }
                sum_rows += p->shape[1];
            }
            if (sum_rows != t.n_out) {
                err = "nemochonk: overlay " + t.name + " row count mismatch";
                return false;
            }
            const DevTensor* w_dec = tensor(pfx + "gdp_decay.weight");
            const DevTensor* w_beta = tensor(pfx + "gdp_beta.weight");
            if (!w_dec || !w_beta || !w_dec->ptr || !w_beta->ptr || w_dec->type != 30 || w_beta->type != 30) {
                err = "nemochonk: missing BF16 gdp_decay/gdp_beta for overlay " + t.name;
                return false;
            }
            const uint64_t db_rows = w_dec->shape[1] + w_beta->shape[1];
            const uint64_t db_bf16_bytes = w_dec->bytes + w_beta->bytes;
            void* db_bf16 = nullptr;
            if (cudaMalloc(&db_bf16, db_bf16_bytes) != cudaSuccess) {
                err = "nemochonk: out of VRAM allocating " + pfx + "gdp_db.weight";
                return false;
            }
            cudaMemcpy(db_bf16, w_dec->ptr, w_dec->bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy(static_cast<uint8_t*>(db_bf16) + w_dec->bytes, w_beta->ptr, w_beta->bytes, cudaMemcpyDeviceToDevice);

            DevTensor db_dt;
            db_dt.name = pfx + "gdp_db.weight";
            db_dt.shape = {t.n_in, db_rows};
            if (cfg_.pack_gdp_mxfp8 && (t.n_in % 128) == 0) {
                const uint64_t mx8_bytes = db_rows * (t.n_in / 128) * 132ull;
                void* mx8_ptr = nullptr;
                if (cudaMalloc(&mx8_ptr, mx8_bytes) == cudaSuccess) {
                    launch_bf16_to_mxfp8_planar_pack(
                        static_cast<const __nv_bfloat16*>(db_bf16),
                        static_cast<uint8_t*>(mx8_ptr),
                        static_cast<int>(db_rows), static_cast<int>(t.n_in), nullptr);
                    cudaDeviceSynchronize();
                    cudaFree(db_bf16);
                    db_dt.ptr = mx8_ptr;
                    db_dt.type = 46;
                    db_dt.bytes = mx8_bytes;
                } else {
                    db_dt.ptr = db_bf16;
                    db_dt.type = 30;
                    db_dt.bytes = db_bf16_bytes;
                }
            } else {
                db_dt.ptr = db_bf16;
                db_dt.type = 30;
                db_dt.bytes = db_bf16_bytes;
            }

            void* exl3_ptr = nullptr;
            uint64_t exl3_bytes = 0;
            if (!upload_exl3(t, exl3_ptr, exl3_bytes)) {
                cudaFree(db_dt.ptr);
                return false;
            }

            for (const char* suf : {"gdp_q.weight", "gdp_k.weight", "gdp_v.weight", "gdp_gate.weight",
                                    "gdp_decay.weight", "gdp_beta.weight"}) {
                auto it = dev_.find(pfx + suf);
                if (it != dev_.end()) {
                    if (it->second.ptr) cudaFree(it->second.ptr);
                    dev_.erase(it);
                }
            }
            dev_.emplace(db_dt.name, std::move(db_dt));

            DevTensor dt;
            dt.name = t.name;
            dt.ptr = exl3_ptr;
            dt.type = t.type;
            dt.bytes = exl3_bytes;
            dt.shape = {t.n_in, t.n_out};
            dev_.emplace(dt.name, std::move(dt));
            overlay_dev_bytes += exl3_bytes;
            ++applied;
            continue;
        }

        if (ends_with(t.name, ".attn_qkv.weight")) {
            const std::string pfx = t.name.substr(0, t.name.size() - std::strlen("attn_qkv.weight"));
            const DevTensor* wq = tensor(pfx + "attn_q.weight");
            const DevTensor* wk = tensor(pfx + "attn_k.weight");
            const DevTensor* wv = tensor(pfx + "attn_v.weight");
            if (!wq || !wk || !wv || wq->shape.size() < 2 || wk->shape.size() < 2 || wv->shape.size() < 2 ||
                wq->shape[0] != t.n_in || (wq->shape[1] + wk->shape[1] + wv->shape[1]) != t.n_out) {
                err = "nemochonk: overlay " + t.name + " mismatches base attn_q/k/v";
                return false;
            }
            const uint64_t q_rows = wq->shape[1];
            const uint64_t kv_rows = wk->shape[1] + wv->shape[1];
            void* exl3_ptr = nullptr;
            uint64_t exl3_bytes = 0;
            if (!upload_exl3(t, exl3_ptr, exl3_bytes)) return false;

            // For MTP DSA, also build the 128-aligned [k|v] slice so advance_mtp_kv skips Q projection.
            if (pfx == "mtp.0." && (q_rows % 128) == 0 && (kv_rows % 128) == 0) {
                const Exl3DevLayout L_full = exl3_dev_layout(t.k2, t.n_in, t.n_out);
                const Exl3DevLayout L_kv = exl3_dev_layout(t.k2, t.n_in, kv_rows);
                const uint64_t q_trellis_bytes = (q_rows * t.n_in * static_cast<uint64_t>(t.k2)) / 16ull;
                void* kv_ptr = nullptr;
                if (cudaMalloc(&kv_ptr, L_kv.total_bytes) == cudaSuccess) {
                    cudaMemcpy(kv_ptr, static_cast<const uint8_t*>(exl3_ptr) + q_trellis_bytes,
                               static_cast<size_t>(L_kv.trellis_bytes), cudaMemcpyDeviceToDevice);
                    cudaMemcpy(static_cast<uint8_t*>(kv_ptr) + L_kv.suh_off,
                               static_cast<const uint8_t*>(exl3_ptr) + L_full.suh_off,
                               static_cast<size_t>(L_kv.suh_bytes), cudaMemcpyDeviceToDevice);
                    cudaMemcpy(static_cast<uint8_t*>(kv_ptr) + L_kv.svh_off,
                               static_cast<const uint8_t*>(exl3_ptr) + L_full.svh_off + q_rows * 2ull,
                               static_cast<size_t>(L_kv.svh_bytes), cudaMemcpyDeviceToDevice);
                    DevTensor kv_dt;
                    kv_dt.name = pfx + "attn_kv.weight";
                    kv_dt.ptr = kv_ptr;
                    kv_dt.type = t.type;
                    kv_dt.bytes = L_kv.total_bytes;
                    kv_dt.shape = {t.n_in, kv_rows};
                    dev_.emplace(kv_dt.name, std::move(kv_dt));
                }
            }

            for (const char* suf : {"attn_q.weight", "attn_k.weight", "attn_v.weight"}) {
                auto it = dev_.find(pfx + suf);
                if (it != dev_.end()) {
                    if (it->second.ptr) cudaFree(it->second.ptr);
                    dev_.erase(it);
                }
            }
            DevTensor dt;
            dt.name = t.name;
            dt.ptr = exl3_ptr;
            dt.type = t.type;
            dt.bytes = exl3_bytes;
            dt.shape = {t.n_in, t.n_out};
            dev_.emplace(dt.name, std::move(dt));
            overlay_dev_bytes += exl3_bytes;
            ++applied;
            continue;
        }

        auto it = dev_.find(t.name);
        if (it == dev_.end() || !it->second.ptr || it->second.shape.size() < 2 ||
            it->second.shape[0] != t.n_in || it->second.shape[1] != t.n_out) {
            err = "nemochonk: overlay tensor '" + t.name + "' does not match any base tensor";
            return false;
        }
        void* exl3_ptr = nullptr;
        uint64_t exl3_bytes = 0;
        if (!upload_exl3(t, exl3_ptr, exl3_bytes)) return false;
        cudaFree(it->second.ptr);
        it->second.ptr = exl3_ptr;
        it->second.type = t.type;
        it->second.bytes = exl3_bytes;
        if (t.name == "output.weight") head_k2 = t.k2;
        overlay_dev_bytes += exl3_bytes;
        ++applied;
    }

    cudaDeviceSynchronize();
    has_trunk_overlay_ = (applied > 0);
    if (head_k2 > 0) {
        basalt::log::info("nemochonk", "loaded calibrated EXL3 trunk overlay (%d tensors, %.2f GB, lm_head=%.1f bpw) from %s",
                          applied, static_cast<double>(overlay_dev_bytes) / 1e9,
                          static_cast<double>(head_k2) * 0.5, cfg_.trunk_overlay.c_str());

        // Build compact 1-bit coarse target lm_head screen (108 MiB for 262144x3072) when VRAM has headroom.
        const DevTensor* out_dt = tensor("output.weight");
        if (out_dt != nullptr && out_dt->ptr != nullptr && out_dt->shape.size() >= 2) {
            const int K = static_cast<int>(out_dt->shape[0]);
            const int N = static_cast<int>(out_dt->shape[1]);
            const int n_ob = N / 128;
            if ((head_k2 == 8 || head_k2 == 12) && (N % 128) == 0 && n_ob <= 2048 && (K % 512) == 0) {
                const size_t scr_bytes = exl3_lmhead_screen_bytes(N, K);
                constexpr int kChunkOb = 64;
                const size_t tmp_bytes = static_cast<size_t>(kChunkOb) * 128u * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    free_b > scr_bytes + tmp_bytes + (512ull << 20)) {
                    __nv_bfloat16* tmp_bf16 = nullptr;
                    if (cudaMalloc(&target_head_screen_, scr_bytes) == cudaSuccess &&
                        cudaMalloc(&tmp_bf16, tmp_bytes) == cudaSuccess) {
                        for (int ob = 0; ob < n_ob; ob += kChunkOb) {
                            const int cur = std::min(kChunkOb, n_ob - ob);
                            launch_exl3_dequant_blocks_to_bf16(out_dt->ptr, tmp_bf16, head_k2, ob, cur, N, K, nullptr);
                            launch_exl3_lmhead_screen_pack_chunk(tmp_bf16, target_head_screen_, ob, cur, N, K, nullptr);
                        }
                        if (cudaDeviceSynchronize() == cudaSuccess) {
                            basalt::log::info("nemochonk",
                                              "packed 2-stage 1-bit target lm_head screen (%.1f MiB, top-%d blocks)",
                                              static_cast<double>(scr_bytes) / (1024.0 * 1024.0),
                                              kExl3LmHeadScreenTopBlocks);
                        } else {
                            cudaFree(target_head_screen_);
                            target_head_screen_ = nullptr;
                        }
                    } else if (target_head_screen_ != nullptr) {
                        cudaFree(target_head_screen_);
                        target_head_screen_ = nullptr;
                    }
                    if (tmp_bf16 != nullptr) cudaFree(tmp_bf16);
                }
            }
        }
    } else {
        basalt::log::info("nemochonk", "loaded calibrated EXL3 trunk overlay (%d tensors, %.2f GB, lm_head=MXFP8) from %s",
                          applied, static_cast<double>(overlay_dev_bytes) / 1e9, cfg_.trunk_overlay.c_str());
    }
    return true;
}

bool NemoChonkModel::fuse_gdp_inputs(std::string& err) {
    static const char* kParts[6] = {
        "gdp_q.weight", "gdp_k.weight", "gdp_v.weight",
        "gdp_gate.weight", "gdp_decay.weight", "gdp_beta.weight",
    };
    const Geometry& g = pack_.geo;
    int fused_count = 0;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (g.blocks[static_cast<size_t>(b)].mixer != MixerKind::Gdp) continue;
        const std::string pfx = "blk." + std::to_string(b) + ".";
        if (tensor(pfx + "gdp_qkvz.weight") != nullptr) continue;
        uint64_t total_bytes = 0;
        uint64_t total_rows = 0;
        const DevTensor* parts[6] = {};
        for (int i = 0; i < 6; ++i) {
            parts[i] = tensor(pfx + kParts[i]);
            if (!parts[i] || !parts[i]->ptr || parts[i]->type != 30) {
                err = "nemochonk: missing BF16 GDP input weight " + pfx + kParts[i];
                return false;
            }
            total_bytes += parts[i]->bytes;
            if (parts[i]->shape.size() >= 2) total_rows += parts[i]->shape[1];
        }
        void* fused_ptr = nullptr;
        if (cudaMalloc(&fused_ptr, total_bytes) != cudaSuccess) {
            // Non-fatal fallback: keep unfused tensors if VRAM is tight
            return true;
        }
        uint64_t off = 0;
        for (int i = 0; i < 6; ++i) {
            cudaMemcpy(static_cast<uint8_t*>(fused_ptr) + off, parts[i]->ptr, parts[i]->bytes, cudaMemcpyDeviceToDevice);
            off += parts[i]->bytes;
        }
        for (int i = 0; i < 6; ++i) {
            auto it = dev_.find(pfx + kParts[i]);
            if (it != dev_.end()) {
                if (it->second.ptr) cudaFree(it->second.ptr);
                dev_.erase(it);
            }
        }
        DevTensor dt;
        dt.name = pfx + "gdp_in.weight";
        dt.shape = {static_cast<uint64_t>(g.n_embd), total_rows};
        if (cfg_.pack_gdp_mxfp8 && (g.n_embd % 128 == 0)) {
            const uint64_t mx8_bytes = total_rows * static_cast<uint64_t>(g.n_embd / 128) * 132ull;
            void* mx8_ptr = nullptr;
            if (cudaMalloc(&mx8_ptr, mx8_bytes) == cudaSuccess) {
                launch_bf16_to_mxfp8_planar_pack(
                    static_cast<const __nv_bfloat16*>(fused_ptr),
                    static_cast<uint8_t*>(mx8_ptr),
                    static_cast<int>(total_rows), g.n_embd, nullptr);
                cudaDeviceSynchronize();
                cudaFree(fused_ptr);
                dt.ptr = mx8_ptr;
                dt.type = 46;
                dt.bytes = mx8_bytes;
            } else {
                dt.ptr = fused_ptr;
                dt.type = 30;
                dt.bytes = total_bytes;
            }
        } else {
            dt.ptr = fused_ptr;
            dt.type = 30;
            dt.bytes = total_bytes;
        }
        dev_.emplace(dt.name, std::move(dt));
        ++fused_count;
    }
    if (fused_count > 0) {
        basalt::log::info("nemochonk", "fused 6 BF16 GDP input projections -> 1 %s matrix across %d GDP blocks",
                          cfg_.pack_gdp_mxfp8 ? "planar MXFP8" : "BF16", fused_count);
    }
    return true;
}

bool NemoChonkModel::repack_mxfp8_planar(std::string& err) {
    auto already_planar = [](const std::string& name) -> bool {
        return (name.size() >= 13 && name.compare(name.size() - 13, 13, "gdp_in.weight") == 0) ||
               (name.size() >= 13 && name.compare(name.size() - 13, 13, "gdp_db.weight") == 0);
    };
    uint64_t max_bytes = 0;
    for (const auto& [name, dt] : dev_) {
        if (dt.type != 46 || !dt.ptr || dt.shape.size() < 2) continue;
        if (already_planar(name)) continue;
        if (dt.bytes > max_bytes) max_bytes = dt.bytes;
    }
    if (max_bytes == 0) return true;

    void* scratch = nullptr;
    if (cudaMalloc(&scratch, max_bytes) != cudaSuccess) {
        err = "nemochonk: out of VRAM allocating planar MXFP8 repack scratch";
        return false;
    }
    int count = 0;
    for (auto& [name, dt] : dev_) {
        if (dt.type != 46 || !dt.ptr || dt.shape.size() < 2) continue;
        if (already_planar(name)) continue;
        const int K = static_cast<int>(dt.shape[0]);
        const int N = static_cast<int>(dt.shape[1]);
        const uint64_t expect = static_cast<uint64_t>(N) * static_cast<uint64_t>(K / 128) * 132ull;
        if ((K % 128) != 0 || dt.bytes != expect) continue;
        launch_mxfp8_repack_planar(
            static_cast<const uint8_t*>(dt.ptr), static_cast<uint8_t*>(scratch), N, K, nullptr);
        cudaMemcpy(dt.ptr, scratch, dt.bytes, cudaMemcpyDeviceToDevice);
        ++count;
    }
    cudaDeviceSynchronize();
    cudaFree(scratch);
    if (count > 0) {
        basalt::log::info("nemochonk", "repacked %d block_mxfp8 tensors to 32B-aligned planar MXFP8 (0 extra VRAM)", count);
    }
    return true;
}

bool NemoChonkModel::fuse_dsa_qkv(std::string& err) {
    (void) err;
    auto concat_planar = [&](const std::vector<const DevTensor*>& parts, const std::string& out_name) -> bool {
        if (parts.empty()) return false;
        const int K = static_cast<int>(parts[0]->shape[0]);
        if ((K % 128) != 0) return false;
        uint64_t total_n = 0;
        for (const DevTensor* p : parts) {
            if (!p || !p->ptr || p->type != 46 || p->shape.size() < 2 || static_cast<int>(p->shape[0]) != K) return false;
            total_n += p->shape[1];
        }
        const uint64_t codes_bytes = total_n * static_cast<uint64_t>(K);
        const uint64_t scales_bytes = total_n * static_cast<uint64_t>(K / 32);
        const uint64_t total_bytes = codes_bytes + scales_bytes;
        void* dst = nullptr;
        if (cudaMalloc(&dst, total_bytes) != cudaSuccess) return false;

        uint64_t c_off = 0;
        uint64_t s_off = codes_bytes;
        for (const DevTensor* p : parts) {
            const uint64_t n = p->shape[1];
            const uint64_t cb = n * static_cast<uint64_t>(K);
            const uint64_t sb = n * static_cast<uint64_t>(K / 32);
            cudaMemcpy(static_cast<uint8_t*>(dst) + c_off, p->ptr, cb, cudaMemcpyDeviceToDevice);
            cudaMemcpy(static_cast<uint8_t*>(dst) + s_off, static_cast<const uint8_t*>(p->ptr) + cb, sb, cudaMemcpyDeviceToDevice);
            c_off += cb;
            s_off += sb;
        }
        DevTensor dt;
        dt.name = out_name;
        dt.type = 46;
        dt.shape = {static_cast<uint64_t>(K), total_n};
        dt.bytes = total_bytes;
        dt.ptr = dst;
        dev_.emplace(out_name, std::move(dt));
        return true;
    };

    auto fuse_prefix = [&](const std::string& pfx, bool also_kv) -> bool {
        const DevTensor* q = tensor(pfx + "attn_q.weight");
        const DevTensor* k = tensor(pfx + "attn_k.weight");
        const DevTensor* v = tensor(pfx + "attn_v.weight");
        if (!q || !k || !v) return false;
        if (!concat_planar({q, k, v}, pfx + "attn_qkv.weight")) return false;
        if (also_kv) {
            concat_planar({k, v}, pfx + "attn_kv.weight");
        }
        for (const char* suf : {"attn_q.weight", "attn_k.weight", "attn_v.weight"}) {
            auto it = dev_.find(pfx + suf);
            if (it != dev_.end()) {
                if (it->second.ptr) cudaFree(it->second.ptr);
                dev_.erase(it);
            }
        }
        return true;
    };

    int fused = 0;
    const Geometry& g = pack_.geo;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (g.blocks[static_cast<size_t>(b)].mixer != MixerKind::Dsa) continue;
        if (fuse_prefix("blk." + std::to_string(b) + ".", /*also_kv=*/false)) ++fused;
    }
    if (g.has_mtp && cfg_.mtp_depth > 0) {
        if (fuse_prefix("mtp.0.", /*also_kv=*/true)) ++fused;
    }
    if (fused > 0) {
        cudaDeviceSynchronize();
        basalt::log::info("nemochonk", "fused attn_q/k/v -> planar MXFP8 attn_qkv across %d DSA layers", fused);
    }
    return true;
}

bool NemoChonkModel::pack_output_and_bf16_planar(std::string& err) {
    (void) err;
    auto pack_one = [&](const std::string& name, uint64_t* packed_bytes_out = nullptr) -> bool {
        auto it = dev_.find(name);
        if (it == dev_.end() || !it->second.ptr || it->second.type != 30 || it->second.shape.size() < 2) return false;
        const int K = static_cast<int>(it->second.shape[0]);
        const int N = static_cast<int>(it->second.shape[1]);
        if ((K % 128) != 0) return false;
        const uint64_t mx8_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K / 128) * 132ull;
        void* mx8_ptr = nullptr;
        if (cudaMalloc(&mx8_ptr, mx8_bytes) != cudaSuccess) return false;
        launch_bf16_to_mxfp8_planar_pack(
            static_cast<const __nv_bfloat16*>(it->second.ptr),
            static_cast<uint8_t*>(mx8_ptr), N, K, nullptr);
        cudaDeviceSynchronize();
        cudaFree(it->second.ptr);
        it->second.ptr = mx8_ptr;
        it->second.type = 46;
        it->second.bytes = mx8_bytes;
        if (packed_bytes_out) *packed_bytes_out = mx8_bytes;
        return true;
    };

    if (cfg_.pack_output_mxfp8) {
        uint64_t out_bytes = 0;
        if (pack_one("output.weight", &out_bytes)) {
            basalt::log::info("nemochonk", "packed output.weight BF16 -> planar MXFP8 (%.2f GB, exact W8A16 decode)",
                              static_cast<double>(out_bytes) / 1e9);
        }
    }
    if (cfg_.pack_bf16_linears_mxfp8) {
        int packed = 0;
        const Geometry& g = pack_.geo;
        for (int b = 0; b < g.n_blocks; ++b) {
            const std::string pfx = "blk." + std::to_string(b) + ".";
            if (g.blocks[static_cast<size_t>(b)].mixer == MixerKind::Gdp) {
                if (pack_one(pfx + "gdp_o.weight")) ++packed;
            }
            if (g.blocks[static_cast<size_t>(b)].ffn == FfnKind::Moe) {
                if (pack_one(pfx + "ffn_routed_down.weight")) ++packed;
                if (pack_one(pfx + "ffn_routed_up.weight")) ++packed;
            }
        }
        if (g.has_mtp) {
            if (pack_one("mtp.linear.weight")) ++packed;
            if (pack_one("mtp.0.ffn_routed_down.weight")) ++packed;
            if (pack_one("mtp.0.ffn_routed_up.weight")) ++packed;
        }
        if (packed > 0) {
            basalt::log::info("nemochonk", "packed %d BF16 trunk linears (gdp_o/routed_down/up) -> planar MXFP8", packed);
        }
    }
    return true;
}

bool NemoChonkModel::load_col_sliced_tensors(std::string& err) {
    if (pending_col_slices_.empty()) return true;
    uint64_t max_full = 0, max_shard = 0;
    for (const auto& p : pending_col_slices_) {
        max_full = std::max(max_full, p.full_bytes);
        max_shard = std::max(max_shard, p.n_rows * p.shard_row_bytes);
    }
    std::vector<uint8_t> raw(static_cast<size_t>(max_full));
    std::vector<uint8_t> sliced(static_cast<size_t>(max_shard));

    for (const auto& p : pending_col_slices_) {
        if (!platform::pread_all(read_fd_, raw.data(), static_cast<size_t>(p.full_bytes), p.file_off)) {
            err = "nemochonk: failed reading col-sliced tensor " + p.name;
            return false;
        }
        for (uint64_t r = 0; r < p.n_rows; ++r) {
            std::memcpy(sliced.data() + r * p.shard_row_bytes,
                        raw.data() + r * p.full_row_bytes + p.shard_col_byte_off,
                        static_cast<size_t>(p.shard_row_bytes));
        }
        const size_t shard_bytes = static_cast<size_t>(p.n_rows * p.shard_row_bytes);
        if (cudaMemcpy(p.dev_ptr, sliced.data(), shard_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "nemochonk: H2D failed for col-sliced tensor " + p.name;
            return false;
        }
    }
    basalt::log::info("nemochonk", "loaded & col-sliced %zu row-parallel tensors for TP rank %d/%d",
                      pending_col_slices_.size(), tp_rank(), tp_size());
    pending_col_slices_.clear();
    return true;
}

bool NemoChonkModel::load_tp_experts(std::string& err) {
    if (tp_size() <= 1) return true;
    const Geometry& g = pack_.geo;
    const ExpertShardSpec es = plan_expert_shard(g.n_latent, g.n_ff_exp, tp_rank(), tp_size());

    auto load_one_layer = [&](uint64_t section_off, const ExpertLayerInfo& ei,
                              uint8_t*& out_slab, std::vector<const uint8_t*>& out_ptrs) -> bool {
        const size_t n_exp = static_cast<size_t>(g.n_expert);
        const size_t slab_bytes = n_exp * static_cast<size_t>(es.blob_bytes);
        if (cudaMalloc(&out_slab, slab_bytes) != cudaSuccess) {
            err = "nemochonk: out of VRAM allocating TP-sharded expert slab";
            return false;
        }
        out_ptrs.resize(n_exp);
        for (size_t e = 0; e < n_exp; ++e) {
            out_ptrs[e] = out_slab + e * static_cast<size_t>(es.blob_bytes);
        }

        // Parallel host pread + intra-expert W1/W2 slice into pinned staging -> H2D
        std::vector<uint8_t> host_slab(slab_bytes);
        const int n_threads = std::min(8, g.n_expert);
        std::atomic<int> next_e{0};
        std::atomic<bool> failed{false};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&] {
                std::vector<uint8_t> w2_raw(static_cast<size_t>(g.n_latent) * static_cast<size_t>(es.w2_full_row));
                for (;;) {
                    const int e = next_e.fetch_add(1);
                    if (e >= g.n_expert || failed.load()) break;
                    const uint64_t blob_off = section_off + ei.offset + static_cast<uint64_t>(e) * ei.blob_bytes;
                    uint8_t* dst = host_slab.data() + static_cast<size_t>(e) * static_cast<size_t>(es.blob_bytes);
                    // 1. Contiguous W1 row slice [n_ff_local, n_latent]
                    if (!platform::pread_all(read_fd_, dst, static_cast<size_t>(es.w1_bytes), blob_off + es.w1_src_off)) {
                        failed.store(true);
                        break;
                    }
                    // 2. W2 col slice [n_latent, n_ff_local]
                    if (!platform::pread_all(read_fd_, w2_raw.data(), w2_raw.size(), blob_off + es.w2_src_base)) {
                        failed.store(true);
                        break;
                    }
                    uint8_t* w2_dst = dst + es.w1_bytes;
                    for (int r = 0; r < g.n_latent; ++r) {
                        std::memcpy(w2_dst + static_cast<size_t>(r) * static_cast<size_t>(es.w2_row_bytes),
                                    w2_raw.data() + static_cast<size_t>(r) * static_cast<size_t>(es.w2_full_row) + es.w2_row_off,
                                    static_cast<size_t>(es.w2_row_bytes));
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        if (failed.load()) {
            err = "nemochonk: failed reading TP-sharded expert layer from pack";
            return false;
        }
        if (cudaMemcpy(out_slab, host_slab.data(), slab_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "nemochonk: H2D failed for TP-sharded expert slab";
            return false;
        }
        tp_expert_total_bytes_ += static_cast<uint64_t>(slab_bytes);
        tp_expert_total_slots_ += static_cast<int64_t>(g.n_expert);
        return true;
    };

    tp_trunk_slabs_.clear();
    tp_trunk_expert_ptrs_.clear();
    tp_expert_total_bytes_ = 0;
    tp_expert_total_slots_ = 0;

    for (int b = 0; b < g.n_blocks; ++b) {
        if (!pack_.has_experts(b)) continue;
        uint8_t* slab = nullptr;
        std::vector<const uint8_t*> ptrs;
        if (!load_one_layer(pack_.experts_range.offset, pack_.experts[static_cast<size_t>(b)], slab, ptrs)) {
            if (slab) cudaFree(slab);
            return false;
        }
        tp_trunk_slabs_.push_back(slab);
        tp_trunk_expert_ptrs_.push_back(std::move(ptrs));
    }

    if (g.has_mtp && cfg_.mtp_depth > 0 && pack_.mtp_experts.blob_bytes > 0) {
        if (!load_one_layer(pack_.mtp_experts_range.offset, pack_.mtp_experts, tp_mtp_slab_, tp_mtp_expert_ptrs_)) {
            return false;
        }
    }

    basalt::log::info("nemochonk", "loaded %zu trunk + %d MTP intra-expert TP=%d MXFP4 slabs (n_ff_exp=%d, %.2f GiB VRAM)",
                      tp_trunk_slabs_.size(), tp_mtp_slab_ ? 1 : 0, tp_size(), es.n_ff_local,
                      static_cast<double>(tp_expert_total_bytes_) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

model::Result NemoChonkModel::attach(const model::LoadRequest& req,
                                     std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (tp_size() == 1) {
        if (tier_ && !tier_->attach(err)) {
            return {model::Status::Error, "nemochonk: trunk tier attach: " + err};
        }
        if (draft_tier_ && !draft_tier_->attach(err)) {
            return {model::Status::Error, "nemochonk: mtp tier attach: " + err};
        }
    } else {
        if (!load_col_sliced_tensors(err)) {
            return {model::Status::Error, err};
        }
        if (!load_tp_experts(err)) {
            return {model::Status::Error, err};
        }
    }
    if (!build_draft_q80_screen(err)) {
        return {model::Status::Error, err};
    }
    if (!apply_trunk_overlay(err)) {
        return {model::Status::Error, err};
    }
    if (!fuse_gdp_inputs(err)) {
        return {model::Status::Error, err};
    }
    if (!repack_mxfp8_planar(err)) {
        return {model::Status::Error, err};
    }
    if (!fuse_dsa_qkv(err)) {
        return {model::Status::Error, err};
    }
    if (!pack_output_and_bf16_planar(err)) {
        return {model::Status::Error, err};
    }

    const int n_sess = req.sessions > 0 ? req.sessions : 1;
    sessions.clear();
    sessions.reserve(static_cast<size_t>(n_sess));
    for (int i = 0; i < n_sess; ++i) {
        auto s = std::make_unique<NemoChonkSession>(*this);
        if (model::Result r = s->init_device(max_context_); !r.ok()) return r;
        sessions.push_back(std::move(s));
    }
    return {};
}

}  // namespace basalt::models::nemochonk
