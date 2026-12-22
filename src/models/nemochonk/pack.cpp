// src/models/nemochonk/pack.cpp - opens a NemoChonk `.basalt` pack into a Pack struct.
#include "models/nemochonk/pack.hpp"

#include <cstdlib>
#include <sstream>

namespace basalt::models::nemochonk {
namespace {

using core::Json;

int int_or(const Json* j, int def) { return (j && j->is_number()) ? static_cast<int>(j->i64()) : def; }
int64_t i64_or(const Json* j, int64_t def) { return (j && j->is_number()) ? j->i64() : def; }
float f32_or(const Json* j, float def) { return (j && j->is_number()) ? static_cast<float>(j->num()) : def; }
bool bool_or(const Json* j, bool def) { return (j && j->type == Json::Type::Bool) ? j->b : def; }
std::string str_or(const Json* j, const char* def) { return (j && j->is_string()) ? j->s : std::string(def); }

}  // namespace

bool parse_expert_layout_text(const std::string& text, int n_blocks, std::vector<ExpertLayerInfo>& out,
                              std::string& err) {
    if (n_blocks <= 0) {
        err = "experts.layout: invalid block count";
        return false;
    }
    out.assign(static_cast<size_t>(n_blocks), ExpertLayerInfo{});
    std::istringstream in(text);
    std::string line;
    int version = 0;
    bool hdr_non_gated = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.rfind("# experts v", 0) == 0) {
                version = std::atoi(line.c_str() + 11);
                if (version > 8) {
                    err = "experts.layout: unsupported version v" + std::to_string(version);
                    return false;
                }
            }
            if (line.find("non_gated 1") != std::string::npos) hdr_non_gated = true;
            continue;
        }
        std::istringstream ls(line);
        long long blk = -1, gu = -1, dt = -1, ut = -1;
        unsigned long long off = 0, blob = 0;
        if (!(ls >> blk >> gu >> dt >> off >> blob) || blk < 0 || blk >= n_blocks ||
            (version >= 7 && !(ls >> ut))) {
            err = "experts.layout: malformed line '" + line + "'";
            return false;
        }
        ExpertLayerInfo info;
        info.gu_type = static_cast<int>(gu);
        info.d_type = static_cast<int>(dt);
        info.offset = off;
        info.blob_bytes = blob;
        info.non_gated = hdr_non_gated || (version >= 8 && ut < 0);
        out[static_cast<size_t>(blk)] = info;
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err)) return false;
    if (!p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const std::string arch = str_or(meta.get("arch"), "");
    if (arch != kArch) {
        err = "pack arch is '" + arch + "', expected '" + std::string(kArch) + "'";
        return false;
    }

    const Json* geo = meta.get("geometry");
    if (!geo || !geo->is_object()) {
        err = "meta missing geometry object";
        return false;
    }

    Geometry& g = p.geo;
    g.n_blocks = int_or(geo->get("block_count"), kDefaultBlocks);
    g.n_embd = int_or(geo->get("embedding_length"), kDefaultEmbd);
    g.n_vocab = int_or(geo->get("vocab_size"), kDefaultVocab);
    g.context_length = i64_or(geo->get("context_length"), 1048576);
    g.n_ff_dense = int_or(geo->get("feed_forward_length"), 12288);
    g.n_heads = int_or(geo->get("attention_head_count"), 16);
    g.n_kv_heads = int_or(geo->get("attention_head_count_kv"), 1);
    g.head_dim = int_or(geo->get("attention_head_dim"), 256);
    g.norm_eps = f32_or(geo->get("norm_eps"), 1e-5f);
    g.wide_streams = int_or(geo->get("wide_residual_streams"), kDefaultStreams);
    g.max_forget = f32_or(geo->get("wide_residual_max_forget"), 0.1f);
    g.hybrid_pattern = str_or(geo->get("hybrid_layer_pattern"), "");

    if (!parse_hybrid_pattern(g.hybrid_pattern, g.blocks, err)) return false;
    if (static_cast<int>(g.blocks.size()) != g.n_blocks) {
        err = "hybrid_layer_pattern block count mismatch";
        return false;
    }

    if (const Json* gdp = geo->get("gdp"); gdp && gdp->is_object()) {
        g.gdp_heads = int_or(gdp->get("n_qk_heads"), 24);
        g.gdp_k_dim = int_or(gdp->get("qk_head_dim"), 128);
        g.gdp_v_dim = int_or(gdp->get("v_head_dim"), 64);
        g.gdp_conv_k = int_or(gdp->get("conv_kernel_size"), 4);
        g.gdp_householder = int_or(gdp->get("num_householder"), 3);
    }
    if (const Json* dsa = geo->get("dsa"); dsa && dsa->is_object()) {
        g.dsa_topk = int_or(dsa->get("topk"), 2048);
        g.dsa_heads = int_or(dsa->get("n_heads"), 4);
        g.dsa_dim = int_or(dsa->get("head_dim"), 128);
        g.dsa_norm_eps = f32_or(dsa->get("norm_eps"), 1e-6f);
        g.dsa_fp8_indexer = bool_or(dsa->get("fp8_indexer"), true);
        g.dsa_fp8_kv_cache = bool_or(dsa->get("fp8_kv_cache"), true);
    }
    if (const Json* moe = geo->get("moe"); moe && moe->is_object()) {
        g.n_expert = int_or(moe->get("expert_count"), kDefaultExperts);
        g.n_expert_used = int_or(moe->get("expert_used_count"), kDefaultExpertsUsed);
        g.n_ff_exp = int_or(moe->get("expert_hidden_dim"), kDefaultExpertFF);
        g.n_latent = int_or(moe->get("expert_latent_dim"), kDefaultExpertLatent);
        g.n_shared = int_or(moe->get("num_shared_experts"), 1);
        g.routed_scale = f32_or(moe->get("routed_scale"), kDefaultRoutedScale);
        g.clamped_relu2_limit = f32_or(moe->get("clamped_relu2_limit"), kDefaultClampedRelu2);
        g.non_gated = bool_or(moe->get("non_gated"), true);
        g.shortcut_moe_pos1 = bool_or(moe->get("shortcut_moe_pos1"), true);
    }

    g.has_mtp = bool_or(meta.get("has_mtp"), false);
    if (const Json* mtp = geo->get("mtp"); mtp && mtp->is_object()) {
        g.mtp_depth = int_or(mtp->get("depth"), kDefaultMtpDepth);
    }
    g.has_vision = bool_or(meta.get("has_vision"), false);

    // Non-routed tensor directory (from `meta.tensors`, offsets relative to `gguf` section)
    p.tensors.clear();
    const core::ModelFile::Section* gg_sec = p.file.find("gguf");
    if (const Json* tdir = meta.get("tensors"); tdir && tdir->is_object() && gg_sec != nullptr) {
        for (const auto& [name, entry] : tdir->members) {
            if (!entry.is_object()) continue;
            TensorRef tr;
            tr.name = name;
            tr.type = int_or(entry.get("type_id"), 0);
            tr.offset = gg_sec->offset + static_cast<uint64_t>(i64_or(entry.get("offset"), 0));
            tr.bytes = static_cast<uint64_t>(i64_or(entry.get("bytes"), 0));
            if (const Json* sh = entry.get("shape"); sh && sh->is_array()) {
                for (const Json& dim : sh->items) tr.shape.push_back(dim.u64());
            }
            p.tensors.emplace(name, std::move(tr));
        }
    }

    // Trunk experts.layout
    p.experts_range = p.file.range("experts");
    if (p.file.find("experts.layout") != nullptr) {
        std::vector<uint8_t> raw;
        if (!p.file.read("experts.layout", raw, err)) return false;
        if (!parse_expert_layout_text(std::string(raw.begin(), raw.end()), g.n_blocks, p.experts, err)) return false;
    } else {
        p.experts.assign(static_cast<size_t>(g.n_blocks), ExpertLayerInfo{});
    }

    // Optional MTP experts.layout
    p.mtp_experts_range = p.file.range("mtp/experts");
    if (p.file.find("mtp/experts.layout") != nullptr) {
        std::vector<uint8_t> raw;
        if (!p.file.read("mtp/experts.layout", raw, err)) return false;
        std::vector<ExpertLayerInfo> mtp_vec;
        if (!parse_expert_layout_text(std::string(raw.begin(), raw.end()), 1, mtp_vec, err)) return false;
        p.mtp_experts = mtp_vec[0];
    }

    // Optional separable Pixtral vision section.
    // core::parse_json caps arrays at Json::kJsonArrayKeep (64), while vision/pixtral.index holds 276 objects,
    // so scan top-level `{...}` elements in the JSON array and parse each object with core::parse_json.
    p.vision_range = p.file.range("vision/pixtral");
    p.vision_tensors.clear();
    if (p.file.find("vision/pixtral.index") != nullptr) {
        std::vector<uint8_t> raw;
        if (!p.file.read("vision/pixtral.index", raw, err)) return false;
        const char* cur = reinterpret_cast<const char*>(raw.data());
        const char* end = cur + raw.size();
        auto skip_ws = [&] {
            while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\n' || *cur == '\r')) ++cur;
        };
        skip_ws();
        if (cur >= end || *cur != '[') {
            err = "vision/pixtral.index: expected JSON array";
            return false;
        }
        ++cur;
        for (;;) {
            skip_ws();
            if (cur >= end) {
                err = "vision/pixtral.index: unterminated JSON array";
                return false;
            }
            if (*cur == ']') {
                ++cur;
                break;
            }
            if (*cur != '{') {
                err = "vision/pixtral.index: expected tensor object";
                return false;
            }
            const char* obj_start = cur;
            int depth = 0;
            bool in_str = false;
            bool esc = false;
            while (cur < end) {
                const char c = *cur++;
                if (in_str) {
                    if (esc) esc = false;
                    else if (c == '\\') esc = true;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') ++depth;
                    else if (c == '}') {
                        if (--depth == 0) break;
                    }
                }
            }
            if (depth != 0) {
                err = "vision/pixtral.index: unterminated tensor object";
                return false;
            }
            Json item;
            if (!core::parse_json(obj_start, static_cast<size_t>(cur - obj_start), item, err)) return false;
            if (item.is_object()) {
                VisionTensorRef vr;
                vr.name = str_or(item.get("name"), "");
                vr.dtype = str_or(item.get("dtype"), "");
                vr.offset = static_cast<uint64_t>(i64_or(item.get("offset"), 0));
                vr.bytes = static_cast<uint64_t>(i64_or(item.get("bytes"), 0));
                if (const Json* sh = item.get("shape"); sh && sh->is_array()) {
                    for (const Json& dim : sh->items) vr.shape.push_back(dim.i64());
                }
                p.vision_tensors.push_back(std::move(vr));
            }
            skip_ws();
            if (cur < end && *cur == ',') {
                ++cur;
                continue;
            }
            if (cur < end && *cur == ']') {
                ++cur;
                break;
            }
            err = "vision/pixtral.index: expected ',' or ']'";
            return false;
        }
    }

    return true;
}

}  // namespace basalt::models::nemochonk
