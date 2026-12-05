// src/models/qwen4exp/decode/dflash2_nvfp4.cpp - Qwen4-35B-A3B DFlash 2 block-diffusion drafter on NVFP4 planes (graphed).
#include "basalt/models/qwen4exp/decode/dflash2_nvfp4.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {

namespace bk = basalt::kernels;
namespace bp = basalt::prefill;
namespace wg = bk::wgemm;

constexpr int kE = kQ4Df2Width;        // 2048
constexpr int kFp4Mats = 7;            // q, k, v, o, gate, up, down

int64_t ring_cells_of(const Dflash2Geo& d) { return (int64_t) d.window + 64; }

// ---- minimal strict JSON parser (handles escapes, 64-bit offsets, nested config/header) ----------------------------

struct JsonVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    std::string s;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const char* k) const {
        if (kind != Obj) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool to_i64(int64_t& out) const {
        if (kind != Num || s.empty()) return false;
        char* end = nullptr;
        long long v = std::strtoll(s.c_str(), &end, 10);
        if (end != s.c_str() + s.size()) return false;
        out = (int64_t) v;
        return true;
    }
    bool to_u64(uint64_t& out) const {
        if (kind != Num || s.empty() || s[0] == '-') return false;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (end != s.c_str() + s.size()) return false;
        out = (uint64_t) v;
        return true;
    }
    bool to_f64(double& out) const {
        if (kind != Num || s.empty()) return false;
        char* end = nullptr;
        double v = std::strtod(s.c_str(), &end);
        if (end != s.c_str() + s.size()) return false;
        out = v;
        return true;
    }
};

class JsonParser {
public:
    explicit JsonParser(const char* p, size_t n) : p_(p), end_(p + n) {}
    bool parse(JsonVal& out) {
        skip();
        if (!val(out, 0)) return false;
        skip();
        return p_ == end_;
    }

private:
    const char *p_, *end_;
    void skip() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool eat(char c) {
        skip();
        if (p_ < end_ && *p_ == c) { ++p_; return true; }
        return false;
    }
    bool str(std::string& out) {
        skip();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - p_ < 4) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *p_++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) out.push_back((char) cp);
                        else if (cp < 0x800) {
                            out.push_back((char) (0xc0 | (cp >> 6)));
                            out.push_back((char) (0x80 | (cp & 0x3f)));
                        } else {
                            out.push_back((char) (0xe0 | (cp >> 12)));
                            out.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
                            out.push_back((char) (0x80 | (cp & 0x3f)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool val(JsonVal& v, int depth) {
        if (depth > 64) return false;
        skip();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '"') {
            v = JsonVal{};
            v.kind = JsonVal::Str;
            return str(v.s);
        }
        if (c == '{') {
            ++p_;
            v = JsonVal{};
            v.kind = JsonVal::Obj;
            if (eat('}')) return true;
            for (;;) {
                std::string k;
                JsonVal item;
                if (!str(k) || !eat(':') || !val(item, depth + 1)) return false;
                v.obj.emplace_back(std::move(k), std::move(item));
                if (eat('}')) return true;
                if (!eat(',')) return false;
            }
        }
        if (c == '[') {
            ++p_;
            v = JsonVal{};
            v.kind = JsonVal::Arr;
            if (eat(']')) return true;
            for (;;) {
                JsonVal item;
                if (!val(item, depth + 1)) return false;
                v.arr.push_back(std::move(item));
                if (eat(']')) return true;
                if (!eat(',')) return false;
            }
        }
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            v = JsonVal{};
            v.kind = JsonVal::Bool;
            v.b = true;
            return true;
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            v = JsonVal{};
            v.kind = JsonVal::Bool;
            v.b = false;
            return true;
        }
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            v = JsonVal{};
            v.kind = JsonVal::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* s0 = p_;
            if (*p_ == '-') ++p_;
            while (p_ < end_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' || *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-'))
                ++p_;
            v = JsonVal{};
            v.kind = JsonVal::Num;
            v.s.assign(s0, p_);
            return true;
        }
        return false;
    }
};

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
};

void bf16_to_f32_host(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

void ws_need(const Dflash2Geo& d, size_t& partial, size_t& tickets) {
    partial = tickets = 0;
    const auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(wg::Format::Bf16, kQ4Df2Targets * kE, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kQ4Df2KV, kQ4Df2KV}, wg::Epilogue::Store);
    need(wg::Format::Bf16, kE, {kQ4Df2Dyn}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kQ4Df2Q, kQ4Df2KV, kQ4Df2KV}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kQ4Df2Q, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(wg::Format::Nvfp4, d.n_ff, {kE}, wg::Epilogue::Store);
    need(wg::Format::Bf16, kE, {kQ4Df2Rank}, wg::Epilogue::Store);
}

// GqaWindowSeg::min_pos = lo_ already clamps row_lo(r, t) = max(lo_, pos0 + t - window + 1).

}  // namespace

// ---- weights ----------------------------------------------------------------------------------------------------------

Qwen4Dflash2Weights::~Qwen4Dflash2Weights() {
    for (void* p : allocs_) cudaFree(p);
}

void* Qwen4Dflash2Weights::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

uint64_t Qwen4Dflash2Weights::finish_bytes_estimate(int64_t n_vocab, int max_slots) {
    const int64_t head_rows = (n_vocab + 127) / 128 * 128;
    const uint64_t head_b = (uint64_t) bk::nvfp4p::bytes(head_rows, kE);
    const uint64_t ring_b = (uint64_t) max_slots * 5ull * 2ull * (2048ull + 64ull) * (uint64_t) kQ4Df2KV * 2ull;
    const uint64_t scr_b = max_slots > 1 ? 192ull << 20 : 96ull << 20;
    return head_b + ring_b + scr_b;
}

bool Qwen4Dflash2Weights::load(const std::string& dir, int64_t n_vocab, int64_t n_embd, int64_t n_target_layers,
                               std::string& err) {
    std::string cfg_txt;
    {
        std::ifstream f(dir + "/config.json");
        if (!f) {
            err = "qwen4exp dflash2: cannot open " + dir + "/config.json";
            return false;
        }
        cfg_txt.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    return load_from(cfg_txt, dir + "/model.safetensors", 0, 0, n_vocab, n_embd, n_target_layers, err);
}

// A pack's dflash2 section (tools/convert/dflash2_attach.py) is the drafter's model.safetensors stored whole and
// meta.dflash2 its settings: the settings are written back as the config.json the directory loader reads, and the
// SafeTensors file is read in place at the section's offset (no re-conversion of an existing pack).
bool Qwen4Dflash2Weights::load_pack(const basalt::core::FileRange& section, const basalt::core::Dflash2Config& c,
                                    int64_t n_vocab, int64_t n_embd, int64_t n_target_layers, std::string& err) {
    if (section.empty() || section.bytes == 0) {
        err = "qwen4exp dflash2: the pack has no dflash2 section";
        return false;
    }
    char num[64];
    auto f64 = [&](double v) { std::snprintf(num, sizeof num, "%.17g", v); return std::string(num); };
    std::string t = "[";
    for (size_t i = 0; i < c.targets.size(); ++i) t += (i ? "," : "") + std::to_string(c.targets[i]);
    t += "]";
    const std::string cfg_txt =
        "{\"hidden_size\":" + std::to_string(n_embd) + ",\"vocab_size\":" + std::to_string(n_vocab) +
        ",\"num_hidden_layers\":" + std::to_string(c.layers) + ",\"num_attention_heads\":" + std::to_string(c.n_head) +
        ",\"num_key_value_heads\":" + std::to_string(c.n_kv) + ",\"head_dim\":" + std::to_string(c.head_dim) +
        ",\"intermediate_size\":" + std::to_string(c.ff) + ",\"sliding_window\":" + std::to_string(c.window) +
        ",\"rms_norm_eps\":" + f64(c.eps) + ",\"rope_theta\":" + f64(c.theta) +
        ",\"is_causal\":" + (c.causal ? "true" : "false") + ",\"block_size\":" + std::to_string(c.block) +
        ",\"dflash_config\":{\"block_size\":" + std::to_string(c.block) + ",\"mask_token_id\":" + std::to_string(c.mask_id) +
        ",\"conv_kernel_size\":2,\"conv_group_size\":" + std::to_string(c.conv_group) +
        ",\"selector_rank\":" + std::to_string(c.rank) + ",\"selector_top_k\":" + std::to_string(c.top_k) +
        ",\"target_layer_ids\":" + t + "}}";
    return load_from(cfg_txt, section.path, section.offset, section.bytes, n_vocab, n_embd, n_target_layers, err);
}

bool Qwen4Dflash2Weights::load_from(const std::string& cfg_txt, const std::string& st_path, uint64_t st_off,
                                    uint64_t st_bytes, int64_t n_vocab, int64_t n_embd, int64_t n_target_layers,
                                    std::string& err) {
    if (n_embd != kE) {
        err = "qwen4exp dflash2: expected target hidden_size=2048";
        return false;
    }
    auto fail = [&](const std::string& msg) {
        err = "qwen4exp dflash2: " + msg;
        return false;
    };

    // 1. Parse config.json (a directory's, or the one load_pack writes from meta.dflash2)
    JsonVal cfg;
    if (!JsonParser(cfg_txt.data(), cfg_txt.size()).parse(cfg)) return fail("invalid config.json");

    auto get_i64 = [](const JsonVal& obj, const char* k, int64_t& out) -> bool {
        const JsonVal* v = obj.get(k);
        return v && v->to_i64(out);
    };
    auto get_f64 = [](const JsonVal& obj, const char* k, double& out) -> bool {
        const JsonVal* v = obj.get(k);
        return v && v->to_f64(out);
    };

    int64_t h_sz = 0, v_sz = 0, nl = 0, nh = 0, nkv = 0, hd = 0, ff = 0, win = 2048;
    double eps = 1e-6, rope_theta = 10000000.0;
    if (!get_i64(cfg, "hidden_size", h_sz) || !get_i64(cfg, "vocab_size", v_sz) ||
        !get_i64(cfg, "num_hidden_layers", nl) || !get_i64(cfg, "num_attention_heads", nh) ||
        !get_i64(cfg, "num_key_value_heads", nkv) || !get_i64(cfg, "intermediate_size", ff))
        return fail("config.json missing required geometry keys");
    if (!get_i64(cfg, "head_dim", hd)) hd = h_sz / nh;
    (void) get_i64(cfg, "sliding_window", win);
    (void) get_f64(cfg, "rms_norm_eps", eps);
    (void) get_f64(cfg, "rope_theta", rope_theta);
    if (const JsonVal* rp = cfg.get("rope_parameters")) (void) get_f64(*rp, "rope_theta", rope_theta);
    if (const JsonVal* rs = cfg.get("rope_scaling")) (void) get_f64(*rs, "rope_theta", rope_theta);

    bool is_causal = true;
    if (const JsonVal* ic = cfg.get("is_causal"); ic && ic->kind == JsonVal::Bool) is_causal = ic->b;
    const JsonVal* dfc = cfg.get("dflash_config");
    if (!dfc || dfc->kind != JsonVal::Obj) return fail("config.json missing dflash_config");

    int64_t blk = kQ4Df2Block, mask_id = -1, ck = 2, cg = 16, srank = 256, stopk = 16;
    if (const JsonVal* bv = cfg.get("block_size")) (void) bv->to_i64(blk);
    (void) get_i64(*dfc, "block_size", blk);
    if (!get_i64(*dfc, "mask_token_id", mask_id)) return fail("dflash_config missing mask_token_id");
    (void) get_i64(*dfc, "conv_kernel_size", ck);
    (void) get_i64(*dfc, "conv_group_size", cg);
    (void) get_i64(*dfc, "selector_rank", srank);
    (void) get_i64(*dfc, "selector_top_k", stopk);
    double softcap = 0.0;
    if (const JsonVal* scv = dfc->get("final_logit_softcapping"); scv && scv->kind == JsonVal::Num)
        (void) scv->to_f64(softcap);

    const JsonVal* tids = dfc->get("target_layer_ids");
    if (!tids || tids->kind != JsonVal::Arr || (int) tids->arr.size() != kQ4Df2Targets)
        return fail("expected 5 target_layer_ids in dflash_config");

    if (h_sz != kE || v_sz != n_vocab || nl < 1 || nl > kQ4Df2MaxLayers || nh != kQ4Df2Heads || nkv != kQ4Df2KvHeads ||
        hd != kQ4Df2HeadDim || blk != kQ4Df2Block || ck != 2 || cg != kQ4Df2ConvGroup || srank != kQ4Df2Rank ||
        stopk != kQ4Df2TopK || ff <= 0 || ff % 256 != 0 || win <= 0 || mask_id < 0 || mask_id >= n_vocab)
        return fail("incompatible DFlash 2 geometry in config.json");

    Dflash2Geo d{};
    d.n_layers = (int) nl;
    d.n_ff = (int) ff;
    d.window = (int) win;
    d.mask_id = (int32_t) mask_id;
    d.rope_base = rope_theta;
    d.rms_eps = (float) eps;
    d.logit_softcap = (float) softcap;
    d.is_causal = is_causal;
    d.causal = basalt::core::exp_flag("dflash2_causal", is_causal ? 1.0 : 0.0) != 0.0;
    d.tap_mask = 0;
    for (int k = 0; k < kQ4Df2Targets; ++k) {
        int64_t tid = -1;
        if (!tids->arr[(size_t) k].to_i64(tid)) return fail("invalid target_layer_ids element");
        if (tid < 0 || tid >= n_target_layers - 1 || tid >= 63)
            return fail("shifted target_layer_id out of target layer range [0, n_layers)");
        const int shifted = (int) tid + 1;
        d.raw_target_ids.push_back((int) tid);
        d.tap_layers.push_back(shifted);
        d.tap_mask |= (1ull << shifted);
    }
    for (int k = 1; k < kQ4Df2Targets; ++k)
        if (d.tap_layers[(size_t) k] <= d.tap_layers[(size_t) k - 1])
            return fail("target_layer_ids must be strictly increasing");

    // 2. Parse model.safetensors header (at st_off in st_path: 0 for a directory's file, the section's offset in a pack)
    std::FILE* sf = std::fopen(st_path.c_str(), "rb");
    if (!sf) return fail("cannot open " + st_path);
    struct FileGuard {
        std::FILE* f = nullptr;
        ~FileGuard() { if (f) std::fclose(f); }
    } fguard{sf};

    // 64-bit size and seek: `long` is 32 bits on Windows.
    uint64_t file_sz = 0;
    if (!basalt::platform::file_size(st_path, file_sz)) return fail("cannot read the size of " + st_path);
    if (st_off > file_sz || (st_bytes != 0 && st_off + st_bytes > file_sz)) return fail("the SafeTensors range lies outside " + st_path);
    const uint64_t fsz = st_bytes != 0 ? st_bytes : file_sz - st_off;   // the SafeTensors file's own size
    if (basalt::platform::fseek64(sf, (int64_t) st_off, SEEK_SET) != 0) return fail("cannot seek in " + st_path);
    uint64_t hlen = 0;
    if (fsz < 8 || std::fread(&hlen, 8, 1, sf) != 1 || hlen == 0 || hlen > (64ull << 20) || 8 + hlen > fsz)
        return fail("invalid SafeTensors header size");
    std::string htxt((size_t) hlen, 0);
    if (std::fread(htxt.data(), 1, (size_t) hlen, sf) != (size_t) hlen) return fail("cannot read SafeTensors header");
    const uint64_t data_base = 8ull + hlen;

    JsonVal hdr;
    if (!JsonParser(htxt.data(), htxt.size()).parse(hdr) || hdr.kind != JsonVal::Obj)
        return fail("corrupt SafeTensors JSON header");

    std::unordered_map<std::string, StTensor> tensors;
    for (const auto& kv : hdr.obj) {
        if (kv.first == "__metadata__") continue;
        if (kv.second.kind != JsonVal::Obj) return fail("corrupt tensor entry in SafeTensors");
        const JsonVal* dt = kv.second.get("dtype");
        const JsonVal* sh = kv.second.get("shape");
        const JsonVal* off = kv.second.get("data_offsets");
        if (!dt || dt->kind != JsonVal::Str || !sh || sh->kind != JsonVal::Arr || !off || off->kind != JsonVal::Arr ||
            off->arr.size() != 2)
            return fail("malformed tensor metadata for " + kv.first);
        StTensor t;
        t.dtype = dt->s;
        uint64_t ne = 1;
        for (const JsonVal& dval : sh->arr) {
            int64_t dv = 0;
            if (!dval.to_i64(dv) || dv < 0) return fail("invalid shape for " + kv.first);
            t.shape.push_back(dv);
            ne *= (uint64_t) dv;
        }
        if (!off->arr[0].to_u64(t.off0) || !off->arr[1].to_u64(t.off1) || t.off1 < t.off0 ||
            data_base + t.off1 > fsz || t.dtype != "BF16" || (t.off1 - t.off0) != ne * 2ull)
            return fail("invalid BF16 range or dtype for " + kv.first);
        tensors.emplace(kv.first, std::move(t));
    }

    auto find_tensor = [&](const std::string& name, std::initializer_list<int64_t> want_shape) -> const StTensor* {
        auto check_one = [&](const std::string& key) -> const StTensor* {
            auto it = tensors.find(key);
            if (it == tensors.end()) return nullptr;
            const StTensor& t = it->second;
            if (t.shape.size() != want_shape.size()) return nullptr;
            size_t idx = 0;
            for (int64_t w : want_shape)
                if (t.shape[idx++] != w) return nullptr;
            return &t;
        };
        if (const StTensor* p = check_one(name)) return p;
        return check_one("model." + name);
    };

    std::vector<uint8_t> h_raw;
    std::vector<float> h_f32;
    auto read_raw = [&](const std::string& name, std::initializer_list<int64_t> shape) -> bool {
        const StTensor* t = find_tensor(name, shape);
        if (!t) {
            err = "qwen4exp dflash2: missing or shape-mismatch tensor " + name;
            return false;
        }
        const size_t nbytes = (size_t) (t->off1 - t->off0);
        h_raw.resize(nbytes);
        if (basalt::platform::fseek64(sf, (int64_t) (st_off + data_base + t->off0), SEEK_SET) != 0 ||
            std::fread(h_raw.data(), 1, nbytes, sf) != nbytes) {
            err = "qwen4exp dflash2: failed reading " + name;
            return false;
        }
        return true;
    };

    bool ok = true;
    auto upload_bf16 = [&](const std::string& name, std::initializer_list<int64_t> shape) -> uint16_t* {
        if (!ok || !read_raw(name, shape)) { ok = false; return nullptr; }
        void* d_ptr = dev(h_raw.size(), ok);
        if (!ok || basalt::core::device_copy(d_ptr, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return static_cast<uint16_t*>(d_ptr);
    };
    auto upload_f32 = [&](const std::string& name, std::initializer_list<int64_t> shape) -> float* {
        if (!ok || !read_raw(name, shape)) { ok = false; return nullptr; }
        const size_t n = h_raw.size() / 2;
        h_f32.resize(n);
        bf16_to_f32_host(reinterpret_cast<const uint16_t*>(h_raw.data()), h_f32.data(), n);
        void* d_ptr = dev(n * 4, ok);
        if (!ok || basalt::core::device_copy(d_ptr, h_f32.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return static_cast<float*>(d_ptr);
    };

    struct DevTmp {
        void* p = nullptr;
        ~DevTmp() { if (p) cudaFree(p); }
    } tmp_bf16;
    const size_t max_fp4_src_bytes = std::max<size_t>((size_t) d.n_ff * kE, (size_t) kQ4Df2Q * kE) * 2;
    if (cudaMalloc(&tmp_bf16.p, max_fp4_src_bytes) != cudaSuccess) return fail("out of VRAM allocating conversion buffer");

    auto upload_nvfp4 = [&](const std::string& name, int64_t rows, int64_t K, float* scale_d) -> void* {
        if (!ok || !read_raw(name, {rows, K})) { ok = false; return nullptr; }
        const size_t nbytes = h_raw.size();
        const size_t fp4_b = bk::nvfp4p::bytes(rows, K);
        void* planes = dev(fp4_b, ok);
        if (!ok || cudaMemcpy(tmp_bf16.p, h_raw.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bk::nvfp4p::from_bf16(tmp_bf16.p, rows, K, planes, scale_d, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return planes;
    };

    geo_ = d;
    n_vocab_ = (int) n_vocab;

    fc_ = upload_bf16("fc.weight", {kE, (int64_t) kQ4Df2Targets * kE});
    hidden_norm_ = upload_f32("hidden_norm.weight", {kE});
    norm_ = upload_f32("norm.weight", {kE});
    sel_h_ = upload_bf16("candidate_selector.hidden_projection.weight", {kQ4Df2Rank, kE});
    pred_ = upload_bf16("candidate_selector.predecessor_codebook", {n_vocab, kQ4Df2Rank});
    succ_ = upload_bf16("candidate_selector.successor_codebook", {n_vocab, kQ4Df2Rank});
    mask_ = (float*) dev((size_t) kE * 4, ok);

    layer_.assign((size_t) d.n_layers, Qwen4Dflash2Layer{});
    for (int l = 0; l < d.n_layers && ok; ++l) {
        Qwen4Dflash2Layer& L = layer_[(size_t) l];
        const std::string p = "layers." + std::to_string(l) + ".";
        L.fp4_scale = (float*) dev(kFp4Mats * 4, ok);
        if (!ok) break;
        L.wq = upload_nvfp4(p + "self_attn.q_proj.weight", kQ4Df2Q, kE, L.fp4_scale + 0);
        L.wk = upload_nvfp4(p + "self_attn.k_proj.weight", kQ4Df2KV, kE, L.fp4_scale + 1);
        L.wv = upload_nvfp4(p + "self_attn.v_proj.weight", kQ4Df2KV, kE, L.fp4_scale + 2);
        L.wo = upload_nvfp4(p + "self_attn.o_proj.weight", kE, kQ4Df2Q, L.fp4_scale + 3);
        L.gate = upload_nvfp4(p + "mlp.gate_proj.weight", d.n_ff, kE, L.fp4_scale + 4);
        L.up = upload_nvfp4(p + "mlp.up_proj.weight", d.n_ff, kE, L.fp4_scale + 5);
        L.down = upload_nvfp4(p + "mlp.down_proj.weight", kE, d.n_ff, L.fp4_scale + 6);
        L.conv_a = upload_bf16(p + "attention_conv.kernel_projection.weight", {kQ4Df2Dyn, kE});
        L.conv_f = upload_bf16(p + "mlp_conv.kernel_projection.weight", {kQ4Df2Dyn, kE});
        L.base_a = upload_f32(p + "attention_conv.base_kernel", {2, 2, kE});
        L.base_f = upload_f32(p + "mlp_conv.base_kernel", {2, 2, kE});
        L.attn_norm = upload_f32(p + "input_layernorm.weight", {kE});
        L.post_norm = upload_f32(p + "post_attention_layernorm.weight", {kE});
        L.q_norm = upload_f32(p + "self_attn.q_norm.weight", {kQ4Df2HeadDim});
        L.k_norm = upload_f32(p + "self_attn.k_norm.weight", {kQ4Df2HeadDim});
    }
    if (!ok) {
        if (err.empty()) err = "qwen4exp dflash2: out of VRAM loading weights";
        return false;
    }

    head_rows_ = ((int64_t) n_vocab_ + 127) / 128 * 128;
    basalt::log::info(
        "basalt generate",
        "drafter: DFlash 2, %d %s sliding-window layers (window %d, causal=%d) reading target layers "
        "[%d,%d,%d,%d,%d], %.2f MiB weights loaded",
        d.n_layers, d.causal ? "causal" : "non-causal", d.window, d.causal ? 1 : 0,
        d.tap_layers[0], d.tap_layers[1], d.tap_layers[2], d.tap_layers[3], d.tap_layers[4],
        (double) bytes_ / (double) (1ull << 20));
    return true;
}

bool Qwen4Dflash2Weights::finish(const basalt::core::NativeHead& head, const basalt::core::NativeEmbed& embed, void* stream,
                                 std::string& err) {
    if (finished_) return true;
    if (!head.loaded() || head.type() != 8) {
        err = "qwen4exp dflash2: requires Q8_0 NativeHead (type=8)";
        return false;
    }
    head_q8_ = head.weights();
    head_planes_ = head.planes();
    embed_ = &embed;

    bool ok = true;
    const size_t hbytes = bk::nvfp4p::bytes(head_rows_, kE);
    head_fp4_ = dev(hbytes, ok);
    head_fp4_scale_ = (float*) dev(4, ok);
    if (!ok) {
        err = "qwen4exp dflash2: out of VRAM for NVFP4 draft head";
        return false;
    }

    const cudaStream_t s = (cudaStream_t) stream;
    embed.gather_one(geo_.mask_id, mask_, s);
    if (head_planes_) {
        bk::nvfp4p::from_q80p(head_q8_, n_vocab_, head_rows_, kE, head_fp4_, head_fp4_scale_, s, kE == 2048);
    } else if (head_rows_ == n_vocab_) {
        bk::nvfp4p::from_q8(head_q8_, head_rows_, kE, head_fp4_, head_fp4_scale_, s);
    } else {
        const size_t rb = (size_t) (kE / 32) * 34;
        void* pad_h = nullptr;
        void* pad_d = nullptr;
        if (cudaHostAlloc(&pad_h, rb * (size_t) head_rows_, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&pad_d, pad_h, 0) != cudaSuccess) {
            if (pad_h) cudaFreeHost(pad_h);
            err = "qwen4exp dflash2: out of host memory padding draft head";
            return false;
        }
        std::memset(static_cast<uint8_t*>(pad_h) + rb * (size_t) n_vocab_, 0, rb * (size_t) (head_rows_ - n_vocab_));
        cudaMemcpyAsync(pad_h, head_q8_, rb * (size_t) n_vocab_, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        bk::nvfp4p::from_q8(pad_d, head_rows_, kE, head_fp4_, head_fp4_scale_, s);
        cudaStreamSynchronize(s);
        cudaFreeHost(pad_h);
    }
    if (!ensure_shared_scratch(err)) return false;
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("qwen4exp dflash2 finish: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    finished_ = true;
    basalt::log::info("basalt generate", "drafter: DFlash 2 head + scratch ready (total %.2f MiB)",
                      (double) bytes_ / (double) (1ull << 20));
    return true;
}

bool Qwen4Dflash2Weights::ensure_shared_scratch(std::string& err) const {
    auto* self = const_cast<Qwen4Dflash2Weights*>(this);
    SharedScratch& s = self->shared_scr_;
    if (s.x != nullptr) return true;
    const int64_t cells = ring_cells_of(geo_);
    const int64_t scr_cells = cells + 64;
    const size_t E = kE, ff = (size_t) geo_.n_ff, R = kQ4Df2Block, D = kQ4Df2Drafts;
    const size_t CR_solo = kSoloCommitMax;
    bool ok = true;
    auto alloc_z = [&](size_t b) -> void* {
        void* p = self->dev(b, ok);
        if (p) cudaMemset(p, 0, std::max<size_t>(b, 16));
        return p;
    };
    auto f = [&](size_t n) { return (float*) alloc_z(n * 4); };

    s.att_cells = scr_cells;
    s.tap_bf16 = alloc_z(wg::act_bytes((int64_t) kQ4Df2Targets * kE));
    s.c_raw = f(CR_solo * E);
    s.kb = f(CR_solo * kQ4Df2KV);
    s.vb = f(CR_solo * kQ4Df2KV);
    s.anchor_emb = f(E);

    s.x = f(R * E);
    s.xn = f(R * E);
    s.z = f(R * E);
    s.dyn = f(R * kQ4Df2Dyn);
    s.q = f(R * kQ4Df2Q);
    s.qr = f(R * kQ4Df2Q);
    s.attn = f(R * kQ4Df2Q);
    s.act_a = alloc_z(wg::act_bytes(kE));
    s.act_q = alloc_z(wg::act_bytes(kQ4Df2Q));
    s.act_h = alloc_z(wg::act_bytes((int64_t) ff));
    {
        size_t pf = 0, tk = 0;
        ws_need(geo_, pf, tk);
        s.ws.partial = f(std::max<size_t>(pf, 1));
        s.ws.tickets = (int32_t*) alloc_z(std::max<size_t>(tk, 1) * 4);
        s.ws.partial_floats = pf;
        s.ws.tickets_n = tk;
    }
    s.att_scr = f(bk::gqa_decode_scratch_floats(scr_cells, kQ4Df2Block, kQ4Df2Heads, kQ4Df2HeadDim));
    s.logits = f(D * (size_t) head_rows_);
    s.g = f(D * kQ4Df2Rank);
    s.tail_lse = f(D * 2);
    s.hq = alloc_z(bk::native_q8_1_bytes(kE, (int) D));
    s.top_scr = alloc_z(q4df2_top16_scratch_bytes((int) D, n_vocab_));
    s.cand = (int32_t*) alloc_z(D * 2 * kQ4Df2TopK * 4);
    s.hd = f(D * E);
    s.head_gs = f(D);
    s.head_act = alloc_z(bp::fp4_dense::act_bytes((int) D, kE));

    if (!ok) {
        err = "qwen4exp dflash2: out of VRAM for shared scratch";
        return false;
    }
    return true;
}

// ---- per-slot hook ----------------------------------------------------------------------------------------------------

Qwen4Dflash2Hook::~Qwen4Dflash2Hook() {
    for (const auto& g : commit_graphs_)
        if (g.exec) cudaGraphExecDestroy(g.exec);
    for (const auto& row : commit_draft_graphs_)
        for (const auto& g : row)
            if (g.exec) cudaGraphExecDestroy(g.exec);
    for (cudaGraphExec_t g : g_draft_)
        if (g) cudaGraphExecDestroy(g);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Qwen4Dflash2Hook::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Qwen4Dflash2Hook::init(const Qwen4Dflash2Weights* w, std::string& err) {
    if (!w) return true;
    const Dflash2Geo& d = w->geo_;
    if (!w->ensure_shared_scratch(err)) return false;
    bool ok = true;
    const int64_t cap = w->ring_cells();
    const size_t ring_b = (size_t) cap * kQ4Df2KV * 2;
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; l < d.n_layers && ok; ++l) {
        Cache& c = cache_[(size_t) l];
        c.cap = cap;
        c.k = static_cast<uint16_t*>(dev(ring_b, ok));
        c.v = static_cast<uint16_t*>(dev(ring_b, ok));
    }
    pos_d_ = (int32_t*) dev(Qwen4Dflash2Weights::kSoloCommitMax * 4, ok);
    meta_d_ = (int32_t*) dev(3 * 4, ok);
    ids_d_ = (int32_t*) dev(kQ4Df2Block * 4, ok);
    conf_d_ = (float*) dev(kQ4Df2Block * 4, ok);
    if (ok && cudaMallocHost((void**) &pos_h_, Qwen4Dflash2Weights::kSoloCommitMax * 4) != cudaSuccess) ok = false;
    if (pos_h_) pinned_.push_back(pos_h_);
    if (ok && cudaMallocHost((void**) &meta_h_, 3 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, kQ4Df2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, kQ4Df2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);
    if (!ok) {
        err = "qwen4exp dflash2: out of VRAM for per-slot KV rings";
        return false;
    }
    w_ = w;
    lo_ = hi_ = 0;
    return true;
}

void Qwen4Dflash2Hook::reset() {
    lo_ = hi_ = 0;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
}

void Qwen4Dflash2Hook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    const int64_t cap = cache_[0].cap;
    const int64_t end = pos0 + rows;
    const int64_t start = rows > cap ? end - cap : pos0;
    if (pos0 == 0 || start > hi_ || end < lo_) lo_ = start;
    else lo_ = std::max(std::min(lo_, start), end - cap);
    hi_ = end;
}

namespace {
template <class Enqueue>
bool capture_draft_graph(cudaGraphExec_t& exec, cudaStream_t stream, Enqueue enqueue) {
    cudaGraph_t graph = nullptr;
    cudaError_t status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (status == cudaSuccess) {
        try {
            enqueue();
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        status = cudaStreamEndCapture(stream, &graph);
        if (status == cudaSuccess) status = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        if (graph) cudaGraphDestroy(graph);
    }
    if (status == cudaSuccess) return true;
    exec = nullptr;
    (void) cudaGetLastError();
    basalt::log::warn("basalt generate", "dflash2: graph capture failed (%s); running without graphs",
                      cudaGetErrorString(status));
    return false;
}
}  // namespace

bool Qwen4Dflash2Hook::commit_seq(const float* tap, int tap_rows, int64_t pos0, int rows, void* stream, std::string& err) {
    if (!w_ || rows <= 0) return true;
    const Dflash2Geo& d = w_->geo_;
    const auto& s = w_->shared_scr_;
    const cudaStream_t st = (cudaStream_t) stream;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };
    try {
        bk::PdlScope pdl(true);
        for (int r0 = 0; r0 < rows; r0 += Qwen4Dflash2Weights::kSoloCommitMax) {
            const int n = std::min(Qwen4Dflash2Weights::kSoloCommitMax, rows - r0);
            for (int t = 0; t < n; ++t) pos_h_[t] = (int32_t) (pos0 + r0 + t);
            const auto enqueue = [&] {
                cudaMemcpyAsync(pos_d_, pos_h_, (size_t) n * 4, cudaMemcpyHostToDevice, st);

                q4df2_pack_tap_bf16(tap + (size_t) r0 * kE, (int64_t) tap_rows * kE, nullptr, n, s.tap_bf16, st);
                wg::Call fc;
                fc.fmt = wg::Format::Bf16;
                fc.K = kQ4Df2Targets * kE;
                fc.m[0] = mat(w_->fc_, kE, nullptr, s.c_raw, kE);
                wg::gemm(fc, s.tap_bf16, n, s.ws, st);
                wg::norm_pack(s.c_raw, w_->hidden_norm_, d.rms_eps, kE, n, s.act_a, nullptr, st);

                for (int l = 0; l < d.n_layers; ++l) {
                    const Qwen4Dflash2Layer& L = w_->layer_[(size_t) l];
                    const Cache& c = cache_[(size_t) l];
                    wg::Call kv;
                    kv.fmt = wg::Format::Nvfp4;
                    kv.K = kE;
                    kv.n = 2;
                    kv.m[0] = mat(L.wk, kQ4Df2KV, L.fp4_scale + 1, s.kb, kQ4Df2KV);
                    kv.m[1] = mat(L.wv, kQ4Df2KV, L.fp4_scale + 2, s.vb, kQ4Df2KV);
                    wg::gemm(kv, s.act_a, n, s.ws, st);
                    Q4Df2CommitSegs segs;
                    segs.k[0] = c.k;
                    segs.v[0] = c.v;
                    q4df2_kv_commit_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d_, nullptr, n, segs, c.cap, st);
                }
            };
            // Only decode windows replay. Retain the tap address and pitch baked into the pack kernel.
            if (graphs_ && st && rows <= kQ4Df2Block) {
                auto& g = commit_graphs_[n];
                if (g.exec && (g.tap != tap || g.tap_rows != tap_rows)) {
                    cudaGraphExecDestroy(g.exec);
                    g.exec = nullptr;
                }
                if (!g.exec) {
                    graphs_ = capture_draft_graph(g.exec, st, enqueue);
                    if (graphs_) {
                        g.tap = tap;
                        g.tap_rows = tap_rows;
                    }
                }
                if (g.exec) {
                    const cudaError_t launch = cudaGraphLaunch(g.exec, st);
                    if (launch != cudaSuccess) {
                        err = std::string("qwen4exp dflash2 commit graph: ") + cudaGetErrorString(launch);
                        return false;
                    }
                    continue;
                }
            }
            enqueue();
        }
        note(pos0, rows);
        return true;
    } catch (const std::exception& e) {
        err = std::string("qwen4exp dflash2 commit: ") + e.what();
        return false;
    }
}

bool Qwen4Dflash2Hook::commit_bf16_prompt(const uint16_t* tap_bf16, int64_t pos0, int rows, void* stream,
                                          std::string& err) {
    if (!w_ || rows <= 0) return true;
    const Dflash2Geo& d = w_->geo_;
    const auto& s = w_->shared_scr_;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cap = cache_[0].cap;
    const int64_t keep = std::min<int64_t>(rows, cap);
    const int64_t r0_all = rows - keep;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };
    try {
        bk::PdlScope pdl(true);
        for (int64_t off = 0; off < keep; off += Qwen4Dflash2Weights::kSoloCommitMax) {
            const int n = (int) std::min<int64_t>(Qwen4Dflash2Weights::kSoloCommitMax, keep - off);
            const int64_t p_off = pos0 + r0_all + off;
            for (int t = 0; t < n; ++t) pos_h_[t] = (int32_t) (p_off + t);
            cudaMemcpyAsync(pos_d_, pos_h_, (size_t) n * 4, cudaMemcpyHostToDevice, st);

            const uint16_t* tap_slice = tap_bf16 + (size_t) (r0_all + off) * kQ4Df2Targets * kE;
            wg::Call fc;
            fc.fmt = wg::Format::Bf16;
            fc.K = kQ4Df2Targets * kE;
            fc.m[0] = mat(w_->fc_, kE, nullptr, s.c_raw, kE);
            wg::gemm(fc, tap_slice, n, s.ws, st);
            wg::norm_pack(s.c_raw, w_->hidden_norm_, d.rms_eps, kE, n, s.act_a, nullptr, st);

            for (int l = 0; l < d.n_layers; ++l) {
                const Qwen4Dflash2Layer& L = w_->layer_[(size_t) l];
                const Cache& c = cache_[(size_t) l];
                wg::Call kv;
                kv.fmt = wg::Format::Nvfp4;
                kv.K = kE;
                kv.n = 2;
                kv.m[0] = mat(L.wk, kQ4Df2KV, L.fp4_scale + 1, s.kb, kQ4Df2KV);
                kv.m[1] = mat(L.wv, kQ4Df2KV, L.fp4_scale + 2, s.vb, kQ4Df2KV);
                wg::gemm(kv, s.act_a, n, s.ws, st);
                Q4Df2CommitSegs segs;
                segs.k[0] = c.k;
                segs.v[0] = c.v;
                q4df2_kv_commit_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d_, nullptr, n, segs, c.cap, st);
            }
            cudaStreamSynchronize(st);   // pos_h_ / shared scratch reuse cleanly across strips
        }
        note(pos0 + r0_all, (int) keep);
        return true;
    } catch (const std::exception& e) {
        err = std::string("qwen4exp dflash2 prompt commit: ") + e.what();
        return false;
    }
}

void Qwen4Dflash2Hook::stage(int k, int n, void* stream) {
    bk::PdlScope pdl(true);
    const Qwen4Dflash2Weights& w = *w_;
    const Dflash2Geo& d = w.geo_;
    const auto& s = w.shared_scr_;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    if (k == 0) {
        w.embed_->gather_dev(meta_d_, 1, s.anchor_emb, stream);
        q4df2_block_inputs_batch(s.anchor_emb, w.mask_, kQ4Df2Block, 1, s.x, stream);
        wg::norm_pack(s.x, w.layer_[0].attn_norm, d.rms_eps, kE, kQ4Df2Block, s.act_a, s.xn, stream);
    }
    if (k > 0) {
        const Qwen4Dflash2Layer& L = w.layer_[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::pack(s.attn, kQ4Df2Q, kQ4Df2Q, kQ4Df2Block, s.act_q, stream);
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kQ4Df2Q;
        o.m[0] = mat(L.wo, kE, sc + 3, s.z, kE);
        wg::gemm(o, s.act_q, kQ4Df2Block, s.ws, stream);
        q4df2_conv2_add_norm_pack(s.z, s.dyn, kQ4Df2Dyn, L.base_a, kQ4Df2Block, 1, s.x, L.post_norm, d.rms_eps,
                                  s.act_a, s.xn, stream);

        wg::Call cf;
        cf.fmt = wg::Format::Bf16;
        cf.K = kE;
        cf.m[0] = mat(L.conv_f, kQ4Df2Dyn, nullptr, s.dyn, kQ4Df2Dyn);
        wg::gemm(cf, s.act_a, kQ4Df2Block, s.ws, stream);
        q4df2_conv2_pack(s.xn, s.dyn, kQ4Df2Dyn, L.base_f, kQ4Df2Block, 1, s.act_a, nullptr, stream);

        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = s.act_h;
        wg::gemm(gu, s.act_a, kQ4Df2Block, s.ws, stream);

        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = d.n_ff;
        dn.m[0] = mat(L.down, kE, sc + 6, s.z, kE);
        wg::gemm(dn, s.act_h, kQ4Df2Block, s.ws, stream);
        if (k < d.n_layers) {
            q4df2_conv2_add_norm_pack(s.z, s.dyn, kQ4Df2Dyn, L.base_f, kQ4Df2Block, 1, s.x,
                                      w.layer_[(size_t) k].attn_norm, d.rms_eps, s.act_a, s.xn, stream);
        } else {
            q4df2_conv2_add(s.z, s.dyn, kQ4Df2Dyn, L.base_f, kQ4Df2Block, 1, s.x, stream);
        }
    }
    if (k < d.n_layers) {
        const Qwen4Dflash2Layer& L = w.layer_[(size_t) k];
        const Cache& c = cache_[(size_t) k];
        const float* sc = L.fp4_scale;
        wg::Call ca;
        ca.fmt = wg::Format::Bf16;
        ca.K = kE;
        ca.m[0] = mat(L.conv_a, kQ4Df2Dyn, nullptr, s.dyn, kQ4Df2Dyn);
        wg::gemm(ca, s.act_a, kQ4Df2Block, s.ws, stream);
        q4df2_conv2_pack(s.xn, s.dyn, kQ4Df2Dyn, L.base_a, kQ4Df2Block, 1, s.act_a, nullptr, stream);

        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kQ4Df2Q, sc + 0, s.q, kQ4Df2Q);
        qkv.m[1] = mat(L.wk, kQ4Df2KV, sc + 1, s.kb, kQ4Df2KV);
        qkv.m[2] = mat(L.wv, kQ4Df2KV, sc + 2, s.vb, kQ4Df2KV);
        wg::gemm(qkv, s.act_a, kQ4Df2Block, s.ws, stream);

        Q4Df2BatchKv kv;
        kv.k[0] = c.k;
        kv.v[0] = c.v;
        q4df2_block_qk_prep_batch(s.q, s.kb, s.vb, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, kQ4Df2Block,
                                  1, s.qr, kv, c.cap, stream);
        return;
    }

    q4df2_norm_draft_pack(s.x, w.norm_, d.rms_eps, kQ4Df2Block, 1, n, s.act_a, s.hq, s.hd, stream);
    bp::fp4_dense::quantize(s.hd, n, kE, kE, s.head_act, s.head_gs, stream);
    bp::fp4_dense::product(w.head_fp4_, w.head_fp4_scale_, w.head_rows_, kE, s.head_act, s.head_gs, n, s.logits,
                           w.head_rows_, false, stream);

    wg::Call sc_call;
    sc_call.fmt = wg::Format::Bf16;
    sc_call.K = kE;
    sc_call.m[0] = mat(w.sel_h_, kQ4Df2Rank, nullptr, s.g, kQ4Df2Rank);
    wg::gemm(sc_call, s.act_a, n, s.ws, stream);

    q4df2_top16(s.logits, w.head_q8_, w.head_planes_, s.hq, n, w.n_vocab_, w.head_rows_, d.logit_softcap, s.top_scr, s.cand,
                s.tail_lse, stream);
    q4df2_select(meta_d_, 2, s.cand, s.tail_lse, s.g, w.pred_, w.succ_, 1, n, d.logit_softcap, ids_d_, kQ4Df2Block,
                 conf_d_, kQ4Df2Block, stream);
    cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

void Qwen4Dflash2Hook::draft_body(int64_t pos, int n, void* stream) {
    const Dflash2Geo& d = w_->geo_;
    const auto& s = w_->shared_scr_;
    const cudaStream_t st = (cudaStream_t) stream;
    cudaMemcpyAsync(meta_d_, meta_h_, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    for (int k = 0; k <= d.n_layers; ++k) {
        if (k > 0) {
            const Cache& c = cache_[(size_t) k - 1];
            const bk::GqaWindowSeg seg = {c.k, c.v, pos, kQ4Df2Block, pos + kQ4Df2Block, d.window, c.cap,
                                          /*block=*/false, {}, lo_, meta_d_ + 1, d.causal, meta_d_ + 2};
            bk::gqa_window_attn_segs(s.qr, kQ4Df2Heads, kQ4Df2KvHeads, kQ4Df2HeadDim, &seg, 1, s.att_scr,
                                     s.att_cells, s.attn, stream, true);
        }
        stage(k, n, stream);
    }
}

basalt::model::Result Qwen4Dflash2Hook::commit_and_draft_begin(const float* tap, int tap_rows, int64_t commit_pos0,
                                                               int commit_rows, int32_t anchor, int64_t draft_pos,
                                                               int n_draft, void* stream) {
    if (!w_) return {basalt::model::Status::NotImplemented, "qwen4exp: no dflash2 drafter"};
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    const int n = std::min(n_draft, kQ4Df2Drafts);
    const cudaStream_t st = (cudaStream_t) stream;
    if (!stream) graphs_ = false;
    static const bool full_graph = basalt::core::exp_flag("df2_full_graph", 1.0) != 0.0;
    static const bool fuse_cd = basalt::core::exp_flag("df2_fuse_commit_draft", 1.0) != 0.0;
    if (fuse_cd && graphs_ && st && full_graph && commit_rows >= 1 && commit_rows <= kQ4Df2Block && n >= 1) {
        // Compute post-commit ring bounds to validate draft_pos and populate meta_h_[2] before single-graph launch.
        const int64_t cap = cache_[0].cap;
        const int64_t end = commit_pos0 + commit_rows;
        const int64_t start = commit_rows > cap ? end - cap : commit_pos0;
        const int64_t new_lo = (commit_pos0 == 0 || start > hi_ || end < lo_)
                                   ? start
                                   : std::max(std::min(lo_, start), end - cap);
        const int64_t new_hi = end;
        if (draft_pos >= 1 && draft_pos - 1 < new_hi && draft_pos - 1 >= new_lo) {
            for (int t = 0; t < commit_rows; ++t) pos_h_[t] = (int32_t) (commit_pos0 + t);
            meta_h_[0] = anchor;
            meta_h_[1] = (int32_t) draft_pos;
            meta_h_[2] = (int32_t) new_lo;
            const Dflash2Geo& d = w_->geo_;
            const auto& s = w_->shared_scr_;
            const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
                return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
            };
            try {
                auto& g = commit_draft_graphs_[commit_rows][n];
                if (g.exec && (g.tap != tap || g.tap_rows != tap_rows)) {
                    cudaGraphExecDestroy(g.exec);
                    g.exec = nullptr;
                }
                if (!g.exec) {
                    const int64_t saved_lo = lo_, saved_hi = hi_;
                    lo_ = new_lo;
                    hi_ = new_hi;
                    const auto enqueue = [&] {
                        {
                            bk::PdlScope pdl(true);
                            cudaMemcpyAsync(pos_d_, pos_h_, (size_t) commit_rows * 4, cudaMemcpyHostToDevice, st);
                            q4df2_pack_tap_bf16(tap, (int64_t) tap_rows * kE, nullptr, commit_rows, s.tap_bf16, st);
                            wg::Call fc;
                            fc.fmt = wg::Format::Bf16;
                            fc.K = kQ4Df2Targets * kE;
                            fc.m[0] = mat(w_->fc_, kE, nullptr, s.c_raw, kE);
                            wg::gemm(fc, s.tap_bf16, commit_rows, s.ws, st);
                            wg::norm_pack(s.c_raw, w_->hidden_norm_, d.rms_eps, kE, commit_rows, s.act_a, nullptr, st);
                            for (int l = 0; l < d.n_layers; ++l) {
                                const Qwen4Dflash2Layer& L = w_->layer_[(size_t) l];
                                const Cache& c = cache_[(size_t) l];
                                wg::Call kv;
                                kv.fmt = wg::Format::Nvfp4;
                                kv.K = kE;
                                kv.n = 2;
                                kv.m[0] = mat(L.wk, kQ4Df2KV, L.fp4_scale + 1, s.kb, kQ4Df2KV);
                                kv.m[1] = mat(L.wv, kQ4Df2KV, L.fp4_scale + 2, s.vb, kQ4Df2KV);
                                wg::gemm(kv, s.act_a, commit_rows, s.ws, st);
                                Q4Df2CommitSegs segs;
                                segs.k[0] = c.k;
                                segs.v[0] = c.v;
                                q4df2_kv_commit_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d_, nullptr,
                                                      commit_rows, segs, c.cap, st);
                            }
                        }
                        draft_body(draft_pos, n, stream);
                    };
                    graphs_ = capture_draft_graph(g.exec, st, enqueue);
                    lo_ = saved_lo;
                    hi_ = saved_hi;
                    if (graphs_) {
                        g.tap = tap;
                        g.tap_rows = tap_rows;
                    }
                }
                if (g.exec) {
                    const cudaError_t launch = cudaGraphLaunch(g.exec, st);
                    if (launch != cudaSuccess)
                        return {basalt::model::Status::Error,
                                std::string("qwen4exp: dflash2 commit+draft graph: ") + cudaGetErrorString(launch)};
                    note(commit_pos0, commit_rows);
                    pending_ = n;
                    return {};
                }
            } catch (const std::exception& e) {
                return {basalt::model::Status::Error, std::string("qwen4exp: dflash2 commit+draft: ") + e.what()};
            }
        }
    }
    std::string cerr;
    if (!commit_seq(tap, tap_rows, commit_pos0, commit_rows, stream, cerr))
        return {basalt::model::Status::Error, cerr};
    return draft_begin(anchor, draft_pos, n_draft, stream);
}

basalt::model::Result Qwen4Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {basalt::model::Status::NotImplemented, "qwen4exp: no dflash2 drafter"};
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    n = std::min(n, kQ4Df2Drafts);
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < lo_) return {};

    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    meta_h_[2] = (int32_t) lo_;
    const cudaStream_t st = (cudaStream_t) stream;
    if (!stream) graphs_ = false;
    // --exp df2_full_graph=0: replay the draft layers eagerly (the GB10 champion's toggle; on by default)
    static const bool full_graph = basalt::core::exp_flag("df2_full_graph", 1.0) != 0.0;
    try {
        if (graphs_ && st && full_graph) {
            cudaGraphExec_t& g = g_draft_[n];
            if (!g) graphs_ = capture_draft_graph(g, st, [&] { draft_body(pos, n, stream); });
            if (g) {
                const cudaError_t launch = cudaGraphLaunch(g, st);
                if (launch != cudaSuccess)
                    return {basalt::model::Status::Error,
                            std::string("qwen4exp: dflash2 drafter: ") + cudaGetErrorString(launch)};
            } else {
                draft_body(pos, n, stream);
            }
        } else {
            draft_body(pos, n, stream);
        }
    } catch (const std::exception& e) {
        return {basalt::model::Status::Error, std::string("qwen4exp: dflash2 drafter: ") + e.what()};
    }
    pending_ = n;
    return {};
}

basalt::model::Result Qwen4Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) {
    n = 0;
    if (!w_) return {basalt::model::Status::NotImplemented, "qwen4exp: no dflash2 drafter"};
    if (pending_ == 0) return {};
    if (batch_owner_ != nullptr) {
        Qwen4Dflash2Batch* owner = batch_owner_;
        const int slot = batch_slot_, pend = pending_;
        batch_owner_ = nullptr;
        batch_slot_ = -1;
        pending_ = 0;
        return owner->take(slot, pend, ids, conf, max_n, n);
    }
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {basalt::model::Status::Error,
                std::string("qwen4exp: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
    const int lim = std::min(pending_, max_n);
    for (int i = 0; i < lim && ids_h_[i] >= 0 && ids_h_[i] < w_->n_vocab_; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
        ++n;
    }
    pending_ = 0;
    return {};
}

size_t Qwen4Dflash2Hook::running_bytes() const {
    if (!w_) return 0;
    size_t n = kRunHeadBytes;
    for (const Cache& c : cache_) n += 2 * (size_t) c.cap * kQ4Df2KV * 2;
    return n;
}

void Qwen4Dflash2Hook::running_state(int64_t pos, bool save, basalt::core::RunningState& st) const {
    if (!w_) return;
    if (save) {
        const int64_t W = std::min<int64_t>(w_->geo_.window, cache_[0].cap);
        const int64_t valid = (pos >= lo_ && pos <= hi_) ? std::clamp<int64_t>(pos - lo_, 0, std::min<int64_t>(W, pos)) : 0;
        const int64_t h[2] = {pos, valid};
        st.head.insert(st.head.end(), reinterpret_cast<const uint8_t*>(h), reinterpret_cast<const uint8_t*>(h) + sizeof h);
    } else {
        st.head.insert(st.head.end(), kRunHeadBytes, 0);
    }
    const size_t rb = (size_t) cache_[0].cap * kQ4Df2KV * 2;
    for (const Cache& c : cache_) {
        st.regions.push_back({c.k, rb});
        st.regions.push_back({c.v, rb});
    }
}

bool Qwen4Dflash2Hook::running_restored(int64_t pos, const uint8_t* head) {
    if (!w_) return true;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    if (!head) {
        lo_ = hi_ = pos;
        return false;
    }
    int64_t h[2] = {};
    std::memcpy(h, head, sizeof h);
    const int64_t W = std::min<int64_t>(w_->geo_.window, cache_[0].cap);
    if (h[0] != pos || h[1] < 0 || h[1] > W || h[1] > pos) {
        lo_ = hi_ = pos;
        return false;
    }
    lo_ = pos - h[1];
    hi_ = pos;
    return true;
}

// ---- multi-slot batched DFlash 2 commit & draft -----------------------------------------------------------------------

Qwen4Dflash2Batch::~Qwen4Dflash2Batch() {
    for (const auto& g : commit_graphs_)
        if (g.exec) cudaGraphExecDestroy(g.exec);
    for (const auto& g : draft_graphs_)
        if (g.exec) cudaGraphExecDestroy(g.exec);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Qwen4Dflash2Batch::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Qwen4Dflash2Batch::init(const Qwen4Dflash2Weights* w, int max_sessions, int max_rows, std::string& err) {
    if (!w || max_sessions <= 1) return true;
    const Dflash2Geo& d = w->geo_;
    const size_t E = kE, ff = (size_t) d.n_ff;
    const int S_all = std::min(max_sessions, (int) bk::kWindowSegsMax);
    const int CR = S_all * kQ4Df2Block;
    const int CD = S_all * kHeadDrafts;
    const int CM = std::max(max_rows, wg::kRows);
    const int CG = (std::max(CR, CM) + wg::kRows - 1) / wg::kRows;
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };

    max_sessions_ = S_all;
    max_rows_ = max_rows;

    c_meta_d_ = (int32_t*) dev((size_t) CM * 3 * 4, ok);
    if (ok && cudaMallocHost((void**) &c_meta_h_, (size_t) CM * 3 * 4) != cudaSuccess) ok = false;
    if (c_meta_h_) pinned_.push_back(c_meta_h_);

    c_tap_bf16_ = dev((size_t) CG * wg::act_bytes((int64_t) kQ4Df2Targets * E), ok);
    c_raw_ = f((size_t) CM * E);
    c_act_ = dev((size_t) CG * wg::act_bytes(E), ok);
    c_kb_ = f((size_t) CM * kQ4Df2KV);
    c_vb_ = f((size_t) CM * kQ4Df2KV);

    anchor_emb_ = f((size_t) S_all * E);

    x_ = f((size_t) CR * E);
    xn_ = f((size_t) CR * E);
    z_ = f((size_t) CR * E);
    dyn_ = f((size_t) CR * kQ4Df2Dyn);
    q_ = f((size_t) CR * kQ4Df2Q);
    kb_ = f((size_t) CR * kQ4Df2KV);
    vb_ = f((size_t) CR * kQ4Df2KV);
    qr_ = f((size_t) CR * kQ4Df2Q);
    attn_ = f((size_t) CR * kQ4Df2Q);
    act_a_ = dev((size_t) CG * wg::act_bytes(E), ok);
    act_q_ = dev((size_t) CG * wg::act_bytes(kQ4Df2Q), ok);
    act_h_ = dev((size_t) CG * wg::act_bytes((int64_t) ff), ok);
    {
        size_t pf = 0, tk = 0;
        ws_need(d, pf, tk);
        pf *= (size_t) CG;
        tk *= (size_t) CG;
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    att_cells_ = ring_cells_of(d) + 64;
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, CR, kQ4Df2Heads, kQ4Df2HeadDim));

    logits_ = f((size_t) CD * (size_t) w->head_rows_);
    hd_ = f((size_t) CD * E);
    head_gs_ = f((size_t) CD);
    head_act_ = dev(bp::fp4_dense::act_bytes(CD, kE), ok);
    g_ = f((size_t) CD * kQ4Df2Rank);
    tail_lse_ = f((size_t) CD * 2);
    hq_ = dev(bk::native_q8_1_bytes(kE, CD), ok);
    top_scr_ = dev(q4df2_top16_scratch_bytes(CD, w->n_vocab_), ok);
    cand_ = (int32_t*) dev((size_t) CD * 2 * kQ4Df2TopK * 4, ok);

    d_meta_d_ = (int32_t*) dev((size_t) S_all * 4 * 4, ok);
    out_d_ = (int32_t*) dev((size_t) S_all * 2 * kQ4Df2Block * 4, ok);
    if (ok && cudaMallocHost((void**) &d_meta_h_, (size_t) S_all * 4 * 4) != cudaSuccess) ok = false;
    if (d_meta_h_) pinned_.push_back(d_meta_h_);
    if (ok && cudaMallocHost((void**) &out_h_, (size_t) S_all * 2 * kQ4Df2Block * 4) != cudaSuccess) ok = false;
    if (out_h_) pinned_.push_back(out_h_);

    if (!ok) {
        cudaGetLastError();
        err = "qwen4exp dflash2: out of VRAM for batched drafter";
        return false;
    }
    w_ = w;
    return true;
}

bool Qwen4Dflash2Batch::commit_kept(Qwen4Dflash2Hook* const* hooks, int n_seg, const int32_t* seg_of_row_h,
                                    const int32_t* row_idx_h, const int32_t* pos_h, int total_rows, const float* tap,
                                    int tap_rows, void* stream, std::string& err) {
    if (!w_ || total_rows <= 0 || n_seg <= 0) return true;
    const Dflash2Geo& d = w_->geo_;
    const cudaStream_t st = (cudaStream_t) stream;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };
    if (!st) graphs_ = false;
    try {
        std::memcpy(c_meta_h_, seg_of_row_h, (size_t) total_rows * 4);
        std::memcpy(c_meta_h_ + total_rows, row_idx_h, (size_t) total_rows * 4);
        std::memcpy(c_meta_h_ + 2 * total_rows, pos_h, (size_t) total_rows * 4);

        const auto enqueue = [&] {
            const int32_t* c_seg_d = c_meta_d_;
            const int32_t* c_ridx_d = c_meta_d_ + total_rows;
            const int32_t* c_pos_d = c_meta_d_ + 2 * total_rows;
            cudaMemcpyAsync(c_meta_d_, c_meta_h_, (size_t) total_rows * 3 * 4, cudaMemcpyHostToDevice, st);

            bk::PdlScope pdl(true);
            q4df2_pack_tap_bf16(tap, (int64_t) tap_rows * kE, c_ridx_d, total_rows, c_tap_bf16_, st);
            wg::Call fc;
            fc.fmt = wg::Format::Bf16;
            fc.K = kQ4Df2Targets * kE;
            fc.m[0] = mat(w_->fc_, kE, nullptr, c_raw_, kE);
            wg::gemm(fc, c_tap_bf16_, total_rows, ws_, st);
            wg::norm_pack(c_raw_, w_->hidden_norm_, d.rms_eps, kE, total_rows, c_act_, nullptr, st);

            Q4Df2CommitSegs segs;
            const int64_t cap = hooks[0]->cache_[0].cap;
            for (int l = 0; l < d.n_layers; ++l) {
                const Qwen4Dflash2Layer& L = w_->layer_[(size_t) l];
                for (int i = 0; i < n_seg; ++i) {
                    segs.k[i] = hooks[i]->cache_[(size_t) l].k;
                    segs.v[i] = hooks[i]->cache_[(size_t) l].v;
                }
                wg::Call kv;
                kv.fmt = wg::Format::Nvfp4;
                kv.K = kE;
                kv.n = 2;
                kv.m[0] = mat(L.wk, kQ4Df2KV, L.fp4_scale + 1, c_kb_, kQ4Df2KV);
                kv.m[1] = mat(L.wv, kQ4Df2KV, L.fp4_scale + 2, c_vb_, kQ4Df2KV);
                wg::gemm(kv, c_act_, total_rows, ws_, st);
                q4df2_kv_commit_batch(c_kb_, c_vb_, L.k_norm, d.rms_eps, d.rope_base, c_pos_d, c_seg_d, total_rows,
                                      segs, cap, st);
            }
        };

        if (graphs_ && st) {
            CommitGraph* cg = nullptr;
            for (CommitGraph& c : commit_graphs_) {
                if (c.exec && c.tap == tap && c.tap_rows == tap_rows && c.total_rows == total_rows &&
                    c.n_seg == n_seg && std::equal(hooks, hooks + n_seg, c.hooks)) {
                    cg = &c;
                    break;
                }
            }
            if (!cg) {
                cg = &commit_graphs_[commit_next_];
                commit_next_ = (commit_next_ + 1) % kGraphCache;
                if (cg->exec) {
                    (void) cudaStreamSynchronize(st);
                    cudaGraphExecDestroy(cg->exec);
                    cg->exec = nullptr;
                }
                if (capture_draft_graph(cg->exec, st, enqueue)) {
                    cg->tap = tap;
                    cg->tap_rows = tap_rows;
                    cg->total_rows = total_rows;
                    cg->n_seg = n_seg;
                    std::copy(hooks, hooks + n_seg, cg->hooks);
                } else {
                    graphs_ = false;
                    cg = nullptr;
                }
            }
            if (cg && cg->exec) {
                const cudaError_t launch = cudaGraphLaunch(cg->exec, st);
                if (launch != cudaSuccess) {
                    err = std::string("qwen4exp dflash2 batch commit graph: ") + cudaGetErrorString(launch);
                    return false;
                }
            } else {
                enqueue();
            }
        } else {
            enqueue();
        }
        int32_t s_pos0[bk::kWindowSegsMax] = {};
        int s_cnt[bk::kWindowSegsMax] = {};
        for (int r = 0; r < total_rows; ++r) {
            const int s = seg_of_row_h[r];
            if (s >= 0 && s < n_seg) {
                if (s_cnt[s]++ == 0) s_pos0[s] = pos_h[r];
            }
        }
        for (int i = 0; i < n_seg; ++i)
            if (s_cnt[i] > 0) hooks[i]->note(s_pos0[i], s_cnt[i]);
        return true;
    } catch (const std::exception& e) {
        err = std::string("qwen4exp dflash2 batch commit: ") + e.what();
        return false;
    }
}

basalt::model::Result Qwen4Dflash2Batch::draft(Qwen4Dflash2Hook* const* hooks, const int32_t* anchors,
                                               const int64_t* pos, const int* n, int count, void* stream) {
    if (!w_) return {basalt::model::Status::NotImplemented, "qwen4exp: no dflash2 drafter"};
    if (count <= 0) return {};
    if (count > max_sessions_) {
        for (int i = 0; i < count; ++i)
            if (basalt::model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
        return {};
    }

    Qwen4Dflash2Hook* act[bk::kWindowSegsMax] = {};
    int32_t act_anchors[bk::kWindowSegsMax] = {};
    int act_n[bk::kWindowSegsMax] = {};
    int64_t act_pos[bk::kWindowSegsMax] = {};
    int B = 0;
    for (int i = 0; i < count; ++i) {
        Qwen4Dflash2Hook& hk = *hooks[i];
        hk.pending_ = 0;
        hk.batch_owner_ = nullptr;
        hk.batch_slot_ = -1;
        const int ni = std::min(n[i], kQ4Df2Drafts);
        const int64_t pi = pos[i];
        if (ni < 1 || pi < 1 || pi - 1 >= hk.hi_ || pi - 1 < hk.lo_) continue;
        act[B] = &hk;
        act_anchors[B] = anchors[i];
        act_n[B] = ni;
        act_pos[B] = pi;
        ++B;
    }
    if (B == 0) return {};
    if (B == 1) return act[0]->draft_begin(act_anchors[0], act_pos[0], act_n[0], stream);

    const Qwen4Dflash2Weights& w = *w_;
    const Dflash2Geo& d = w.geo_;
    const cudaStream_t st = (cudaStream_t) stream;
    if (!st) graphs_ = false;
    for (int c = 0; c < B; ++c) {
        d_meta_h_[2 * c] = act_anchors[c];
        d_meta_h_[2 * c + 1] = (int32_t) act_pos[c];
        d_meta_h_[2 * B + c] = act_anchors[c];
        d_meta_h_[3 * B + c] = (int32_t) act[c]->lo_;
    }

    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    int n_max = 1;
    for (int b = 0; b < B; ++b) n_max = std::max(n_max, act_n[b]);
    const int blk = n_max + 1;
    const int R = B * blk;

    try {
        const auto enqueue = [&] {
            const int32_t* meta_d = d_meta_d_;
            const int32_t* anchor_d = d_meta_d_ + 2 * B;
            const int32_t* lo_d = d_meta_d_ + 3 * B;
            int32_t* ids_d = out_d_;
            float* conf_d = reinterpret_cast<float*>(out_d_ + (size_t) B * kQ4Df2Block);
            cudaMemcpyAsync(d_meta_d_, d_meta_h_, (size_t) B * 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st);

            bk::PdlScope pdl(true);
            w.embed_->gather_dev(anchor_d, B, anchor_emb_, st);
            q4df2_block_inputs_batch(anchor_emb_, w.mask_, blk, B, x_, st);
            wg::norm_pack(x_, w.layer_[0].attn_norm, d.rms_eps, kE, R, act_a_, xn_, st);

            for (int l = 0; l < d.n_layers; ++l) {
                const Qwen4Dflash2Layer& L = w.layer_[(size_t) l];
                const float* sc = L.fp4_scale;
                wg::Call ca;
                ca.fmt = wg::Format::Bf16;
                ca.K = kE;
                ca.m[0] = mat(L.conv_a, kQ4Df2Dyn, nullptr, dyn_, kQ4Df2Dyn);
                wg::gemm(ca, act_a_, R, ws_, st);
                q4df2_conv2_pack(xn_, dyn_, kQ4Df2Dyn, L.base_a, blk, B, act_a_, nullptr, st);

                wg::Call qkv;
                qkv.fmt = wg::Format::Nvfp4;
                qkv.K = kE;
                qkv.n = 3;
                qkv.m[0] = mat(L.wq, kQ4Df2Q, sc + 0, q_, kQ4Df2Q);
                qkv.m[1] = mat(L.wk, kQ4Df2KV, sc + 1, kb_, kQ4Df2KV);
                qkv.m[2] = mat(L.wv, kQ4Df2KV, sc + 2, vb_, kQ4Df2KV);
                wg::gemm(qkv, act_a_, R, ws_, st);

                Q4Df2BatchKv kv;
                for (int c = 0; c < B; ++c) {
                    const auto& cc = act[c]->cache_[(size_t) l];
                    kv.k[c] = cc.k;
                    kv.v[c] = cc.v;
                }
                q4df2_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d, blk, B,
                                          qr_, kv, act[0]->cache_[(size_t) l].cap, st);
                {
                    bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
                    for (int c = 0; c < B; ++c) {
                        const auto& cc = act[c]->cache_[(size_t) l];
                        const int64_t p0 = act_pos[c];
                        gsegs[c] = {cc.k, cc.v, p0, blk, p0 + blk, d.window, cc.cap, /*block=*/false, {},
                                    act[c]->lo_, meta_d + 2 * c + 1, d.causal, lo_d + c};
                    }
                    bk::gqa_window_attn_segs(qr_, kQ4Df2Heads, kQ4Df2KvHeads, kQ4Df2HeadDim, gsegs, B, att_scr_,
                                             att_cells_, attn_, st, true);
                }

                wg::pack(attn_, kQ4Df2Q, kQ4Df2Q, R, act_q_, st);
                wg::Call o;
                o.fmt = wg::Format::Nvfp4;
                o.K = kQ4Df2Q;
                o.m[0] = mat(L.wo, kE, sc + 3, z_, kE);
                wg::gemm(o, act_q_, R, ws_, st);
                q4df2_conv2_add_norm_pack(z_, dyn_, kQ4Df2Dyn, L.base_a, blk, B, x_, L.post_norm, d.rms_eps, act_a_,
                                          xn_, st);

                wg::Call cf;
                cf.fmt = wg::Format::Bf16;
                cf.K = kE;
                cf.m[0] = mat(L.conv_f, kQ4Df2Dyn, nullptr, dyn_, kQ4Df2Dyn);
                wg::gemm(cf, act_a_, R, ws_, st);
                q4df2_conv2_pack(xn_, dyn_, kQ4Df2Dyn, L.base_f, blk, B, act_a_, nullptr, st);

                wg::Call gu;
                gu.fmt = wg::Format::Nvfp4;
                gu.K = kE;
                gu.n = 2;
                gu.epi = wg::Epilogue::SwiGLU;
                gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
                gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
                gu.act_out = act_h_;
                wg::gemm(gu, act_a_, R, ws_, st);

                wg::Call dn;
                dn.fmt = wg::Format::Nvfp4;
                dn.K = d.n_ff;
                dn.m[0] = mat(L.down, kE, sc + 6, z_, kE);
                wg::gemm(dn, act_h_, R, ws_, st);
                if (l + 1 < d.n_layers) {
                    q4df2_conv2_add_norm_pack(z_, dyn_, kQ4Df2Dyn, L.base_f, blk, B, x_,
                                              w.layer_[(size_t) l + 1].attn_norm, d.rms_eps, act_a_, xn_, st);
                } else {
                    q4df2_conv2_add(z_, dyn_, kQ4Df2Dyn, L.base_f, blk, B, x_, st);
                }
            }

            const int head_slots = std::max(1, max_sessions_ * kHeadDrafts / n_max);
            for (int s0 = 0; s0 < B; s0 += head_slots) {
                const int cn = std::min(head_slots, B - s0);
                const int D_rows = cn * n_max;
                q4df2_norm_draft_pack(x_ + (size_t) s0 * blk * kE, w.norm_, d.rms_eps, blk, cn, n_max, act_a_, hq_,
                                      hd_, st);
                bp::fp4_dense::quantize(hd_, D_rows, kE, kE, head_act_, head_gs_, st);
                bp::fp4_dense::product(w.head_fp4_, w.head_fp4_scale_, w.head_rows_, kE, head_act_, head_gs_, D_rows,
                                       logits_, w.head_rows_, false, st);

                wg::Call sc_call;
                sc_call.fmt = wg::Format::Bf16;
                sc_call.K = kE;
                sc_call.m[0] = mat(w.sel_h_, kQ4Df2Rank, nullptr, g_, kQ4Df2Rank);
                wg::gemm(sc_call, act_a_, D_rows, ws_, st);

                q4df2_top16(logits_, w.head_q8_, w.head_planes_, hq_, D_rows, w.n_vocab_, w.head_rows_, d.logit_softcap,
                            top_scr_, cand_, tail_lse_, st);
                q4df2_select(meta_d + 2 * s0, 2, cand_, tail_lse_, g_, w.pred_, w.succ_, cn, n_max, d.logit_softcap,
                             ids_d + (size_t) s0 * kQ4Df2Block, kQ4Df2Block, conf_d + (size_t) s0 * kQ4Df2Block,
                             kQ4Df2Block, st);
            }
            cudaMemcpyAsync(out_h_, out_d_, (size_t) B * 2 * kQ4Df2Block * 4, cudaMemcpyDeviceToHost, st);
        };

        if (graphs_ && st) {
            DraftGraph* dg = nullptr;
            for (DraftGraph& g : draft_graphs_) {
                if (g.exec && g.B == B && g.blk == blk && g.n_max == n_max && std::equal(act, act + B, g.hooks)) {
                    dg = &g;
                    break;
                }
            }
            if (!dg) {
                dg = &draft_graphs_[draft_next_];
                draft_next_ = (draft_next_ + 1) % kGraphCache;
                if (dg->exec) {
                    (void) cudaStreamSynchronize(st);
                    cudaGraphExecDestroy(dg->exec);
                    dg->exec = nullptr;
                }
                if (capture_draft_graph(dg->exec, st, enqueue)) {
                    dg->B = B;
                    dg->blk = blk;
                    dg->n_max = n_max;
                    std::copy(act, act + B, dg->hooks);
                } else {
                    graphs_ = false;
                    dg = nullptr;
                }
            }
            if (dg && dg->exec) {
                const cudaError_t launch = cudaGraphLaunch(dg->exec, st);
                if (launch != cudaSuccess)
                    return {basalt::model::Status::Error,
                            std::string("qwen4exp: dflash2 draft graph: ") + cudaGetErrorString(launch)};
            } else {
                enqueue();
            }
        } else {
            enqueue();
        }
    } catch (const std::exception& e) {
        return {basalt::model::Status::Error, std::string("qwen4exp: dflash2 drafter: ") + e.what()};
    }

    batch_B_ = B;
    sync_stream_ = stream;
    synced_ = false;
    for (int b = 0; b < B; ++b) {
        act[b]->pending_ = act_n[b];
        act[b]->batch_owner_ = this;
        act[b]->batch_slot_ = b;
    }
    return {};
}

basalt::model::Result Qwen4Dflash2Batch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!synced_) {
        if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
            return {basalt::model::Status::Error,
                    std::string("qwen4exp: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
        synced_ = true;
    }
    const int lim = std::min(pending, max_n);
    const int32_t* si = out_h_ + (size_t) slot * kQ4Df2Block;
    const float* sc = reinterpret_cast<const float*>(out_h_ + (size_t) batch_B_ * kQ4Df2Block) + (size_t) slot * kQ4Df2Block;
    for (int i = 0; i < lim && si[i] >= 0 && si[i] < w_->n_vocab_; ++i) {
        ids[i] = si[i];
        conf[i] = sc[i];
        ++n;
    }
    return {};
}

}  // namespace basalt::models::qwen4exp
