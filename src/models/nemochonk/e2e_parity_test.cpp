// src/models/nemochonk/e2e_parity_test.cpp - Live GPU end-to-end 40-block + MTP depth-3 parity harness
// against Tier B real-checkpoint oracle (100% VRAM resident & simulated 32 GB RAM-offload modes).
#include "basalt/core/tp_comm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/platform/system.hpp"
#include "models/nemochonk/adapter.hpp"
#include "models/nemochonk/options.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::nemochonk;

namespace {

const std::vector<int32_t> kPromptTokens = {1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4};
const std::vector<int32_t> kExpectedMtp = {1073, 2731, 14852};

std::string resolve_tier_b_dir(const std::string& raw) {
    if (raw.empty()) return {};
    namespace fs = std::filesystem;
    const fs::path base(raw);
    const fs::path candidates[] = {base, base / "tier_b"};
    for (const fs::path& cand : candidates) {
        if (fs::is_regular_file(cand / "last_top64_ids.bin") &&
            fs::is_regular_file(cand / "last_top64_logits.bin")) {
            return cand.string();
        }
    }
    return {};
}

template <typename T>
std::vector<T> load_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "FATAL: cannot open %s\n", path.c_str());
        std::exit(1);
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

void save_bin(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

double softmax_kl(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
    const size_t n = p_logits.size();
    double mp = -1e30, mq = -1e30;
    for (size_t i = 0; i < n; ++i) {
        if (p_logits[i] > mp) mp = p_logits[i];
        if (q_logits[i] > mq) mq = q_logits[i];
    }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sp += std::exp(static_cast<double>(p_logits[i]) - mp);
        sq += std::exp(static_cast<double>(q_logits[i]) - mq);
    }
    const double lp_z = mp + std::log(sp);
    const double lq_z = mq + std::log(sq);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = static_cast<double>(p_logits[i]) - lp_z;
        const double log_q = static_cast<double>(q_logits[i]) - lq_z;
        const double p = std::exp(log_p);
        if (p > 1e-30) kl += p * (log_p - log_q);
    }
    return kl;
}

}  // namespace

int main(int argc, char** argv) {
    bool offload_32g = false;
    bool q80_screen = true;
    bool no_overlap = false;
    bool pack_gdp_mxfp8 = true;
    bool pack_output_mxfp8 = true;
    bool pack_bf16_linears_mxfp8 = true;
    int diag_vram = -1;
    int vram_reserve_mib = 2048;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29501";
    std::string tp_backend = "auto";
    std::string pack_path;
    std::string golden_raw;
    std::string trunk_overlay_path;
    std::string save_logits_path;
    std::string ref_logits_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--offload-32g") {
            offload_32g = true;
            vram_reserve_mib = 65536;  // Leave ~30 GiB usable VRAM on 96 GiB RTX PRO 6000
        } else if (a == "--pack" && i + 1 < argc) {
            pack_path = argv[++i];
        } else if (a == "--golden" && i + 1 < argc) {
            golden_raw = argv[++i];
        } else if (a == "--diag-vram" && i + 1 < argc) {
            diag_vram = std::atoi(argv[++i]);
        } else if (a == "--vram-reserve-mib" && i + 1 < argc) {
            vram_reserve_mib = std::atoi(argv[++i]);
        } else if (a == "--draft-bf16") {
            q80_screen = false;
        } else if (a == "--draft-q80-screen") {
            q80_screen = true;
        } else if (a == "--no-overlap") {
            no_overlap = true;
        } else if (a == "--pack-gdp-mxfp8") {
            pack_gdp_mxfp8 = true;
        } else if (a == "--no-pack-gdp-mxfp8") {
            pack_gdp_mxfp8 = false;
        } else if (a == "--pack-output-mxfp8") {
            pack_output_mxfp8 = true;
        } else if (a == "--no-pack-output-mxfp8") {
            pack_output_mxfp8 = false;
        } else if (a == "--pack-bf16-linears-mxfp8") {
            pack_bf16_linears_mxfp8 = true;
        } else if (a == "--no-pack-bf16-linears-mxfp8") {
            pack_bf16_linears_mxfp8 = false;
        } else if (a == "--trunk-overlay" && i + 1 < argc) {
            trunk_overlay_path = argv[++i];
        } else if (a == "--save-logits" && i + 1 < argc) {
            save_logits_path = argv[++i];
        } else if (a == "--ref-logits" && i + 1 < argc) {
            ref_logits_path = argv[++i];
        } else if (a == "--tp" && i + 1 < argc) {
            tp_size = std::atoi(argv[++i]);
        } else if (a == "--tp-rank" && i + 1 < argc) {
            tp_rank = std::atoi(argv[++i]);
        } else if (a == "--tp-master" && i + 1 < argc) {
            tp_master = argv[++i];
        } else if (a == "--tp-backend" && i + 1 < argc) {
            tp_backend = argv[++i];
        }
    }

    if (pack_path.empty()) pack_path = basalt::platform::get_env("BASALT_NEMOCHONK_PACK");
    if (golden_raw.empty()) golden_raw = basalt::platform::get_env("BASALT_NEMOCHONK_GOLDEN_DIR");
    const std::string tier_b_dir = resolve_tier_b_dir(golden_raw);
    if (pack_path.empty() || !std::filesystem::is_regular_file(pack_path) || tier_b_dir.empty()) {
        std::printf("SKIP: NemoChonk pack or Tier B golden fixtures not found "
                    "(pass --pack/--golden or set BASALT_NEMOCHONK_PACK and BASALT_NEMOCHONK_GOLDEN_DIR)\n");
        return 77;
    }

    std::shared_ptr<core::TpComm> tp_comm;
    if (tp_size > 1) {
        core::TpConfig tcfg;
        tcfg.world_size = tp_size;
        tcfg.rank = tp_rank;
        tcfg.master = tp_master;
        if (!core::parse_tp_backend(tp_backend, tcfg.backend)) {
            std::fprintf(stderr, "FATAL: unknown --tp-backend '%s'\n", tp_backend.c_str());
            return 2;
        }
        std::string terr;
        tp_comm = core::TpComm::create(tcfg, terr);
        if (!tp_comm) {
            std::fprintf(stderr, "TP INIT FAILED: %s\n", terr.c_str());
            return 1;
        }
    }

    auto ad = make_adapter();
    auto opts_base = ad->make_options();
    auto* opts = dynamic_cast<NemoChonkOptions*>(opts_base.get());
    opts->draft_lm_head = q80_screen ? DraftLmHeadMode::Q80Screen : DraftLmHeadMode::Bf16;
    opts->shortcut_moe_overlap = !no_overlap;
    opts->mtp_depth = 3;
    opts->mtp_adaptive = false;  // Force depth=3 even in 32GB offload parity test to verify MTP correctness!
    opts->vision_mode = VisionMode::Off;
    opts->prefix_cache = true;
    opts->pack_gdp_mxfp8 = pack_gdp_mxfp8;
    opts->pack_output_mxfp8 = pack_output_mxfp8;
    opts->pack_bf16_linears_mxfp8 = pack_bf16_linears_mxfp8;
    opts->trunk_overlay = trunk_overlay_path;
    ad->finish_flags(*opts_base);

    model::LoadRequest req;
    req.paths = {pack_path};
    req.max_context = 4096;
    req.sessions = 1;
    req.spec = 4;
    req.draft = true;
    req.vision = false;
    req.vram_reserve_mib = vram_reserve_mib;
    req.vram_reserve_given = true;
    req.diag_tier_vram = diag_vram;
    req.gpus.cards.emplace_back();
    req.gpus.cards[0].device = 0;
    req.tp = tp_comm;

    const auto t0 = std::chrono::steady_clock::now();
    model::Started started;
    model::Result r = ad->start(req, started);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!r.ok()) {
        std::fprintf(stderr, "START FAILED: %s\n", r.message.c_str());
        return 1;
    }
    auto* sess = started.sessions[0].get();
    std::printf("Loaded %s in %.2fs | %s | kv=%.1f MiB | running=%.1f MiB\n",
                offload_32g ? "OFFLOAD-32G" : "RESIDENT-PRO6000", load_s,
                sess->info_words().c_str(),
                static_cast<double>(sess->kv_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(sess->running_bytes()) / (1024.0 * 1024.0));

    // Prefill tokens 0..10 (11 tokens), then decode token 11 to get exact logits at pos 11
    model::PrefillRequest pr;
    pr.tokens = kPromptTokens.data();
    pr.n_tokens = static_cast<int>(kPromptTokens.size()) - 1;
    pr.pos = 0;
    r = sess->prefill_chunk(pr);
    if (!r.ok()) {
        std::fprintf(stderr, "PREFILL FAILED: %s\n", r.message.c_str());
        return 1;
    }

    const int n_vocab = static_cast<int>(started.model->desc().n_vocab);
    std::vector<float> logits(static_cast<size_t>(n_vocab), 0.0f);
    int32_t next_tok = -1;
    model::DecodeRequest dr;
    dr.tokens = &kPromptTokens.back();
    dr.n_tokens = 1;
    dr.pos = static_cast<int64_t>(kPromptTokens.size()) - 1;
    dr.next_token = &next_tok;
    dr.logits = logits.data();
    r = sess->decode_window(dr);
    if (!r.ok()) {
        std::fprintf(stderr, "DECODE FAILED: %s\n", r.message.c_str());
        return 1;
    }

    if (!save_logits_path.empty()) save_bin(save_logits_path, logits);

    // Compare against Tier B golden top-64 logits
    auto ref_ids = load_bin<int32_t>(tier_b_dir + "/last_top64_ids.bin");
    auto ref_top64 = load_bin<float>(tier_b_dir + "/last_top64_logits.bin");
    std::vector<float> got_top64(ref_ids.size());
    double max_abs_top64 = 0.0;
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        got_top64[i] = logits[static_cast<size_t>(ref_ids[i])];
        max_abs_top64 = std::max(max_abs_top64, std::abs(static_cast<double>(got_top64[i]) - static_cast<double>(ref_top64[i])));
    }
    const double kl_tierb = softmax_kl(ref_top64, got_top64);
    std::printf("[TRUNK] top1=%d (expected %d) | logit[34]=%.4f (ref %.4f) | top64 max_abs=%.4e | top64 KL=%.3e\n",
                next_tok, ref_ids[0], logits[34], ref_top64[0], max_abs_top64, kl_tierb);

    double kl_vs_res = 0.0;
    if (!ref_logits_path.empty()) {
        auto res_logits = load_bin<float>(ref_logits_path);
        double max_abs_full = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            max_abs_full = std::max(max_abs_full, std::abs(static_cast<double>(logits[i]) - static_cast<double>(res_logits[i])));
        }
        kl_vs_res = softmax_kl(res_logits, logits);
        std::printf("[FULL-VOCAB VS RESIDENT] 262144-way KL=%.3e | max_abs=%.4e\n", kl_vs_res, max_abs_full);
    }

    // Sequential MTP depth-3 draft check
    r = sess->draft_begin(next_tok, static_cast<int64_t>(kPromptTokens.size()), 3);
    if (!r.ok()) {
        std::fprintf(stderr, "DRAFT_BEGIN FAILED: %s\n", r.message.c_str());
        return 1;
    }
    int32_t d_ids[3] = {-1, -1, -1};
    float d_conf[3] = {0.f, 0.f, 0.f};
    int d_n = 0;
    r = sess->draft_end(d_ids, d_conf, 3, d_n, {});
    if (!r.ok()) {
        std::fprintf(stderr, "DRAFT_END FAILED: %s\n", r.message.c_str());
        return 1;
    }
    std::printf("[MTP depth=%d head=%s] got=[%d, %d, %d] expected=[%d, %d, %d]\n",
                d_n, q80_screen ? "q80-screen" : "bf16",
                d_ids[0], d_ids[1], d_ids[2], kExpectedMtp[0], kExpectedMtp[1], kExpectedMtp[2]);

    // Verify 4-token verify window + GDP rollback equivalence!
    const std::vector<int32_t> ver_toks = {next_tok, d_ids[0], d_ids[1], d_ids[2]};
    int32_t ver_picks[4] = {-1, -1, -1, -1};
    model::DecodeRequest vdr;
    vdr.tokens = ver_toks.data();
    vdr.n_tokens = 4;
    vdr.pos = static_cast<int64_t>(kPromptTokens.size());
    vdr.row_tokens = ver_picks;
    r = sess->decode_window(vdr);
    if (!r.ok()) {
        std::fprintf(stderr, "VERIFY WINDOW FAILED: %s\n", r.message.c_str());
        return 1;
    }
    int kept = 1;
    for (int j = 0; j < 3; ++j) {
        if (ver_picks[j] == d_ids[j]) ++kept;
        else break;
    }
    model::ModelSession* s_arr[1] = {sess};
    r = sess->decode_kept(s_arr, &kept, 1);
    if (!r.ok()) {
        std::fprintf(stderr, "DECODE_KEPT FAILED: %s\n", r.message.c_str());
        return 1;
    }
    std::printf("[VERIFY+ROLLBACK] picks=[%d, %d, %d, %d] | accepted_window_rows=%d/4\n",
                ver_picks[0], ver_picks[1], ver_picks[2], ver_picks[3], kept);

    auto ec = sess->expert_counts();
    auto cards = sess->experts_by_card();
    const double hit_pct = ec.lookups > 0 ? 100.0 * static_cast<double>(ec.hits) / static_cast<double>(ec.lookups) : 0.0;
    std::printf("[EXPERT TIER] slots=%lld (%.2f GiB) | hits=%lld/%lld (%.1f%%) offloaded=%lld files=%lld\n",
                cards.empty() ? 0ll : static_cast<long long>(cards[0].slots),
                cards.empty() ? 0.0 : static_cast<double>(cards[0].bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<long long>(ec.hits), static_cast<long long>(ec.lookups), hit_pct,
                static_cast<long long>(ec.offloaded), static_cast<long long>(ec.files));

    const bool mtp_ok = (d_n == 3 && d_ids[0] == kExpectedMtp[0] && d_ids[1] == kExpectedMtp[1] && d_ids[2] == kExpectedMtp[2]);
    const bool pass = (next_tok == ref_ids[0]) && (kl_tierb < 1e-4) && (ref_logits_path.empty() || kl_vs_res < 1e-4) && mtp_ok;
    std::printf("nemochonk_e2e_parity_test: %s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
