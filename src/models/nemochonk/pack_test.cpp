// src/models/nemochonk/pack_test.cpp - CPU unit tests for NemoChonk hybrid pattern, v8 non-gated layout,
// CLI flags, adaptive MTP depth gate, and Tekken v15 pre-tokenizer.
#include "basalt/core/model_file.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "models/nemochonk/adapter.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/model.hpp"
#include "models/nemochonk/options.hpp"
#include "models/nemochonk/pack.hpp"
#include "models/nemochonk/session.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

using namespace basalt::models::nemochonk;

static void test_hybrid_pattern() {
    const std::string pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::vector<BlockSpec> blocks;
    std::string err;
    CHECK(parse_hybrid_pattern(pat, blocks, err));
    CHECK(blocks.size() == 40);

    int n_gdp = 0, n_dsa = 0, n_dense = 0, n_moe = 0, n_none = 0;
    for (const BlockSpec& b : blocks) {
        if (b.mixer == MixerKind::Gdp) ++n_gdp;
        else ++n_dsa;
        if (b.ffn == FfnKind::Dense) ++n_dense;
        else if (b.ffn == FfnKind::Moe) ++n_moe;
        else ++n_none;
    }
    CHECK(n_gdp == 32 && n_dsa == 8);
    CHECK(n_dense == 4 && n_moe == 28 && n_none == 8);
    CHECK(blocks[0].mixer == MixerKind::Gdp && blocks[0].ffn == FfnKind::Dense && blocks[0].dense_ffn_slot == 1);
    CHECK(blocks[3].mixer == MixerKind::Dsa && blocks[3].ffn == FfnKind::Moe && blocks[3].mixer_slot == 5);
}

static void test_v8_nongated_expert_layout() {
    using namespace basalt::kernels::cpu;
    NativeFmt f;
    std::string err;
    CHECK(native_fmt(39, 39, 768, 4096, f, err, 0.f, -1, true, 16.0f));
    CHECK(f.non_gated);
    CHECK(f.clamped_relu2_limit == 16.0f);
    CHECK(f.up_off == 0 && f.up_row == 0);
    CHECK(f.down_off == 4096ull * 24ull * 17ull);
    CHECK(f.bytes == 3342336ull);

    const std::string text =
        "# experts v8: layer gu_type d_type offset blob_bytes up_type "
        "(n_expert 2, total 6684672, non_gated 1, clamped_relu2 16.0)\n"
        "0 39 39 0 3342336 -1\n";
    CHECK(expert_layout_load_text(text, 1, 2, err, 768, 4096));
    CHECK(expert_layout().version == 8);
    CHECK(expert_layout().fmt[0].non_gated);
    CHECK(expert_layout().fmt[0].clamped_relu2_limit == 16.0f);
    CHECK(expert_layout().blob_bytes(0) == 3342336ull);
}

static void test_adapter_flags() {
    auto ad = make_adapter();
    CHECK(std::string(ad->arch()) == "nemochonk");
    auto opts_base = ad->make_options();
    auto* opts = dynamic_cast<NemoChonkOptions*>(opts_base.get());
    CHECK(opts != nullptr);

    const char* argv_raw[] = {
        "basalt",
        "--draft-lm-head", "q80-screen",
        "--shortcut-moe-overlap",
        "--mtp-depth", "3",
        "--suffix-draft", "3",
        "--mtp-adaptive",
        "--pack-mxfp8-on-load",
        "--prefix-cache",
        "--trunk-overlay", "/tmp/test_overlay.ncto",
    };
    const int argc = static_cast<int>(sizeof(argv_raw) / sizeof(argv_raw[0]));
    std::vector<char*> argv(argc);
    for (int i = 0; i < argc; ++i) argv[i] = const_cast<char*>(argv_raw[i]);

    for (int i = 1; i < argc; ++i) {
        int code = 0;
        basalt::model::FlagArgs fa(argc, argv.data(), i);
        CHECK(ad->parse_flag(argv[i], fa, *opts_base, code));
        CHECK(code == 0);
    }
    CHECK(!ad->finish_flags(*opts_base).has_value());
    CHECK(opts->draft_lm_head == DraftLmHeadMode::Q80Screen);
    CHECK(opts->shortcut_moe_overlap == true);
    CHECK(opts->mtp_depth == 3);
    CHECK(opts->suffix_draft == 3);
    CHECK(opts->mtp_adaptive == true);
    CHECK(opts->pack_mxfp8_on_load == true);
    CHECK(opts->vision_mode == VisionMode::Off);
    CHECK(opts->vision == false);
    CHECK(opts->prefix_cache == true);
    CHECK(opts->trunk_overlay == "/tmp/test_overlay.ncto");
    CHECK(opts->spec == 4);

    // Shared CLI `--vision` sets o.vision=true, o.vision_in_engine=true -> VisionMode::Dynamic.
    {
        auto vopts = ad->make_options();
        auto* vo = dynamic_cast<NemoChonkOptions*>(vopts.get());
        CHECK(vo != nullptr);
        vo->vision = true;
        vo->vision_in_engine = true;
        CHECK(!ad->finish_flags(*vopts).has_value());
        CHECK(vo->vision_mode == VisionMode::Dynamic);
    }
    // Shared CLI `--vision-external` sets o.vision=true, o.vision_in_engine=false -> refused (exit code 2).
    {
        auto vopts = ad->make_options();
        vopts->vision = true;
        vopts->vision_in_engine = false;
        const auto rc = ad->finish_flags(*vopts);
        CHECK(rc.has_value() && *rc == 2);
    }
    // Restore resolved_cfg_ to VisionMode::Off for make_model() check below.
    CHECK(!ad->finish_flags(*opts_base).has_value());

    // Adaptive MTP hit-rate gate invariants (never slower than plain on low hit rates)
    CHECK(adaptive_mtp_depth(3, 0.95, true) == 3);
    CHECK(adaptive_mtp_depth(3, 0.65, true) == 3);
    CHECK(adaptive_mtp_depth(3, 0.50, true) == 2);
    CHECK(adaptive_mtp_depth(3, 0.40, true) == 1);
    CHECK(adaptive_mtp_depth(3, 0.25, true) == 0);
    CHECK(adaptive_mtp_depth(3, 0.25, false) == 3);

    // Verify resolved options flow from Adapter::finish_flags into make_model()
    auto lm = ad->make_model();
    auto* nm = dynamic_cast<NemoChonkModel*>(lm.get());
    CHECK(nm != nullptr);
    CHECK(nm->config().draft_lm_head == DraftLmHeadMode::Q80Screen);
    CHECK(nm->config().shortcut_moe_overlap == true);
    CHECK(nm->config().mtp_depth == 3);
    CHECK(nm->config().vision_mode == VisionMode::Off);
    CHECK(nm->config().prefix_cache == true);
    CHECK(nm->tier_epoch() == 0);
    CHECK(nm->bump_tier_epoch() == 1);
    CHECK(nm->tier_epoch() == 1);
    CHECK(nm->bump_tier_epoch() == 2);
    CHECK(nm->tier_epoch() == 2);
}

static void test_real_pack_cpu(const std::string& cli_pack_path) {
    const std::string pack_path =
        !cli_pack_path.empty() ? cli_pack_path : basalt::platform::get_env("BASALT_NEMOCHONK_PACK");
    if (pack_path.empty() || !std::filesystem::exists(pack_path)) {
        std::printf("nemochonk_pack_test: skipping real-pack check "
                    "(pass --pack <path> or set BASALT_NEMOCHONK_PACK)\n");
        return;
    }
    Pack pack;
    std::string err;
    CHECK(open_pack(pack_path, pack, err));
    CHECK(pack.geo.n_blocks == 40);
    CHECK(pack.geo.n_embd == 3072);
    CHECK(pack.geo.n_vocab == 262144);
    CHECK(pack.geo.n_expert == 512);
    CHECK(pack.geo.n_expert_used == 10);
    CHECK(pack.geo.n_latent == 768);
    CHECK(pack.geo.n_ff_exp == 4096);
    CHECK(pack.geo.has_mtp);
    CHECK(pack.geo.has_vision);
    CHECK(pack.tensors.size() == 1081);
    CHECK(pack.tensors.count("token_embd.weight") == 1);
    CHECK(pack.tensors.count("output.weight") == 1);
    CHECK(pack.tensors.count("blk.3.attn_q.weight") == 1);
    CHECK(pack.tensors.at("blk.3.attn_q.weight").type == 46);  // MXFP8 packed
    CHECK(pack.tensors.count("mtp.linear.weight") == 1);
    CHECK(pack.tensors.count("mtp.0.ffn_routed_down.weight") == 1);
    CHECK(pack.mtp_experts.blob_bytes == 3342336ull);
    CHECK(pack.vision_range.bytes == 3339231232ull);
    CHECK(pack.vision_tensors.size() == 276);
    bool has_w_in = false, has_w_out = false;
    for (const VisionTensorRef& vr : pack.vision_tensors) {
        if (vr.name == "vision_language_adapter.w_in.weight") has_w_in = true;
        if (vr.name == "vision_language_adapter.w_out.weight") has_w_out = true;
    }
    CHECK(has_w_in && has_w_out);

    int moe_blocks = 0;
    for (int b = 0; b < pack.geo.n_blocks; ++b) {
        if (pack.has_experts(b)) {
            CHECK(pack.experts[static_cast<size_t>(b)].blob_bytes == 3342336ull);
            CHECK(pack.experts[static_cast<size_t>(b)].non_gated);
            ++moe_blocks;
        }
    }
    CHECK(moe_blocks == 28);

    // Verify ModelFile::register_gguf_view() + GgufFile + Adapter::validate/describe on the real 62 GB pack!
    CHECK(pack.file.register_gguf_view(err));
    basalt::GgufFile gf(pack_path);
    auto ad = make_adapter();
    CHECK(ad->validate(gf).empty());
    const basalt::model::ModelDesc d = ad->describe(gf);
    CHECK(d.arch == "nemochonk");
    CHECK(d.n_layers == 40);
    CHECK(d.n_embd == 3072);
    CHECK(d.n_vocab == 262144);
    CHECK(d.n_expert == 512);
    CHECK(d.n_expert_used == 10);
    std::printf("nemochonk_pack_test: verified real 62 GB pack (%zu tensors, 28 trunk + 1 MTP MoE layers)\n",
                pack.tensors.size());
}

static void test_pretok_nemochonk() {
    const std::string sample = "Hello, world! 1234567\ndef f(x): return x + 1\n";
    std::vector<size_t> ends;
    pretok_nemochonk(sample.data(), sample.size(), ends);
    CHECK(!ends.empty());
    CHECK(ends.back() == sample.size());
    size_t prev = 0;
    std::string rebuilt;
    for (size_t e : ends) {
        CHECK(e > prev && e <= sample.size());
        rebuilt.append(sample, prev, e - prev);
        prev = e;
    }
    CHECK(rebuilt == sample);
}

static bool grammar_accepts_full(const basalt::program::grammar::RequestGrammar& rg, const std::string& text) {
    using namespace basalt::program::grammar;
    if (!rg.grammar) return false;
    GrammarState st(rg.grammar, rg.triggers);
    for (size_t i = 0; i < text.size(); ++i) {
        if (!st.accept(text.substr(i, 1))) return false;
    }
    return st.allows_end();
}

static void test_nemochonk_tool_grammar() {
    using namespace basalt::program::grammar;
    auto ad = make_adapter();
    const ToolForm tf = ad->tool_form();
    CHECK(tf.json_args == true);
    CHECK(tf.call_open == "[TOOL_CALLS]");
    CHECK(tf.fn_mid == "[ARGS]");
    CHECK(tf.trigger == "[TOOL_CALLS]");

    const ToolForm saved = tool_form();
    set_tool_form(tf);
    struct RestoreForm {
        ToolForm prev;
        ~RestoreForm() { set_tool_form(prev); }
    } restore{saved};

    // 1. Single tool with string, integer, and enum args (strict: false & strict: true)
    for (const char* strict_s : {"false", "true"}) {
        std::string req = std::string(R"({"kind":"tools","tool_choice":"auto","tools":[)") +
                          R"({"type":"function","function":{"name":"get_weather","strict":)" + strict_s +
                          R"(,"parameters":{"type":"object","properties":{"city":{"type":"string"},)" +
                          R"("unit":{"type":"string","enum":["celsius","fahrenheit"]},"days":{"type":"integer"}},)" +
                          R"("required":["city"]}}}]})";
        std::string err;
        const RequestGrammar rg = grammar_from_request(req, err);
        CHECK(err.empty());
        CHECK(rg.grammar != nullptr);
        CHECK(rg.triggers.words.size() == 1 && rg.triggers.words[0] == "[TOOL_CALLS]");
        CHECK(grammar_accepts_full(rg, R"([TOOL_CALLS]get_weather[ARGS]{"city":"Berlin","unit":"celsius","days":3})"));
        CHECK(grammar_accepts_full(rg, R"(Checking weather...[TOOL_CALLS]get_weather[ARGS]{"city":"Munich"})"));
        CHECK(!grammar_accepts_full(rg, R"([TOOL_CALLS]get_weather[ARGS]<parameter=city>Berlin</parameter>)"));
        CHECK(!grammar_accepts_full(rg, R"([TOOL_CALLS]get_weather[ARGS]{"city":"Berlin","unit":"kelvin"})"));
    }

    // 2. Multi-tool + chained calls + nested JSON object/array args
    {
        const std::string req = R"({
            "kind":"tools",
            "tool_choice":"auto",
            "tools":[
                {"type":"function","function":{"name":"get_weather","strict":true,"parameters":{
                    "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
                {"type":"function","function":{"name":"query_db","strict":false,"parameters":{
                    "type":"object",
                    "properties":{
                        "table":{"type":"string"},
                        "filters":{"type":"array","items":{
                            "type":"object",
                            "properties":{
                                "field":{"type":"string"},
                                "values":{"type":"array","items":{"type":"integer"}}
                            },
                            "required":["field","values"]
                        }},
                        "meta":{"type":"object","properties":{"dry_run":{"type":"boolean"}},"required":["dry_run"]}
                    },
                    "required":["table","filters"]
                }}}
            ]
        })";
        std::string err;
        const RequestGrammar rg = grammar_from_request(req, err);
        CHECK(err.empty());
        CHECK(rg.grammar != nullptr);
        CHECK(grammar_accepts_full(
            rg,
            R"([TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}[TOOL_CALLS]query_db[ARGS]{"table":"orders","filters":[{"field":"id","values":[1,2,3]}],"meta":{"dry_run":true}})"));
        CHECK(!grammar_accepts_full(
            rg, R"([TOOL_CALLS]query_db[ARGS]{"table":"orders","filters":[{"field":"id","values":["bad"]}]})"));
    }

    // 3. tool_choice: required, none, and named function
    {
        const std::string tools_arr =
            R"([{"type":"function","function":{"name":"alpha","parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}},)"
            R"({"type":"function","function":{"name":"beta","parameters":{"type":"object","properties":{"y":{"type":"string"}},"required":["y"]}}}])";
        std::string err;
        const RequestGrammar r_req = grammar_from_request(
            std::string(R"({"kind":"tools","tool_choice":"required","tools":)") + tools_arr + "}", err);
        CHECK(err.empty() && r_req.grammar != nullptr && r_req.must_call);

        const RequestGrammar r_none = grammar_from_request(
            std::string(R"({"kind":"tools","tool_choice":"none","tools":)") + tools_arr + "}", err);
        CHECK(err.empty() && r_none.grammar == nullptr);

        const RequestGrammar r_named = grammar_from_request(
            std::string(R"({"kind":"tools","tool_choice":{"type":"function","function":{"name":"beta"}},"tools":)") +
                tools_arr + "}",
            err);
        CHECK(err.empty() && r_named.grammar != nullptr);
        CHECK(grammar_accepts_full(r_named, R"([TOOL_CALLS]beta[ARGS]{"y":"ok"})"));
        CHECK(!grammar_accepts_full(r_named, R"([TOOL_CALLS]alpha[ARGS]{"x":1})"));
    }

    // 4. Combined json_schema + tools (answer_schema | tool calls, non-lazy)
    {
        const std::string req = R"({
            "kind":"json_schema",
            "schema":{"type":"object","properties":{"answer":{"type":"string"},"score":{"type":"integer"}},"required":["answer","score"]},
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}}]
        })";
        std::string err;
        const RequestGrammar rg = grammar_from_request(req, err);
        CHECK(err.empty() && rg.grammar != nullptr);
        CHECK(!rg.triggers.lazy());
        CHECK(grammar_accepts_full(rg, R"({"answer":"ok","score":42})"));
        CHECK(grammar_accepts_full(rg, R"([TOOL_CALLS]lookup[ARGS]{"q":"test"})"));
        CHECK(!grammar_accepts_full(rg, "plain prose without json or tool call"));
    }
}

static void test_resample_row_contract() {
    // Uninitialized session must report Status::Error (not Status::NotImplemented).
    NemoChonkOptions opts;
    NemoChonkModel model(opts);
    NemoChonkSession sess(model);
    float bias[4] = {0.f, 0.f, 0.f, 0.f};
    int32_t tok = -1;
    const basalt::model::Result r = sess.resample_row(0, bias, tok);
    CHECK(!r.ok());
    CHECK(r.status == basalt::model::Status::Error);

    // Guard::redraw must return Redraw::failed cleanly when the draw callback fails (no abort/exit).
    using namespace basalt::program::grammar;
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(R"({"{":0,"}":1,"a":2,"</s>":3})", "[1,1,1,3]", 4, {3}, pv, err));
    Guard g(pv);
    CHECK(g.begin(R"({"kind":"json_object"})", nullptr, 0, err));
    CHECK(g.on());
    const int32_t bad_tok = 2;  // 'a' is not allowed at start of JSON object
    CHECK(g.scan(&bad_tok, 1, 0) == 0);
    int32_t out_tok = -1;
    const Redraw verdict = g.redraw(
        {},
        [](const std::vector<float>&, int32_t&) { return false; },
        [](std::vector<float>&) { return false; },
        out_tok);
    CHECK(verdict == Redraw::failed);
}

static void test_unified_memory_keep_homes() {
    // Text-only always keeps single-copy homes.
    CHECK(resolve_keep_homes(VisionMode::Off, false, false) == true);
    CHECK(resolve_keep_homes(VisionMode::Off, true, false) == true);
    CHECK(resolve_keep_homes(VisionMode::Off, true, true) == true);
    // --vision dynamic on integrated/unified-memory GPU without explicit --resident-budget-gib keeps single copy.
    CHECK(resolve_keep_homes(VisionMode::Dynamic, true, false) == true);
    // Explicit --resident-budget-gib override on integrated GPU is preserved.
    CHECK(resolve_keep_homes(VisionMode::Dynamic, true, true) == false);
    // Discrete GPUs preserve separate host-RAM/VRAM lending under --vision dynamic.
    CHECK(resolve_keep_homes(VisionMode::Dynamic, false, false) == false);
    CHECK(resolve_keep_homes(VisionMode::Dynamic, false, true) == false);

    // Verify plan_homes yields single-copy (main=512, ram=0) when keep_homes=true (ram_cap=0),
    // versus dual-copy (main=0, ram=512) when keep_homes=false on roomy unified/host RAM.
    const auto single = basalt::core::policy::plan_homes(512, 512, 0, 512, /*ram_cap=*/0);
    CHECK(single.main == 512 && single.ram == 0 && single.file == 0);
    const auto dual = basalt::core::policy::plan_homes(512, 512, 0, 512, /*ram_cap=*/1200);
    CHECK(dual.main == 0 && dual.ram == 512 && dual.file == 0);
}

int main(int argc, char** argv) {
    std::string pack_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0) pack_path = argv[++i];
    }
    test_hybrid_pattern();
    test_v8_nongated_expert_layout();
    test_adapter_flags();
    test_nemochonk_tool_grammar();
    test_resample_row_contract();
    test_unified_memory_keep_homes();
    test_pretok_nemochonk();
    test_real_pack_cpu(pack_path);
    std::printf("nemochonk_pack_test: ALL PASSED\n");
    return 0;
}
