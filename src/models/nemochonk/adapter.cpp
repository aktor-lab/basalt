// src/models/nemochonk/adapter.cpp - NemoChonk-Nano-95B adapter, CLI flag parsing, and Mistral grammar forms.
#include "models/nemochonk/adapter.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/model.hpp"
#include "models/nemochonk/options.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace basalt::models::nemochonk {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemoChonkModel>(resolved_cfg_); }

    const char* model_name(const core::Json&) const override { return "NemoChonk-Nano-95B-A7B-Preview"; }

    int max_slots() const override { return kMaxBatchSlots; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemochonk"}; }

    program::GpuModes gpu_modes() const override { return {2, 0, 0, true}; }

    PreTokenizer pretokenizer() const override { return {"tekken_v15", pretok_nemochonk, true, false}; }

    model::TokenNames token_names() const override {
        return {{"</s>"}, "[INST]", "[IMG]", "", ""};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.call_close = "";
        f.fn_open = "";
        f.fn_mid = "[ARGS]";
        f.fn_close = "";
        f.trigger = "[TOOL_CALLS]";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        return f;
    }

    std::unique_ptr<program::CommonOptions> make_options() const override {
        return std::make_unique<NemoChonkOptions>();
    }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& base, int& code) const override {
        auto* o = dynamic_cast<NemoChonkOptions*>(&base);
        if (!o) return false;

        if (a == "--draft-lm-head") {
            const std::string v = args.next("--draft-lm-head");
            if (v == "q80-screen") o->draft_lm_head = DraftLmHeadMode::Q80Screen;
            else if (v == "bf16") o->draft_lm_head = DraftLmHeadMode::Bf16;
            else {
                basalt::log::error("nemochonk", "--draft-lm-head expects q80-screen or bf16, got '%s'", v.c_str());
                code = 2;
            }
            return true;
        }
        if (a == "--shortcut-moe-overlap") {
            o->shortcut_moe_overlap = true;
            return true;
        }
        if (a == "--no-shortcut-moe-overlap") {
            o->shortcut_moe_overlap = false;
            return true;
        }
        if (a == "--mtp-depth") {
            const int d = std::atoi(args.next("--mtp-depth"));
            if (d < 0 || d > 3) {
                basalt::log::error("nemochonk", "--mtp-depth must be in [0, 3], got %d", d);
                code = 2;
            } else {
                o->mtp_depth = d;
                o->spec = d > 0 ? (1 + d) : 1;
                o->spec_given = true;
            }
            return true;
        }
        if (a == "--suffix-draft") {
            const int n = std::atoi(args.next("--suffix-draft"));
            if (n < 0 || n > 16) {
                basalt::log::error("nemochonk", "--suffix-draft must be in [0, 16], got %d", n);
                code = 2;
            } else {
                o->suffix_draft = n;
            }
            return true;
        }
        if (a == "--mtp-adaptive") {
            o->mtp_adaptive = true;
            return true;
        }
        if (a == "--no-mtp-adaptive") {
            o->mtp_adaptive = false;
            return true;
        }
        if (a == "--pack-mxfp8-on-load") {
            o->pack_mxfp8_on_load = true;
            return true;
        }
        if (a == "--pack-gdp-mxfp8") {
            o->pack_gdp_mxfp8 = true;
            return true;
        }
        if (a == "--no-pack-gdp-mxfp8") {
            o->pack_gdp_mxfp8 = false;
            return true;
        }
        if (a == "--pack-output-mxfp8") {
            o->pack_output_mxfp8 = true;
            return true;
        }
        if (a == "--no-pack-output-mxfp8") {
            o->pack_output_mxfp8 = false;
            return true;
        }
        if (a == "--pack-bf16-linears-mxfp8") {
            o->pack_bf16_linears_mxfp8 = true;
            return true;
        }
        if (a == "--no-pack-bf16-linears-mxfp8") {
            o->pack_bf16_linears_mxfp8 = false;
            return true;
        }
        if (a == "--vision") {
            const char* peek = args.peek();
            if (peek && std::strcmp(peek, "off") == 0) {
                args.take();
                o->vision_mode = VisionMode::Off;
                o->vision = false;
                o->vision_in_engine = false;
                return true;
            }
            if (peek && (std::strcmp(peek, "resident") == 0 || std::strcmp(peek, "cpu-stage") == 0 ||
                         std::strcmp(peek, "dynamic") == 0 || std::strcmp(peek, "cpu") == 0)) {
                args.take();
            }
            basalt::log::error("nemochonk",
                               "Pixtral vision runtime is not yet implemented (the 3.34 GB vision/pixtral weights are "
                               "already bundled in the .basalt pack; drop --vision or pass --vision off)");
            code = 2;
            return true;
        }
        if (a == "--prefix-cache") {
            o->prefix_cache = true;
            return true;
        }
        if (a == "--no-prefix-cache") {
            o->prefix_cache = false;
            return true;
        }
        if (a == "--trunk-overlay") {
            o->trunk_overlay = args.next("--trunk-overlay");
            return true;
        }
        return false;
    }

    std::optional<int> finish_flags(program::CommonOptions& base) const override {
        auto* o = dynamic_cast<NemoChonkOptions*>(&base);
        if (!o) return std::nullopt;
        if (o->mtp_depth > 0 && !o->spec_given) {
            o->spec = 1 + o->mtp_depth;
        }
        resolved_cfg_ = *o;
        return std::nullopt;
    }

private:
    mutable NemoChonkOptions resolved_cfg_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::nemochonk
