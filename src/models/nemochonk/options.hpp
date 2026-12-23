// src/models/nemochonk/options.hpp - NemoChonk CLI flags extending program::CommonOptions.
#pragma once

#include "basalt/program/options.hpp"

#include <string>

namespace basalt::models::nemochonk {

enum class DraftLmHeadMode { Bf16, Q80Screen };
enum class VisionMode { Off, Dynamic };

/// Keep homes on the main card (single expert copy) for text-only mode and for --vision dynamic on
/// integrated/unified-memory GPUs unless an explicit host-RAM budget override is provided.
inline bool resolve_keep_homes(VisionMode mode, bool integrated_gpu, bool explicit_ram_budget) {
    if (mode == VisionMode::Off) return true;
    return integrated_gpu && !explicit_ram_budget;
}

struct NemoChonkOptions final : program::CommonOptions {
    DraftLmHeadMode draft_lm_head = DraftLmHeadMode::Q80Screen;
    bool shortcut_moe_overlap = true;
    int mtp_depth = 3;
    bool mtp_adaptive = true;
    bool pack_mxfp8_on_load = true;
    bool pack_gdp_mxfp8 = true;
    bool pack_output_mxfp8 = true;
    bool pack_bf16_linears_mxfp8 = true;
    VisionMode vision_mode = VisionMode::Off;
    bool prefix_cache = true;
    std::string trunk_overlay;
};

}  // namespace basalt::models::nemochonk
