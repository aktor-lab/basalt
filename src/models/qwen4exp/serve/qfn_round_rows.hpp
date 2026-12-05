#pragma once

#include <algorithm>

namespace basalt::models::qwen4exp::serve {

struct Df2RoundRowsParams {
    int batch_rows = 0;
    int slots = 0;
    int dm_rows = 0;           ///< verifier.dm_rows() (0 when all-resident or disabled)
    int default_dm_rows = 16;  ///< basalt::kernels::kVerifyDmMaxRows
    int df2_busy_slots = 0;    ///< active slots at which DF2 stands down (8 on sm_121)
    int df2_c4_cap = -1;       ///< <0: auto default, 0: explicitly disabled, >0: explicit cap
    int df2_c8_cap = 0;        ///< >0: explicit c>=8 cap
    bool sm121 = false;        ///< BASALT_CUDA_CC == 121
    bool wide_sm120 = false;   ///< BASALT_CUDA_CC == 120 on a planning card of >= kDf2WideSm120Sms SMs
};

// The SM count from which an sm_120 card takes the c=4 cap by default: RTX 5090 (170) and RTX PRO 6000 (188) gain
// from it (Item #263: DF2 c=4 +10.32% stream, c=8 +2.62%), RTX PRO 4500 (82 SMs) lost (Item #256: c=4 -1.58%).
inline constexpr int kDf2WideSm120Sms = 160;

// Compute the DFlash2 batch-window row budget for a decode round.
// On sm_121, when 4 <= slots < df2_busy_slots and df2_c4_cap is not explicitly overridden (< 0),
// cap the batch window at max(slots, dm_rows > 0 ? dm_rows : default_dm_rows) to mirror the
// non-DF2 path and keep 4..7-slot windows within the device-planned MoE row limit (kVerifyDmMaxRows = 16).
// On sm_120 with >= kDf2WideSm120Sms SMs (no DF2 stand-down there), the default is the measured --exp df2_c4_cap=16:
// 4 <= slots < default_dm_rows cap at default_dm_rows; from default_dm_rows slots on, the window is left as it was.
// Explicit --exp df2_c4_cap=N overrides the default (N > 0 applies cap N; N == 0 disables the cap).
inline int df2_round_rows(const Df2RoundRowsParams& p) {
    int br = p.batch_rows;
    if (p.slots >= 8 && p.df2_c8_cap > 0) {
        br = std::min(br, std::max(p.slots, p.df2_c8_cap));
    } else if (p.slots >= 4 && p.df2_c4_cap > 0) {
        br = std::min(br, std::max(p.slots, p.df2_c4_cap));
    } else if (p.sm121 && p.df2_c4_cap < 0 && p.slots >= 4 && p.slots < p.df2_busy_slots) {
        const int dm = p.dm_rows > 0 ? p.dm_rows : p.default_dm_rows;
        br = std::min(br, std::max(p.slots, dm));
    } else if (p.wide_sm120 && p.df2_c4_cap < 0 && p.slots >= 4 && p.slots < p.default_dm_rows) {
        br = std::min(br, std::max(p.slots, p.default_dm_rows));
    }
    return br;
}

}  // namespace basalt::models::qwen4exp::serve
