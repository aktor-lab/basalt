#include "models/qwen4exp/serve/qfn_round_rows.hpp"

#include <cstdio>

namespace {

bool check(bool ok, const char* msg) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", msg);
    return ok;
}

}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::Df2RoundRowsParams;
    using basalt::models::qwen4exp::serve::df2_round_rows;

    // 1. sm_121 default (all-resident: dm_rows == 0 -> fallback kVerifyDmMaxRows == 16, df2_busy_slots == 8)
    Df2RoundRowsParams p;
    p.batch_rows = 40;
    p.dm_rows = 0;
    p.default_dm_rows = 16;
    p.df2_busy_slots = 8;
    p.df2_c4_cap = -1;
    p.df2_c8_cap = 0;
    p.sm121 = true;

    for (int s : {1, 2, 3}) {
        p.slots = s;
        if (!check(df2_round_rows(p) == 40, "sm_121 default must not cap slots < 4")) return 1;
    }
    for (int s : {4, 5, 6, 7}) {
        p.slots = s;
        if (!check(df2_round_rows(p) == 16, "sm_121 default must cap 4 <= slots < df2_busy_slots at kVerifyDmMaxRows (16)")) return 1;
    }
    for (int s : {8, 16, 32}) {
        p.slots = s;
        if (!check(df2_round_rows(p) == 40, "sm_121 default must leave slots >= df2_busy_slots uncapped (busy_window stands down)")) return 1;
    }

    // 2. sm_121 with verifier dm_rows > 0 (e.g. partial residency / peer = 12)
    p.dm_rows = 12;
    p.slots = 4;
    if (!check(df2_round_rows(p) == 12, "sm_121 default must honor verifier dm_rows() when positive")) return 1;
    p.dm_rows = 12;
    p.slots = 7;
    if (!check(df2_round_rows(p) == 12, "sm_121 default must cap slots=7 at max(7, dm_rows=12)")) return 1;
    p.dm_rows = 0;

    // 3. sm_121 explicit overrides via --exp df2_c4_cap
    p.slots = 4;
    p.df2_c4_cap = 0;
    if (!check(df2_round_rows(p) == 40, "explicit df2_c4_cap=0 must disable sm_121 default cap")) return 1;
    p.df2_c4_cap = 12;
    if (!check(df2_round_rows(p) == 12, "explicit df2_c4_cap=12 must override sm_121 default cap")) return 1;
    p.df2_c4_cap = 20;
    if (!check(df2_round_rows(p) == 20, "explicit df2_c4_cap=20 must override sm_121 default cap")) return 1;
    p.df2_c4_cap = -1;

    // 4. sm_121 explicit df2_c8_cap still takes precedence for slots >= 8
    p.slots = 8;
    p.df2_c8_cap = 24;
    if (!check(df2_round_rows(p) == 24, "explicit df2_c8_cap=24 must apply at slots >= 8")) return 1;
    p.df2_c8_cap = 0;

    // 5. sm_121 with df2_busy_slots == 0 (stand-down disabled): 4 <= slots < 0 is false
    p.df2_busy_slots = 0;
    p.slots = 4;
    if (!check(df2_round_rows(p) == 40, "sm_121 default cap requires slots < df2_busy_slots")) return 1;
    p.df2_busy_slots = 8;

    // 6. sm_121 with batch_rows smaller than cap respects batch_rows
    p.batch_rows = 10;
    p.slots = 4;
    if (!check(df2_round_rows(p) == 10, "cap must not exceed batch_rows")) return 1;
    p.batch_rows = 40;

    // 7. sm_120 (non-sm121): default remains uncapped, explicit df2_c4_cap still works
    p.sm121 = false;
    p.df2_c4_cap = -1;
    p.slots = 4;
    if (!check(df2_round_rows(p) == 40, "sm_120 default must remain uncapped")) return 1;
    p.df2_c4_cap = 8;
    if (!check(df2_round_rows(p) == 8, "sm_120 explicit df2_c4_cap=8 must still apply")) return 1;
    p.df2_c4_cap = 0;
    if (!check(df2_round_rows(p) == 40, "sm_120 explicit df2_c4_cap=0 must remain uncapped")) return 1;

    // 8. sm_120 with >= 160 SMs (RTX 5090 / PRO 6000, df2_busy_slots == 0): the default is --exp df2_c4_cap=16
    //    for 4 <= slots < 16; slots >= 16 and slots < 4 stay as before; explicit overrides still win
    p.df2_busy_slots = 0;
    p.dm_rows = 0;
    p.wide_sm120 = true;
    p.df2_c4_cap = -1;
    for (int s : {1, 2, 3}) {
        p.slots = s;
        if (!check(df2_round_rows(p) == 40, "wide sm_120 default must not cap slots < 4")) return 1;
    }
    for (int s : {4, 5, 8, 12, 15}) {
        p.slots = s;
        Df2RoundRowsParams q = p;
        q.wide_sm120 = false;
        q.df2_c4_cap = 16;
        if (!check(df2_round_rows(p) == 16 && df2_round_rows(p) == df2_round_rows(q),
                   "wide sm_120 default must equal --exp df2_c4_cap=16 for 4 <= slots < 16")) return 1;
    }
    for (int s : {16, 32, 64}) {
        p.slots = s;
        if (!check(df2_round_rows(p) == 40, "wide sm_120 default must leave slots >= 16 uncapped")) return 1;
    }
    p.slots = 4;
    p.df2_c4_cap = 0;
    if (!check(df2_round_rows(p) == 40, "explicit df2_c4_cap=0 must disable the wide sm_120 default")) return 1;
    p.df2_c4_cap = 8;
    if (!check(df2_round_rows(p) == 8, "explicit df2_c4_cap=8 must override the wide sm_120 default")) return 1;
    p.df2_c4_cap = -1;
    p.slots = 8;
    p.df2_c8_cap = 24;
    if (!check(df2_round_rows(p) == 24, "explicit df2_c8_cap=24 must apply at slots >= 8 on wide sm_120")) return 1;
    p.df2_c8_cap = 0;

    // 9. sm_120 below 160 SMs (RTX PRO 4500 82 / RTX 5060 Ti 36): default stays uncapped
    p.wide_sm120 = false;
    for (int s : {4, 8, 15}) {
        p.slots = s;
        if (!check(df2_round_rows(p) == 40, "sm_120 below 160 SMs must stay uncapped by default")) return 1;
    }

    return 0;
}
