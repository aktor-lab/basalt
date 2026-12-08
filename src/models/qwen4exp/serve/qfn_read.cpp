// src/models/qwen4exp/serve/qfn_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_q4.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

// the batched path's slots are lent just before its first run and given back (refilled) before a window
// reads - so the windows always see the whole expert cache - or once the prompt is read
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool QfnRead::refill_issue(PfPart& p, std::string& e, bool assign) {
    const basalt::core::OnDevice on(p.dev);
    for (const auto& [i, slot] : p.lent) {   // queued, one wait
        const uint8_t* b = rt_.srcp->blob(i / rt_.g.n_expert, i % rt_.g.n_expert);
        const int64_t nb = (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(i / rt_.g.n_expert);
        if (b == nullptr || !(p.cache->fill_slot_queued(slot, b, e, nb)))
            return false;
        if (assign) rt_.host_res[(size_t) i] = slot;
    }
    return true;
}

bool QfnRead::refill_wait(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}

bool QfnRead::refill_one(PfPart& p, std::string& e) {
    if (p.lent.empty()) return true;
    if (ov_copied) {
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
        p.lent.clear();
        p.lent_chunk = 0;
        ov_copied = false;
        return true;
    }
    return refill_issue(p, e) && refill_wait(p, e);
}

// the memory a read beside the decoding slots holds its buffers in, given back: Prefill exposes no wait for the
// prompt path's streams of its own, and another stream (a draft layer's K/V work during the read) may still read
// rows from the region
void QfnRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const basalt::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool QfnRead::refill(std::string& e) {
    int64_t n_lent = 0, n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
    if (n_parts > 1) {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0) rt_.res_upload();
    ov_copied = false;
    return true;
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool QfnRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head) {
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = false;   // a read owns the card: the slots wait for it (the shared engine reads one prompt at a time)
    if (rt_.pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    basalt::prefill::Prefill::set_ring_depth(beside_ ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    // A bare `auto` reads a prompt in equal chunks of at most this many tokens: past a few thousand tokens
    // a chunk's cost per token stops falling (its experts stream once whatever its size) and then rises
    // with the chunk, so the rule is the fewest equal parts of at most this size, never a small tail.
    // `auto:N` and a fixed N keep the operator's number.  (Chunking changes the GEMM tiles and so the rounding of
    // a prompt's K/V; the answers can differ from another chunking by greedy near-ties.)
    int64_t cap = rt_.read_cap();
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and takes only slots whose expert has a RAM copy (a lent slot is refilled from RAM, never read
    // from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    if (beside_) {
        loan_lim = rt_.kLendCapDecoding;
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (rt_.src.complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, rt_.src.resident_lent_slots() -
                                                                         (rt_.xcache.full_slots() - rt_.xcache.slots())));
    }
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, !beside_ && rt_.stages.empty(),
                                                           rt_.o.prefill_auto_fit);
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    const int64_t want = want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    const int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(want);
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    const bool own_vram =
        basalt::core::exp_flag("prefill_own_vram", basalt::core::exp_flag("prefill_p1", 0.0)) != 0.0;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - rt_.part_slots(p, want)));
        // Single-GPU own-VRAM prefill: allocate p.own once at read_cap() (so mixed prompt lengths never
        // realloc/cudaFree) and lay out at `want` (matching baseline m.T / chunk geometry bit-for-bit).
        if (!keep_loan && (beside_ || own_vram) && rt_.pf_parts.size() == 1) {
            const basalt::core::OnDevice on_own(p.dev);
            const uint64_t alloc_need = (own_vram && !beside_ && cap >= want)
                                            ? basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, cap)
                                            : basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want);
            const uint64_t need = basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = false;
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + rt_.kOwnHeadroom;
            uint64_t target_alloc = alloc_need;
            if (p.own_bytes < target_alloc && target_alloc > need) {
                mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                if (!mem_read) (void) cudaGetLastError();
                const uint64_t avail = mem_read ? (uint64_t) free_b + p.own_bytes : 0;
                if (!own_buffers_fit(avail, own_floor, target_alloc)) {
                    target_alloc = need;
                    mem_read = false;
                }
            }
            // a bigger region than the part holds: the held one goes back first, so its bytes count as free below
            // (the prompt path is idle inside `lend`, and `relayout` needs nothing of an earlier layout)
            if (p.own != nullptr && p.own_bytes < target_alloc) {
                free_own(p);
                mem_read = false;
            }
            if (p.own_bytes < target_alloc) {
                void* ptr = nullptr;
                if (!mem_read) {
                    mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                    if (!mem_read) (void) cudaGetLastError();   // a refused read of the free memory: this code's own error
                }
                const bool room = mem_read && own_buffers_fit((uint64_t) free_b, own_floor, target_alloc);
                bool kept = false;
                if (room) {
                    kept = cudaMalloc(&ptr, (size_t) target_alloc) == cudaSuccess;
                    if (!kept) (void) cudaGetLastError();   // a refused malloc: this code's own error
                }
                if (kept) {
                    p.own = ptr;
                    p.own_bytes = target_alloc;
                    basalt::log::info("basalt batch", "prefill keeps its own buffers (%.2f GiB, cap %lld) and lends no cache slot",
                                      (double) target_alloc / 1073741824.0, (long long) (target_alloc == alloc_need ? cap : want));
                }
            }
            if (p.own != nullptr) {   // the region holds this chunk: the layout sits on it
                // the adaptive tier's copies in flight land before the read starts, as on the loan path
                if (rt_.ba_job) { rt_.ba_thr.join(); rt_.ba_job = false; }
                if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
                // an earlier part of this prompt was read alone with a loan out: it goes back, table and all
                if (!p.lent.empty()) {
                    if (!refill_one(p, e)) return false;
                    rt_.res_upload();
                }
                if (!p.own_now || want != p.sp->chunk() || p.sp->ring_depth() != ring_now) {
                    if (!p.sp->relayout(want, p.own, p.own_bytes, e)) {
                        // the layout did not bind on the region: the read lends cache slots below
                        basalt::log::warn("basalt batch", "prefill cannot lay its buffers out in memory of its own (%s): lending cache slots",
                                          e.c_str());
                        free_own(p);
                        e.clear();
                    } else {
                        p.own_now = true;
                        p.first_now = -1;   // no cache layout: the next loan from the cache always relayouts
                    }
                }
                if (p.own_now) {
                    p.lent_chunk = 0;
                    continue;   // nothing is lent: no table entry moves, nothing to upload, no slot to move out
                }
            }
            // the card has no room for the buffers, or their layout did not bind: the read lends cache slots below
            // the line below carries the sizes: a refused read of the free memory shows 0.00 and must leave no error
            if (!mem_read && basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
            basalt::log::info("basalt batch", "prefill lends cache slots for a part of %lld tokens (chunk %lld): its buffers need %.2f GiB, %.2f GiB is free and %.2f GiB of it stays free",
                              (long long) tokens, (long long) want, (double) need / 1073741824.0,
                              (double) free_b / 1073741824.0, (double) own_floor / 1073741824.0);
        }
        std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
        if (!p.lent.empty()) {
            if (want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied &&
                (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): only their table entries go back, and the loop that follows
            // lends them again; the new loan's refill brings their experts back after the prompt
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                for (const auto& [i, slot] : split.again) rt_.host_res[(size_t) i] = slot;
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            if (!refill_one(p, e)) return false;
        }
        const basalt::core::OnDevice on(p.dev);
        if (beside_ && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            if (rt_.ba_job) { rt_.ba_thr.join(); rt_.ba_job = false; }   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now) {
            if (!p.sp->relayout(want, p.cache->device_slot(first), rt_.part_bytes(p, first), e)) return false;
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
        }
        for (int64_t l = p.lb; l < p.le; ++l)              // this participant's layers only
            for (int64_t ex = 0; ex < rt_.g.n_expert; ++ex) {
                const size_t i = (size_t) (l * rt_.g.n_expert + ex);
                if (rt_.host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, rt_.host_res[i]);
                    rt_.host_res[i] = basalt::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want;
    }
    if (any) rt_.res_upload();
    return true;
}


bool QfnRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    const bool df2 = rt_.df2_on;
    const bool persist_tap =
        df2 && basalt::core::exp_flag("prefill_df2_tap_persist", basalt::core::exp_flag("prefill_p1", 0.0)) != 0.0;
    const int64_t keep_a = df2 ? std::max<int64_t>(a0, b0 - rt_.df2_w.ring_cells()) : b0;
    uint16_t* local_tap = nullptr;
    void* local_host = nullptr;
    int64_t local_cap = 0;
    bool local_pinned = false;
    uint16_t*& df2_tap = persist_tap ? rt_.df2_prompt_tap_ : local_tap;
    void*& df2_host = persist_tap ? rt_.df2_prompt_host_ : local_host;
    int64_t& df2_cap = persist_tap ? rt_.df2_prompt_cap_ : local_cap;
    bool& df2_pinned = persist_tap ? rt_.df2_prompt_pinned_ : local_pinned;
    std::string df2_err;
    struct Df2Guard {
        basalt::prefill::Prefill& head;
        uint16_t*& tap;
        void*& host;
        bool& pinned;
        bool keep;
        ~Df2Guard() {
            head.on_chunk = nullptr;
            head.on_tap = nullptr;
            head.tap_mask = 0;
            if (!keep && tap != nullptr) {
                const basalt::core::OnDevice on0(0);
                if (pinned) cudaFreeHost(host);
                else cudaFree(tap);
                tap = nullptr;
                host = nullptr;
            }
        }
    } df2_guard{head, df2_tap, df2_host, df2_pinned, persist_tap};
    if (df2) {
        const auto& taps = rt_.df2_w.tap_layers();
        head.tap_mask = rt_.df2_w.tap_mask();
        head.on_tap = [&](int64_t layer, const uint16_t* mixed_bf, int64_t T, int64_t p0, void* stream) {
            if (p0 + T <= keep_a || !df2_err.empty()) return;
            const int64_t s_off = std::max<int64_t>(0, keep_a - p0);
            const int64_t keep_n = T - s_off;
            int slot = -1;
            for (size_t i = 0; i < taps.size(); ++i)
                if (taps[i] == layer) { slot = (int) i; break; }
            if (slot < 0) return;
            const basalt::core::OnDevice on0(0);
            if (keep_n > df2_cap) {
                if (df2_tap != nullptr) {
                    if (df2_pinned) cudaFreeHost(df2_host);
                    else cudaFree(df2_tap);
                    df2_tap = nullptr;
                    df2_host = nullptr;
                    df2_cap = 0;
                    df2_pinned = false;
                }
                const size_t bytes = (size_t) keep_n * kQ4Df2Targets * kQ4Df2Width * sizeof(uint16_t);
                if (cudaMalloc((void**) &df2_tap, bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    void* hp = nullptr;
                    void* dp = nullptr;
                    if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped) != cudaSuccess ||
                        cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
                        if (hp) cudaFreeHost(hp);
                        df2_err = "qwen4exp dflash2: out of memory allocating prompt tap buffer";
                        return;
                    }
                    df2_host = hp;
                    df2_tap = static_cast<uint16_t*>(dp);
                    df2_pinned = true;
                }
                df2_cap = keep_n;
            }
            try {
                q4df2_copy_tap_bf16(mixed_bf + (size_t) s_off * kQ4Df2Width, (int) keep_n, slot, df2_tap, stream);
            } catch (const std::exception& ex) {
                df2_err = ex.what();
            }
        };
    }
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& ce) -> bool {
        if (df2 && p0 + T > keep_a) {   // the NVFP4 DFlash 2 engine's context: the prompt taps its ring can still reach
            if (!df2_err.empty()) { ce = df2_err; return false; }
            const int64_t s_off = std::max<int64_t>(0, keep_a - p0);
            const int64_t keep_n = T - s_off;
            const basalt::core::OnDevice on0(0);
            if (!rt_.df2_hooks[(size_t) slot_b_].commit_bf16_prompt(df2_tap, p0 + s_off, (int) keep_n, rt_.main_cs, ce))
                return false;
        }
        if (rt_.mtp_on) {
            std::vector<int32_t> nxt((size_t) T);
            for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = ids[(size_t) (p0 + t + 1)];
            // batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage)
            const bool batched = !rt_.multi_gpu && rt_.sp.draft_kv(rt_.mtp, R_rows, nxt.data(), T, p0, ce);
            if (!ce.empty() || (!batched && !rt_.mtp.prefill(R_rows, nxt.data(), T, p0, ce))) return false;
        }
        if (rt_.df_on) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, 0, (int) nt, p0 + T - nt, nullptr, ce)) return false;
        }
        if (progress_) progress_(p0 + T);
        basalt::core::progress_at("reading the prompt (batched), done up to token", p0 + T);
        basalt::core::progress_beat();
        return true;
    };
    head.on_chunk = on_chunk;
    const SplitPlan split = split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
    bool ok = lend(b0 - a0, e, split.chunk, split.head);
    bool ran = true;
    if (ok) {
        if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else ok = read_part(a0, b0, e);
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            basalt::log::warn("basalt serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool QfnRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    return ok;
}

bool QfnRead::finish(std::string& e) {
    if (!refill(e)) return false;
    // Keep p.own persistent across prompts when prefill_own_vram is active; elastic KV / VRAM shrink frees it on demand.
    const bool keep_own =
        basalt::core::exp_flag("prefill_own_vram", basalt::core::exp_flag("prefill_p1", 0.0)) != 0.0;
    if (!keep_own) {
        for (PfPart& p : rt_.pf_parts) free_own(p);
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
