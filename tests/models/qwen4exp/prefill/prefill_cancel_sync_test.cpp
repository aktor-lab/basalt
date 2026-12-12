// prefill_cancel_sync_test - verifies that Prefill::run drains its CUDA streams before returning on
// early exit (should_stop cancellation and chunk execution error), so borrowed expert-cache slots
// are idle before the caller refills them. Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/core/weights.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

struct DelayState {
    std::atomic<bool> done{false};
    int delay_ms = 50;
};

void CUDART_CB delay_host_func(void* user_data) {
    auto* st = static_cast<DelayState*>(user_data);
    std::this_thread::sleep_for(std::chrono::milliseconds(st->delay_ms));
    st->done.store(true, std::memory_order_release);
}

bool check_synced_early_exit(basalt::prefill::Prefill& pf, cudaStream_t cs, const std::vector<int64_t>& toks,
                             const char* label, bool expect_cancelled) {
    DelayState st;
    if (cudaLaunchHostFunc(cs, delay_host_func, &st) != cudaSuccess) {
        std::printf("%s: FAIL cudaLaunchHostFunc failed\n", label);
        return false;
    }
    std::string err;
    const bool ok = pf.run(toks.data(), (int64_t) toks.size(), 0, err);
    const cudaError_t q = cudaStreamQuery(cs);
    const bool completed = st.done.load(std::memory_order_acquire);
    if (ok) {
        std::printf("%s: FAIL expected false return, got true\n", label);
        return false;
    }
    if (expect_cancelled && err != "cancelled") {
        std::printf("%s: FAIL expected err='cancelled', got '%s'\n", label, err.c_str());
        return false;
    }
    if (!expect_cancelled && err.empty()) {
        std::printf("%s: FAIL expected non-empty error string\n", label);
        return false;
    }
    if (!completed || q != cudaSuccess) {
        std::printf("%s: FAIL stream not synchronized on early exit (completed=%d query=%s)\n",
                    label, (int) completed, cudaGetErrorName(q));
        cudaStreamSynchronize(cs);
        return false;
    }
    std::printf("%s: PASS (err='%s', stream idle immediately on return)\n", label, err.c_str());
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    basalt::core::ModelGeometry g;
    basalt::core::WeightTable wt;
    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = 4096;
    qs.kv_mode = 0;
    qs.kv_int8 = true;
    qs.n_pages = 64;
    ss.qsa_states = &qs;

    constexpr int64_t kChunk = 64;
    const uint64_t need = basalt::prefill::Prefill::bytes_needed(g, ss, kChunk);
    void* borrow = nullptr;
    if (cudaMalloc(&borrow, need) != cudaSuccess) {
        std::printf("cudaMalloc(%llu) failed: skipped\n", (unsigned long long) need);
        ss.qsa_states = nullptr;
        return 77;
    }
    cudaStream_t cs = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("cudaStreamCreateWithFlags failed\n");
        cudaFree(borrow);
        ss.qsa_states = nullptr;
        return 1;
    }

    int fails = 0;
    {
        basalt::prefill::Prefill pf;
        std::string err;
        if (!pf.init(wt, g, ss, nullptr, nullptr, nullptr, kChunk, cs, err, borrow, need)) {
            std::printf("Prefill::init failed: %s\n", err.c_str());
            fails = 1;
        } else {
            std::vector<int64_t> toks(kChunk, 5);
            // Case 1: immediate cancel via should_stop() after mmq::iota is enqueued on m.cs.
            pf.should_stop = [] { return true; };
            if (!check_synced_early_exit(pf, cs, toks, "cancel_should_stop", true)) ++fails;

            // Case 2: early error exit from Chunk::execute() (empty WeightTable fails inputs()).
            pf.should_stop = nullptr;
            if (!check_synced_early_exit(pf, cs, toks, "abort_chunk_execute", false)) ++fails;
        }
    }

    cudaStreamSynchronize(cs);
    cudaStreamDestroy(cs);
    cudaFree(borrow);
    ss.qsa_states = nullptr;
    return fails ? 1 : 0;
}
