// include/basalt/models/qwen4exp/prefill/gemm.hpp - the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.  On a card
// other than the main one (a prompt stage, a split's later stage) each product runs the algorithm cuBLAS picks for it on
// the main card, through cublasLt: a thin product's split of K follows the card's SMs, and the stage must read a
// prompt with the main card's bits.
#pragma once

#include "basalt/prefill/i8_gemm.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::prefill {

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// Creates the current device's cuBLAS handle ahead of the first `init_external` there, which then takes it. A
    /// server calls this before sizing the expert cache so the handle's device memory is already out of the free
    /// figure the cache is sized from.
    static bool prepare_handle(std::string& err);

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f);

    /// `bf16`, or, when W is an 8-bit copy standing for a BF16 matrix that is not
    /// in VRAM (hc_fused.hpp), the same product with W's row slices dequantized to BF16 in the scratch.
    void bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0);

    /// W [N, K] as BF16 rows for a kernel of the caller's own, the values `bf16_w` multiplies by: W itself, or its 8-bit
    /// copy dequantized into the scratch (valid until the next product that uses the scratch).  nullptr: the
    /// scratch cannot hold the N rows at once.
    const uint16_t* bf16_rows(const uint16_t* W, int64_t N, int64_t K);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f);

    /// W given as native GGUF blocks, leaving as BF16 rows (FP32 product rounded once).
    void bind_native(float* buf, int64_t elems) { nat_ = buf; nat_elems_ = elems; }
    void native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy = 0);

    /// Bind caller-owned activation INT8 plane (prefill::i8::plane_bytes).
    void bind_i8(void* plane, size_t bytes) { i8_act_ = plane; i8_act_bytes_ = bytes; }
    void* i8_plane() const { return i8_act_; }

    /// Native GGUF blocks -> per-row INT8 in scratch_ -> W8A8 INT8 tensor cores (prefill::i8::gemm_segmented).
    /// Returns true if executed on INT8 TC; false if unsupported (caller falls back to FP16 native).
    struct NativeI8Out {
        int ggml_type;
        const void* blocks;
        int64_t N;
        void* Y;
        int64_t ldy;
    };
    bool native_i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const NativeI8Out* outs, int n,
                         prefill::i8::Epilogue epi = prefill::i8::Epilogue::Store);

    /// BF16/HC8 matrix -> per-row INT8 in scratch_ -> W8A8 INT8 tensor cores (e.g., hc_down [256, 8192]).
    /// If X is null, reads already-populated i8_plane().
    bool bf16_i8(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0);

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    /// Y = op(W)^T . X in cuBLAS's column-major view, W and X of `type` (CUDA_R_16BF or CUDA_R_16F).
    void product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                 float beta, const char* what);

    float* nat_ = nullptr;
    int64_t nat_elems_ = 0;
    void* i8_act_ = nullptr;
    size_t i8_act_bytes_ = 0;

    void* handle_ = nullptr;
    void* lt_ = nullptr;          ///< off the main card: the cublasLt handle the main card's algorithms run through
    size_t ws_bytes_ = 0;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    bool external_ = false;
    int device_ = -1;
};

/// The BF16 rows of `n` values as FP16 (exact where the value is in FP16's range), in place when in == out.
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, void* stream);
/// fp16(silu(g) * u), saturated, of `rows` rows of `width` BF16 values (out may be g or u).
void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream);

}  // namespace basalt::prefill
