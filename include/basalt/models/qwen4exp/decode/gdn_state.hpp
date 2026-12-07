#pragma once

#include "basalt/models/qwen4exp/decode/layout.hpp"

namespace basalt::core {

/// Session arenas and segment tables address 32-bit aligned words.
/// In FP16-scaled mode each layer stores:
///   1) [S][h_v][S] IEEE FP16 matrix values (2 per word, 16B/256B aligned),
///   2) [RG=4][h_v][S] uint8 E8M0 power-of-two exponent scales (4 per word, 1 scale per 32-element row-group slice),
///   3) [C][d_conv-1] FP32 convolution history (unchanged).
/// In FP8-scaled mode each layer stores:
///   1) [S][h_v][S] FP8-E4M3 matrix values (4 per word, 16B/256B aligned),
///   2) [RG=4][h_v][S] FP32 continuous scales (1 per word, 1 scale per 32-element row-group slice),
///   3) [C][d_conv-1] FP32 convolution history (unchanged).
struct GdnStateLayout {
    static constexpr uint64_t kRowGroups = 4;
    uint64_t matrix_values;
    uint64_t scale_bytes;
    uint64_t history_values;
    basalt::kernels::GdnStateDtype dtype;

    static constexpr uint64_t scale_bytes_for(const ModelGeometry& g) {
        switch (g.gdn_state_dtype) {
            case basalt::kernels::GdnStateDtype::Fp16Scaled:
                return kRowGroups * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size;
            case basalt::kernels::GdnStateDtype::Fp8Scaled:
                return kRowGroups * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size * sizeof(float);
            default:
                return 0;
        }
    }

    constexpr GdnStateLayout(const ModelGeometry& g)
        : matrix_values((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size),
          scale_bytes(scale_bytes_for(g)),
          history_values((uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)),
          dtype(g.gdn_state_dtype) {}

    constexpr bool is_scaled() const { return basalt::kernels::gdn_state_is_scaled(dtype); }
    constexpr uint64_t matrix_words() const {
        switch (dtype) {
            case basalt::kernels::GdnStateDtype::Fp16Scaled: return matrix_values / 2;
            case basalt::kernels::GdnStateDtype::Fp8Scaled: return matrix_values / 4;
            default: return matrix_values;
        }
    }
    constexpr uint64_t scale_words() const { return scale_bytes / sizeof(float); }
    constexpr uint64_t state_data_words() const { return matrix_words() + scale_words(); }
    constexpr uint64_t layer_words() const { return state_data_words() + history_values; }
    constexpr uint64_t bytes(uint64_t layers) const { return layers * layer_words() * sizeof(float); }

    // Zero retains compatibility with FP32 checkpoints. Distinct tags for scaled FP16 and FP8 state.
    constexpr uint32_t checkpoint_format() const {
        switch (dtype) {
            case basalt::kernels::GdnStateDtype::Fp16Scaled: return 0x47463136u;
            case basalt::kernels::GdnStateDtype::Fp8Scaled: return 0x47463038u;
            default: return 0;
        }
    }
};

}  // namespace basalt::core
