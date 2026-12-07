#pragma once

#include <cstdint>

namespace basalt::kernels {

enum class GdnStateDtype : uint8_t {
    Fp32 = 0,
    Fp16Scaled = 1,
    Fp8Scaled = 2,
};

constexpr bool gdn_state_is_scaled(GdnStateDtype d) { return d != GdnStateDtype::Fp32; }

constexpr const char* gdn_state_dtype_name(GdnStateDtype d) {
    switch (d) {
        case GdnStateDtype::Fp16Scaled: return "fp16_scaled";
        case GdnStateDtype::Fp8Scaled: return "fp8_scaled";
        default: return "fp32";
    }
}

}  // namespace basalt::kernels
