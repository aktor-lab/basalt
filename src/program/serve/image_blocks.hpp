// The embeddings file holds one record per picture or two-frame video group, in prompt order.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::serve {

inline constexpr int32_t kEmbeddingsMagic = 0x31455653;

struct ImageBlock {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// Adjacent pictures can share one pad run. Each header gives the length of just its own block.
// Keep its start, grid and embedding hash separate even when the next token is another identical pad.
inline std::string read_image_blocks(std::FILE* file, const std::vector<int64_t>& ids, int64_t image_pad,
                                     int64_t video_pad, int64_t expected_embd, std::vector<ImageBlock>& blocks,
                                     std::vector<basalt::core::ConversationImageKey>& keys) {
    constexpr auto mismatch = "the prompt and its images do not match";
    const auto is_pad = [&](int64_t id) { return id == image_pad || (video_pad >= 0 && id == video_pad); };
    if (ids.empty()) return "empty prompt";
    for (size_t i = 0; i < ids.size();) {
        if (!is_pad(ids[i])) { ++i; continue; }
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, file);
        if (got == 0 && std::feof(file)) return mismatch;
        if (got != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
            (expected_embd > 0 && hdr[4] != expected_embd)) return "bad embeddings file";
        const size_t count = (size_t) hdr[1];
        if (count > ids.size() - i) return mismatch;
        for (size_t j = 1; j < count; ++j)
            if (ids[i + j] != ids[i]) return mismatch;
        if (count > (std::numeric_limits<size_t>::max)() / sizeof(float) / (size_t) hdr[4]) return "bad embeddings file";
        ImageBlock b;
        b.at = (int64_t) i;
        b.n_rows = hdr[1];
        if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
        b.rows.resize(count * (size_t) hdr[4]);
        if (std::fread(b.rows.data(), sizeof(float), b.rows.size(), file) != b.rows.size()) return "short embeddings file";
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = fnv1a(grid, sizeof grid);
        h = fnv1a(b.rows.data(), b.rows.size() * sizeof(float), h);
        keys.push_back({b.at, h});
        blocks.push_back(std::move(b));
        i += count;
    }
    if (is_pad(ids.back())) return "the prompt must end with text";
    if (blocks.empty() || std::fgetc(file) != EOF) return mismatch;
    if (std::ferror(file)) return "bad embeddings file";
    return {};
}

}  // namespace basalt::program::serve
