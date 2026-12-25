// The same prompt ids can stand for several pictures or one larger picture.
#include "program/serve/image_blocks.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using basalt::core::ConversationImageKey;
using basalt::program::serve::ImageBlock;
using basalt::program::serve::kEmbeddingsMagic;
using basalt::program::serve::read_image_blocks;

struct Record {
    int32_t nx, ny;
    std::vector<float> rows;
};

struct Prompt {
    std::vector<int64_t> ids;
    std::vector<ImageBlock> blocks;
    std::vector<ConversationImageKey> keys;
    std::string error;

    Prompt(std::vector<int64_t> tokens, const std::vector<Record>& records, int width = 1) : ids(std::move(tokens)) {
        const char* path = "image_blocks_test.sve";
        std::FILE* file = std::fopen(path, "w+bx");
        if (!file) { error = "cannot create test file"; return; }
        for (const Record& r : records) {
            const int32_t hdr[5] = {kEmbeddingsMagic, r.nx * r.ny, r.nx, r.ny, width};
            std::fwrite(hdr, sizeof hdr, 1, file);
            std::fwrite(r.rows.data(), sizeof(float), r.rows.size(), file);
        }
        std::rewind(file);
        error = read_image_blocks(file, ids, 10, 11, 1, blocks, keys);
        std::fclose(file);
        std::remove(path);
    }
};
}  // namespace

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int run_image_blocks_test() {
    const Record a{2, 1, {1, 2}}, b{2, 1, {3, 4}}, c{3, 1, {5, 6, 7}};
    const std::vector<int64_t> ids{1, 10, 10, 10, 10, 2};
    const Prompt pair(ids, {a, b});
    CHECK(pair.error.empty() && pair.blocks.size() == 2 && pair.keys.size() == 2);
    CHECK(pair.blocks[0].at == 1 && pair.blocks[1].at == 3 && pair.blocks[1].rows == b.rows);
    CHECK(pair.keys[0].start == 1 && pair.keys[1].start == 3 && pair.keys[0].hash != pair.keys[1].hash);
    const Prompt three({1, 10, 10, 10, 10, 10, 10, 10, 2}, {a, c, b});
    CHECK(three.error.empty() && three.blocks.size() == 3);
    CHECK(three.blocks[1].at == 3 && three.blocks[1].n_rows == 3 && three.blocks[1].grid.nx == 3);
    CHECK(three.blocks[2].at == 6 && three.blocks[2].rows == b.rows);
    const Prompt longer({1, 10, 10, 10, 10, 2, 10, 10, 10, 3}, {a, b, c});
    CHECK(longer.error.empty() && longer.blocks.size() == 3 && longer.blocks[2].at == 6);
    CHECK(Prompt({1, 10, 10, 11, 11, 2}, {a, b}).error.empty());

    // A turn checkpoint can extend across the same pictures, never across a change in content or segmentation.
    basalt::core::ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(ids.begin(), ids.end());
    checkpoint.imgs = pair.keys;
    CHECK(conversation_prefix(checkpoint, longer.ids, longer.keys) == 6);
    const Prompt changed(longer.ids, {a, a, c});
    const Prompt combined(longer.ids, {{4, 1, {1, 2, 3, 4}}, c});
    const Prompt reshaped(longer.ids, {{1, 2, {1, 2}}, b, c});
    CHECK(changed.error.empty() && combined.error.empty() && reshaped.error.empty());
    CHECK(conversation_prefix(checkpoint, changed.ids, changed.keys) == 0);
    CHECK(conversation_prefix(checkpoint, combined.ids, combined.keys) == 0);
    CHECK(conversation_prefix(checkpoint, reshaped.ids, reshaped.keys) == 0);
    checkpoint.ids.resize(3);
    checkpoint.imgs.resize(1);
    CHECK(conversation_prefix(checkpoint, changed.ids, changed.keys) == 3);
    CHECK(conversation_prefix(checkpoint, combined.ids, combined.keys) == 0);

    const std::string mismatch = "the prompt and its images do not match";
    CHECK(Prompt(ids, {a}).error == mismatch);
    CHECK(Prompt(ids, {a, b, c}).error == mismatch);
    CHECK(Prompt({1, 2}, {a}).error == mismatch);
    CHECK(Prompt({1, 10, 2, 10, 3}, {a}).error == mismatch);
    CHECK(Prompt({1, 10, 11, 2}, {a}).error == mismatch);
    CHECK(Prompt({1, 10, 10}, {a}).error == "the prompt must end with text");
    CHECK(Prompt(ids, {a, {2, 1, {3}}}).error == "short embeddings file");
    CHECK(Prompt(ids, {a, b}, 2).error == "bad embeddings file");
    CHECK(Prompt(ids, {{0, 1, {}}}).error == "bad embeddings file");
    return 0;
}
