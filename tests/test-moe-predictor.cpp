#include "../src/llama-moe-predictor.h"

#include <cstdio>
#include <limits>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (0)

int main() {
    using ids = std::vector<int32_t>;
    const ids a = { 0, 1, 2, 3, 4, 5, 6, 255 };
    const ids b = { 8, 9, 10, 11, 12, 13, 14, 15 };
    const ids c = { 16, 17, 18, 19, 20, 21, 22, 23 };
    constexpr int capacity = 32;
    std::array<int32_t, 256> slots;
    slots.fill(capacity);
    llama_moe_predictor p;
    auto predict = [&](const ids & from) { return p.predict(from, slots.data(), capacity); };

    CHECK(predict(a) == -1);
    p.observe(a, { 1, 2 }); // a last layer may see fewer tokens
    CHECK(predict(a) == -1);
    p.observe(a, b);
    CHECK(predict(a) == 8);
    CHECK(predict(b) == -1);
    CHECK(predict({ 0, 1, 2, 3, 4, 5, 99, 100 }) == 8); // 18/24
    CHECK(predict({ 0, 1, 2, 3, 4, 99, 98, 100 }) == -1);
    CHECK(predict({ 255, 6, 5, 4, 3, 2, 1, 0 }) == -1); // same set, rank mismatch
    slots[8] = 0;
    CHECK(predict(a) == 9);
    for (int e : b) {
        slots[e] = e;
    }
    CHECK(predict(a) == -1);
    slots.fill(capacity);
    p.observe(a, c);
    CHECK(predict(a) == 16); // most recent tie

    ids from = b;
    from.insert(from.end(), a.begin(), a.end());
    ids to = c;
    to.insert(to.end(), b.begin(), b.end());
    p.observe(from, to);
    CHECK(predict(a) == 8);
    CHECK(predict(b) == 16);
    CHECK(predict(ids(9*8, 1)) == -1);
    for (int i = 0; i < 128; ++i) {
        p.observe(c, a);
    }
    CHECK(predict(a) == -1);
    CHECK(predict(c) == 0);

    auto hidden = [&](const std::vector<float> & logits, int n_experts = 16) {
        return llama_moe_predictor::predict_hidden(logits, n_experts, slots.data(), capacity);
    };
    std::vector<float> logits(16, 0.0f);
    CHECK(hidden(logits) == -1); // tie at the selection boundary
    logits[15] = llama_moe_predictor::min_margin - 0.01f;
    CHECK(hidden(logits) == -1);
    logits[15] = llama_moe_predictor::min_margin;
    CHECK(hidden(logits) == 15);
    for (int i = 0; i < 7; ++i) {
        logits[i] = 2.0f;
        slots[i] = i;
    }
    CHECK(hidden(logits) == 15); // eighth, after seven resident experts
    logits[7] = 1.0f;
    slots[7] = 7;
    CHECK(hidden(logits) == -1); // all eight resident, never promote rank nine

    slots.fill(capacity);
    std::vector<float> batch(32, 100.0f);
    batch[8] = 101.0f;
    std::fill(batch.begin() + 16, batch.end(), -5.0f);
    batch[16 + 6] = -3.0f;
    CHECK(hidden(batch) == 6); // larger margin despite a lower absolute score
    batch[16] = std::numeric_limits<float>::quiet_NaN();
    CHECK(hidden(batch) == 8); // skip only the invalid row
    slots.fill(0);
    CHECK(hidden(batch) == -1);
    slots.fill(capacity);
    CHECK(hidden({}) == -1);
    CHECK(hidden(logits, 0) == -1);
    CHECK(hidden(logits, 8) == -1);
    CHECK(hidden(logits, 15) == -1);
    CHECK(hidden(logits, 257) == -1);
    std::vector<float> large(8*256);
    large.back() = 1.0f;
    CHECK(hidden(large, 256) == 255);
    large.resize(9*256);
    CHECK(hidden(large, 256) == -1);
    return 0;
}
