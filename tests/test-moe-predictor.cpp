#include "../src/llama-moe-predictor.h"

#include <cstdio>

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
    return 0;
}
