#pragma once

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <vector>

// One history per pair of adjacent layers. Only the router's actual selections
// enter the history. A prediction is a hint for a copy, never a routing decision.
class llama_moe_predictor {
public:
    static constexpr int width = 8;
    static constexpr int max_experts = 256;
    static constexpr int max_tokens = 8;
    static constexpr int min_score = 18;

    void observe(const std::vector<int32_t> & from, const std::vector<int32_t> & to) {
        if (from.size() != to.size() || from.size() % width != 0) {
            return;
        }
        for (size_t i = 0; i < from.size(); i += width) {
            auto & sample = history[write];
            sample.mask.reset();
            for (int k = 0; k < width; ++k) {
                sample.mask.set(from[i + k]);
                sample.from[k] = from[i + k];
                sample.to[k]   = to[i + k];
            }
            write = (write + 1) % history.size();
            if (count < history.size()) {
                ++count;
            }
        }
    }

    // The router ranks its eight choices. Give two points per shared expert
    // and one more per rank match. Prefer a more recent example on ties.
    int32_t predict(const std::vector<int32_t> & ids, const int32_t * slots, int32_t n_slots) const {
        if (ids.size() % width != 0 || ids.size() > max_tokens*width) {
            return -1;
        }
        int best = min_score - 1;
        int32_t expert = -1;
        for (size_t i = 0; i < ids.size(); i += width) {
            std::bitset<max_experts> mask;
            for (int k = 0; k < width; ++k) {
                mask.set(ids[i + k]);
            }
            for (size_t h = 0; h < count; ++h) {
                const auto & sample = history[(write + history.size() - 1 - h) % history.size()];
                int score = 2*(int) (sample.mask & mask).count();
                if (score + score/2 <= best) {
                    continue;
                }
                for (int k = 0; k < width; ++k) {
                    score += sample.from[k] == ids[i + k];
                }
                if (score > best) {
                    for (int32_t e : sample.to) {
                        if (slots[e] >= n_slots) {
                            best   = score;
                            expert = e;
                            break;
                        }
                    }
                }
            }
        }
        return expert;
    }

private:
    struct route {
        std::bitset<max_experts> mask;
        std::array<int32_t, width> from;
        std::array<int32_t, width> to;
    };
    std::array<route, 128> history;
    size_t count = 0;
    size_t write = 0;
};
