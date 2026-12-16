#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// A prediction is a hint for a copy, never a routing decision.
class llama_moe_predictor {
public:
    static constexpr int width = 8;
    static constexpr int max_experts = 256;
    static constexpr int max_tokens = 8;
    static constexpr int min_score = 18;

    static constexpr float min_margin = 0.35f; // Qwen4 router logits, before softmax
    static constexpr int max_prefetch = 4;

    // Online per-layer Robbins-Monro controller for GPU softmax probability margins.
    // Equilibrium satisfies E[delta] = p * (-step*(1-target)) + (1-p) * (step*target) = 0 => p = target.
    struct adaptive_threshold {
        static constexpr float default_target_prec = 0.70f;
        static constexpr float default_init        = 0.0014f;
        static constexpr float default_step        = 0.0004f;
        static constexpr float default_min         = 0.00015f;
        static constexpr float default_max         = 0.0080f;

        float value       = default_init;
        float target_prec = default_target_prec;
        float step        = default_step;
        float min_val     = default_min;
        float max_val     = default_max;

        void update(bool hit) {
            value += hit ? -step * (1.0f - target_prec) : step * target_prec;
            value = std::clamp(value, min_val, max_val);
        }
    };

    struct candidates {
        int count = 0;
        std::array<int32_t, max_prefetch> experts = {};
        std::array<float, max_prefetch> margins = {};

        int index(int32_t expert) const {
            for (int i = 0; i < count; ++i) {
                if (experts[i] == expert) {
                    return i;
                }
            }
            return -1;
        }

        // Keep one copy of each expert, using its strongest token as evidence.
        void add(int32_t expert, float margin, int limit) {
            if (expert < 0 || limit < 1 || limit > max_prefetch) {
                return;
            }
            int pos = index(expert);
            if (pos < 0) {
                if (count == limit && margin <= margins[count - 1]) {
                    return;
                }
                count = std::min(count + 1, limit);
                pos = count - 1;
            } else if (margin <= margins[pos]) {
                return;
            }
            while (pos > 0 && margins[pos - 1] < margin) {
                margins[pos] = margins[pos - 1];
                experts[pos] = experts[pos - 1];
                --pos;
            }
            margins[pos] = margin;
            experts[pos] = expert;
        }
    };

    // The GPU filters the top eight. Only the host knows which slots were
    // evicted by the just-completed lookup, so apply the residency mask here.
    static candidates from_gpu(const int32_t * packed, int n_ids, const int32_t * slots,
            int n_experts, int n_slots, int limit, float threshold = min_margin) {
        candidates result;
        if (n_ids <= 0 || n_ids > width*max_tokens || n_ids % width != 0 || n_experts <= width || n_experts > max_experts) {
            return result;
        }
        for (int i = 0; i < n_ids; ++i) {
            const int32_t expert = packed[n_ids + i];
            if (expert < 0 || expert >= n_experts || slots[expert] < n_slots) {
                continue;
            }
            float margin;
            std::memcpy(&margin, packed + 2*n_ids + i, sizeof(margin));
            if (std::isfinite(margin) && margin >= threshold) {
                result.add(expert, margin, limit);
            }
        }
        return result;
    }

    // Select one nonresident expert across the microbatch. Compare against
    // the first excluded logit, so that token-specific offsets cancel out.
    static int32_t predict_hidden(const std::vector<float> & logits, int32_t n_experts,
            const int32_t * slots, int32_t n_slots) {
        if (n_experts <= width || n_experts > max_experts || logits.size() % n_experts != 0 ||
                logits.size() > size_t(max_tokens*n_experts)) {
            return -1;
        }
        int32_t best = -1;
        float best_margin = 0.0f;
        std::array<float, max_experts> row;
        for (size_t i = 0; i < logits.size(); i += n_experts) {
            int32_t e = -1;
            for (int32_t j = 0; j < n_experts; ++j) {
                row[j] = logits[i + j];
                if (!std::isfinite(row[j])) {
                    e = -1;
                    break;
                }
                if (slots[j] >= n_slots && (e < 0 || row[j] > row[e])) {
                    e = j;
                }
            }
            if (e < 0) {
                continue;
            }
            std::nth_element(row.begin(), row.begin() + width, row.begin() + n_experts,
                    [](float a, float b) { return a > b; });
            const float margin = logits[i + e] - row[width];
            if (std::isfinite(margin) && margin >= min_margin && margin > best_margin) {
                best = e;
                best_margin = margin;
            }
        }
        return best;
    }

    // One history per pair of adjacent layers, populated only by actual selections.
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
