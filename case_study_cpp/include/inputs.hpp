// inputs.hpp - port of config_rng() / make_input() from code.py.
// Uses the Python-exact Random, so the arrays are identical to the Python ones.
#pragma once
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include "common.hpp"
#include "pyrandom.hpp"

constexpr int64_t RANDOM_SEED = 12345;
constexpr int64_t ORDER_SEED = 12346;

inline const std::vector<std::string>& PATTERNS() {
    static const std::vector<std::string> p = {"random", "sorted", "reverse",
                                               "duplicates", "skewed", "narrow_range"};
    return p;
}

// f"{RANDOM_SEED}-{size}-{low}-{high}-{pattern}"
inline pyrand::Random config_rng(int64_t size, int64_t low, int64_t high, const std::string& pattern) {
    return pyrand::Random(std::to_string(RANDOM_SEED) + "-" + std::to_string(size) + "-" +
                          std::to_string(low) + "-" + std::to_string(high) + "-" + pattern);
}

inline Vec make_input(int64_t size, int64_t low, int64_t high, const std::string& pattern,
                      pyrand::Random& rng) {
    if (size < 0) throw std::invalid_argument("size must be non-negative");
    if (low < 0 || high < low) throw std::invalid_argument("Value bounds must satisfy 0 <= low <= high");
    const auto& P = PATTERNS();
    if (std::find(P.begin(), P.end(), pattern) == P.end())
        throw std::invalid_argument("Unknown pattern: " + pattern);

    Vec values;
    values.reserve(size_t(size));
    if (pattern == "duplicates") {
        int64_t upper = std::min(high, low + 10);
        for (int64_t i = 0; i < size; ++i) values.push_back(rng.randint(low, upper));
        return values;
    }
    if (pattern == "narrow_range") {
        int64_t upper = std::min(high, low + std::max<int64_t>(10, (high - low) / 100));
        for (int64_t i = 0; i < size; ++i) values.push_back(rng.randint(low, upper));
        return values;
    }
    if (pattern == "skewed") {
        int64_t clustered_count = int64_t(double(size) * 0.95);        // int(size * 0.95)
        int64_t cluster_high = std::min(high, low + std::max<int64_t>(10, (high - low) / 20));
        for (int64_t i = 0; i < clustered_count; ++i) values.push_back(rng.randint(low, cluster_high));
        for (int64_t i = 0; i < size - clustered_count; ++i) values.push_back(rng.randint(low, high));
        rng.shuffle(values);
        return values;
    }
    for (int64_t i = 0; i < size; ++i) values.push_back(rng.randint(low, high));
    if (pattern == "random") return values;
    if (pattern == "sorted") { std::sort(values.begin(), values.end()); return values; }
    /* reverse */           std::sort(values.begin(), values.end(), std::greater<Val>());
    return values;
}
