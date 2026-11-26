// sorts.hpp - line-by-line C++ port of the nine algorithms in code.py.
//
// Nothing is "improved": same loop structure, same buffers, same
// stable counting passes, same pivot rule, same final copy-back rules.
// Every function has the signature  void f(Vec& values, Vec& result):
//   * in-place algorithms sort `values` and leave `result` untouched;
//   * Python sorted() builds a new list, returned through `result`.
#pragma once
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>
#include "common.hpp"
#include "pyrandom.hpp"

constexpr int64_t QUICKSORT_SEED = 2027;

// ---------------- validation (outside every timer, shared by all methods)
inline void check_input(const Vec& values, int digit_bits) {
    if (digit_bits <= 0) throw std::invalid_argument("digit_bits must be positive");
    if (!values.empty() && *std::min_element(values.begin(), values.end()) < 0)
        throw std::invalid_argument("Only non-negative integers are supported");
}

// ---------------- 2. conventional LSD radix sort (timed "core" version)
inline void radix_sort_core(Vec& values, int digit_bits) {
    if (values.empty()) return;
    Vec* result = &values;                       // work directly on the supplied list
    Val maximum = *std::max_element(result->begin(), result->end());
    if (maximum == 0) return;
    Vec output(result->size(), 0);               // output = [0] * len(result)
    Vec* out = &output;
    const size_t base = size_t(1) << digit_bits;
    const Val mask = Val(base) - 1;
    int shift = 0;
    while (shift < 64 && (maximum >> shift) > 0) {
        std::vector<size_t> counts(base, 0);
        for (Val value : *result) counts[size_t((value >> shift) & mask)] += 1;
        size_t total = 0;
        for (size_t digit = 0; digit < base; ++digit) {
            size_t count = counts[digit];
            counts[digit] = total;
            total += count;
        }
        for (Val value : *result) {              // stable distribution
            size_t digit = size_t((value >> shift) & mask);
            (*out)[counts[digit]] = value;
            counts[digit] += 1;
        }
        std::swap(result, out);                  // result, output = output, result
        shift += digit_bits;
    }
    if (result != &values) values = *result;     // values[:] = result  (same size, no realloc)
}

// ---------------- 3. bit-length-compartment radix sort (timed "core")
inline void compartment_radix_sort_core(Vec& values, int digit_bits) {
    if (values.size() <= 1) return;
    // compartments[b] holds the values whose bit_length() is b (1..63).
    std::vector<Vec> compartments(65);
    size_t zero_count = 0;
    for (Val value : values) {
        if (value == 0) ++zero_count;
        else compartments[size_t(bit_length(value))].push_back(value);
    }
    for (int bits = 1; bits < 65; ++bits) {
        Vec& component = compartments[size_t(bits)];
        if (component.size() <= 1) continue;
        bool all_equal = true;                    // all(x == component[0] for x in component)
        for (Val x : component) if (x != component[0]) { all_equal = false; break; }
        if (all_equal) continue;
        Vec output(component.size(), 0);
        // The leading 1 bit is shared by the compartment, so it is not processed.
        for (int shift = 0; shift < bits - 1; shift += digit_bits) {
            int width = std::min(digit_bits, bits - 1 - shift);
            size_t base = size_t(1) << width;
            Val mask = Val(base) - 1;
            std::vector<size_t> counts(base, 0);
            for (Val value : component) counts[size_t((value >> shift) & mask)] += 1;
            size_t total = 0;
            for (size_t digit = 0; digit < base; ++digit) {
                size_t count = counts[digit];
                counts[digit] = total;
                total += count;
            }
            for (Val value : component) {
                size_t digit = size_t((value >> shift) & mask);
                output[counts[digit]] = value;
                counts[digit] += 1;
            }
            component.swap(output);               // component, output = output, component
        }
    }
    // Reconstruct the original list in ascending order (zeros, then b = 1, 2, ...).
    size_t pos = 0;
    for (; pos < zero_count; ++pos) values[pos] = 0;
    for (int bits = 1; bits < 65; ++bits)
        for (Val v : compartments[size_t(bits)]) values[pos++] = v;
}

// public (validating) versions, used by the correctness tests
inline Vec& radix_sort(Vec& values, int digit_bits) {
    check_input(values, digit_bits);
    radix_sort_core(values, digit_bits);
    return values;
}
inline void compartment_radix_sort(Vec& values, int digit_bits) {
    check_input(values, digit_bits);
    compartment_radix_sort_core(values, digit_bits);
}

// ---------------- 4. iterative three-way quick sort
inline void quick_sort(Vec& arr) {
    if (arr.size() <= 1) return;
    pyrand::Random rng(QUICKSORT_SEED);           // seeded per call, like code.py
    std::vector<std::pair<int64_t, int64_t>> stack;
    stack.emplace_back(0, int64_t(arr.size()) - 1);
    while (!stack.empty()) {
        auto [low, high] = stack.back();
        stack.pop_back();
        if (low >= high) continue;
        // median of three random positions
        Val a = arr[size_t(rng.randint(low, high))];
        Val b = arr[size_t(rng.randint(low, high))];
        Val c = arr[size_t(rng.randint(low, high))];
        if (a > b) std::swap(a, b);
        if (b > c) b = c;
        Val pivot = a > b ? a : b;
        int64_t lt = low, i = low, gt = high;
        while (i <= gt) {                         // three-way partitioning
            if (arr[size_t(i)] < pivot) {
                std::swap(arr[size_t(lt)], arr[size_t(i)]);
                ++lt; ++i;
            } else if (arr[size_t(i)] > pivot) {
                std::swap(arr[size_t(i)], arr[size_t(gt)]);
                --gt;
            } else {
                ++i;
            }
        }
        int64_t left_size = lt - low, right_size = high - gt;
        if (left_size < right_size) {             // push the larger partition first
            if (gt + 1 < high) stack.emplace_back(gt + 1, high);
            if (low < lt - 1) stack.emplace_back(low, lt - 1);
        } else {
            if (low < lt - 1) stack.emplace_back(low, lt - 1);
            if (gt + 1 < high) stack.emplace_back(gt + 1, high);
        }
    }
}

// ---------------- 5. iterative bottom-up merge sort
inline void merge_sort(Vec& values) {
    const size_t n = values.size();
    if (n <= 1) return;
    Vec* source = &values;
    Vec target(n, 0);
    Vec* tgt = &target;
    for (size_t width = 1; width < n; width *= 2) {
        for (size_t left = 0; left < n; left += 2 * width) {
            size_t mid = std::min(left + width, n);
            size_t right = std::min(left + 2 * width, n);
            size_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if ((*source)[i] <= (*source)[j]) (*tgt)[k] = (*source)[i++];
                else                               (*tgt)[k] = (*source)[j++];
                ++k;
            }
            while (i < mid) (*tgt)[k++] = (*source)[i++];
            while (j < right) (*tgt)[k++] = (*source)[j++];
        }
        std::swap(source, tgt);
    }
    if (source != &values) values = *source;
}

// ---------------- 6. built-in sort
// Python's sorted() copies the list and sorts the copy; std::sort on a fresh
// copy is the same contract (new output vector, input untouched).
inline void builtin_sorted(const Vec& values, Vec& result) {
    result = values;
    std::sort(result.begin(), result.end());
}

// ---------------- 7./8. wrappers and registry (same order as code.py)
struct Algo {
    const char* name;
    const char* short_name;
    void (*fn)(Vec& values, Vec& result);
    bool mutates;
};

inline void radix_1bit(Vec& v, Vec&) { radix_sort_core(v, 1); }
inline void radix_2bit(Vec& v, Vec&) { radix_sort_core(v, 2); }
inline void radix_3bit(Vec& v, Vec&) { radix_sort_core(v, 3); }
inline void compartment_1bit(Vec& v, Vec&) { compartment_radix_sort_core(v, 1); }
inline void compartment_2bit(Vec& v, Vec&) { compartment_radix_sort_core(v, 2); }
inline void compartment_3bit(Vec& v, Vec&) { compartment_radix_sort_core(v, 3); }
inline void quick_sort_w(Vec& v, Vec&) { quick_sort(v); }
inline void merge_sort_w(Vec& v, Vec&) { merge_sort(v); }
inline void python_sorted_w(Vec& v, Vec& r) { builtin_sorted(v, r); }

inline std::vector<Algo> make_algorithms() {
    return {
        {"Radix 1-bit", "R1", radix_1bit, true},
        {"Radix 2-bit", "R2", radix_2bit, true},
        {"Radix 3-bit", "R3", radix_3bit, true},
        {"Compartment 1-bit", "C1", compartment_1bit, true},
        {"Compartment 2-bit", "C2", compartment_2bit, true},
        {"Compartment 3-bit", "C3", compartment_3bit, true},
        {"Quick Sort", "QS", quick_sort_w, true},
        {"Merge Sort", "MS", merge_sort_w, true},
        {"Python sorted", "PS", python_sorted_w, false},   // name kept = std::sort copy
    };
}
