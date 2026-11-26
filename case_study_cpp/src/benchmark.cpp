// benchmark.cpp - C++ port of code.py (same protocol, same inputs).
//
// Protocol (unchanged from the Python script):
//  * every configuration (size, range, pattern) has its own seeded generator;
//  * input validation is done once, outside every timer, for all methods;
//  * the previous call's vectors are freed BEFORE the timer starts;
//  * algorithm order is shuffled on every repetition (Python-exact shuffle,
//    ORDER_SEED = 12346), after one shuffled warm-up pass;
//  * every measured result is compared with the expected sorted array;
//  * memory is measured in separate runs, never while timing;
//  * "sorting_only": the input copy is outside the timer;
//    "end_to_end":   the input copy is inside the timer.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "common.hpp"
#include "inputs.hpp"
#include "memtrack.hpp"
#include "pyrandom.hpp"
#include "sorts.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static const std::vector<int64_t> ARRAY_SIZES = {10000, 50000, 100000, 500000};
static const std::vector<std::pair<int64_t, int64_t>> VALUE_RANGES = {
    {0, 255}, {0, 100000}, {0, 1000000}, {100000, 1000000}};
static const int DEFAULT_REPEATS = 20;
static const int DEFAULT_MEMORY_REPEATS = 5;

static const std::vector<Algo> ALGORITHMS = make_algorithms();

// ------------------------------------------------------------ correctness tests
static void verify_algorithms() {
    std::vector<Vec> cases = {
        {}, {0}, {5}, {0, 0, 0}, {1, 1, 1}, {3, 2, 1, 0},
        {255, 256, 257, 1023, 1024}, {8, 4, 2, 1, 16, 32, 0},
        {2147483647LL, 0, 2147483648LL, 1, 65536}};
    pyrand::Random rng(999);
    for (int c = 0; c < 200; ++c) {
        int64_t len = rng.randint(0, 500);          // range(rng.randint(0, 500)) is evaluated first
        Vec v;
        for (int64_t i = 0; i < len; ++i) v.push_back(rng.randint(0, 1000000));
        cases.push_back(std::move(v));
    }
    int case_no = 0;
    for (const Vec& original : cases) {
        ++case_no;
        Vec expected = original;
        std::sort(expected.begin(), expected.end());
        for (const Algo& a : ALGORITHMS) {
            Vec values = original, result;
            a.fn(values, result);
            const Vec& got = a.mutates ? values : result;
            if (got != expected)
                throw std::runtime_error(std::string(a.name) + " failed case " + std::to_string(case_no));
        }
    }
    auto must_throw = [](auto&& f, const char* what) {
        try { f(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error(std::string(what) + " must reject invalid input");
    };
    for (int bits = 1; bits <= 3; ++bits)
        for (Vec bad : {Vec{-1, 0, 1}, Vec{-5}}) {
            Vec b1 = bad, b2 = bad;
            must_throw([&] { radix_sort(b1, bits); }, "radix_sort");
            must_throw([&] { compartment_radix_sort(b2, bits); }, "compartment_radix_sort");
        }
    std::puts("Correctness tests passed for all nine algorithms.");
}

static void verify_edge_cases() {
    for (int bits = 1; bits <= 3; ++bits) {
        for (const Vec& original : {Vec{}, Vec{0}, Vec{7}, Vec{0, 0, 0}, Vec{9, 1, 9, 0, 1}}) {
            Vec expected = original;
            std::sort(expected.begin(), expected.end());
            Vec a = original;
            Vec& ra = radix_sort(a, bits);
            if (&ra != &a || a != expected) throw std::runtime_error("radix_sort edge case failed");
            Vec b = original;
            compartment_radix_sort(b, bits);
            if (b != expected) throw std::runtime_error("compartment_radix_sort edge case failed");
        }
        Vec one = {1};
        bool r1 = false, r2 = false;
        try { radix_sort(one, 0); } catch (const std::invalid_argument&) { r1 = true; }
        try { compartment_radix_sort(one, 0); } catch (const std::invalid_argument&) { r2 = true; }
        if (!r1 || !r2) throw std::runtime_error("digit_bits <= 0 must be rejected");
    }
    std::puts("Edge-case and mutability checks passed.");
}

// ------------------------------------------------------------ timing
struct TimingRow { int repetition; std::string algorithm; double time_ms; std::string mode; };
struct MemoryRow { int repetition; std::string algorithm; size_t current_bytes, peak_bytes; };

static std::vector<TimingRow> benchmark_timings(const Vec& original, const Vec& expected, int repeats,
                                                const std::string& mode, pyrand::Random& order_rng) {
    std::vector<TimingRow> rows;

    // warm-up (shuffled order, consumes order_rng exactly like the Python script)
    {
        std::vector<Algo> warmup = ALGORITHMS;
        order_rng.shuffle(warmup);
        for (const Algo& a : warmup) {
            Vec values = original, result;
            a.fn(values, result);
            if ((a.mutates ? values : result) != expected)
                throw std::runtime_error(std::string(a.name) + " failed during warm-up");
        }
    }

    Vec values, result;
    for (int rep = 1; rep <= repeats; ++rep) {
        std::vector<Algo> order = ALGORITHMS;
        order_rng.shuffle(order);
        for (const Algo& a : order) {
            // free the previous call's vectors here, outside the timer
            Vec().swap(values);
            Vec().swap(result);

            Clock::time_point start;
            if (mode == "sorting_only") {
                values = original;                       // copy outside the timer
                start = Clock::now();
                a.fn(values, result);
            } else {
                start = Clock::now();                    // copy inside the timer
                values = original;
                a.fn(values, result);
            }
            auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();

            if ((a.mutates ? values : result) != expected)
                throw std::runtime_error(std::string(a.name) + " returned an incorrect result");
            rows.push_back({rep, a.name, double(elapsed_ns) / 1e6, mode});
        }
    }
    return rows;
}

// ------------------------------------------------------------ memory
static std::vector<MemoryRow> benchmark_memory(const Vec& original, const Vec& expected, int memory_repeats) {
    std::vector<MemoryRow> rows;
    for (const Algo& a : ALGORITHMS) {
        for (int rep = 1; rep <= memory_repeats; ++rep) {
            Vec values, result;
            size_t cur = 0, peak = 0;
            memtrack::start();
            try {
                values = original;                       // same caller-side copy for every algorithm
                a.fn(values, result);
                memtrack::get(cur, peak);
            } catch (...) { memtrack::stop(); throw; }
            memtrack::stop();
            if ((a.mutates ? values : result) != expected)
                throw std::runtime_error(std::string(a.name) + " failed during memory measurement");
            rows.push_back({rep, a.name, cur, peak});
        }
    }
    return rows;
}

// ------------------------------------------------------------ CSV output
struct Table {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;
    void write(const fs::path& path) const {
        if (rows.empty()) return;
        std::ofstream f(path, std::ios::binary);
        auto line = [&](const std::vector<std::string>& r) {
            for (size_t i = 0; i < r.size(); ++i) f << (i ? "," : "") << r[i];
            f << "\r\n";                                  // csv module default terminator
        };
        line(header);
        for (auto& r : rows) line(r);
    }
};

int main(int argc, char** argv) {
    const bool quick = has_flag(argc, argv, "--quick");
    const std::string mode = arg_value(argc, argv, "--mode", "sorting_only");
    if (mode != "sorting_only" && mode != "end_to_end") { std::fprintf(stderr, "--mode must be sorting_only or end_to_end\n"); return 2; }
    const int arg_repeats = std::stoi(arg_value(argc, argv, "--repeats", std::to_string(DEFAULT_REPEATS)));
    const int arg_mem_repeats = std::stoi(arg_value(argc, argv, "--memory-repeats", std::to_string(DEFAULT_MEMORY_REPEATS)));
    fs::path output_dir = arg_value(argc, argv, "--output-dir", "benchmark_results");
    if (arg_repeats < 1) { std::fprintf(stderr, "--repeats must be >= 1\n"); return 2; }
    if (arg_mem_repeats < 1) { std::fprintf(stderr, "--memory-repeats must be >= 1\n"); return 2; }

    std::vector<int64_t> arg_sizes;                       // --sizes a b c ...
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--sizes")
            for (int j = i + 1; j < argc && argv[j][0] != '-'; ++j) arg_sizes.push_back(std::stoll(argv[j]));
    for (auto s : arg_sizes) if (s < 1) { std::fprintf(stderr, "All --sizes values must be >= 1\n"); return 2; }

    try {
        verify_algorithms();
        verify_edge_cases();

        std::vector<int64_t> sizes;
        std::vector<std::pair<int64_t, int64_t>> ranges;
        std::vector<std::string> patterns;
        int repeats, memory_repeats;
        if (quick) {
            sizes = {1000, 5000};
            ranges = {{0, 255}, {0, 1000000}};
            patterns = {"random", "duplicates", "skewed"};
            repeats = 3; memory_repeats = 1;
            output_dir /= "quick_test";
        } else {
            sizes = arg_sizes.empty() ? ARRAY_SIZES : arg_sizes;
            ranges = VALUE_RANGES;
            patterns = PATTERNS();
            repeats = arg_repeats; memory_repeats = arg_mem_repeats;
        }
        fs::create_directories(output_dir);

        pyrand::Random order_rng(ORDER_SEED);

        Table timing_t, memory_t, summary_t;
        timing_t.header = {"repetition", "algorithm", "time_ms", "timing_mode", "size", "low", "high", "pattern"};
        memory_t.header = {"memory_repetition", "algorithm", "current_bytes", "peak_bytes", "peak_MB", "size", "low", "high", "pattern"};
        summary_t.header = {"size", "low", "high", "pattern"};
        for (auto& a : ALGORITHMS) {
            summary_t.header.push_back(std::string(a.name) + " median_ms");
            summary_t.header.push_back(std::string(a.name) + " peak_MB");
        }
        for (int d = 1; d <= 3; ++d) summary_t.header.push_back(std::to_string(d) + "-bit speedup R/C");

        const size_t total = sizes.size() * ranges.size() * patterns.size();
        size_t index = 0;

        std::puts("\n====================================");
        std::puts("RADIX SORT BENCHMARK (C++)");
        std::puts("====================================");
        std::printf("\nMode: %s\n", mode.c_str());
        std::printf("Sizes:");
        for (auto s : sizes) std::printf(" %lld", (long long)s);
        std::printf("; timing repeats: %d; memory repeats: %d\n", repeats, memory_repeats);
        std::puts("Timing runs have memory tracking disabled.");
        std::puts("Memory runs are measured separately.");
        std::puts("Algorithm order is shuffled on every timing repetition.");
        std::puts("Input-copy policy: one caller-side copy per algorithm.");
        std::puts(mode == "sorting_only" ? "Caller-side input copying is excluded from timing."
                                         : "Caller-side input copying is included in timing.");
        std::puts("Input validation is outside the timer.");

        for (int64_t size : sizes)
            for (auto [low, high] : ranges)
                for (const std::string& pattern : patterns) {
                    ++index;
                    std::printf("\n[%zu/%zu] n=%lld, range=(%lld,%lld), pattern=%s\n", index, total,
                                (long long)size, (long long)low, (long long)high, pattern.c_str());

                    auto crng = config_rng(size, low, high, pattern);
                    Vec original = make_input(size, low, high, pattern, crng);
                    check_input(original, 1);                         // once, outside every timer
                    Vec expected = original;
                    std::sort(expected.begin(), expected.end());

                    auto trows = benchmark_timings(original, expected, repeats, mode, order_rng);
                    auto mrows = benchmark_memory(original, expected, memory_repeats);

                    const std::vector<std::string> cfg = {std::to_string(size), std::to_string(low),
                                                          std::to_string(high), pattern};
                    std::map<std::string, std::vector<double>> tcol;
                    std::map<std::string, double> peakmax;
                    for (auto& r : trows) {
                        std::vector<std::string> row = {std::to_string(r.repetition), r.algorithm,
                                                        pyfloat(r.time_ms), r.mode};
                        row.insert(row.end(), cfg.begin(), cfg.end());
                        timing_t.rows.push_back(row);
                        tcol[r.algorithm].push_back(r.time_ms);
                    }
                    for (auto& r : mrows) {
                        double mb = double(r.peak_bytes) / (1024.0 * 1024.0);
                        std::vector<std::string> row = {std::to_string(r.repetition), r.algorithm,
                                                        std::to_string(r.current_bytes), std::to_string(r.peak_bytes),
                                                        pyfloat(mb)};
                        row.insert(row.end(), cfg.begin(), cfg.end());
                        memory_t.rows.push_back(row);
                        peakmax[r.algorithm] = std::max(peakmax[r.algorithm], mb);   // max over repetitions
                    }
                    std::map<std::string, double> med;
                    for (auto& [k, v] : tcol) med[k] = median(v);

                    std::vector<std::string> srow = cfg;
                    for (auto& a : ALGORITHMS) {
                        srow.push_back(pyfloat(med[a.name]));
                        srow.push_back(pyfloat(peakmax[a.name]));
                    }
                    double sp[4];
                    for (int d = 1; d <= 3; ++d) {
                        sp[d] = med["Radix " + std::to_string(d) + "-bit"] / med["Compartment " + std::to_string(d) + "-bit"];
                        srow.push_back(pyfloat(sp[d]));
                    }
                    summary_t.rows.push_back(srow);

                    std::printf("\n  Speedup R/C: 1-bit %.3fx | 2-bit %.3fx | 3-bit %.3fx\n", sp[1], sp[2], sp[3]);
                    std::printf("\n  Median time (ms): R1 %.3f, C1 %.3f, R2 %.3f, C2 %.3f, R3 %.3f, C3 %.3f\n",
                                med["Radix 1-bit"], med["Compartment 1-bit"], med["Radix 2-bit"],
                                med["Compartment 2-bit"], med["Radix 3-bit"], med["Compartment 3-bit"]);
                    std::printf("\n  Peak memory (MB): R3 %.3f, C3 %.3f\n", peakmax["Radix 3-bit"], peakmax["Compartment 3-bit"]);

                    // save after every configuration, so an interrupted run keeps its results
                    timing_t.write(output_dir / "raw_timings.csv");
                    memory_t.write(output_dir / "raw_memory.csv");
                    summary_t.write(output_dir / "summary.csv");
                }

        std::puts("\n====================================");
        std::puts("EXPERIMENT COMPLETED");
        std::puts("====================================");
        std::printf("\nResults directory: %s\n", fs::absolute(output_dir).c_str());
        std::puts("\nGenerated files:\n1. raw_timings.csv\n2. raw_memory.csv\n3. summary.csv");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
