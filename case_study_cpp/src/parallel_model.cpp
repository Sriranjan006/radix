// parallel_model.cpp - C++ port of parallel_model_1.py.
// Model-based parallel speedup (Eq. (5) of the paper) for the benchmark
// inputs at n = 5e5 and for the Linux file sizes. It does not time anything;
// it only needs the (Python-identical) inputs. Writes <out>/parallel.tex and
// parallel.json (path given by --json, default ./parallel.json).
//
// --H: overhead constant, default 0.66 as in the Python script (fitted on the
// Python benchmark; refit it if you want the model to describe C++ timings).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "common.hpp"
#include "inputs.hpp"
#include "pyrandom.hpp"

namespace fs = std::filesystem;

static double H = 0.66;

// works(): one work item per non-trivial bit-length group
static std::vector<int64_t> works(const Vec& data, int d) {
    struct G { size_t count = 0; Val mn = 0, mx = 0; };
    std::vector<G> g(65);
    std::vector<int> first_seen;                               // dict insertion order
    for (Val v : data) if (v) {
        int b = bit_length(v);
        G& x = g[size_t(b)];
        if (x.count == 0) { x.mn = x.mx = v; first_seen.push_back(b); }
        x.mn = std::min(x.mn, v); x.mx = std::max(x.mx, v);
        ++x.count;
    }
    std::vector<int64_t> ws;
    for (int b : first_seen) {
        const G& x = g[size_t(b)];
        if (x.count > 1 && x.mn != x.mx) ws.push_back(int64_t(x.count) * ((b - 1 + d - 1) / d));
    }
    return ws;
}

// lpt(): longest-processing-time-first schedule, returns the makespan
static int64_t lpt(std::vector<int64_t> ws, int64_t P) {
    std::vector<int64_t> loads(size_t(P), 0);
    std::sort(ws.begin(), ws.end(), std::greater<int64_t>());
    for (int64_t w : ws) {
        size_t i = size_t(std::min_element(loads.begin(), loads.end()) - loads.begin());
        loads[i] += w;
    }
    return *std::max_element(loads.begin(), loads.end());
}

static double speed(const std::vector<int64_t>& ws, int64_t n, int64_t P, bool par_group = false) {
    int64_t sum = 0, mx = 0;
    for (auto w : ws) { sum += w; mx = std::max(mx, w); }
    double m = double(sum) / double(n);
    double hp = par_group ? H / double(P) : H;
    double L = P < 1000000 ? double(lpt(ws, P)) / double(n) : (ws.empty() ? 0.0 : double(mx) / double(n));
    return (m + H) / (hp + L);
}

static double share_of(const std::vector<int64_t>& ws) {
    int64_t sum = 0, mx = 0;
    for (auto w : ws) { sum += w; mx = std::max(mx, w); }
    return double(mx) / double(sum);
}

struct Res { double S2, S4, S8, Sinf, share, S8pg; size_t g; bool share_is_int; };

static Res evaluate(const std::vector<int64_t>& ws, int64_t n) {
    Res r;
    r.S2 = speed(ws, n, 2); r.S4 = speed(ws, n, 4); r.S8 = speed(ws, n, 8);
    r.Sinf = speed(ws, n, 1000000000LL);
    r.share_is_int = ws.empty();
    r.share = ws.empty() ? 1.0 : share_of(ws);
    r.S8pg = speed(ws, n, 8, true);
    r.g = ws.size();
    return r;
}

static std::string res_json(const Res& r, const std::string& ind) {
    auto f = [](double v) { return pyfloat(v); };
    return "{\n" + ind + "\"S2\": " + f(r.S2) + ",\n" + ind + "\"S4\": " + f(r.S4) + ",\n" + ind + "\"S8\": " + f(r.S8) +
           ",\n" + ind + "\"Sinf\": " + f(r.Sinf) + ",\n" + ind + "\"share\": " + (r.share_is_int ? "1" : f(r.share)) +
           ",\n" + ind + "\"S8pg\": " + f(r.S8pg) + ",\n" + ind + "\"g\": " + std::to_string(r.g) + "\n" +
           ind.substr(0, ind.size() - 1) + "}";
}

int main(int argc, char** argv) {
    const std::string data_path = arg_value(argc, argv, "--data", "data/linux_v6_6_file_sizes.txt");
    const fs::path out = arg_value(argc, argv, "--out", "tables");
    const std::string json_path = arg_value(argc, argv, "--json", "parallel.json");
    H = std::stod(arg_value(argc, argv, "--H", "0.66"));
    try {
        const std::vector<std::pair<int64_t, int64_t>> RANGES = {{0, 255}, {0, 100000}, {0, 1000000}, {100000, 1000000}};
        const std::vector<std::string> PATS = {"random", "sorted", "reverse", "duplicates", "skewed", "narrow_range"};
        const int64_t n = 500000;

        std::vector<std::pair<std::string, Res>> res;           // keyed like str((lo, hi, p, d)) in Python
        for (auto [lo, hi] : RANGES)
            for (const auto& p : PATS) {
                auto rng = config_rng(n, lo, hi, p);
                Vec data = make_input(n, lo, hi, p, rng);
                for (int d : {1, 3}) {
                    auto ws = works(data, d);
                    Res r = evaluate(ws, n);
                    std::string key = "(" + std::to_string(lo) + ", " + std::to_string(hi) + ", '" + p + "', " + std::to_string(d) + ")";
                    res.emplace_back(key, r);
                    std::printf("%s {S2: %.2f, S4: %.2f, S8: %.2f, Sinf: %.2f, share: %.2f, S8pg: %.2f, g: %zu}\n",
                                key.c_str(), r.S2, r.S4, r.S8, r.Sinf, r.share, r.S8pg, r.g);
                }
            }

        Vec sizes = read_ints(data_path);
        std::map<int, Res> cs;
        for (int d : {1, 3}) {
            auto ws = works(sizes, d);
            cs[d] = evaluate(ws, int64_t(sizes.size()));
            const Res& r = cs[d];
            std::printf("case %d {S2: %.2f, S4: %.2f, S8: %.2f, Sinf: %.2f, share: %.2f, S8pg: %.2f, g: %zu}\n",
                        d, r.S2, r.S4, r.S8, r.Sinf, r.share, r.S8pg, r.g);
        }
        {
            std::ofstream f(json_path);
            f << "{\n \"bench\": {\n";
            for (size_t i = 0; i < res.size(); ++i)
                f << "  \"" << res[i].first << "\": " << res_json(res[i].second, "   ") << (i + 1 < res.size() ? ",\n" : "\n");
            f << " },\n \"case\": {\n";
            f << "  \"1\": " << res_json(cs[1], "   ") << ",\n  \"3\": " << res_json(cs[3], "   ") << "\n }\n}\n";
        }

        // ---- LaTeX table
        auto n_exp = [](const Vec& data) { std::set<int> s; for (Val v : data) if (v) s.insert(bit_length(v)); return s.size(); };
        std::vector<std::string> rows;
        auto row = [&](const std::string& label, const Vec& data, int d, int64_t nn) {
            auto ws = works(data, d);
            double v[4] = {speed(ws, nn, 2), speed(ws, nn, 4), speed(ws, nn, 8), speed(ws, nn, 8, true)};
            double sh = ws.empty() ? 100.0 : 100 * share_of(ws);
            rows.push_back(label + " & " + std::to_string(d) + " & " + std::to_string(n_exp(data)) + " & " + fmt("%.0f", sh) +
                           " & " + fmt("%.2f", v[0]) + " & " + fmt("%.2f", v[1]) + " & " + fmt("%.2f", v[2]) + " & " +
                           fmt("%.2f", v[3]) + " \\\\");
        };
        struct Sel { std::string label; int64_t lo, hi; std::string p; };
        const std::vector<Sel> sel = {
            {"random, $[0,10^6]$", 0, 1000000, "random"},
            {"random, $[0,255]$", 0, 255, "random"},
            {"skewed, $[0,255]$", 0, 255, "skewed"},
            {"skewed, $[0,10^6]$", 0, 1000000, "skewed"},
            {"duplicates, $[0,10^5]$", 0, 100000, "duplicates"},
            {"narrow, $[0,10^6]$", 0, 1000000, "narrow_range"},
            {"narrow, $[10^5,10^6]$\\textsuperscript{\\dag}", 100000, 1000000, "narrow_range"}};
        for (auto& s : sel) {
            auto rng = config_rng(n, s.lo, s.hi, s.p);
            row(s.label, make_input(n, s.lo, s.hi, s.p, rng), 3, n);
        }
        rows.push_back("\\midrule");
        row("Linux v6.6 file sizes", sizes, 1, int64_t(sizes.size()));
        row("Linux v6.6 file sizes", sizes, 3, int64_t(sizes.size()));
        fs::create_directories(out);
        std::ofstream f(out / "parallel.tex");
        for (auto& r : rows) f << r << "\n";
        for (auto& r : rows) std::puts(r.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
