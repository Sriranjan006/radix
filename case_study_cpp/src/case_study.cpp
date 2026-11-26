// case_study.cpp - C++ port of case_study_1.py (Linux v6.6 file sizes).
//
// Same protocol as benchmark.cpp / code.py: the nine algorithms, 20
// repetitions, shuffled order (Random(12346)), copy and validation outside the
// timer, every result verified. Writes
//   <out>/case_study.tex    rows of the case-study table
//   <out>/case_macros.tex   numbers quoted in the text
//   <out>/case_study.json   raw medians and macros
//
// NOTE on --H: the overhead constant H = 0.66 of the pass-count model was
// FITTED on the Python benchmark. It is kept as the default so nothing is
// changed silently; for C++ timings refit it and pass --H <value>.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "common.hpp"
#include "inputs.hpp"
#include "pyrandom.hpp"
#include "sorts.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Macro { std::string key, tex, json; };
static Macro num(const std::string& k, const std::string& v) { return {k, v, v}; }
static Macro str(const std::string& k, const std::string& v) {
    std::string j = "\"";
    for (char c : v) { if (c == '\\' || c == '"') j += '\\'; j += c; }
    return {k, v, j + "\""};
}

int main(int argc, char** argv) {
    const std::string data_path = arg_value(argc, argv, "--data", "data/linux_v6_6_file_sizes.txt");
    const fs::path out = arg_value(argc, argv, "--out", "tables");
    const double H = std::stod(arg_value(argc, argv, "--H", "0.66"));
    const int REPEATS = std::stoi(arg_value(argc, argv, "--repeats", "20"));
    fs::create_directories(out);

    try {
        Vec sizes = read_ints(data_path);
        check_input(sizes, 1);                                 // validation, outside every timer
        Vec expected = sizes;
        std::sort(expected.begin(), expected.end());
        const size_t n = sizes.size();
        const std::vector<Algo> ALG = make_algorithms();

        // warm-up (fixed order, as in case_study_1.py)
        for (const Algo& a : ALG) {
            Vec v = sizes, r;
            a.fn(v, r);
            if ((a.mutates ? v : r) != expected) throw std::runtime_error(std::string(a.name) + " warm-up failed");
        }

        std::map<std::string, std::vector<double>> times;
        pyrand::Random rng(ORDER_SEED);
        for (int rep = 0; rep < REPEATS; ++rep) {
            std::vector<Algo> order = ALG;
            rng.shuffle(order);
            for (const Algo& a : order) {
                Vec v, r;                                       // previous call's data already freed
                v = sizes;                                      // copy outside the timer
                auto t0 = Clock::now();
                a.fn(v, r);
                auto t1 = Clock::now();
                if ((a.mutates ? v : r) != expected) throw std::runtime_error(std::string(a.name) + " wrong result");
                times[a.short_name].push_back(
                    double(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) / 1e6);
            }
        }
        std::map<std::string, double> med;
        for (auto& [k, v] : times) med[k] = median(v);

        // ---- pass-count model (Eq. (3)-(4) of the paper)
        struct G { size_t count = 0; Val mn = 0, mx = 0; };
        std::vector<G> groups(65);                              // by bit length of non-zero values
        for (Val x : sizes) if (x) {
            G& g = groups[size_t(bit_length(x))];
            if (g.count == 0) g.mn = g.mx = x;
            g.mn = std::min(g.mn, x); g.mx = std::max(g.mx, x);
            ++g.count;
        }
        const Val maxv = *std::max_element(sizes.begin(), sizes.end());
        const int w = bit_length(maxv);
        size_t ngroups = 0, largest = 0;
        for (auto& g : groups) if (g.count) { ++ngroups; largest = std::max(largest, g.count); }

        std::vector<std::string> rows;
        std::vector<Macro> macros;
        const char* L3 = "ABC";
        for (int d = 1; d <= 3; ++d) {
            int c = (w + d - 1) / d;                            // ceil(w / d)
            int64_t acc = 0;
            for (int b = 1; b < 65; ++b) {
                const G& g = groups[size_t(b)];
                if (g.count > 1 && g.mn != g.mx) acc += int64_t(g.count) * ((b - 1 + d - 1) / d);
            }
            double m = double(acc) / double(n);
            double pred = c / (m + H);
            const std::string R = "R" + std::to_string(d), C = "C" + std::to_string(d);
            double obs = med[R] / med[C];
            rows.push_back(fmt("%d-bit & %d & %.2f & %.2f & %.1f & %.1f & \\textbf{%.2f} \\\\", d, c, m, pred,
                               med[R], med[C], obs));
            std::string s(1, L3[d - 1]);
            macros.push_back(num("csC" + s, std::to_string(c)));
            macros.push_back(str("csM" + s, fmt("%.2f", m)));
            macros.push_back(str("csPred" + s, fmt("%.2f", pred)));
            macros.push_back(str("csObs" + s, fmt("%.2f", obs)));
            macros.push_back(str("csR" + s, fmt("%.1f", med[R])));
            macros.push_back(str("csCmp" + s, fmt("%.1f", med[C])));
        }

        std::string best = "R1";
        for (const char* k : {"R1", "R2", "R3", "C1", "C2", "C3", "QS", "MS"}) if (med[k] < med[best]) best = k;
        double share = double(largest) / double(n);

        // csN = f"{n:,}".replace(",", "{,}")
        std::string digits = std::to_string(n), csN;
        for (size_t i = 0; i < digits.size(); ++i) {
            if (i && (digits.size() - i) % 3 == 0) csN += "{,}";
            csN += digits[i];
        }
        // statistics.median of the non-zero bit lengths (int if odd count, float if even)
        std::vector<double> bl;
        for (Val x : sizes) if (x) bl.push_back(bit_length(x));
        double medbits = median(bl);
        std::string medbits_txt = (bl.size() % 2) ? std::to_string(int(medbits)) : pyfloat(medbits);
        std::vector<double> sz(sizes.begin(), sizes.end());
        double med_size = median(sz);
        size_t short_count = 0;
        for (int b = 0; b < 65; ++b) if (b <= w - 8) short_count += groups[size_t(b)].count;

        macros.push_back(str("csN", csN));
        macros.push_back(num("csW", std::to_string(w)));
        macros.push_back(num("csMedianBits", medbits_txt));
        macros.push_back(str("csMaxMB", fmt("%.1f", double(maxv) / 1e6)));
        macros.push_back(str("csMedianKB", fmt("%.1f", med_size / 1e3)));
        macros.push_back(str("csQS", fmt("%.1f", med["QS"])));
        macros.push_back(str("csMS", fmt("%.1f", med["MS"])));
        macros.push_back(str("csPS", fmt("%.1f", med["PS"])));
        macros.push_back(str("csBest", best));
        macros.push_back(str("csCthreeVsQS", fmt("%.2f", med["QS"] / med["C3"])));
        macros.push_back(str("csPSvsCthree", fmt("%.1f", med["C3"] / med["PS"])));
        macros.push_back(str("csLargestShare", fmt("%.1f", 100 * share)));
        macros.push_back(num("csShortBits", std::to_string(w - 8)));
        macros.push_back(str("csShortShare", fmt("%.1f", 100.0 * double(short_count) / double(n))));
        macros.push_back(num("csG", std::to_string(ngroups)));

        // sentence about observed vs predicted, computed from the printed (rounded) values
        auto get = [&](const std::string& k) {
            for (auto& m : macros) if (m.key == k) return std::stod(m.tex);
            return 0.0;
        };
        double lo = 1e300, hi = -1e300;
        for (char L : std::string("ABC")) {
            double r = get(std::string("csObs") + L) / get(std::string("csPred") + L);
            lo = std::min(lo, r); hi = std::max(hi, r);
        }
        std::string sent;
        if (lo > 1.02)
            sent = fmt("The measured gain is larger than predicted at every digit width "
                       "(observed/predicted %.2f--%.2f), so for this input the model is conservative.", lo, hi);
        else if (hi < 0.98)
            sent = fmt("The measured gain is smaller than predicted at every digit width "
                       "(observed/predicted %.2f--%.2f).", lo, hi);
        else
            sent = fmt("Observed and predicted speedups agree to within %.0f\\%% at every digit width.",
                       100 * std::max(std::fabs(lo - 1), std::fabs(hi - 1)));
        macros.push_back(str("csModelSentence", sent));

        // ---- write the three files
        {
            std::ofstream f(out / "case_study.tex");
            for (auto& r : rows) f << r << "\n";
        }
        {
            std::ofstream f(out / "case_macros.tex");
            for (auto& m : macros) f << "\\newcommand{\\" << m.key << "}{" << m.tex << "}\n";
        }
        {
            std::ofstream f(out / "case_study.json");
            f << "{\n \"median_ms\": {\n";
            const char* order[] = {"R1", "R2", "R3", "C1", "C2", "C3", "QS", "MS", "PS"};
            for (int i = 0; i < 9; ++i)
                f << "  \"" << order[i] << "\": " << pyfloat(med[order[i]]) << (i < 8 ? ",\n" : "\n");
            f << " },\n \"macros\": {\n";
            for (size_t i = 0; i < macros.size(); ++i)
                f << "  \"" << macros[i].key << "\": " << macros[i].json << (i + 1 < macros.size() ? ",\n" : "\n");
            f << " }\n}\n";
        }
        for (auto& r : rows) std::puts(r.c_str());
        std::printf("{");
        const char* order[] = {"R1", "R2", "R3", "C1", "C2", "C3", "QS", "MS", "PS"};
        for (int i = 0; i < 9; ++i) std::printf("'%s': %.1f%s", order[i], med[order[i]], i < 8 ? ", " : "");
        std::printf("}\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
