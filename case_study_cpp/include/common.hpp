// common.hpp - small helpers shared by the three programs.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Val = int64_t;            // one key (the Python benchmark uses non-negative ints)
using Vec = std::vector<Val>;   // the Python `list`

// printf-style formatting into a std::string.
template <class... A>
inline std::string fmt(const char* f, A... a) {
    int n = std::snprintf(nullptr, 0, f, a...);
    std::string s(size_t(n) + 1, '\0');
    std::snprintf(s.data(), s.size(), f, a...);
    s.resize(size_t(n));
    return s;
}

// Shortest round-trip text of a double, in the style of Python's repr(float)
// (so CSV/JSON cells look the same as the ones written by the Python scripts).
inline std::string pyfloat(double v) {
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof buf, v);
    std::string s(buf, r.ptr);
    if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
    return s;
}

// statistics.median
inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n == 0) throw std::runtime_error("median of empty data");
    return (n % 2) ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// int.bit_length() for a non-negative value
inline int bit_length(Val v) { return v == 0 ? 0 : 64 - __builtin_clzll(static_cast<unsigned long long>(v)); }

// Reads one integer per line (the Linux file-size list).
inline Vec read_ints(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Vec v; long long x;
    while (in >> x) v.push_back(x);
    return v;
}

// Tiny command-line helper: value of "--name value", or def.
inline std::string arg_value(int argc, char** argv, const std::string& name, const std::string& def) {
    for (int i = 1; i + 1 < argc; ++i) if (name == argv[i]) return argv[i + 1];
    return def;
}
inline bool has_flag(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i) if (name == argv[i]) return true;
    return false;
}
