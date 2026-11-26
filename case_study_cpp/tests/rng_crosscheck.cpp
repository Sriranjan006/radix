// Prints fingerprints of everything the benchmark takes from Python's RNG.
// tests/rng_crosscheck.py prints the same lines from code.py; they must match.
#include <cstdio>
#include "../include/inputs.hpp"
#include "../include/sorts.hpp"

static uint64_t fnv(const Vec& v) {                  // FNV-1a over 8-byte little-endian values
    uint64_t h = 1469598103934665603ULL;
    for (Val x : v) for (int b = 0; b < 8; ++b) { h ^= uint64_t((uint64_t(x) >> (8 * b)) & 0xff); h *= 1099511628211ULL; }
    return h;
}
int main() {
    auto d = pyrand::sha512("12345-500000-0-255-random");
    std::printf("sha512 ");
    for (int i = 0; i < 8; ++i) std::printf("%02x", d[size_t(i)]);
    std::printf("\n");
    const std::pair<int64_t, int64_t> R[] = {{0, 255}, {0, 100000}, {0, 1000000}, {100000, 1000000}};
    for (int64_t n : {1000, 10000, 500000})
        for (auto [lo, hi] : R)
            for (const auto& p : PATTERNS()) {
                auto rng = config_rng(n, lo, hi, p);
                Vec v = make_input(n, lo, hi, p, rng);
                std::printf("input %lld %lld %lld %s %llu %lld %lld\n", (long long)n, (long long)lo, (long long)hi,
                            p.c_str(), (unsigned long long)fnv(v), (long long)v.front(), (long long)v.back());
            }
    pyrand::Random o(ORDER_SEED);
    auto algos = make_algorithms();
    for (int k = 0; k < 5; ++k) {
        auto a = algos; o.shuffle(a);
        std::printf("order");
        for (auto& x : a) std::printf(" %s", x.short_name);
        std::printf("\n");
    }
    pyrand::Random q(QUICKSORT_SEED);
    std::printf("pivots");
    for (int i = 0; i < 12; ++i) std::printf(" %lld", (long long)q.randint(0, 99999 + i));
    std::printf("\n");
    pyrand::Random t(999);
    long long len = t.randint(0, 500);               // sequenced explicitly (argument order is unspecified in C++)
    long long first = t.randint(0, 1000000);
    std::printf("testcase %lld %lld\n", len, first);
}
