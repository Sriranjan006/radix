/*
C++ port of code.py (same benchmark, same algorithms, same steps).

R1/R2/R3 = Conventional LSD Radix Sort (1/2/3-bit digits)
C1/C2/C3 = Bit-Length-Compartment Radix Sort (1/2/3-bit digits)
QS       = Iterative three-way Quick Sort
MS       = Bottom-up Merge Sort
std::sort = C++ built-in sort (in place of Python sorted())

Same as the Python version
--------------------------
- Same algorithms, line by line, except the Compartment Radix Sort
  grouping (see below).
- Same random number generator as Python (Mersenne Twister with Python's
  exact seeding, randint and shuffle). So the generated input arrays,
  the Quick Sort pivot choices and the shuffled algorithm order are
  exactly the same numbers as in code.py.
- Same configs, same modes (sorting_only / end_to_end), same command-line
  options, same three CSV files with the same columns.

Compartment Radix Sort in this version
--------------------------------------
1. Count first, then place: one pass counts how many numbers have each
   bit length (65 counters, zeros = bit length 0); every number is then
   put straight into its group inside one temporary array.
2. Each group is sorted in place, using that one shared temporary array
   (passes go back and forth between the temporary array and the input).
3. No merging step: groups are already in order (zeros, 1-bit, 2-bit,
   ...), so each sorted group is copied back once to its final place.
The sorting passes inside each group are unchanged (leading 1 bit is
skipped, same digit widths). Workspace is now one extra array of n
numbers, the same as the conventional Radix Sort.

Fairness rules (all nine algorithms)
-------------------------------------
- Radix and Compartment use the SAME counting_pass() function for every
  digit pass, so their sorting loops are identical code.
- Radix, Compartment and Merge Sort each use one extra array of n numbers.
- Every algorithm sorts the same input copy in place; the copy is made
  outside the timer (sorting_only) or inside it for all (end_to_end).
- Input validation is done once, outside every timer.
- Same warm-up for all; algorithm order is shuffled every repetition;
  the median of the repeats is reported.

Differences that cannot be avoided
----------------------------------
- Python sorted() -> std::sort, sorting the input in place like all the
  other algorithms (no extra copy inside the timer). Column name is
  "std::sort".
- tracemalloc -> a counting operator new/delete. It counts heap bytes
  allocated during the memory run (input copy + algorithm workspace),
  the same thing tracemalloc counts, but C++ stores 8 bytes per number.
- C++ has no garbage collector, so there is nothing to disable.
- Numbers are 64-bit integers (Python ints have no limit).

Build
-----
g++ -O2 -std=c++17 -o code code.cpp
(Windows MSVC: cl /O2 /std:c++17 /EHsc code.cpp)

Run
---
./code --quick
./code
./code --mode end_to_end
./code --sizes 10000 --repeats 20 --memory-repeats 5
*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

using Vec = std::vector<int64_t>;
namespace fs = std::filesystem;


// ============================================================
// 0. MEMORY TRACKING (replacement for tracemalloc)
// ============================================================

namespace memtrack {
    static bool active = false;
    static uint64_t generation = 0;
    static long long current_bytes = 0;
    static long long peak_bytes = 0;

    void start() {
        ++generation;
        current_bytes = 0;
        peak_bytes = 0;
        active = true;
    }

    void stop() { active = false; }
}

struct alignas(16) AllocHeader {
    size_t size;
    uint64_t gen;
};

static void* tracked_alloc(size_t n) {
    void* raw = std::malloc(n + sizeof(AllocHeader));
    if (!raw) throw std::bad_alloc();
    AllocHeader* h = static_cast<AllocHeader*>(raw);
    h->size = n;
    if (memtrack::active) {
        h->gen = memtrack::generation;
        memtrack::current_bytes += (long long)n;
        if (memtrack::current_bytes > memtrack::peak_bytes)
            memtrack::peak_bytes = memtrack::current_bytes;
    } else {
        h->gen = 0;
    }
    return h + 1;
}

static void tracked_free(void* p) noexcept {
    if (!p) return;
    AllocHeader* h = static_cast<AllocHeader*>(p) - 1;
    // Like tracemalloc: only blocks allocated during the current
    // tracing session are subtracted.
    if (memtrack::active && h->gen != 0 && h->gen == memtrack::generation)
        memtrack::current_bytes -= (long long)h->size;
    std::free(h);
}

void* operator new(size_t n) { return tracked_alloc(n); }
void* operator new[](size_t n) { return tracked_alloc(n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try { return tracked_alloc(n); } catch (...) { return nullptr; }
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    try { return tracked_alloc(n); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept { tracked_free(p); }
void operator delete[](void* p) noexcept { tracked_free(p); }
void operator delete(void* p, size_t) noexcept { tracked_free(p); }
void operator delete[](void* p, size_t) noexcept { tracked_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { tracked_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { tracked_free(p); }


// ============================================================
// 0b. PYTHON-COMPATIBLE RANDOM GENERATOR
//     (same numbers as Python's random.Random)
// ============================================================

static std::vector<uint8_t> sha512(const std::vector<uint8_t>& msg) {
    static const uint64_t K[80] = {
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
    };
    uint64_t H[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    auto rotr = [](uint64_t x, int n) { return (x >> n) | (x << (64 - n)); };

    std::vector<uint8_t> data(msg);
    uint64_t bit_len = (uint64_t)msg.size() * 8;
    data.push_back(0x80);
    while (data.size() % 128 != 112) data.push_back(0);
    for (int i = 0; i < 8; ++i) data.push_back(0);
    for (int i = 7; i >= 0; --i) data.push_back((uint8_t)(bit_len >> (8 * i)));

    for (size_t block = 0; block < data.size(); block += 128) {
        uint64_t w[80];
        for (int t = 0; t < 16; ++t) {
            uint64_t v = 0;
            for (int b = 0; b < 8; ++b) v = (v << 8) | data[block + t * 8 + b];
            w[t] = v;
        }
        for (int t = 16; t < 80; ++t) {
            uint64_t s0 = rotr(w[t - 15], 1) ^ rotr(w[t - 15], 8) ^ (w[t - 15] >> 7);
            uint64_t s1 = rotr(w[t - 2], 19) ^ rotr(w[t - 2], 61) ^ (w[t - 2] >> 6);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint64_t a = H[0], b = H[1], c = H[2], d = H[3];
        uint64_t e = H[4], f = H[5], g = H[6], h = H[7];
        for (int t = 0; t < 80; ++t) {
            uint64_t S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
            uint64_t ch = (e & f) ^ (~e & g);
            uint64_t t1 = h + S1 + ch + K[t] + w[t];
            uint64_t S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
            uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint64_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }

    std::vector<uint8_t> out;
    for (int i = 0; i < 8; ++i)
        for (int b = 7; b >= 0; --b) out.push_back((uint8_t)(H[i] >> (8 * b)));
    return out;
}

static int bit_length_u64(uint64_t v) {
    int n = 0;
    while (v) { ++n; v >>= 1; }
    return n;
}

class PyRandom {

    static const int N = 624;
    static const int M = 397;
    uint32_t mt[N];
    int index = N + 1;

    void init_genrand(uint32_t s) {
        mt[0] = s;
        for (int i = 1; i < N; ++i)
            mt[i] = 1812433253U * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
        index = N;
    }

    void init_by_array(const std::vector<uint32_t>& key) {
        init_genrand(19650218U);
        size_t i = 1, j = 0;
        size_t key_length = key.size();
        size_t k = (N > key_length ? N : key_length);
        for (; k; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525U))
                    + key[j] + (uint32_t)j;
            ++i; ++j;
            if (i >= (size_t)N) { mt[0] = mt[N - 1]; i = 1; }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941U))
                    - (uint32_t)i;
            ++i;
            if (i >= (size_t)N) { mt[0] = mt[N - 1]; i = 1; }
        }
        mt[0] = 0x80000000U;
    }

public:

    // random.Random(int)
    explicit PyRandom(uint64_t seed) {
        std::vector<uint32_t> key;
        if (seed == 0) key.push_back(0);
        while (seed) { key.push_back((uint32_t)(seed & 0xffffffffU)); seed >>= 32; }
        init_by_array(key);
    }

    // random.Random(str)  (Python seed version 2)
    explicit PyRandom(const std::string& seed) {
        std::vector<uint8_t> bytes(seed.begin(), seed.end());
        std::vector<uint8_t> digest = sha512(bytes);
        bytes.insert(bytes.end(), digest.begin(), digest.end());
        // int.from_bytes(bytes, "big"), split into 32-bit words,
        // least significant word first.
        size_t start = 0;
        while (start < bytes.size() && bytes[start] == 0) ++start;
        std::vector<uint32_t> key;
        long long pos = (long long)bytes.size();
        while (pos > (long long)start) {
            uint32_t word = 0;
            long long from = std::max<long long>((long long)start, pos - 4);
            for (long long p = from; p < pos; ++p) word = (word << 8) | bytes[p];
            key.push_back(word);
            pos = from;
        }
        if (key.empty()) key.push_back(0);
        init_by_array(key);
    }

    uint32_t genrand_uint32() {
        static const uint32_t mag01[2] = {0x0U, 0x9908b0dfU};
        uint32_t y;
        if (index >= N) {
            int kk;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt[kk] & 0x80000000U) | (mt[kk + 1] & 0x7fffffffU);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt[kk] & 0x80000000U) | (mt[kk + 1] & 0x7fffffffU);
                mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            y = (mt[N - 1] & 0x80000000U) | (mt[0] & 0x7fffffffU);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            index = 0;
        }
        y = mt[index++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }

    // random.getrandbits(k), k <= 64
    uint64_t getrandbits(int k) {
        if (k <= 0) return 0;
        if (k <= 32) return genrand_uint32() >> (32 - k);
        uint64_t low = genrand_uint32();
        uint64_t high = genrand_uint32() >> (64 - k);
        return low | (high << 32);
    }

    // random._randbelow(n)
    uint64_t randbelow(uint64_t n) {
        int k = bit_length_u64(n);
        uint64_t r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }

    // random.randint(a, b)
    int64_t randint(int64_t a, int64_t b) {
        return a + (int64_t)randbelow((uint64_t)(b - a + 1));
    }

    // random.shuffle(x)
    template <class T>
    void shuffle(std::vector<T>& x) {
        for (size_t i = x.size(); i-- > 1;) {
            size_t j = (size_t)randbelow((uint64_t)(i + 1));
            std::swap(x[i], x[j]);
        }
    }
};


// ============================================================
// 1. EXPERIMENT CONFIGURATION
// ============================================================

static const std::vector<long long> ARRAY_SIZES = {
    10000,
    50000,
    100000,
    500000
};

static const std::vector<std::pair<long long, long long>> VALUE_RANGES = {
    {0, 255},
    {0, 100000},
    {0, 1000000},
    {100000, 1000000}
};

static const std::vector<std::string> PATTERNS = {
    "random",
    "sorted",
    "reverse",
    "duplicates",
    "skewed",
    "narrow_range"
};

static const int DEFAULT_REPEATS = 20;
static const int DEFAULT_MEMORY_REPEATS = 5;

static const uint64_t RANDOM_SEED = 12345;
static const uint64_t ORDER_SEED = 12346;
static const uint64_t QUICKSORT_SEED = 2027;


// ============================================================
// 2. CONVENTIONAL LSD RADIX SORT
// ============================================================

// Same as Python's int.bit_length() for positive numbers.
static inline int bit_length(int64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return v == 0 ? 0 : 64 - __builtin_clzll((unsigned long long)v);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx;
    if (!_BitScanReverse64(&idx, (unsigned long long)v)) return 0;
    return (int)idx + 1;
#else
    return bit_length_u64((uint64_t)v);
#endif
}

// Shared validation for both radix variants (not timed).
void check_input(const Vec& values, int digit_bits) {

    if (digit_bits <= 0)
        throw std::invalid_argument("digit_bits must be positive");

    if (!values.empty() && *std::min_element(values.begin(), values.end()) < 0)
        throw std::invalid_argument("Only non-negative integers are supported");
}

Vec& radix_sort_core(Vec& values, int digit_bits);

// Public version: validates, then sorts in place.
Vec& radix_sort(Vec& values, int digit_bits) {

    check_input(values, digit_bits);

    return radix_sort_core(values, digit_bits);
}

// ONE stable counting-sort pass on one digit.
// Shared by BOTH Radix Sort and Compartment Radix Sort, so their
// inner loops are exactly the same code (fair comparison).
// Sorts src[0..len) by the digit (value >> shift) & (2^width - 1)
// and writes the result to dst[0..len).
static void counting_pass(const int64_t* src, int64_t* dst, size_t len,
                          int shift, int width) {

    int64_t base = (int64_t)1 << width;
    int64_t mask = base - 1;

    Vec counts(base, 0);

    // Count digit occurrences.
    for (size_t k = 0; k < len; ++k)
        counts[(src[k] >> shift) & mask] += 1;

    // Convert counts into starting positions.
    int64_t total = 0;

    for (int64_t digit = 0; digit < base; ++digit) {

        int64_t count = counts[digit];
        counts[digit] = total;
        total += count;
    }

    // Stable distribution.
    for (size_t k = 0; k < len; ++k) {

        int64_t value = src[k];
        int64_t digit = (value >> shift) & mask;

        dst[counts[digit]] = value;
        counts[digit] += 1;
    }
}

// Timed version: assumes validated input.
Vec& radix_sort_core(Vec& values, int digit_bits) {

    size_t n = values.size();

    if (n == 0)
        return values;

    int64_t maximum = *std::max_element(values.begin(), values.end());

    if (maximum == 0)
        return values;

    // One temporary array of n numbers.
    Vec temp(n, 0);

    // Passes go back and forth between the input and the temporary array.
    int64_t* src = values.data();
    int64_t* dst = temp.data();

    int shift = 0;

    while (shift < 64 && (maximum >> shift) > 0) {

        counting_pass(src, dst, n, shift, digit_bits);

        std::swap(src, dst);

        shift += digit_bits;
    }

    // Ensure the final sorted result is in the original list.
    if (src != values.data())
        std::copy(src, src + n, values.data());

    return values;
}


// ============================================================
// 3. BIT-LENGTH-COMPARTMENT RADIX SORT
// ============================================================

void compartment_radix_sort_core(Vec& values, int digit_bits);

// Public version: validates, then sorts in place.
void compartment_radix_sort(Vec& values, int digit_bits) {

    check_input(values, digit_bits);

    compartment_radix_sort_core(values, digit_bits);
}

// Timed version: assumes validated input.
//
// Step 1: count first, then place (group by bit length).
// Step 2: sort each group in place, inside one shared temporary array.
// Step 3: no merging; each sorted group is already in its final place.
//
// Workspace: one temporary array of n numbers plus small count arrays,
// the same as the conventional LSD Radix Sort above.
void compartment_radix_sort_core(Vec& values, int digit_bits) {

    size_t n = values.size();

    if (n <= 1)
        return;

    // --------------------------------------------------------
    // Step 1: count first, then place.
    // --------------------------------------------------------

    // group_counts[b] = how many numbers have bit length b.
    // b = 0 is the zeros group; b goes up to 64.
    Vec group_counts(65, 0);

    for (int64_t value : values)
        group_counts[bit_length(value)] += 1;

    // group_start[b] = where group b starts; group_start[65] = n.
    Vec group_start(66, 0);

    int64_t total = 0;

    for (int b = 0; b <= 64; ++b) {

        group_start[b] = total;
        total += group_counts[b];
    }

    group_start[65] = total;

    // The one shared temporary array.
    Vec grouped(n, 0);

    // Next free position in each group.
    Vec next_pos(group_start.begin(), group_start.begin() + 65);

    // Put every number straight into its group (stable).
    for (int64_t value : values) {

        int b = bit_length(value);

        grouped[next_pos[b]] = value;
        next_pos[b] += 1;
    }

    // --------------------------------------------------------
    // Step 2: sort each group in place.
    // Each group is a section [start, end). Passes ping-pong
    // between the section in "grouped" and the same section
    // in "values" (which is free to use as scratch now).
    // --------------------------------------------------------

    for (int bits = 0; bits <= 64; ++bits) {

        size_t start = (size_t)group_start[bits];
        size_t len = (size_t)(group_start[bits + 1] - group_start[bits]);

        if (len == 0)
            continue;

        int64_t* final_place = values.data() + start;
        int64_t* src = grouped.data() + start;
        int64_t* dst = final_place;

        bool all_same = true;
        for (size_t k = 1; k < len; ++k)
            if (src[k] != src[0]) { all_same = false; break; }

        // Zeros, single numbers and all-equal groups are
        // already sorted: just move them to their final place.
        if (bits == 0 || len <= 1 || all_same) {

            std::copy(src, src + len, final_place);
            continue;
        }

        // The leading 1 bit is shared by all numbers
        // in this compartment, so it is not processed.
        for (int shift = 0; shift < bits - 1; shift += digit_bits) {

            int width = std::min(digit_bits, bits - 1 - shift);

            counting_pass(src, dst, len, shift, width);

            std::swap(src, dst);
        }

        // --------------------------------------------------------
        // Step 3: no merging. If the sorted group ended up in the
        // temporary array, copy it back once to its final place.
        // --------------------------------------------------------

        if (src != final_place)
            std::copy(src, src + len, final_place);
    }
}


// ============================================================
// 4. ITERATIVE THREE-WAY QUICK SORT
// ============================================================

void quick_sort(Vec& values) {

    // Operates directly on the supplied list.
    Vec& arr = values;

    if (arr.size() <= 1)
        return;

    // Seeded, so every run makes the same pivot choices.
    PyRandom pick_rng(QUICKSORT_SEED);
    auto pick = [&](int64_t a, int64_t b) { return pick_rng.randint(a, b); };

    std::vector<std::pair<int64_t, int64_t>> stack;
    stack.push_back({0, (int64_t)arr.size() - 1});

    while (!stack.empty()) {

        int64_t low = stack.back().first;
        int64_t high = stack.back().second;
        stack.pop_back();

        if (low >= high)
            continue;

        // Median of three random positions. Median of
        // low/mid/high degenerates here: three-way
        // partitioning rotates sorted runs, so the next
        // low/mid/high sample is close to the minimum.
        int64_t a = arr[pick(low, high)];
        int64_t b = arr[pick(low, high)];
        int64_t c = arr[pick(low, high)];

        if (a > b)
            std::swap(a, b);

        if (b > c)
            b = c;

        int64_t pivot = a > b ? a : b;

        int64_t lt = low, i = low;
        int64_t gt = high;

        // Three-way partitioning.
        while (i <= gt) {

            if (arr[i] < pivot) {

                std::swap(arr[lt], arr[i]);

                lt += 1;
                i += 1;

            } else if (arr[i] > pivot) {

                std::swap(arr[i], arr[gt]);

                gt -= 1;

            } else {

                i += 1;
            }
        }

        int64_t left_size = lt - low;
        int64_t right_size = high - gt;

        // Push the larger partition first,
        // so the smaller partition is processed next.
        if (left_size < right_size) {

            if (gt + 1 < high)
                stack.push_back({gt + 1, high});

            if (low < lt - 1)
                stack.push_back({low, lt - 1});

        } else {

            if (low < lt - 1)
                stack.push_back({low, lt - 1});

            if (gt + 1 < high)
                stack.push_back({gt + 1, high});
        }
    }
}


// ============================================================
// 5. ITERATIVE BOTTOM-UP MERGE SORT
// ============================================================

void merge_sort(Vec& values) {

    int64_t n = (int64_t)values.size();

    if (n <= 1)
        return;

    // Use the supplied list as the initial source.
    Vec* source = &values;

    Vec target_buf(n, 0);
    Vec* target = &target_buf;

    int64_t width = 1;

    while (width < n) {

        Vec& src = *source;
        Vec& dst = *target;

        for (int64_t left = 0; left < n; left += 2 * width) {

            int64_t mid = std::min(left + width, n);
            int64_t right = std::min(left + 2 * width, n);

            int64_t i = left;
            int64_t j = mid;
            int64_t k = left;

            // Merge two sorted sections.
            while (i < mid && j < right) {

                if (src[i] <= src[j]) {

                    dst[k] = src[i];
                    i += 1;

                } else {

                    dst[k] = src[j];
                    j += 1;
                }

                k += 1;
            }

            // Copy remaining left elements.
            while (i < mid) {

                dst[k] = src[i];

                i += 1;
                k += 1;
            }

            // Copy remaining right elements.
            while (j < right) {

                dst[k] = src[j];

                j += 1;
                k += 1;
            }
        }

        std::swap(source, target);

        width *= 2;
    }

    // Ensure the final output is in the original list.
    if (source != &values)
        std::copy(source->begin(), source->end(), values.begin());
}


// ============================================================
// 6. C++ BUILT-IN SORTING
// ============================================================

// std::sort sorts the input in place, like every other algorithm here,
// so no algorithm pays for an extra copy inside the timer.


// ============================================================
// 7. ALGORITHM WRAPPERS
// ============================================================

// Every wrapper gets the input list and a "result" slot.
// All nine algorithms sort "values" in place and ignore "result".

void radix_1bit(Vec& v, Vec&) { radix_sort_core(v, 1); }
void radix_2bit(Vec& v, Vec&) { radix_sort_core(v, 2); }
void radix_3bit(Vec& v, Vec&) { radix_sort_core(v, 3); }

void compartment_1bit(Vec& v, Vec&) { compartment_radix_sort_core(v, 1); }
void compartment_2bit(Vec& v, Vec&) { compartment_radix_sort_core(v, 2); }
void compartment_3bit(Vec& v, Vec&) { compartment_radix_sort_core(v, 3); }

void quick_sort_w(Vec& v, Vec&) { quick_sort(v); }
void merge_sort_w(Vec& v, Vec&) { merge_sort(v); }

void builtin_sort_w(Vec& v, Vec&) { std::sort(v.begin(), v.end()); }


// ============================================================
// 8. ALGORITHM REGISTRY
// ============================================================

using SortFunc = void (*)(Vec&, Vec&);

struct Algorithm {
    std::string name;
    SortFunc func;
    bool mutates;
};

static const std::vector<Algorithm> ALGORITHMS = {

    {"Radix 1-bit", radix_1bit, true},
    {"Radix 2-bit", radix_2bit, true},
    {"Radix 3-bit", radix_3bit, true},

    {"Compartment 1-bit", compartment_1bit, true},
    {"Compartment 2-bit", compartment_2bit, true},
    {"Compartment 3-bit", compartment_3bit, true},

    {"Quick Sort", quick_sort_w, true},
    {"Merge Sort", merge_sort_w, true},

    {"std::sort", builtin_sort_w, true}
};


// ============================================================
// 9. INPUT GENERATION
// ============================================================

// Deterministic generator for one configuration.
PyRandom config_rng(long long size, long long low, long long high, const std::string& pattern) {

    return PyRandom(
        std::to_string(RANDOM_SEED) + "-" + std::to_string(size) + "-" +
        std::to_string(low) + "-" + std::to_string(high) + "-" + pattern
    );
}

Vec make_input(long long size, int64_t low, int64_t high, const std::string& pattern, PyRandom& rng) {

    if (size < 0)
        throw std::invalid_argument("size must be non-negative");

    if (low < 0 || high < low)
        throw std::invalid_argument("Value bounds must satisfy 0 <= low <= high");

    if (std::find(PATTERNS.begin(), PATTERNS.end(), pattern) == PATTERNS.end())
        throw std::invalid_argument("Unknown pattern: " + pattern);

    // Duplicate-heavy input.
    if (pattern == "duplicates") {

        int64_t upper = std::min(high, low + 10);

        Vec values;
        for (long long i = 0; i < size; ++i)
            values.push_back(rng.randint(low, upper));
        return values;
    }

    // Narrow-range input.
    if (pattern == "narrow_range") {

        int64_t upper = std::min(high, low + std::max<int64_t>(10, (high - low) / 100));

        Vec values;
        for (long long i = 0; i < size; ++i)
            values.push_back(rng.randint(low, upper));
        return values;
    }

    // Skewed input.
    if (pattern == "skewed") {

        long long clustered_count = (long long)(size * 0.95);

        int64_t cluster_high = std::min(high, low + std::max<int64_t>(10, (high - low) / 20));

        Vec values;
        for (long long i = 0; i < clustered_count; ++i)
            values.push_back(rng.randint(low, cluster_high));

        for (long long i = 0; i < size - clustered_count; ++i)
            values.push_back(rng.randint(low, high));

        rng.shuffle(values);

        return values;
    }

    // Random input.
    Vec values;
    for (long long i = 0; i < size; ++i)
        values.push_back(rng.randint(low, high));

    if (pattern == "random")
        return values;

    if (pattern == "sorted") {
        std::sort(values.begin(), values.end());
        return values;
    }

    if (pattern == "reverse") {
        std::sort(values.begin(), values.end(), std::greater<int64_t>());
        return values;
    }

    throw std::invalid_argument("Unknown pattern: " + pattern);
}


// ============================================================
// 10. CORRECTNESS TESTING
// ============================================================

static Vec sorted_copy(const Vec& v) {
    Vec s(v);
    std::sort(s.begin(), s.end());
    return s;
}

void verify_algorithms() {

    std::vector<Vec> cases = {

        {},
        {0},
        {5},
        {0, 0, 0},
        {1, 1, 1},

        {3, 2, 1, 0},

        {255, 256, 257, 1023, 1024},

        {8, 4, 2, 1, 16, 32, 0},

        {(int64_t(1) << 31) - 1, 0, int64_t(1) << 31, 1, int64_t(1) << 16}
    };

    PyRandom rng(999);

    // Generate additional random test cases.
    for (int t = 0; t < 200; ++t) {

        int64_t len = rng.randint(0, 500);
        Vec c;
        for (int64_t i = 0; i < len; ++i)
            c.push_back(rng.randint(0, 1000000));
        cases.push_back(c);
    }

    for (size_t case_no = 1; case_no <= cases.size(); ++case_no) {

        const Vec& original = cases[case_no - 1];
        Vec expected = sorted_copy(original);

        for (const Algorithm& alg : ALGORITHMS) {

            Vec values = original;
            Vec result;

            alg.func(values, result);

            const Vec& out = alg.mutates ? values : result;

            if (out != expected)
                throw std::runtime_error(
                    alg.name + " failed case " + std::to_string(case_no));

            if (alg.mutates && values != expected)
                throw std::runtime_error(
                    alg.name + " did not sort its input in place");
        }
    }

    // Negative-value tests for radix algorithms.
    for (int which = 0; which < 2; ++which) {

        for (int digit_bits = 1; digit_bits <= 3; ++digit_bits) {

            for (Vec bad : {Vec{-1, 0, 1}, Vec{-5}}) {

                bool raised = false;

                try {
                    if (which == 0) radix_sort(bad, digit_bits);
                    else compartment_radix_sort(bad, digit_bits);
                } catch (const std::invalid_argument&) {
                    raised = true;
                }

                if (!raised)
                    throw std::runtime_error(
                        std::string(which == 0 ? "radix_sort" : "compartment_radix_sort")
                        + " must reject negative values");
            }
        }
    }

    std::cout << "Correctness tests passed for all nine algorithms." << std::endl;
}

// Check in-place behavior and invalid arguments.
void verify_edge_cases() {

    for (int digit_bits = 1; digit_bits <= 3; ++digit_bits) {

        for (int which = 0; which < 2; ++which) {

            const char* fname = which == 0 ? "radix_sort" : "compartment_radix_sort";

            for (const Vec& original : {Vec{}, Vec{0}, Vec{7}, Vec{0, 0, 0}, Vec{9, 1, 9, 0, 1}}) {

                Vec values = original;

                if (which == 1) {

                    // compartment_radix_sort returns nothing (void),
                    // like Python's None.
                    compartment_radix_sort(values, digit_bits);

                    if (values != sorted_copy(original))
                        throw std::runtime_error(std::string(fname) + " edge case failed");

                } else {

                    Vec& result = radix_sort(values, digit_bits);

                    if (&result != &values || values != sorted_copy(original))
                        throw std::runtime_error(std::string(fname) + " edge case failed");
                }
            }

            // Invalid digit-width test.
            bool raised = false;
            Vec one = {1};

            try {
                if (which == 0) radix_sort(one, 0);
                else compartment_radix_sort(one, 0);
            } catch (const std::invalid_argument&) {
                raised = true;
            }

            if (!raised)
                throw std::runtime_error(std::string(fname) + " must reject digit_bits <= 0");
        }
    }

    std::cout << "Edge-case and mutability checks passed." << std::endl;
}


// ============================================================
// CSV helpers (Python csv / float repr compatible)
// ============================================================

// Same text as Python's repr(float).
std::string py_float(double x) {

    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    if (x == 0) return std::signbit(x) ? "-0.0" : "0.0";

    char buf[64];
    for (int prec = 1; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*e", prec - 1, x);
        if (std::strtod(buf, nullptr) == x) break;
    }

    std::string s(buf);
    bool neg = false;
    if (s[0] == '-') { neg = true; s.erase(0, 1); }

    size_t epos = s.find('e');
    std::string mant = s.substr(0, epos);
    int exp10 = std::atoi(s.c_str() + epos + 1);

    std::string digits;
    for (char ch : mant) if (ch >= '0' && ch <= '9') digits += ch;
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();

    std::string out;
    int decpt = exp10 + 1;

    if (exp10 < -4 || exp10 >= 16) {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += eb;
    } else if (decpt <= 0) {
        out = "0." + std::string(-decpt, '0') + digits;
    } else if (decpt >= (int)digits.size()) {
        out = digits + std::string(decpt - digits.size(), '0') + ".0";
    } else {
        out = digits.substr(0, decpt) + "." + digits.substr(decpt);
    }

    return neg ? "-" + out : out;
}

// One CSV row = list of (column name, text value), in column order.
using Row = std::vector<std::pair<std::string, std::string>>;

void write_csv(const fs::path& path, const std::vector<Row>& rows) {

    if (rows.empty())
        return;

    // Binary mode + "\r\n", same as Python's csv module.
    std::ofstream f(path, std::ios::binary | std::ios::trunc);

    for (size_t c = 0; c < rows[0].size(); ++c)
        f << (c ? "," : "") << rows[0][c].first;
    f << "\r\n";

    for (const Row& row : rows) {
        for (size_t c = 0; c < row.size(); ++c)
            f << (c ? "," : "") << row[c].second;
        f << "\r\n";
    }
}


// ============================================================
// 11. TIMING BENCHMARK
// ============================================================

struct TimingRow {
    int repetition;
    std::string algorithm;
    double time_ms;
    std::string timing_mode;
};

std::vector<TimingRow> benchmark_timings(
    const Vec& original,
    const Vec& expected,
    int repeats,
    const std::string& mode,
    PyRandom& order_rng
) {

    std::vector<TimingRow> rows;

    // --------------------------------------------------------
    // Warm-up runs
    // --------------------------------------------------------

    std::vector<Algorithm> warmup_order = ALGORITHMS;

    order_rng.shuffle(warmup_order);

    for (const Algorithm& alg : warmup_order) {

        Vec values = original;
        Vec result;

        alg.func(values, result);

        const Vec& out = alg.mutates ? values : result;

        if (out != expected)
            throw std::runtime_error(alg.name + " failed during warm-up");
    }

    // --------------------------------------------------------
    // Actual timing runs
    // --------------------------------------------------------

    Vec values, result;

    // (C++ has no garbage collector, so nothing to disable.)

    for (int repetition = 1; repetition <= repeats; ++repetition) {

        std::vector<Algorithm> order = ALGORITHMS;

        order_rng.shuffle(order);

        for (const Algorithm& alg : order) {

            // Free the previous call's list here, outside the timer.
            values = Vec();
            result = Vec();

            std::chrono::steady_clock::time_point start, stop;

            if (mode == "sorting_only") {

                // Input copying is outside the timed interval.
                values = original;

                start = std::chrono::steady_clock::now();

                alg.func(values, result);

                stop = std::chrono::steady_clock::now();

            } else {

                // Input copying and sorting are both timed.
                start = std::chrono::steady_clock::now();

                values = original;

                alg.func(values, result);

                stop = std::chrono::steady_clock::now();
            }

            long long elapsed_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();

            const Vec& out = alg.mutates ? values : result;

            // Verify every measured result.
            if (out != expected)
                throw std::runtime_error(alg.name + " returned an incorrect result");

            rows.push_back({repetition, alg.name, (double)elapsed_ns / 1000000.0, mode});
        }
    }

    return rows;
}


// ============================================================
// 12. MEMORY BENCHMARK
// ============================================================

struct MemoryRow {
    int memory_repetition;
    std::string algorithm;
    long long current_bytes;
    long long peak_bytes;
    double peak_MB;
};

std::vector<MemoryRow> benchmark_memory(
    const Vec& original,
    const Vec& expected,
    int memory_repeats
) {

    std::vector<MemoryRow> rows;

    for (const Algorithm& alg : ALGORITHMS) {

        for (int repetition = 1; repetition <= memory_repeats; ++repetition) {

            Vec values, result;

            memtrack::stop();

            memtrack::start();

            long long current_bytes, peak_bytes;

            // The same caller-side copy is traced
            // for every algorithm.
            values = original;

            alg.func(values, result);

            current_bytes = memtrack::current_bytes;
            peak_bytes = memtrack::peak_bytes;

            memtrack::stop();

            const Vec& out = alg.mutates ? values : result;

            if (out != expected)
                throw std::runtime_error(alg.name + " failed during memory measurement");

            rows.push_back({
                repetition,
                alg.name,
                current_bytes,
                peak_bytes,
                (double)peak_bytes / (1024.0 * 1024.0)
            });
        }
    }

    return rows;
}


// ============================================================
// 13. SUMMARY CALCULATIONS
// ============================================================

// statistics.median
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

struct Config {
    long long size;
    long long low;
    long long high;
    std::string pattern;
};

struct Summary {
    Row row;
    std::map<std::string, double> num;
};

Summary summarize(
    const Config& config,
    const std::vector<TimingRow>& timing_rows,
    const std::vector<MemoryRow>& memory_rows
) {

    std::map<std::string, std::vector<double>> time_groups;
    for (const TimingRow& r : timing_rows)
        time_groups[r.algorithm].push_back(r.time_ms);

    // The paper reports the maximum over repetitions.
    std::map<std::string, double> memory;
    for (const MemoryRow& r : memory_rows) {
        auto it = memory.find(r.algorithm);
        if (it == memory.end() || r.peak_MB > it->second)
            memory[r.algorithm] = r.peak_MB;
    }

    std::map<std::string, double> times;
    for (auto& g : time_groups)
        times[g.first] = median(g.second);

    Summary s;

    s.row.push_back({"size", std::to_string(config.size)});
    s.row.push_back({"low", std::to_string(config.low)});
    s.row.push_back({"high", std::to_string(config.high)});
    s.row.push_back({"pattern", config.pattern});

    // Add timing and memory results.
    for (const Algorithm& alg : ALGORITHMS) {

        s.num[alg.name + " median_ms"] = times[alg.name];
        s.num[alg.name + " peak_MB"] = memory[alg.name];

        s.row.push_back({alg.name + " median_ms", py_float(times[alg.name])});
        s.row.push_back({alg.name + " peak_MB", py_float(memory[alg.name])});
    }

    // Equal-digit-width speedup comparisons.
    // Speedup > 1 means Compartment Sort is faster.
    for (int digit = 1; digit <= 3; ++digit) {

        std::string r_name = "Radix " + std::to_string(digit) + "-bit";
        std::string c_name = "Compartment " + std::to_string(digit) + "-bit";
        std::string key = std::to_string(digit) + "-bit speedup R/C";

        double speedup = times[r_name] / times[c_name];

        s.num[key] = speedup;
        s.row.push_back({key, py_float(speedup)});
    }

    return s;
}


// ============================================================
// 14. MAIN EXPERIMENT
// ============================================================

static void usage(const char* prog) {
    std::printf(
        "usage: %s [-h] [--quick] [--mode {sorting_only,end_to_end}]\n"
        "       [--sizes SIZES [SIZES ...]] [--repeats REPEATS]\n"
        "       [--memory-repeats MEMORY_REPEATS] [--output-dir OUTPUT_DIR]\n",
        prog);
}

static void arg_error(const char* prog, const std::string& msg) {
    usage(prog);
    std::fprintf(stderr, "%s: error: %s\n", prog, msg.c_str());
    std::exit(2);
}

static long long parse_int(const char* prog, const std::string& opt, const std::string& s) {
    try {
        size_t pos = 0;
        long long v = std::stoll(s, &pos);
        if (pos != s.size()) throw std::invalid_argument("x");
        return v;
    } catch (...) {
        arg_error(prog, "argument " + opt + ": invalid int value: '" + s + "'");
    }
    return 0;
}

int run(int argc, char** argv) {

    const char* prog = argv[0];

    bool quick = false;
    std::string mode = "sorting_only";
    std::vector<long long> arg_sizes;
    bool sizes_given = false;
    long long arg_repeats = DEFAULT_REPEATS;
    long long arg_memory_repeats = DEFAULT_MEMORY_REPEATS;
    fs::path arg_output_dir = "benchmark_results";

    for (int i = 1; i < argc; ++i) {

        std::string a = argv[i];

        auto need_value = [&](const std::string& opt) -> std::string {
            if (i + 1 >= argc) arg_error(prog, "argument " + opt + ": expected one argument");
            return argv[++i];
        };

        if (a == "-h" || a == "--help") {
            usage(prog);
            std::exit(0);
        } else if (a == "--quick") {
            quick = true;
        } else if (a == "--mode") {
            mode = need_value("--mode");
            if (mode != "sorting_only" && mode != "end_to_end")
                arg_error(prog, "argument --mode: invalid choice: '" + mode +
                                "' (choose from 'sorting_only', 'end_to_end')");
        } else if (a == "--sizes") {
            sizes_given = true;
            arg_sizes.clear();
            while (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0)
                arg_sizes.push_back(parse_int(prog, "--sizes", argv[++i]));
            if (arg_sizes.empty())
                arg_error(prog, "argument --sizes: expected at least one argument");
        } else if (a == "--repeats") {
            arg_repeats = parse_int(prog, "--repeats", need_value("--repeats"));
        } else if (a == "--memory-repeats") {
            arg_memory_repeats = parse_int(prog, "--memory-repeats", need_value("--memory-repeats"));
        } else if (a == "--output-dir") {
            arg_output_dir = need_value("--output-dir");
        } else {
            arg_error(prog, "unrecognized arguments: " + a);
        }
    }

    if (arg_repeats < 1)
        arg_error(prog, "--repeats must be >= 1");

    if (arg_memory_repeats < 1)
        arg_error(prog, "--memory-repeats must be >= 1");

    if (sizes_given)
        for (long long s : arg_sizes)
            if (s < 1) arg_error(prog, "All --sizes values must be >= 1");

    // --------------------------------------------------------
    // Run correctness tests first.
    // --------------------------------------------------------

    verify_algorithms();

    verify_edge_cases();

    // --------------------------------------------------------
    // Experiment configuration.
    // --------------------------------------------------------

    std::vector<long long> sizes;
    std::vector<std::pair<long long, long long>> ranges;
    std::vector<std::string> patterns;
    int repeats, memory_repeats;
    fs::path output_dir;

    if (quick) {

        sizes = {1000, 5000};

        ranges = {{0, 255}, {0, 1000000}};

        patterns = {"random", "duplicates", "skewed"};

        repeats = 3;

        memory_repeats = 1;

        output_dir = arg_output_dir / "quick_test";

    } else {

        sizes = sizes_given ? arg_sizes : ARRAY_SIZES;

        ranges = VALUE_RANGES;

        patterns = PATTERNS;

        repeats = (int)arg_repeats;

        memory_repeats = (int)arg_memory_repeats;

        output_dir = arg_output_dir;
    }

    fs::create_directories(output_dir);

    // --------------------------------------------------------
    // Reproducible random generators.
    // --------------------------------------------------------

    PyRandom order_rng(ORDER_SEED);

    std::vector<Row> timing_all;

    std::vector<Row> memory_all;

    std::vector<Row> summary_all;

    size_t total = sizes.size() * ranges.size() * patterns.size();

    size_t index = 0;

    // --------------------------------------------------------
    // Experiment information.
    // --------------------------------------------------------

    std::printf("\n====================================\n");
    std::printf("RADIX SORT BENCHMARK (C++)\n");
    std::printf("====================================\n");

    std::printf("\nMode: %s\n", mode.c_str());

    std::printf("Sizes: [");
    for (size_t i = 0; i < sizes.size(); ++i)
        std::printf("%s%lld", i ? ", " : "", sizes[i]);
    std::printf("]; timing repeats: %d; memory repeats: %d\n", repeats, memory_repeats);

    std::printf("Timing runs have memory tracking disabled.\n");
    std::printf("Memory runs are measured separately.\n");
    std::printf("Algorithm order is shuffled on every timing repetition.\n");
    std::printf("Input-copy policy: one caller-side copy per algorithm.\n");

    if (mode == "sorting_only")
        std::printf("Caller-side input copying is excluded from timing.\n");
    else
        std::printf("Caller-side input copying is included in timing.\n");

    std::printf("Input validation is outside the timer; C++ has no garbage collector.\n");
    std::fflush(stdout);

    // --------------------------------------------------------
    // Run all experiment configurations.
    // --------------------------------------------------------

    for (long long size : sizes) {

        for (auto& range : ranges) {

            long long low = range.first;
            long long high = range.second;

            for (const std::string& pattern : patterns) {

                index += 1;

                std::printf("\n[%zu/%zu] n=%lld, range=(%lld,%lld), pattern=%s\n",
                            index, total, size, low, high, pattern.c_str());
                std::fflush(stdout);

                // Each configuration has its own seed, so it can
                // be regenerated exactly regardless of what else was run.
                PyRandom rng = config_rng(size, low, high, pattern);
                Vec original = make_input(size, low, high, pattern, rng);

                // Validate once, outside every timer, for all
                // methods alike.
                check_input(original, 1);

                Vec expected = sorted_copy(original);

                // Timing experiment.
                std::vector<TimingRow> timing_rows =
                    benchmark_timings(original, expected, repeats, mode, order_rng);

                // Separate memory experiment.
                std::vector<MemoryRow> memory_rows =
                    benchmark_memory(original, expected, memory_repeats);

                Config config{size, low, high, pattern};

                // Generate summary.
                Summary summary = summarize(config, timing_rows, memory_rows);

                // Attach configuration information.
                for (const TimingRow& r : timing_rows) {
                    timing_all.push_back({
                        {"repetition", std::to_string(r.repetition)},
                        {"algorithm", r.algorithm},
                        {"time_ms", py_float(r.time_ms)},
                        {"timing_mode", r.timing_mode},
                        {"size", std::to_string(size)},
                        {"low", std::to_string(low)},
                        {"high", std::to_string(high)},
                        {"pattern", pattern}
                    });
                }

                for (const MemoryRow& r : memory_rows) {
                    memory_all.push_back({
                        {"memory_repetition", std::to_string(r.memory_repetition)},
                        {"algorithm", r.algorithm},
                        {"current_bytes", std::to_string(r.current_bytes)},
                        {"peak_bytes", std::to_string(r.peak_bytes)},
                        {"peak_MB", py_float(r.peak_MB)},
                        {"size", std::to_string(size)},
                        {"low", std::to_string(low)},
                        {"high", std::to_string(high)},
                        {"pattern", pattern}
                    });
                }

                summary_all.push_back(summary.row);

                auto& n = summary.num;

                // ------------------------------------------------
                // Print speedup results.
                // ------------------------------------------------

                std::printf("\n  Speedup R/C: 1-bit %.3fx | 2-bit %.3fx | 3-bit %.3fx\n",
                            n["1-bit speedup R/C"],
                            n["2-bit speedup R/C"],
                            n["3-bit speedup R/C"]);

                // ------------------------------------------------
                // Print median timing results.
                // ------------------------------------------------

                std::printf("\n  Median time (ms): R1 %.3f, C1 %.3f, R2 %.3f, C2 %.3f, R3 %.3f, C3 %.3f\n",
                            n["Radix 1-bit median_ms"],
                            n["Compartment 1-bit median_ms"],
                            n["Radix 2-bit median_ms"],
                            n["Compartment 2-bit median_ms"],
                            n["Radix 3-bit median_ms"],
                            n["Compartment 3-bit median_ms"]);

                // ------------------------------------------------
                // Print memory results.
                // ------------------------------------------------

                std::printf("\n  Peak memory (MB): R3 %.3f, C3 %.3f\n",
                            n["Radix 3-bit peak_MB"],
                            n["Compartment 3-bit peak_MB"]);
                std::fflush(stdout);

                // ------------------------------------------------
                // Save after every configuration.
                // This protects results if a long run is interrupted.
                // ------------------------------------------------

                write_csv(output_dir / "raw_timings.csv", timing_all);

                write_csv(output_dir / "raw_memory.csv", memory_all);

                write_csv(output_dir / "summary.csv", summary_all);
            }
        }
    }

    // --------------------------------------------------------
    // Experiment completed.
    // --------------------------------------------------------

    std::printf("\n====================================\n");
    std::printf("EXPERIMENT COMPLETED\n");
    std::printf("====================================\n");

    std::printf("\nResults directory: %s\n",
                fs::weakly_canonical(fs::absolute(output_dir)).string().c_str());

    std::printf("\nGenerated files:\n");
    std::printf("1. raw_timings.csv\n");
    std::printf("2. raw_memory.csv\n");
    std::printf("3. summary.csv\n");

    return 0;
}


// ============================================================
// 15. PROGRAM ENTRY POINT
// ============================================================

int main(int argc, char** argv) {

    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}