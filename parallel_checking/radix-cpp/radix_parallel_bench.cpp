/*
===============================================================================
 Parallel benchmark: Conventional LSD Radix Sort vs Bit-Length-Compartment
 Radix Sort (C++17 + OpenMP)

 C++ / parallel continuation of the Python study (code.py).

 Implementations (every one sorts a std::vector<Key> in place)
 ---------------------------------------------------------------
   R<d>-seq                 conventional LSD radix sort, d-bit digits, 1 thread
   C<d>-seq                 compartment radix sort,      d-bit digits, 1 thread
   R<d>-par-t<T>            parallel conventional LSD radix sort, T threads
   C<d>-par-<policy>-t<T>   parallel compartment radix sort, T threads
   R<d>o-..., C<d>o-...     OPTIMIZED versions of the four above ("opt"):
       improvement 1 (C only): grouping fused with the first LSD pass
       improvement 2 (R and C): fewer reads of the keys - sequential: all
           digit histograms counted in one read; parallel: each scatter also
           counts the next digit, so every pass reads the keys once
   std::sort                sequential library baseline
   gnu-par-sort-t<T>        __gnu_parallel::sort (libstdc++ parallel mode)

 Version notes
 -------------
   v3: optimized variants (improvements 1 and 2), --impl option,
       new CSV column "impl" and summary column "opt_gain_vs_base".
   v2: false sharing removed - every thread counts in private, padded
       memory and writes the shared table once per pass; phase times use
       steady_clock (omp_get_wtime has only 1 ms resolution on MinGW).

 How the parallel versions work
 ------------------------------
   Parallel LSD pass (used by R and by large compartments of C):
     each thread counts digits of its own contiguous chunk  -> local histogram
     one thread turns all histograms into write offsets     -> (digit, thread)
     each thread scatters its chunk to the offsets           -> stable pass

   Parallel compartment sort:
     Phase 1 (grouping)  : the same 3 steps, with "bit length" as the digit.
                           Keys land in one buffer already ordered by bit
                           length, so no concatenation is needed later.
     Phase 2 (sorting)   : each compartment is LSD-sorted on bits 0..b-2.
       policy "tasks"  : every compartment is one sequential task,
                         dynamic scheduling, largest first.
       policy "data"   : compartments one after another, each with all
                         threads (parallel LSD passes).
       policy "hybrid" : compartments larger than max(par_cutoff, n/T)
                         use all threads; the rest are tasks.
     Compartments with <= 1 key or all-equal keys are only copied back,
     exactly as in the Python version.

 Fairness rules (same as the Python study)
 -----------------------------------------
   * A fresh copy of the input is made OUTSIDE the timed region.
   * Each sort allocates its own buffer INSIDE the timed region.
   * R and C use the same LSD kernels and the same par_cutoff, below which a
     parallel kernel falls back to the sequential one.
   * The order of all implementations is shuffled in every repetition.
   * One untimed warm-up call per implementation and configuration.
   * Every timed result is compared with std::sort (outside the timer).
   * Memory is measured in a separate pass (operator new/delete counter):
     peak bytes allocated by the sort itself, NOT including the input copy.

 Build (MSYS2 UCRT64 g++ or any GCC >= 9)
 ----------------------------------------
   g++ -O3 -march=native -std=c++17 -fopenmp -static radix_parallel_bench.cpp -o radix_bench.exe
   (-static is required on Windows/MinGW: the memory tracker replaces operator
    new/delete, and with the libstdc++ DLL some objects would be allocated by
    the DLL and freed by the tracker, which crashes the program silently)
   add -DKEY64 to use 64-bit keys instead of 32-bit keys

 Run
 ---
   .\radix_bench.exe --quick                      (pipeline test, ~1 min)
   .\radix_bench.exe --sizes 1000000 --repeats 20 (one size per run, like the Python study)
   .\radix_bench.exe --help

   Recommended thread pinning (PowerShell):
     $env:OMP_PROC_BIND="close"; $env:OMP_PLACES="cores"

 Output (in --output-dir, default benchmark_results_cpp)
 -------------------------------------------------------
   raw_timings.csv  every timed call
   raw_memory.csv   peak extra allocation of every memory call
   phase_stats.csv  phase times and load balance of parallel compartment sort
   model.csv        pass-count model inputs c(d), m(d) on the exact timed data
   summary.csv      medians, throughput and all speedups per implementation
   system_info.csv  compiler, threads, settings
===============================================================================
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#include <parallel/algorithm>

#ifdef KEY64
using Key = std::uint64_t;
#else
using Key = std::uint32_t;
#endif

constexpr int KEY_BITS = static_cast<int>(sizeof(Key) * 8);
constexpr int NBUCKETS = KEY_BITS + 1;              // bit lengths 0..KEY_BITS
constexpr Key KEY_MAX = static_cast<Key>(~Key(0));

// Wall clock in seconds for phase timing. omp_get_wtime() has only 1 ms
// resolution in MinGW's libgomp on Windows, so steady_clock is used instead.
static inline double wall_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline int bit_length(Key x) {
    if (x == 0) return 0;
    if constexpr (sizeof(Key) == 8)
        return 64 - __builtin_clzll(static_cast<unsigned long long>(x));
    else
        return 32 - __builtin_clz(static_cast<unsigned int>(x));
}

// ============================================================================
// 1. MEMORY TRACKER (replaces global operator new / delete)
// ============================================================================

namespace memtrack {
std::atomic<long long> current{0};
std::atomic<long long> peak{0};

inline void add(long long s) {
    long long c = current.fetch_add(s, std::memory_order_relaxed) + s;
    long long p = peak.load(std::memory_order_relaxed);
    while (c > p && !peak.compare_exchange_weak(p, c, std::memory_order_relaxed)) {}
}
inline void sub(long long s) { current.fetch_sub(s, std::memory_order_relaxed); }
inline long long reset_peak() {
    long long c = current.load();
    peak.store(c);
    return c;
}
}  // namespace memtrack

static constexpr std::size_t HEADER = 16;  // keeps 16-byte alignment

static void* tracked_alloc(std::size_t n) {
    void* p = std::malloc(n + HEADER);
    if (!p) throw std::bad_alloc();
    *static_cast<std::size_t*>(p) = n;
    memtrack::add(static_cast<long long>(n));
    return static_cast<char*>(p) + HEADER;
}
static void tracked_free(void* p) noexcept {
    if (!p) return;
    char* base = static_cast<char*>(p) - HEADER;
    memtrack::sub(static_cast<long long>(*reinterpret_cast<std::size_t*>(base)));
    std::free(base);
}

void* operator new(std::size_t n) { return tracked_alloc(n); }
void* operator new[](std::size_t n) { return tracked_alloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return tracked_alloc(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try { return tracked_alloc(n); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept { tracked_free(p); }
void operator delete[](void* p) noexcept { tracked_free(p); }
void operator delete(void* p, std::size_t) noexcept { tracked_free(p); }
void operator delete[](void* p, std::size_t) noexcept { tracked_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { tracked_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { tracked_free(p); }

// ============================================================================
// 2. GLOBAL SETTINGS
// ============================================================================

// Below this many keys a "parallel" kernel runs sequentially (same rule for
// R and C). Changed only by --par-cutoff and by the correctness tests.
static std::size_t g_par_cutoff = 1u << 16;

// ============================================================================
// 3. LSD KERNELS (shared by conventional and compartment sort)
// ============================================================================

// Sorts src[0..m) by bits lo..hi-1 with d-bit digits, ping-ponging between
// src and dst. Returns the pointer that holds the sorted keys.
// The last digit of a range may be narrower than d (count array 2^width).
static Key* lsd_seq(Key* src, Key* dst, std::size_t m, int lo, int hi, int d) {
    if (hi <= lo || m <= 1) return src;
    std::vector<std::size_t> cnt(std::size_t(1) << d);
    for (int shift = lo; shift < hi; shift += d) {
        const int w = std::min(d, hi - shift);
        const std::size_t base = std::size_t(1) << w;
        const Key mask = static_cast<Key>(base - 1);
        std::fill(cnt.begin(), cnt.begin() + base, 0);
        for (std::size_t i = 0; i < m; ++i) ++cnt[(src[i] >> shift) & mask];
        std::size_t sum = 0;
        for (std::size_t k = 0; k < base; ++k) {
            std::size_t c = cnt[k];
            cnt[k] = sum;
            sum += c;
        }
        for (std::size_t i = 0; i < m; ++i) {
            const Key v = src[i];
            dst[cnt[(v >> shift) & mask]++] = v;
        }
        std::swap(src, dst);
    }
    return src;
}

// Parallel version: per-thread histograms, global prefix sum, stable scatter.
static Key* lsd_par(Key* src, Key* dst, std::size_t m, int lo, int hi, int d, int T) {
    if (hi <= lo || m <= 1) return src;
    if (T <= 1 || m < g_par_cutoff) return lsd_seq(src, dst, m, lo, hi, d);

    const std::size_t maxbase = std::size_t(1) << d;
    std::vector<std::size_t> hist(static_cast<std::size_t>(T) * maxbase);

#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const std::size_t beg = m * t / nt, end = m * (t + 1) / nt;
        // Thread-private counters, padded by 64 bytes on both sides so that no
        // two threads ever write to the same cache line (no false sharing).
        // The shared table "hist" is written only once per pass.
        std::vector<std::size_t> loc_store(maxbase + 16);
        std::size_t* loc = loc_store.data() + 8;
        std::size_t* row = &hist[static_cast<std::size_t>(t) * maxbase];

        for (int shift = lo; shift < hi; shift += d) {
            const int w = std::min(d, hi - shift);
            const std::size_t base = std::size_t(1) << w;
            const Key mask = static_cast<Key>(base - 1);

            std::fill(loc, loc + base, 0);
            for (std::size_t i = beg; i < end; ++i) ++loc[(src[i] >> shift) & mask];
            std::copy(loc, loc + base, row);
#pragma omp barrier
#pragma omp single
            {
                std::size_t sum = 0;
                for (std::size_t k = 0; k < base; ++k)
                    for (int tt = 0; tt < nt; ++tt) {
                        std::size_t& cell = hist[static_cast<std::size_t>(tt) * maxbase + k];
                        std::size_t c = cell;
                        cell = sum;
                        sum += c;
                    }
            }  // implicit barrier
            std::copy(row, row + base, loc);
            for (std::size_t i = beg; i < end; ++i) {
                const Key v = src[i];
                dst[loc[(v >> shift) & mask]++] = v;
            }
#pragma omp barrier
#pragma omp single
            std::swap(src, dst);  // implicit barrier
        }
    }
    return src;
}

static void par_copy(const Key* s, Key* d, std::size_t m, int T) {
    if (T <= 1 || m < g_par_cutoff) {
        std::memcpy(d, s, m * sizeof(Key));
        return;
    }
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const std::size_t beg = m * t / nt, end = m * (t + 1) / nt;
        if (end > beg) std::memcpy(d + beg, s + beg, (end - beg) * sizeof(Key));
    }
}

// ============================================================================
// 4. CONVENTIONAL LSD RADIX SORT
// ============================================================================

static void radix_seq(std::vector<Key>& a, int d) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    const Key mx = *std::max_element(a.begin(), a.end());
    const int w = bit_length(mx);
    if (w == 0) return;
    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* r = lsd_seq(a.data(), buf.get(), n, 0, w, d);
    if (r != a.data()) std::memcpy(a.data(), r, n * sizeof(Key));
}

static void radix_par(std::vector<Key>& a, int d, int T) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    const Key* p = a.data();
    Key mx = 0;
#pragma omp parallel for num_threads(T) reduction(max : mx) schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i)
        if (p[i] > mx) mx = p[i];
    const int w = bit_length(mx);
    if (w == 0) return;
    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* r = lsd_par(a.data(), buf.get(), n, 0, w, d, T);
    if (r != a.data()) par_copy(r, a.data(), n, T);
}

// ============================================================================
// 5. BIT-LENGTH-COMPARTMENT RADIX SORT
// ============================================================================

struct PhaseStats {
    double group_ms = 0, copy_ms = 0, sort_large_ms = 0, sort_small_ms = 0;
    int n_compartments = 0, n_large = 0, n_small = 0;
    double small_busy_max_ms = 0, small_busy_mean_ms = 0;
};

static void compartment_seq(std::vector<Key>& a, int d) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    std::size_t cnt[NBUCKETS] = {0};
    Key mn[NBUCKETS], mx[NBUCKETS];
    std::fill(mn, mn + NBUCKETS, KEY_MAX);
    std::fill(mx, mx + NBUCKETS, Key(0));

    // Count compartment sizes (and min/max for the all-equal skip rule).
    for (std::size_t i = 0; i < n; ++i) {
        const Key v = a[i];
        const int b = bit_length(v);
        ++cnt[b];
        if (v < mn[b]) mn[b] = v;
        if (v > mx[b]) mx[b] = v;
    }
    std::size_t off[NBUCKETS + 1], pos[NBUCKETS];
    off[0] = 0;
    for (int b = 0; b < NBUCKETS; ++b) off[b + 1] = off[b] + cnt[b];
    std::copy(off, off + NBUCKETS, pos);

    // Stable distribution into compartments (zeros first, then by bit length).
    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* B = buf.get();
    Key* A = a.data();
    for (std::size_t i = 0; i < n; ++i) {
        const Key v = A[i];
        B[pos[bit_length(v)]++] = v;
    }

    // Sort each compartment on its lower b-1 bits; result ends in a.
    for (int b = 0; b < NBUCKETS; ++b) {
        const std::size_t m = cnt[b], o = off[b];
        if (m == 0) continue;
        if (b <= 1 || m <= 1 || mn[b] == mx[b]) {
            std::memcpy(A + o, B + o, m * sizeof(Key));
        } else {
            Key* r = lsd_seq(B + o, A + o, m, 0, b - 1, d);
            if (r != A + o) std::memcpy(A + o, r, m * sizeof(Key));
        }
    }
}

enum class Policy { Hybrid, Tasks, Data };

static const char* policy_name(Policy p) {
    switch (p) {
        case Policy::Hybrid: return "hybrid";
        case Policy::Tasks: return "tasks";
        case Policy::Data: return "data";
    }
    return "?";
}

static void compartment_par(std::vector<Key>& a, int d, int T, Policy pol, PhaseStats* st) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    if (T < 1) T = 1;
    double t0 = st ? wall_s() : 0.0;

    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* A = a.data();
    Key* B = buf.get();
    std::vector<std::size_t> hist(static_cast<std::size_t>(T) * NBUCKETS, 0);
    std::vector<Key> tmn(static_cast<std::size_t>(T) * NBUCKETS, KEY_MAX);
    std::vector<Key> tmx(static_cast<std::size_t>(T) * NBUCKETS, Key(0));
    std::size_t off[NBUCKETS + 1];

    // ---- Phase 1: parallel grouping by bit length ------------------------
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const std::size_t beg = n * t / nt, end = n * (t + 1) / nt;
        // Thread-private counters on each thread's own stack (no false
        // sharing); the shared tables are written once.
        std::size_t lc[NBUCKETS] = {0};
        Key lmn[NBUCKETS], lmx[NBUCKETS];
        std::fill(lmn, lmn + NBUCKETS, KEY_MAX);
        std::fill(lmx, lmx + NBUCKETS, Key(0));
        for (std::size_t i = beg; i < end; ++i) {
            const Key v = A[i];
            const int b = bit_length(v);
            ++lc[b];
            if (v < lmn[b]) lmn[b] = v;
            if (v > lmx[b]) lmx[b] = v;
        }
        std::size_t* row = &hist[static_cast<std::size_t>(t) * NBUCKETS];
        std::copy(lc, lc + NBUCKETS, row);
        std::copy(lmn, lmn + NBUCKETS, &tmn[static_cast<std::size_t>(t) * NBUCKETS]);
        std::copy(lmx, lmx + NBUCKETS, &tmx[static_cast<std::size_t>(t) * NBUCKETS]);
#pragma omp barrier
#pragma omp single
        {
            std::size_t sum = 0;
            for (int b = 0; b < NBUCKETS; ++b) {
                off[b] = sum;
                for (int tt = 0; tt < nt; ++tt) {
                    std::size_t& cell = hist[static_cast<std::size_t>(tt) * NBUCKETS + b];
                    std::size_t c = cell;
                    cell = sum;
                    sum += c;
                }
            }
            off[NBUCKETS] = sum;
        }  // implicit barrier
        std::copy(row, row + NBUCKETS, lc);
        for (std::size_t i = beg; i < end; ++i) {
            const Key v = A[i];
            B[lc[bit_length(v)]++] = v;
        }
    }

    Key gmn[NBUCKETS], gmx[NBUCKETS];
    for (int b = 0; b < NBUCKETS; ++b) {
        gmn[b] = KEY_MAX;
        gmx[b] = 0;
        for (int t = 0; t < T; ++t) {
            gmn[b] = std::min(gmn[b], tmn[static_cast<std::size_t>(t) * NBUCKETS + b]);
            gmx[b] = std::max(gmx[b], tmx[static_cast<std::size_t>(t) * NBUCKETS + b]);
        }
    }
    double t1 = st ? wall_s() : 0.0;

    // ---- Phase 2: classify compartments ----------------------------------
    struct Job { int b; std::size_t o, m; };
    std::vector<Job> copy_jobs, large, small;
    const std::size_t big =
        std::max<std::size_t>(g_par_cutoff, n / static_cast<std::size_t>(T));
    int ncomp = 0;
    for (int b = 0; b < NBUCKETS; ++b) {
        const std::size_t m = off[b + 1] - off[b];
        if (m == 0) continue;
        ++ncomp;
        Job j{b, off[b], m};
        if (b <= 1 || m <= 1 || gmn[b] == gmx[b]) copy_jobs.push_back(j);
        else if (pol == Policy::Data) large.push_back(j);
        else if (pol == Policy::Hybrid && m >= big) large.push_back(j);
        else small.push_back(j);
    }

    for (const Job& j : copy_jobs) par_copy(B + j.o, A + j.o, j.m, T);
    double t2 = st ? wall_s() : 0.0;

    // Large compartments: one after another, all threads on each.
    for (const Job& j : large) {
        Key* r = lsd_par(B + j.o, A + j.o, j.m, 0, j.b - 1, d, T);
        if (r != A + j.o) par_copy(r, A + j.o, j.m, T);
    }
    double t3 = st ? wall_s() : 0.0;

    // Small compartments: independent sequential tasks, largest first.
    std::vector<double> busy(static_cast<std::size_t>(T), 0.0);
    if (!small.empty()) {
        std::sort(small.begin(), small.end(),
                  [](const Job& x, const Job& y) { return x.m > y.m; });
        auto run_job = [&](const Job& j) {
            Key* r = lsd_seq(B + j.o, A + j.o, j.m, 0, j.b - 1, d);
            if (r != A + j.o) std::memcpy(A + j.o, r, j.m * sizeof(Key));
        };
        if (T == 1 || small.size() == 1) {
            double s = st ? wall_s() : 0.0;
            for (const Job& j : small) run_job(j);
            if (st) busy[0] = wall_s() - s;
        } else {
#pragma omp parallel num_threads(T)
            {
                double my = 0.0;
#pragma omp for schedule(dynamic, 1) nowait
                for (long long i = 0; i < static_cast<long long>(small.size()); ++i) {
                    double s = st ? wall_s() : 0.0;
                    run_job(small[static_cast<std::size_t>(i)]);
                    if (st) my += wall_s() - s;
                }
                if (st) busy[static_cast<std::size_t>(omp_get_thread_num())] = my;
            }
        }
    }
    double t4 = st ? wall_s() : 0.0;

    if (st) {
        st->group_ms = (t1 - t0) * 1e3;
        st->copy_ms = (t2 - t1) * 1e3;
        st->sort_large_ms = (t3 - t2) * 1e3;
        st->sort_small_ms = (t4 - t3) * 1e3;
        st->n_compartments = ncomp;
        st->n_large = static_cast<int>(large.size());
        st->n_small = static_cast<int>(small.size());
        double mxb = 0, sum = 0;
        for (double v : busy) { mxb = std::max(mxb, v); sum += v; }
        st->small_busy_max_ms = mxb * 1e3;
        st->small_busy_mean_ms = sum / T * 1e3;
    }
}

// ============================================================================
// 5b. OPTIMIZED VARIANTS ("opt")
//
//  Improvement 1 (compartment sort) - grouping is fused with the first LSD
//    pass: one read counts keys by (bit length, first digit), and one
//    scatter moves every key straight into its compartment AND its
//    first-digit bucket. This removes one full pass over the data.
//  Improvement 2 (both R and C, so the comparison stays fair) - fewer reads:
//    sequential: all remaining digit histograms of a list (R: the whole
//                array; C: each compartment) are counted in ONE read, then
//                every pass is a single scatter.
//    parallel  : the first pass is counted as usual; after that every scatter
//                also counts the NEXT digit for the thread that will own
//                each key in the next pass, so each pass reads the keys once.
//  Counting all passes of all compartments during grouping was tried and
//  rejected: the per-key loop length differs between compartments, which
//  causes branch mispredictions that cost more than the saved read.
//  Digit widths above OPT_MAX_DIGIT are not offered for opt (table sizes).
// ============================================================================

static constexpr int OPT_MAX_DIGIT = 12;

// Sequential LSD with all histograms counted in one read.
// 32-bit counters (a list here never has 2^32 keys) and an unrolled counting
// loop for up to 4 passes keep this read as cheap as a single counting pass.
static Key* lsd_seq_allcount(Key* src, Key* dst, std::size_t m, int lo, int hi, int d) {
    if (hi <= lo || m <= 1) return src;
    if (m > 0xFFFFFFFFull) return lsd_seq(src, dst, m, lo, hi, d);  // counters are 32-bit
    const int P = (hi - lo + d - 1) / d;
    const std::size_t maxbase = std::size_t(1) << d;
    std::vector<std::uint32_t> H(static_cast<std::size_t>(P) * maxbase, 0);
    int sh[64];
    Key mk[64];
    std::size_t nb[64];
    for (int p = 0; p < P; ++p) {
        sh[p] = lo + p * d;
        const int w = std::min(d, hi - sh[p]);
        nb[p] = std::size_t(1) << w;
        mk[p] = static_cast<Key>(nb[p] - 1);
    }
    std::uint32_t* h0 = H.data();
    std::uint32_t* h1 = h0 + maxbase;
    std::uint32_t* h2 = h1 + maxbase;
    std::uint32_t* h3 = h2 + maxbase;
    switch (P) {  // the ONE counting read
        case 1:
            for (std::size_t i = 0; i < m; ++i) ++h0[(src[i] >> sh[0]) & mk[0]];
            break;
        case 2:
            for (std::size_t i = 0; i < m; ++i) {
                const Key v = src[i];
                ++h0[(v >> sh[0]) & mk[0]]; ++h1[(v >> sh[1]) & mk[1]];
            }
            break;
        case 3:
            for (std::size_t i = 0; i < m; ++i) {
                const Key v = src[i];
                ++h0[(v >> sh[0]) & mk[0]]; ++h1[(v >> sh[1]) & mk[1]]; ++h2[(v >> sh[2]) & mk[2]];
            }
            break;
        case 4:
            for (std::size_t i = 0; i < m; ++i) {
                const Key v = src[i];
                ++h0[(v >> sh[0]) & mk[0]]; ++h1[(v >> sh[1]) & mk[1]];
                ++h2[(v >> sh[2]) & mk[2]]; ++h3[(v >> sh[3]) & mk[3]];
            }
            break;
        default:
            for (std::size_t i = 0; i < m; ++i) {
                const Key v = src[i];
                for (int p = 0; p < P; ++p) ++H[static_cast<std::size_t>(p) * maxbase + ((v >> sh[p]) & mk[p])];
            }
    }
    std::vector<std::size_t> c(maxbase);
    for (int p = 0; p < P; ++p) {
        const std::uint32_t* h = &H[static_cast<std::size_t>(p) * maxbase];
        std::size_t sum = 0;
        for (std::size_t k = 0; k < nb[p]; ++k) { c[k] = sum; sum += h[k]; }
        const int s_ = sh[p];
        const Key k_ = mk[p];
        for (std::size_t i = 0; i < m; ++i) {
            const Key v = src[i];
            dst[c[(v >> s_) & k_]++] = v;
        }
        std::swap(src, dst);
    }
    return src;
}

// Parallel LSD, one read per pass (next pass counted during the scatter).
static Key* lsd_par_fused(Key* src, Key* dst, std::size_t m, int lo, int hi, int d, int T) {
    if (hi <= lo || m <= 1) return src;
    if (T <= 1 || m < g_par_cutoff) return lsd_seq_allcount(src, dst, m, lo, hi, d);

    const std::size_t maxbase = std::size_t(1) << d;
    const std::size_t CS = maxbase + 16;                                // padded row stride
    const std::size_t WS = static_cast<std::size_t>(T) * maxbase + 16;  // padded writer region
    std::vector<std::size_t> cur(static_cast<std::size_t>(T) * CS, 0);  // [owner][digit]
    std::vector<std::size_t> nxt(static_cast<std::size_t>(T) * WS, 0);  // [writer][owner][digit]
    std::vector<std::size_t> cb(static_cast<std::size_t>(T) + 1, 0);    // chunk boundaries

#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        const int nt = omp_get_num_threads();
#pragma omp single
        for (int q = 0; q <= nt; ++q) cb[q] = m * static_cast<std::size_t>(q) / nt;
        const std::size_t beg = cb[t], end = cb[t + 1];

        std::vector<std::size_t> store(3 * maxbase + 48);  // private, padded
        std::size_t* loc = store.data() + 8;                // write cursors
        std::size_t* own = loc + maxbase + 16;              // current owner per digit
        std::size_t* bnd = own + maxbase + 16;              // end of that owner's chunk
        std::size_t* myrow = &cur[static_cast<std::size_t>(t) * CS];
        std::size_t* mynxt = &nxt[static_cast<std::size_t>(t) * WS];

        // First pass: ordinary count of this thread's chunk.
        {
            const int w = std::min(d, hi - lo);
            const std::size_t base = std::size_t(1) << w;
            const Key mask = static_cast<Key>(base - 1);
            std::fill(loc, loc + base, 0);
            for (std::size_t i = beg; i < end; ++i) ++loc[(src[i] >> lo) & mask];
            std::copy(loc, loc + base, myrow);
        }

        for (int shift = lo; shift < hi; shift += d) {
            const int w = std::min(d, hi - shift);
            const std::size_t base = std::size_t(1) << w;
            const Key mask = static_cast<Key>(base - 1);
            const int ns = shift + d;
            const bool has_next = ns < hi;
            const int nw = has_next ? std::min(d, hi - ns) : 0;
            const std::size_t nbase = std::size_t(1) << nw;
            const Key nmask = static_cast<Key>(nbase - 1);

#pragma omp barrier
#pragma omp single
            {
                std::size_t sum = 0;
                for (std::size_t k = 0; k < base; ++k)
                    for (int q = 0; q < nt; ++q) {
                        std::size_t& cell = cur[static_cast<std::size_t>(q) * CS + k];
                        std::size_t c = cell;
                        cell = sum;
                        sum += c;
                    }
            }  // implicit barrier
            std::copy(myrow, myrow + base, loc);

            if (has_next) {
                std::fill(mynxt, mynxt + static_cast<std::size_t>(nt) * maxbase, 0);
                std::size_t q = 0;
                for (std::size_t k = 0; k < base; ++k) {  // loc[] increases with k
                    while (q + 1 < static_cast<std::size_t>(nt) && loc[k] >= cb[q + 1]) ++q;
                    own[k] = q;
                    bnd[k] = cb[q + 1];
                }
                for (std::size_t i = beg; i < end; ++i) {
                    const Key v = src[i];
                    const std::size_t k = (v >> shift) & mask;
                    const std::size_t pos = loc[k]++;
                    dst[pos] = v;
                    while (pos >= bnd[k]) bnd[k] = cb[++own[k] + 1];
                    ++mynxt[own[k] * maxbase + ((v >> ns) & nmask)];
                }
            } else {
                for (std::size_t i = beg; i < end; ++i) {
                    const Key v = src[i];
                    dst[loc[(v >> shift) & mask]++] = v;
                }
            }
#pragma omp barrier
            if (has_next) {  // this thread, as next-pass owner, sums its counts
                for (std::size_t k = 0; k < nbase; ++k) {
                    std::size_t s = 0;
                    for (int wtr = 0; wtr < nt; ++wtr)
                        s += nxt[static_cast<std::size_t>(wtr) * WS + static_cast<std::size_t>(t) * maxbase + k];
                    myrow[k] = s;
                }
            }
#pragma omp single
            std::swap(src, dst);  // implicit barrier
        }
    }
    return src;
}

static void radix_opt_seq(std::vector<Key>& a, int d) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    const Key mx = *std::max_element(a.begin(), a.end());
    const int w = bit_length(mx);
    if (w == 0) return;
    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* r = lsd_seq_allcount(a.data(), buf.get(), n, 0, w, d);
    if (r != a.data()) std::memcpy(a.data(), r, n * sizeof(Key));
}

static void radix_opt_par(std::vector<Key>& a, int d, int T) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    const Key* p = a.data();
    Key mx = 0;
#pragma omp parallel for num_threads(T) reduction(max : mx) schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i)
        if (p[i] > mx) mx = p[i];
    const int w = bit_length(mx);
    if (w == 0) return;
    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* r = lsd_par_fused(a.data(), buf.get(), n, 0, w, d, T);
    if (r != a.data()) par_copy(r, a.data(), n, T);
}

// Number of passes and the mask of pass p for compartment b (lower b-1 bits).
static inline int comp_passes(int b, int d) { return b >= 2 ? (b - 1 + d - 1) / d : 0; }
static inline Key comp_mask(int b, int p, int d) {
    const int w = std::min(d, (b - 1) - p * d);
    return static_cast<Key>((Key(1) << w) - 1);
}

static void compartment_opt_seq(std::vector<Key>& a, int d) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    const std::size_t maxbase = std::size_t(1) << d;
    Key fm[NBUCKETS];
    for (int b = 0; b < NBUCKETS; ++b) fm[b] = comp_passes(b, d) ? comp_mask(b, 0, d) : Key(0);
    std::vector<std::size_t> H(static_cast<std::size_t>(NBUCKETS) * maxbase, 0);
    std::size_t cnt[NBUCKETS] = {0};
    Key mn[NBUCKETS], mx[NBUCKETS];
    std::fill(mn, mn + NBUCKETS, KEY_MAX);
    std::fill(mx, mx + NBUCKETS, Key(0));
    Key* A = a.data();
    for (std::size_t i = 0; i < n; ++i) {
        const Key v = A[i];
        const int b = bit_length(v);
        ++cnt[b];
        if (v < mn[b]) mn[b] = v;
        if (v > mx[b]) mx[b] = v;
        ++H[static_cast<std::size_t>(b) * maxbase + (v & fm[b])];
    }
    std::size_t off[NBUCKETS + 1];
    off[0] = 0;
    for (int b = 0; b < NBUCKETS; ++b) off[b + 1] = off[b] + cnt[b];
    bool skip[NBUCKETS];
    Key m0[NBUCKETS];
    for (int b = 0; b < NBUCKETS; ++b) {
        skip[b] = (b <= 1 || cnt[b] <= 1 || mn[b] == mx[b]);
        m0[b] = skip[b] ? Key(0) : fm[b];
        std::size_t* h = &H[static_cast<std::size_t>(b) * maxbase];
        if (skip[b]) { h[0] = off[b]; continue; }
        std::size_t sum = off[b];
        for (std::size_t k = 0; k <= static_cast<std::size_t>(m0[b]); ++k) { std::size_t c = h[k]; h[k] = sum; sum += c; }
    }
    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* B = buf.get();
    for (std::size_t i = 0; i < n; ++i) {
        const Key v = A[i];
        const int b = bit_length(v);
        B[H[static_cast<std::size_t>(b) * maxbase + (v & m0[b])]++] = v;
    }
    for (int b = 0; b < NBUCKETS; ++b) {
        const std::size_t m = cnt[b], o = off[b];
        if (m == 0) continue;
        Key* r = B + o;
        if (!skip[b]) r = lsd_seq_allcount(B + o, A + o, m, d, b - 1, d);
        if (r != A + o) std::memcpy(A + o, r, m * sizeof(Key));
    }
}

static void compartment_opt_par(std::vector<Key>& a, int d, int T, Policy pol, PhaseStats* st) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    if (T < 1) T = 1;
    double t0 = st ? wall_s() : 0.0;
    const std::size_t maxbase = std::size_t(1) << d;
    const std::size_t TS = static_cast<std::size_t>(NBUCKETS) * maxbase + 16;  // padded table stride

    std::unique_ptr<Key[]> buf(new Key[n]);
    Key* A = a.data();
    Key* B = buf.get();
    // Per thread: counts by (bit length, first digit), then the cursors.
    std::vector<std::size_t> tab(static_cast<std::size_t>(T) * TS, 0);
    std::vector<std::size_t> tcnt(static_cast<std::size_t>(T) * (NBUCKETS + 8), 0);
    std::vector<Key> tmn(static_cast<std::size_t>(T) * NBUCKETS, KEY_MAX);
    std::vector<Key> tmx(static_cast<std::size_t>(T) * NBUCKETS, Key(0));
    std::size_t off[NBUCKETS + 1];
    bool skip[NBUCKETS];
    Key m0[NBUCKETS], fm[NBUCKETS];
    for (int b = 0; b < NBUCKETS; ++b) fm[b] = comp_passes(b, d) ? comp_mask(b, 0, d) : Key(0);

    // ---- Phase 1: one read + grouping fused with the first pass ----------
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const std::size_t beg = n * t / nt, end = n * (t + 1) / nt;
        std::size_t* my = &tab[static_cast<std::size_t>(t) * TS];  // own padded region
        std::size_t lc[NBUCKETS] = {0};
        Key lmn[NBUCKETS], lmx[NBUCKETS];
        std::fill(lmn, lmn + NBUCKETS, KEY_MAX);
        std::fill(lmx, lmx + NBUCKETS, Key(0));
        for (std::size_t i = beg; i < end; ++i) {
            const Key v = A[i];
            const int b = bit_length(v);
            ++lc[b];
            if (v < lmn[b]) lmn[b] = v;
            if (v > lmx[b]) lmx[b] = v;
            ++my[static_cast<std::size_t>(b) * maxbase + (v & fm[b])];
        }
        std::copy(lc, lc + NBUCKETS, &tcnt[static_cast<std::size_t>(t) * (NBUCKETS + 8)]);
        std::copy(lmn, lmn + NBUCKETS, &tmn[static_cast<std::size_t>(t) * NBUCKETS]);
        std::copy(lmx, lmx + NBUCKETS, &tmx[static_cast<std::size_t>(t) * NBUCKETS]);
#pragma omp barrier
#pragma omp single
        {
            std::size_t sum = 0;
            for (int b = 0; b < NBUCKETS; ++b) {
                off[b] = sum;
                Key gmn = KEY_MAX, gmx = 0;
                std::size_t c = 0;
                for (int tt = 0; tt < nt; ++tt) {
                    gmn = std::min(gmn, tmn[static_cast<std::size_t>(tt) * NBUCKETS + b]);
                    gmx = std::max(gmx, tmx[static_cast<std::size_t>(tt) * NBUCKETS + b]);
                    c += tcnt[static_cast<std::size_t>(tt) * (NBUCKETS + 8) + b];
                }
                skip[b] = (b <= 1 || c <= 1 || gmn == gmx);
                m0[b] = skip[b] ? Key(0) : fm[b];
                if (skip[b]) {  // keep arrival order: one bucket
                    for (int tt = 0; tt < nt; ++tt) {
                        std::size_t& cell = tab[static_cast<std::size_t>(tt) * TS + static_cast<std::size_t>(b) * maxbase];
                        const std::size_t cc = tcnt[static_cast<std::size_t>(tt) * (NBUCKETS + 8) + b];
                        cell = sum;
                        sum += cc;
                    }
                } else {
                    const std::size_t nb0 = static_cast<std::size_t>(m0[b]) + 1;
                    for (std::size_t k = 0; k < nb0; ++k)
                        for (int tt = 0; tt < nt; ++tt) {
                            std::size_t& cell = tab[static_cast<std::size_t>(tt) * TS + static_cast<std::size_t>(b) * maxbase + k];
                            const std::size_t cc = cell;
                            cell = sum;
                            sum += cc;
                        }
                }
            }
            off[NBUCKETS] = sum;
        }  // implicit barrier
        std::vector<std::size_t> cur(my, my + static_cast<std::size_t>(NBUCKETS) * maxbase);  // private copy
        for (std::size_t i = beg; i < end; ++i) {
            const Key v = A[i];
            const int b = bit_length(v);
            B[cur[static_cast<std::size_t>(b) * maxbase + (v & m0[b])]++] = v;
        }
    }
    double t1 = st ? wall_s() : 0.0;

    // ---- Phase 2: remaining passes ---------------------------------------
    struct Job { int b; std::size_t o, m; };
    std::vector<Job> copy_jobs, large, small;
    const std::size_t big = std::max<std::size_t>(g_par_cutoff, n / static_cast<std::size_t>(T));
    int ncomp = 0;
    for (int b = 0; b < NBUCKETS; ++b) {
        const std::size_t m = off[b + 1] - off[b];
        if (m == 0) continue;
        ++ncomp;
        Job j{b, off[b], m};
        if (skip[b] || comp_passes(b, d) <= 1) copy_jobs.push_back(j);  // already sorted in B
        else if (pol == Policy::Data) large.push_back(j);
        else if (pol == Policy::Hybrid && m >= big) large.push_back(j);
        else small.push_back(j);
    }
    for (const Job& j : copy_jobs) par_copy(B + j.o, A + j.o, j.m, T);
    double t2 = st ? wall_s() : 0.0;

    for (const Job& j : large) {  // passes 2.. with all threads, one read per pass
        Key* r = lsd_par_fused(B + j.o, A + j.o, j.m, d, j.b - 1, d, T);
        if (r != A + j.o) par_copy(r, A + j.o, j.m, T);
    }
    double t3 = st ? wall_s() : 0.0;

    std::vector<double> busy(static_cast<std::size_t>(T), 0.0);
    if (!small.empty()) {
        std::sort(small.begin(), small.end(), [](const Job& x, const Job& y) { return x.m > y.m; });
        auto run_job = [&](const Job& j) {
            Key* r = lsd_seq_allcount(B + j.o, A + j.o, j.m, d, j.b - 1, d);
            if (r != A + j.o) std::memcpy(A + j.o, r, j.m * sizeof(Key));
        };
        if (T == 1 || small.size() == 1) {
            double s = st ? wall_s() : 0.0;
            for (const Job& j : small) run_job(j);
            if (st) busy[0] = wall_s() - s;
        } else {
#pragma omp parallel num_threads(T)
            {
                double myb = 0.0;
#pragma omp for schedule(dynamic, 1) nowait
                for (long long i = 0; i < static_cast<long long>(small.size()); ++i) {
                    double s = st ? wall_s() : 0.0;
                    run_job(small[static_cast<std::size_t>(i)]);
                    if (st) myb += wall_s() - s;
                }
                if (st) busy[static_cast<std::size_t>(omp_get_thread_num())] = myb;
            }
        }
    }
    double t4 = st ? wall_s() : 0.0;
    if (st) {
        st->group_ms = (t1 - t0) * 1e3;
        st->copy_ms = (t2 - t1) * 1e3;
        st->sort_large_ms = (t3 - t2) * 1e3;
        st->sort_small_ms = (t4 - t3) * 1e3;
        st->n_compartments = ncomp;
        st->n_large = static_cast<int>(large.size());
        st->n_small = static_cast<int>(small.size());
        double mxb = 0, sum = 0;
        for (double v : busy) { mxb = std::max(mxb, v); sum += v; }
        st->small_busy_max_ms = mxb * 1e3;
        st->small_busy_mean_ms = sum / T * 1e3;
    }
}

// ============================================================================
// 6. LIBRARY BASELINES
// ============================================================================

static void std_sort_seq(std::vector<Key>& a) { std::sort(a.begin(), a.end()); }

static void gnu_parallel_sort(std::vector<Key>& a, int T) {
    omp_set_num_threads(T);
    __gnu_parallel::sort(a.begin(), a.end());
}

// ============================================================================
// 7. ALGORITHM REGISTRY
// ============================================================================

struct Algo {
    std::string name, family, variant, policy;  // family: radix, compartment, std_sort, gnu_parallel_sort
    int digit = 0, threads = 1;
    std::function<void(std::vector<Key>&, PhaseStats*)> run;
    std::string impl = "base";                  // base or opt (optimized)
};

// Names: R8-seq, C8-par-hybrid-t16 (base); R8o-seq, C8o-par-hybrid-t16 (opt).
static std::vector<Algo> build_registry(const std::vector<int>& digits,
                                        const std::vector<int>& threads,
                                        const std::vector<Policy>& policies,
                                        const std::vector<std::string>& impls) {
    std::vector<Algo> v;
    for (const std::string& im : impls) {
        const bool opt = (im == "opt");
        const std::string o = opt ? "o" : "";
        for (int d : digits) {
            if (opt && d > OPT_MAX_DIGIT) continue;
            const std::string D = std::to_string(d);
            Algo r{"R" + D + o + "-seq", "radix", "seq", "-", d, 1,
                   [d, opt](std::vector<Key>& x, PhaseStats*) { opt ? radix_opt_seq(x, d) : radix_seq(x, d); }, im};
            Algo c{"C" + D + o + "-seq", "compartment", "seq", "-", d, 1,
                   [d, opt](std::vector<Key>& x, PhaseStats*) { opt ? compartment_opt_seq(x, d) : compartment_seq(x, d); }, im};
            v.push_back(r);
            v.push_back(c);
            for (int T : threads) {
                Algo rp{"R" + D + o + "-par-t" + std::to_string(T), "radix", "par", "-", d, T,
                        [d, T, opt](std::vector<Key>& x, PhaseStats*) { opt ? radix_opt_par(x, d, T) : radix_par(x, d, T); }, im};
                v.push_back(rp);
                for (Policy p : policies) {
                    Algo cp{"C" + D + o + "-par-" + policy_name(p) + "-t" + std::to_string(T), "compartment", "par",
                            policy_name(p), d, T,
                            [d, T, p, opt](std::vector<Key>& x, PhaseStats* st) {
                                opt ? compartment_opt_par(x, d, T, p, st) : compartment_par(x, d, T, p, st);
                            }, im};
                    v.push_back(cp);
                }
            }
        }
    }
    v.push_back({"std::sort", "std_sort", "seq", "-", 0, 1,
                 [](std::vector<Key>& a, PhaseStats*) { std_sort_seq(a); }, "base"});
    for (int T : threads)
        v.push_back({"gnu-par-sort-t" + std::to_string(T), "gnu_parallel_sort", "par", "-", 0, T,
                     [T](std::vector<Key>& a, PhaseStats*) { gnu_parallel_sort(a, T); }, "base"});
    return v;
}

// Index of the implementation with these attributes, or -1.
static long find_algo(const std::vector<Algo>& v, const std::string& family, const std::string& variant,
                      const std::string& policy, int digit, int threads, const std::string& impl) {
    for (std::size_t k = 0; k < v.size(); ++k) {
        const Algo& a = v[k];
        if (a.family == family && a.variant == variant && a.policy == policy && a.digit == digit &&
            a.threads == threads && a.impl == impl)
            return static_cast<long>(k);
    }
    return -1;
}

// ============================================================================
// 8. REPRODUCIBLE INPUT GENERATION (same patterns as the Python study)
// ============================================================================

// mt19937_64 is fully specified by the C++ standard; randint and shuffle are
// written by hand so the data are identical on every compiler and OS.
struct Rng {
    std::mt19937_64 g;
    explicit Rng(std::uint64_t seed) : g(seed) {}
    std::uint64_t randint(std::uint64_t lo, std::uint64_t hi) {  // inclusive
        const std::uint64_t span = hi - lo;
        if (span == UINT64_MAX) return g();
        const std::uint64_t range = span + 1;
        const std::uint64_t limit = (UINT64_MAX / range) * range;
        std::uint64_t x;
        do { x = g(); } while (x >= limit);
        return lo + x % range;
    }
    template <class T> void shuffle(std::vector<T>& v) {
        for (std::size_t i = v.size(); i > 1; --i) {
            std::size_t j = static_cast<std::size_t>(randint(0, i - 1));
            std::swap(v[i - 1], v[j]);
        }
    }
};

static const std::vector<std::string> ALL_PATTERNS = {
    "random", "sorted", "reverse", "duplicates", "skewed", "narrow_range"};

static std::vector<Key> make_input(std::size_t size, std::uint64_t low, std::uint64_t high,
                                   const std::string& pattern, Rng& rng) {
    if (high < low || high > static_cast<std::uint64_t>(KEY_MAX))
        throw std::invalid_argument("bad value range for this key type");
    std::vector<Key> v(size);
    auto fill = [&](std::size_t from, std::size_t to, std::uint64_t lo, std::uint64_t hi) {
        for (std::size_t i = from; i < to; ++i) v[i] = static_cast<Key>(rng.randint(lo, hi));
    };
    if (pattern == "duplicates") {
        fill(0, size, low, std::min(high, low + 10));
    } else if (pattern == "narrow_range") {
        fill(0, size, low, std::min(high, low + std::max<std::uint64_t>(10, (high - low) / 100)));
    } else if (pattern == "skewed") {
        const std::size_t clustered = static_cast<std::size_t>(size * 0.95);
        fill(0, clustered, low, std::min(high, low + std::max<std::uint64_t>(10, (high - low) / 20)));
        fill(clustered, size, low, high);
        rng.shuffle(v);
    } else {
        fill(0, size, low, high);
        if (pattern == "sorted") std::sort(v.begin(), v.end());
        else if (pattern == "reverse") std::sort(v.begin(), v.end(), std::greater<Key>());
        else if (pattern != "random") throw std::invalid_argument("unknown pattern " + pattern);
    }
    return v;
}

// ============================================================================
// 9. CORRECTNESS TESTS
// ============================================================================

static void verify_algorithms(const std::vector<Algo>& algos) {
    std::vector<std::vector<Key>> cases = {
        {}, {0}, {5}, {0, 0, 0}, {1, 1, 1}, {3, 2, 1, 0},
        {255, 256, 257, 1023, 1024}, {8, 4, 2, 1, 16, 32, 0},
        {KEY_MAX, 0, KEY_MAX, 1, Key(1) << 16, KEY_MAX - 1},
        {Key(1) << (KEY_BITS - 1), (Key(1) << (KEY_BITS - 1)) + 1, 7, 0}};
    Rng rng(999);
    for (int k = 0; k < 200; ++k) {
        std::vector<Key> c(static_cast<std::size_t>(rng.randint(0, 500)));
        for (Key& x : c) x = static_cast<Key>(rng.randint(0, 1000000));
        cases.push_back(c);
    }
    // Larger lists of every pattern, including full-width keys.
    for (const std::string& p : ALL_PATTERNS) {
        cases.push_back(make_input(20000, 0, 1000000, p, rng));
        cases.push_back(make_input(20000, 0, KEY_MAX, p, rng));
    }

    const std::size_t saved = g_par_cutoff;
    for (std::size_t cutoff : {std::size_t(0), saved}) {  // 0 forces every parallel path
        g_par_cutoff = cutoff;
        for (std::size_t ci = 0; ci < cases.size(); ++ci) {
            std::vector<Key> expected = cases[ci];
            std::sort(expected.begin(), expected.end());
            for (const Algo& al : algos) {
                std::vector<Key> work = cases[ci];
                PhaseStats st;
                al.run(work, &st);
                if (work != expected) {
                    std::ostringstream os;
                    os << al.name << " failed test case " << ci + 1 << " (n=" << cases[ci].size()
                       << ", par_cutoff=" << cutoff << ")";
                    throw std::runtime_error(os.str());
                }
            }
        }
    }
    g_par_cutoff = saved;
    std::cout << "Correctness tests passed: " << algos.size() << " implementations x "
              << cases.size() << " lists x 2 cutoffs.\n";
}

// ============================================================================
// 10. PASS-COUNT MODEL INPUTS (exact, on the timed data)
// ============================================================================

struct ModelRow {
    int d, w, c, n_comp;
    double m, largest_frac;
};

static std::vector<ModelRow> model_inputs(const std::vector<Key>& a, const std::vector<int>& digits) {
    std::size_t cnt[NBUCKETS] = {0};
    Key mn[NBUCKETS], mx[NBUCKETS];
    std::fill(mn, mn + NBUCKETS, KEY_MAX);
    std::fill(mx, mx + NBUCKETS, Key(0));
    Key gmax = 0;
    for (Key v : a) {
        int b = bit_length(v);
        ++cnt[b];
        mn[b] = std::min(mn[b], v);
        mx[b] = std::max(mx[b], v);
        gmax = std::max(gmax, v);
    }
    const int w = bit_length(gmax);
    int ncomp = 0;
    std::size_t largest = 0;
    for (int b = 0; b < NBUCKETS; ++b)
        if (cnt[b]) { ++ncomp; largest = std::max(largest, cnt[b]); }
    std::vector<ModelRow> rows;
    for (int d : digits) {
        double ep = 0;
        for (int b = 2; b < NBUCKETS; ++b)
            if (cnt[b] > 1 && mn[b] != mx[b]) ep += double(cnt[b]) * ((b - 1 + d - 1) / d);
        rows.push_back({d, w, (w + d - 1) / d, ncomp, a.empty() ? 0.0 : ep / a.size(),
                        a.empty() ? 0.0 : double(largest) / a.size()});
    }
    return rows;
}

// ============================================================================
// 11. CSV HELPERS
// ============================================================================

struct Config {
    std::size_t size;
    std::uint64_t low, high;
    std::string pattern;
};

static std::string cfg_cols(const Config& c) {
    std::ostringstream os;
    os << c.size << ',' << c.low << ',' << c.high << ',' << c.pattern;
    return os.str();
}

static std::string algo_cols(const Algo& a) {
    std::ostringstream os;
    os << a.name << ',' << a.family << ',' << a.impl << ',' << a.variant << ',' << a.policy << ','
       << a.digit << ',' << a.threads;
    return os.str();
}

static std::ofstream open_csv(const std::string& path, const std::string& header) {
    std::ofstream f(path, std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << header << '\n';
    f << std::fixed << std::setprecision(6);
    return f;
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static double quantile_of(std::vector<double> v, double q) {  // linear interpolation
    std::sort(v.begin(), v.end());
    const double pos = q * (v.size() - 1);
    const std::size_t i = static_cast<std::size_t>(pos);
    if (i + 1 >= v.size()) return v.back();
    return v[i] + (pos - i) * (v[i + 1] - v[i]);
}

// ============================================================================
// 12. COMMAND LINE
// ============================================================================

struct Args {
    bool quick = false, wide = false, user_threads = false, user_digits = false, skip_memory = false, skip_phases = false, skip_tests = false;
    std::vector<std::size_t> sizes = {100000, 1000000, 10000000};
    std::vector<int> digits = {1, 2, 3, 4, 8};
    std::vector<int> threads;  // default filled in main
    std::vector<Policy> policies = {Policy::Hybrid};
    std::vector<std::string> impls = {"base", "opt"};
    std::vector<std::string> patterns = ALL_PATTERNS;
    int repeats = 20, memory_repeats = 3, phase_repeats = 3;
    std::string output_dir = "benchmark_results_cpp";
};

static void print_help() {
    std::cout <<
        "Usage: radix_bench [options]\n"
        "  --quick                 small pipeline test\n"
        "  --sizes N ...           input sizes (default 100000 1000000 10000000)\n"
        "  --digits D ...          digit widths in bits (default 1 2 3 4 8)\n"
        "  --threads T ...         thread counts (default 1 2 4 8 12 16, capped at #cores)\n"
        "  --policies P ...        hybrid tasks data (default hybrid)\n"
        "  --impl I ...            base opt (default both; opt = improvements 1+2, digits <= 12)\n"
        "  --patterns P ...        subset of random sorted reverse duplicates skewed narrow_range\n"
        "  --wide                  also run the full key range 0..max key\n"
        "  --repeats R             timed repetitions (default 20)\n"
        "  --memory-repeats R      memory repetitions (default 3)\n"
        "  --phase-repeats R       instrumented phase-time repetitions (default 3)\n"
        "  --par-cutoff N          below N keys a parallel kernel runs sequentially (default 65536)\n"
        "  --skip-memory --skip-phases --skip-tests\n"
        "  --output-dir DIR        (default benchmark_results_cpp)\n";
}

static Args parse_args(int argc, char** argv) {
    Args a;
    auto list = [&](int& i) {
        std::vector<std::string> out;
        while (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) out.push_back(argv[++i]);
        if (out.empty()) throw std::invalid_argument(std::string(argv[i]) + " needs values");
        return out;
    };
    auto one = [&](int& i) {
        if (i + 1 >= argc) throw std::invalid_argument(std::string(argv[i]) + " needs a value");
        return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--help" || s == "-h") { print_help(); std::exit(0); }
        else if (s == "--quick") a.quick = true;
        else if (s == "--wide") a.wide = true;
        else if (s == "--skip-memory") a.skip_memory = true;
        else if (s == "--skip-phases") a.skip_phases = true;
        else if (s == "--skip-tests") a.skip_tests = true;
        else if (s == "--sizes") { a.sizes.clear(); for (auto& x : list(i)) a.sizes.push_back(std::stoull(x)); }
        else if (s == "--digits") { a.user_digits = true; a.digits.clear(); for (auto& x : list(i)) a.digits.push_back(std::stoi(x)); }
        else if (s == "--threads") { a.user_threads = true; a.threads.clear(); for (auto& x : list(i)) a.threads.push_back(std::stoi(x)); }
        else if (s == "--patterns") a.patterns = list(i);
        else if (s == "--impl") {
            a.impls = list(i);
            for (auto& x : a.impls)
                if (x != "base" && x != "opt") throw std::invalid_argument("unknown impl " + x);
        }
        else if (s == "--policies") {
            a.policies.clear();
            for (auto& x : list(i)) {
                if (x == "hybrid") a.policies.push_back(Policy::Hybrid);
                else if (x == "tasks") a.policies.push_back(Policy::Tasks);
                else if (x == "data") a.policies.push_back(Policy::Data);
                else throw std::invalid_argument("unknown policy " + x);
            }
        }
        else if (s == "--repeats") a.repeats = std::stoi(one(i));
        else if (s == "--memory-repeats") a.memory_repeats = std::stoi(one(i));
        else if (s == "--phase-repeats") a.phase_repeats = std::stoi(one(i));
        else if (s == "--par-cutoff") g_par_cutoff = std::stoull(one(i));
        else if (s == "--output-dir") a.output_dir = one(i);
        else throw std::invalid_argument("unknown option " + s + " (see --help)");
    }
    for (int d : a.digits)
        if (d < 1 || d > 16) throw std::invalid_argument("digit widths must be in 1..16");
    for (int t : a.threads)
        if (t < 1) throw std::invalid_argument("thread counts must be >= 1");
    for (auto& p : a.patterns)
        if (std::find(ALL_PATTERNS.begin(), ALL_PATTERNS.end(), p) == ALL_PATTERNS.end())
            throw std::invalid_argument("unknown pattern " + p);
    if (a.repeats < 1 || a.memory_repeats < 1 || a.phase_repeats < 1)
        throw std::invalid_argument("repeat counts must be >= 1");
    return a;
}

// ============================================================================
// 13. MAIN EXPERIMENT
// ============================================================================

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    const int procs = omp_get_num_procs();
    if (args.threads.empty()) {
        for (int t : {1, 2, 4, 8, 12, 16}) if (t <= procs) args.threads.push_back(t);
        if (std::find(args.threads.begin(), args.threads.end(), procs) == args.threads.end())
            args.threads.push_back(procs);
    }

    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges = {
        {0, 255}, {0, 100000}, {0, 1000000}, {100000, 1000000}};
    if (args.wide) ranges.push_back({0, static_cast<std::uint64_t>(KEY_MAX)});

    if (args.quick) {
        args.sizes = {10000, 200000};
        if (!args.user_digits) args.digits = {2, 8};
        if (!args.user_threads) args.threads = {1, procs};
        args.patterns = {"random", "duplicates", "skewed"};
        ranges = {{0, 255}, {0, 1000000}};
        args.repeats = 3;
        args.memory_repeats = 1;
        args.phase_repeats = 1;
        args.output_dir += "/quick_test";
    }

    std::string mk = "mkdir \"" + args.output_dir + "\"";
#ifdef _WIN32
    for (char& ch : mk) if (ch == '/') ch = '\\';
    mk += " 2>nul";
#else
    mk = "mkdir -p \"" + args.output_dir + "\"";
#endif
    if (std::system(mk.c_str()) != 0) { /* folder may already exist */ }

    const std::vector<Algo> algos = build_registry(args.digits, args.threads, args.policies, args.impls);

    std::cout << "\n====================================\n"
                 "PARALLEL RADIX SORT BENCHMARK (C++)\n"
                 "====================================\n";
    std::cout << "Key type: " << KEY_BITS << "-bit unsigned | logical processors: " << procs
              << " | omp_get_max_threads: " << omp_get_max_threads() << '\n';
    std::cout << "Implementations: " << algos.size() << " | repeats: " << args.repeats
              << " | par_cutoff: " << g_par_cutoff << '\n';
    const char* bind = std::getenv("OMP_PROC_BIND");
    const char* places = std::getenv("OMP_PLACES");
    std::cout << "OMP_PROC_BIND=" << (bind ? bind : "(unset)")
              << "  OMP_PLACES=" << (places ? places : "(unset)") << '\n';

    if (!args.skip_tests) {
        try {
            verify_algorithms(algos);
        } catch (const std::exception& e) {
            std::cerr << "CORRECTNESS TEST FAILED: " << e.what() << '\n';
            return 2;
        }
    }

    const std::string dir = args.output_dir + "/";
    {
        std::ofstream f(dir + "system_info.csv");
        f << "key,value\n";
        f << "compiler," << __VERSION__ << '\n';
        f << "key_bits," << KEY_BITS << '\n';
        f << "logical_processors," << procs << '\n';
        f << "omp_max_threads," << omp_get_max_threads() << '\n';
        f << "OMP_PROC_BIND," << (bind ? bind : "") << '\n';
        f << "OMP_PLACES," << (places ? places : "") << '\n';
        f << "par_cutoff," << g_par_cutoff << '\n';
        f << "repeats," << args.repeats << '\n';
        f << "memory_repeats," << args.memory_repeats << '\n';
        f << "data_seed,12345\norder_seed,12346\n";
        f << "timing_mode,sorting_only (input copy outside timer)\n";
    }

    const std::string algo_hdr = "algorithm,family,impl,variant,policy,digit_bits,threads";
    const std::string cfg_hdr = "size,low,high,pattern";
    auto f_time = open_csv(dir + "raw_timings.csv", "repetition," + algo_hdr + ",time_ms," + cfg_hdr);
    auto f_mem = open_csv(dir + "raw_memory.csv", "memory_repetition," + algo_hdr +
                                                      ",peak_extra_bytes,peak_extra_bytes_per_key," + cfg_hdr);
    auto f_phase = open_csv(dir + "phase_stats.csv",
                            "repetition," + algo_hdr +
                                ",group_ms,copy_ms,sort_large_ms,sort_small_ms,n_compartments,n_large,"
                                "n_small,small_busy_max_ms,small_busy_mean_ms,small_imbalance," + cfg_hdr);
    auto f_model = open_csv(dir + "model.csv", cfg_hdr +
                                                   ",digit_bits,max_bit_length,c_passes,m_element_passes_per_key,"
                                                   "n_compartments,largest_compartment_fraction");
    auto f_sum = open_csv(dir + "summary.csv",
                          cfg_hdr + "," + algo_hdr +
                              ",median_ms,q1_ms,q3_ms,mkeys_per_s,peak_extra_bytes_per_key,"
                              "rc_speedup,abs_speedup_vs_seq_same_family,rel_speedup_vs_1thread,opt_gain_vs_base,"
                              "parallel_efficiency,speedup_vs_std_sort");

    Rng data_rng(12345), order_rng(12346);
    const std::size_t total = args.sizes.size() * ranges.size() * args.patterns.size();
    std::size_t index = 0;
    const auto run_start = std::chrono::steady_clock::now();

    for (std::size_t size : args.sizes) {
        for (auto [low, high] : ranges) {
            for (const std::string& pattern : args.patterns) {
                ++index;
                const Config cfg{size, low, high, pattern};
                std::cout << "\n[" << index << '/' << total << "] n=" << size << ", range=(" << low
                          << ',' << high << "), pattern=" << pattern << std::flush;

                const std::vector<Key> original = make_input(size, low, high, pattern, data_rng);
                std::vector<Key> expected = original;
                std::sort(expected.begin(), expected.end());
                std::vector<Key> work;
                work.reserve(size);

                auto check = [&](const Algo& al, const char* when) {
                    if (work != expected) {
                        std::cerr << "\nERROR: " << al.name << " wrong result during " << when << '\n';
                        std::exit(3);
                    }
                };

                // ---- warm-up ----------------------------------------------
                {
                    std::vector<std::size_t> order(algos.size());
                    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
                    order_rng.shuffle(order);
                    for (std::size_t k : order) {
                        work.assign(original.begin(), original.end());
                        algos[k].run(work, nullptr);
                        check(algos[k], "warm-up");
                    }
                }

                // ---- timing -----------------------------------------------
                std::vector<std::vector<double>> times(algos.size());
                for (int rep = 1; rep <= args.repeats; ++rep) {
                    std::vector<std::size_t> order(algos.size());
                    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
                    order_rng.shuffle(order);
                    for (std::size_t k : order) {
                        work.assign(original.begin(), original.end());  // outside timer
                        const auto t0 = std::chrono::steady_clock::now();
                        algos[k].run(work, nullptr);
                        const auto t1 = std::chrono::steady_clock::now();
                        check(algos[k], "timing");
                        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        times[k].push_back(ms);
                        f_time << rep << ',' << algo_cols(algos[k]) << ',' << ms << ',' << cfg_cols(cfg) << '\n';
                    }
                }

                // ---- memory (separate pass) -------------------------------
                std::vector<double> mem_bpk(algos.size(), NAN);
                if (!args.skip_memory) {
                    for (std::size_t k = 0; k < algos.size(); ++k) {
                        long long worst = 0;
                        for (int rep = 1; rep <= args.memory_repeats; ++rep) {
                            work.assign(original.begin(), original.end());
                            const long long base = memtrack::reset_peak();
                            algos[k].run(work, nullptr);
                            const long long extra = memtrack::peak.load() - base;
                            check(algos[k], "memory");
                            worst = std::max(worst, extra);
                            f_mem << rep << ',' << algo_cols(algos[k]) << ',' << extra << ','
                                  << (size ? double(extra) / size : 0.0) << ',' << cfg_cols(cfg) << '\n';
                        }
                        mem_bpk[k] = size ? double(worst) / size : 0.0;
                    }
                }

                // ---- phase times / load balance (separate pass) -----------
                if (!args.skip_phases) {
                    for (std::size_t k = 0; k < algos.size(); ++k) {
                        if (algos[k].family != "compartment" || algos[k].variant != "par") continue;
                        for (int rep = 1; rep <= args.phase_repeats; ++rep) {
                            work.assign(original.begin(), original.end());
                            PhaseStats st;
                            algos[k].run(work, &st);
                            check(algos[k], "phase measurement");
                            const double imb = st.small_busy_mean_ms > 0
                                                   ? st.small_busy_max_ms / st.small_busy_mean_ms
                                                   : NAN;
                            f_phase << rep << ',' << algo_cols(algos[k]) << ',' << st.group_ms << ','
                                    << st.copy_ms << ',' << st.sort_large_ms << ',' << st.sort_small_ms << ','
                                    << st.n_compartments << ',' << st.n_large << ',' << st.n_small << ','
                                    << st.small_busy_max_ms << ',' << st.small_busy_mean_ms << ',' << imb
                                    << ',' << cfg_cols(cfg) << '\n';
                        }
                    }
                }

                // ---- model inputs on the exact timed data -----------------
                for (const ModelRow& r : model_inputs(original, args.digits))
                    f_model << cfg_cols(cfg) << ',' << r.d << ',' << r.w << ',' << r.c << ',' << r.m << ','
                            << r.n_comp << ',' << r.largest_frac << '\n';

                // ---- summary -----------------------------------------------
                std::vector<double> med(algos.size());
                std::map<std::string, std::size_t> by_name;
                for (std::size_t k = 0; k < algos.size(); ++k) {
                    med[k] = median_of(times[k]);
                    by_name[algos[k].name] = k;
                }
                auto med_of = [&](const std::string& nm) -> double {
                    auto it = by_name.find(nm);
                    return it == by_name.end() ? NAN : med[it->second];
                };
                const double std_med = med_of("std::sort");

                auto med_at = [&](long k) -> double { return k < 0 ? NAN : med[static_cast<std::size_t>(k)]; };
                for (std::size_t k = 0; k < algos.size(); ++k) {
                    const Algo& al = algos[k];
                    double rc = NAN, abs_sp = NAN, rel_sp = NAN, eff = NAN, gain = NAN;
                    // compartment vs conventional: same impl, variant, digit, threads
                    if (al.family == "compartment")
                        rc = med_at(find_algo(algos, "radix", al.variant, "-", al.digit, al.threads, al.impl)) / med[k];
                    if (al.variant == "par") {
                        long seq_k, one_k;
                        if (al.family == "radix" || al.family == "compartment") {
                            seq_k = find_algo(algos, al.family, "seq", "-", al.digit, 1, al.impl);
                            one_k = find_algo(algos, al.family, "par", al.policy, al.digit, 1, al.impl);
                        } else {
                            seq_k = find_algo(algos, "std_sort", "seq", "-", 0, 1, "base");
                            one_k = find_algo(algos, "gnu_parallel_sort", "par", "-", 0, 1, "base");
                        }
                        abs_sp = med_at(seq_k) / med[k];
                        rel_sp = med_at(one_k) / med[k];
                        eff = abs_sp / al.threads;
                    }
                    if (al.impl == "opt")  // how much the improvements helped this sort
                        gain = med_at(find_algo(algos, al.family, al.variant, al.policy, al.digit, al.threads, "base")) / med[k];
                    f_sum << cfg_cols(cfg) << ',' << algo_cols(al) << ',' << med[k] << ','
                          << quantile_of(times[k], 0.25) << ',' << quantile_of(times[k], 0.75) << ','
                          << (med[k] > 0 ? size / (med[k] * 1e3) : NAN) << ',' << mem_bpk[k] << ',' << rc
                          << ',' << abs_sp << ',' << rel_sp << ',' << gain << ',' << eff << ',' << std_med / med[k] << '\n';
                }
                f_time.flush(); f_mem.flush(); f_phase.flush(); f_model.flush(); f_sum.flush();

                // ---- console summary ---------------------------------------
                const int tmax = *std::max_element(args.threads.begin(), args.threads.end());
                const std::string TM = std::to_string(tmax);
                std::cout << std::fixed << std::setprecision(2);
                const std::string pol0 = policy_name(args.policies[0]);
                for (const std::string& im : args.impls) {
                    for (int d : args.digits) {
                        const long rs = find_algo(algos, "radix", "seq", "-", d, 1, im);
                        const long cs = find_algo(algos, "compartment", "seq", "-", d, 1, im);
                        const long rp = find_algo(algos, "radix", "par", "-", d, tmax, im);
                        const long cp = find_algo(algos, "compartment", "par", pol0, d, tmax, im);
                        if (rs < 0 || cs < 0) continue;
                        std::cout << "\n  " << im << " d=" << d << ": R/C seq " << med_at(rs) / med_at(cs)
                                  << "x | R/C t" << TM << ' ' << med_at(rp) / med_at(cp)
                                  << "x | par speedup R " << med_at(rs) / med_at(rp)
                                  << "x, C " << med_at(cs) / med_at(cp) << 'x';
                    }
                }
                std::cout << "\n  std::sort " << std_med << " ms | gnu-par-sort-t" << TM << ' '
                          << med_of("gnu-par-sort-t" + TM) << " ms";
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
                std::cout << "  [elapsed " << std::setprecision(0) << el << " s]" << std::flush;
            }
        }
    }

    std::cout << "\n\n====================================\nEXPERIMENT COMPLETED\n"
                 "====================================\nResults in: "
              << args.output_dir
              << "\n  raw_timings.csv, raw_memory.csv, phase_stats.csv, model.csv, summary.csv, system_info.csv\n";
    return 0;
}