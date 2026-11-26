# C++ port of the radix-sort benchmark (code.py, case_study_1.py, parallel_model_1.py)

Faithful C++17 port. Algorithms, inputs, timing protocol and outputs follow the
Python scripts; nothing was tuned or "optimised" for either side.

## Build and run
    make                      # builds bin/benchmark, bin/case_study, bin/parallel_model  (g++ -O2)
    make check                # proves inputs/order/pivots are IDENTICAL to code.py (needs python3)

    ./bin/benchmark --quick                      # small pipeline test
    ./bin/benchmark                              # full run, sorting_only mode
    ./bin/benchmark --mode end_to_end
    ./bin/benchmark --sizes 10000 --repeats 20 --memory-repeats 5 --output-dir results

    ./bin/case_study     --data data/linux_v6_6_file_sizes.txt --out tables
    ./bin/parallel_model --data data/linux_v6_6_file_sizes.txt --out tables --json parallel.json

Outputs have the same names/columns as the Python scripts:
raw_timings.csv, raw_memory.csv, summary.csv, tables/case_study.tex,
tables/case_macros.tex, tables/case_study.json, tables/parallel.tex, parallel.json.
For stable timings run on an idle machine, pinned to one core (`taskset -c 2 ./bin/benchmark`).

## Layout
    include/pyrandom.hpp   bit-exact Python random.Random (MT19937, str/int seeding via SHA-512, randint, shuffle)
    include/sorts.hpp      the nine algorithms (R1-3, C1-3, QS, MS, PS)
    include/inputs.hpp     config_rng() / make_input()
    include/memtrack.hpp, src/memtrack.cpp   allocation counter = tracemalloc equivalent
    src/benchmark.cpp      port of code.py        src/case_study.cpp     port of case_study_1.py
    src/parallel_model.cpp port of parallel_model_1.py
    tests/                 RNG cross-check against the original code.py
    python_reference/      your three original scripts, UNMODIFIED
    data/                  linux_v6_6_file_sizes.txt (81,703 sizes)

## What is identical to the Python protocol
* Same inputs, element for element: Python's RNG is re-implemented exactly, and `make check`
  compares 72 generated arrays, the algorithm-shuffle order, quick-sort pivots, etc. with code.py.
* Same per-configuration seeds, ORDER_SEED = 12346, shuffled algorithm order every repetition + shuffled warm-up.
* Validation outside the timer for every method; previous vectors freed before the timer starts;
  every measured result compared with the expected sorted array; memory measured in separate runs.
* sorting_only / end_to_end modes, medians over repetitions, max peak memory, same CSV columns.
* Algorithms are line-by-line ports: same buffers, same stable counting passes, same
  leading-bit skip in compartments, same random median-of-3 quick-sort pivot (same pivot sequence
  as Python), same bottom-up merge sort. The built-in `sorted()` is std::sort on a fresh copy
  (new output vector, input untouched, copy inside the timer, as in Python).

## Unavoidable language differences (please mention in the paper)
1. Python ints are arbitrary precision; C++ uses int64_t. Keys here are < 2^63, so results are the same.
2. Python `sorted()` is Timsort; C++ baseline is std::sort (introsort). Swap in std::stable_sort in
   `builtin_sorted()` (sorts.hpp) if you prefer a stable baseline.
3. Compartments are stored in an array indexed by bit length (Python used a dict) and the final
   concatenation writes straight into the input vector (Python built a temporary list, then copied).
4. Memory: tracemalloc counts Python objects; memtrack counts every `operator new` byte.
   Absolute MB are therefore not comparable with the Python tables (8 B/key here), only relative sizes are.
5. The overhead constant H = 0.66 was FITTED on Python timings. It is kept as the default so nothing is
   silently changed, but for C++ timings it must be refitted: `--H <value>` (case_study, parallel_model).
   The compartment gain depends on language/compiler/CPU, so C++ speedups will differ from the Python ones.
