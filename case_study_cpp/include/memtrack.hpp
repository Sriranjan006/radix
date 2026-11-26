// memtrack.hpp - C++ counterpart of tracemalloc.
// memtrack.cpp replaces global operator new/delete. While tracking is ON it
// keeps the number of live heap bytes and their peak, exactly like
// tracemalloc.start() / get_traced_memory() / stop(). While OFF (all timing
// runs) the only cost is one predictable branch per allocation, identical
// for every algorithm.
#pragma once
#include <cstddef>
namespace memtrack {
void start();                                   // reset counters, begin tracking
void get(size_t& current_bytes, size_t& peak_bytes);
void stop();
}
