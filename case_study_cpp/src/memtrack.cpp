#include "memtrack.hpp"
#include <cstdlib>
#include <new>

namespace {
bool g_on = false;
size_t g_cur = 0, g_peak = 0;
struct alignas(16) Header { size_t size; size_t tracked; };   // 16 bytes, keeps 16-byte alignment
}

namespace memtrack {
void start() { g_cur = 0; g_peak = 0; g_on = true; }
void get(size_t& c, size_t& p) { c = g_cur; p = g_peak; }
void stop() { g_on = false; }
}

void* operator new(std::size_t n) {
    void* raw = std::malloc(n + sizeof(Header));
    if (!raw) throw std::bad_alloc();
    Header* h = static_cast<Header*>(raw);
    h->size = n;
    h->tracked = g_on ? 1 : 0;
    if (g_on) { g_cur += n; if (g_cur > g_peak) g_peak = g_cur; }
    return h + 1;
}
void operator delete(void* p) noexcept {
    if (!p) return;
    Header* h = static_cast<Header*>(p) - 1;
    if (h->tracked && g_on) g_cur -= h->size;
    std::free(h);
}
void operator delete(void* p, std::size_t) noexcept { operator delete(p); }
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete[](void* p) noexcept { operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { operator delete(p); }
