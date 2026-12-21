// The read gate (include/pycauset/core/ReadGate.hpp): page protection and a fault handler that
// counts reads through a first-in, first-out window of accessible pages.
#include "pycauset/core/ReadGate.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#endif

namespace pycauset::core::read_gate {

#if defined(__linux__)
namespace {

// The system's page. (Not larger blocks: a mirror tile's runs are a page long, ooc/MirrorTiles.hpp,
// so a 16 KB block is shared by four bands and the gate would fail every tiled route.)
constexpr uintptr_t kPage = 4096;

struct Range {
    uintptr_t begin = 0;  // page aligned
    uint64_t pages = 0;
    uint64_t first = 0;   // index of its first page among all gated pages
};

// Process-wide state (a .cpp: CLAUDE.md's Windows rule; one gate at a time). Every vector is
// sized in start(), so the handler allocates nothing.
std::vector<Range> g_ranges;
std::vector<uint8_t> g_open, g_seen;  // per page: accessible now, read at least once
std::vector<uint64_t> g_ring;         // the window: page indices, oldest at g_head
uint64_t g_head = 0, g_held = 0, g_last = ~uint64_t{0}, g_cap = 0;
Counts g_counts;
bool g_active = false;
std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
struct sigaction g_prev {};

uintptr_t page_addr(uint64_t p) {
    for (const Range& r : g_ranges)
        if (p >= r.first && p < r.first + r.pages) return r.begin + (p - r.first) * kPage;
    return 0;
}

bool find(uintptr_t a, uint64_t& p) {
    for (const Range& r : g_ranges)
        if (a >= r.begin && a < r.begin + r.pages * kPage) {
            p = r.first + (a - r.begin) / kPage;
            return true;
        }
    return false;
}

void open_all() {
    for (const Range& r : g_ranges)
        if (r.pages) mprotect(reinterpret_cast<void*>(r.begin), r.pages * kPage, PROT_READ | PROT_WRITE);
}

void chain(int sig, siginfo_t* info, void* ctx) {
    if (g_prev.sa_flags & SA_SIGINFO) {
        if (g_prev.sa_sigaction) return g_prev.sa_sigaction(sig, info, ctx);
    } else if (g_prev.sa_handler != SIG_IGN && g_prev.sa_handler != SIG_DFL && g_prev.sa_handler) {
        return g_prev.sa_handler(sig);
    }
    // Default action: restore it and return; the fault repeats and terminates as without the gate.
    signal(sig, SIG_DFL);
}

void on_fault(int sig, siginfo_t* info, void* ctx) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(info->si_addr);
    uint64_t p = 0;
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    if (!g_active || !find(a, p)) {
        g_lock.clear(std::memory_order_release);
        // Not a gated page (or the gate just stopped and gave every page back: the access retries).
        if (g_active || !find(a, p)) chain(sig, info, ctx);
        return;
    }
    if (!g_open[p]) {  // (open: another thread gave it back between its fault and this one)
        mprotect(reinterpret_cast<void*>(a & ~(kPage - 1)), kPage, PROT_READ | PROT_WRITE);
        g_open[p] = 1;
        ++g_counts.faults;
        if (!g_seen[p]) g_seen[p] = 1, ++g_counts.distinct;
        if (p != g_last + 1) ++g_counts.jumps;
        g_last = p;
        const uint64_t w = g_ring.size();
        if (g_held == w) {  // the window is full: its oldest page is taken away
            const uint64_t q = g_ring[g_head];
            g_head = (g_head + 1) % w;
            --g_held;
            g_open[q] = 0;
            mprotect(reinterpret_cast<void*>(page_addr(q)), kPage, PROT_NONE);
        }
        g_ring[(g_head + g_held) % w] = p;
        ++g_held;
        if (g_counts.faults >= g_cap) {  // reads enough to fail: stop counting, run at RAM speed
            g_counts.capped = true;
            open_all();
            std::fill(g_open.begin(), g_open.end(), uint8_t{1});
            g_held = 0;
            g_ring.assign(g_ring.size(), 0);
            g_cap = ~uint64_t{0};
        }
    }
    g_lock.clear(std::memory_order_release);
}

}  // namespace

bool supported() { return true; }

void start(const std::vector<Region>& regions, double window, double cap) {
    if (g_active) throw std::runtime_error("read gate: already started");
    g_ranges.clear();
    uint64_t total = 0;
    for (const Region& r : regions) {
        const uintptr_t b = (reinterpret_cast<uintptr_t>(r.begin) + kPage - 1) & ~(kPage - 1);
        const uintptr_t e = (reinterpret_cast<uintptr_t>(r.begin) + r.bytes) & ~(kPage - 1);
        if (e <= b) continue;
        bool shared = false;  // (two views of one storage: one range)
        for (const Range& q : g_ranges) shared |= q.begin == b;
        if (shared) continue;
        g_ranges.push_back(Range{b, (e - b) / kPage, total});
        total += (e - b) / kPage;
    }
    g_open.assign(total, 0);
    g_seen.assign(total, 0);
    // (At least 256 pages (1 MB): a small storage, a diagonal, fits; every line across a gated stored
    // order touches more stored rows than that.)
    g_ring.assign(std::max<uint64_t>(static_cast<uint64_t>(window * static_cast<double>(total)), 256), 0);
    g_head = g_held = 0;
    g_last = ~uint64_t{0};
    g_cap = static_cast<uint64_t>(std::max(1.0, cap * static_cast<double>(total)));
    g_counts = Counts{};
    g_counts.stored_pages = total;
    struct sigaction sa {};
    sa.sa_sigaction = &on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &g_prev) != 0) throw std::runtime_error("read gate: sigaction failed");
    g_active = true;
    for (const Range& r : g_ranges)
        if (mprotect(reinterpret_cast<void*>(r.begin), r.pages * kPage, PROT_NONE) != 0) {
            g_active = false;
            open_all();
            sigaction(SIGSEGV, &g_prev, nullptr);
            throw std::runtime_error(std::string("read gate: mprotect failed: ") + std::strerror(errno));
        }
}

Counts stop() {
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    const bool was = g_active;
    if (was) open_all();
    g_active = false;
    g_lock.clear(std::memory_order_release);
    if (was) sigaction(SIGSEGV, &g_prev, nullptr);
    Counts c = g_counts;
    g_ranges.clear();
    return c;
}

#else

bool supported() { return false; }
void start(const std::vector<Region>&, double, double) {
    throw std::runtime_error("read gate: Linux only (page protection and a fault handler)");
}
Counts stop() { return Counts{}; }

#endif

}  // namespace pycauset::core::read_gate
