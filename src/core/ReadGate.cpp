// The read gate (include/pycauset/core/ReadGate.hpp): page protection and a fault handler that
// counts reads through a first-in, first-out window of accessible pages. The counting is one code
// for every system; only taking a page away / giving it back and catching the fault differ
// (mprotect and SIGSEGV on Linux, VirtualProtect and a vectored exception handler on Windows).
#include "pycauset/core/ReadGate.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#define PYCAUSET_READ_GATE 1
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define PYCAUSET_READ_GATE 1
#endif

namespace pycauset::core::read_gate {

#if defined(PYCAUSET_READ_GATE)
namespace {

// The system's page (4 KB on both). (Not larger blocks: a mirror tile's runs are a page long,
// math/Access.hpp, so a 16 KB block is shared by four bands and the gate would fail every tiled route.)
constexpr uintptr_t kPage = 4096;

struct Range {
    uintptr_t begin = 0;  // page aligned
    uint64_t pages = 0;
    uint64_t first = 0;   // index of its first page among all gated pages
#if defined(_WIN32)
    DWORD access = PAGE_READWRITE;  // its protection before the gate, given back as it was
#endif
};

// Process-wide state (a .cpp: CLAUDE.md's Windows rule; one gate at a time). Every vector is
// sized in start(), so the handler allocates nothing.
std::vector<Range> g_ranges;
std::vector<uint8_t> g_open, g_seen;  // per page: accessible now, read at least once
std::vector<uint64_t> g_ring;         // the window: page indices, oldest at g_head
std::vector<uint64_t> g_range_faults; // per range
std::vector<size_t> g_region_range;   // per region given to start(): its range
uint64_t g_head = 0, g_held = 0, g_last = ~uint64_t{0}, g_cap = 0;
Counts g_counts;
std::atomic<bool> g_active{false};  // (atomic: covers() reads it without the lock)
std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
std::atomic<double> g_declared{0.0};  // (Counts::declared: plans are made outside the fault handler)

// --- The system's part: a page range taken away or given back. ---
#if defined(__linux__)
bool set_access(const Range&, uintptr_t a, uint64_t bytes, bool open) {
    return mprotect(reinterpret_cast<void*>(a), bytes, open ? PROT_READ | PROT_WRITE : PROT_NONE) == 0;
}
std::string last_error() { return std::strerror(errno); }
#else
bool set_access(const Range& r, uintptr_t a, uint64_t bytes, bool open) {
    DWORD old = 0;
    return VirtualProtect(reinterpret_cast<void*>(a), bytes, open ? r.access : PAGE_NOACCESS, &old) != 0;
}
std::string last_error() { return "error " + std::to_string(GetLastError()); }
#endif

const Range* range_of_page(uint64_t p) {
    for (const Range& r : g_ranges)
        if (p >= r.first && p < r.first + r.pages) return &r;
    return nullptr;
}

const Range* find(uintptr_t a, uint64_t& p) {
    for (const Range& r : g_ranges)
        if (a >= r.begin && a < r.begin + r.pages * kPage) {
            p = r.first + (a - r.begin) / kPage;
            return &r;
        }
    return nullptr;
}

void open_all() {
    for (const Range& r : g_ranges)
        if (r.pages) set_access(r, r.begin, r.pages * kPage, true);
}

// A fault at address a. False when it is not the gate's: the system's own handling goes on.
bool on_fault(uintptr_t a) {
    uint64_t p = 0;
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    const Range* r = g_active ? find(a, p) : nullptr;
    if (!r) {
        g_lock.clear(std::memory_order_release);
        // Not a gated page, or the gate just stopped and gave every page back: the access retries.
        return !g_active && find(a, p);
    }
    if (!g_open[p]) {  // (open: another thread gave it back between its fault and this one)
        set_access(*r, a & ~(kPage - 1), kPage, true);
        g_open[p] = 1;
        ++g_counts.faults;
        ++g_range_faults[static_cast<size_t>(r - g_ranges.data())];
        if (!g_seen[p]) g_seen[p] = 1, ++g_counts.distinct;
        if (p != g_last + 1) ++g_counts.jumps;
        g_last = p;
        const uint64_t w = g_ring.size();
        if (g_held == w) {  // the window is full: its oldest page is taken away
            const uint64_t q = g_ring[g_head];
            g_head = (g_head + 1) % w;
            --g_held;
            g_open[q] = 0;
            const Range* rq = range_of_page(q);
            set_access(*rq, rq->begin + (q - rq->first) * kPage, kPage, false);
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
    return true;
}

// --- The system's part: the fault hook. ---
#if defined(__linux__)
struct sigaction g_prev {};

void chain(int sig, siginfo_t* info, void* ctx) {
    if (g_prev.sa_flags & SA_SIGINFO) {
        if (g_prev.sa_sigaction) return g_prev.sa_sigaction(sig, info, ctx);
    } else if (g_prev.sa_handler != SIG_IGN && g_prev.sa_handler != SIG_DFL && g_prev.sa_handler) {
        return g_prev.sa_handler(sig);
    }
    // Default action: restore it and return; the fault repeats and terminates as without the gate.
    signal(sig, SIG_DFL);
}

void on_signal(int sig, siginfo_t* info, void* ctx) {
    if (!on_fault(reinterpret_cast<uintptr_t>(info->si_addr))) chain(sig, info, ctx);
}

void hook() {
    struct sigaction sa {};
    sa.sa_sigaction = &on_signal;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &g_prev) != 0) throw std::runtime_error("read gate: sigaction failed");
}
void unhook() { sigaction(SIGSEGV, &g_prev, nullptr); }
#else
PVOID g_handler = nullptr;

LONG CALLBACK on_exception(PEXCEPTION_POINTERS e) {
    const EXCEPTION_RECORD* x = e->ExceptionRecord;
    if (x->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || x->NumberParameters < 2)
        return EXCEPTION_CONTINUE_SEARCH;
    return on_fault(static_cast<uintptr_t>(x->ExceptionInformation[1])) ? EXCEPTION_CONTINUE_EXECUTION
                                                                       : EXCEPTION_CONTINUE_SEARCH;
}

void hook() {
    g_handler = AddVectoredExceptionHandler(1, &on_exception);  // first, before any other handler
    if (!g_handler) throw std::runtime_error("read gate: AddVectoredExceptionHandler failed");
}
void unhook() {
    if (g_handler) RemoveVectoredExceptionHandler(g_handler);
    g_handler = nullptr;
}
#endif

}  // namespace

bool supported() { return true; }

void start(const std::vector<Region>& regions, double window, double cap) {
    if (g_active) throw std::runtime_error("read gate: already started");
    g_ranges.clear();
    uint64_t total = 0;
    g_region_range.clear();
    for (const Region& r : regions) {
        const uintptr_t b = (reinterpret_cast<uintptr_t>(r.begin) + kPage - 1) & ~(kPage - 1);
        const uintptr_t e = (reinterpret_cast<uintptr_t>(r.begin) + r.bytes) & ~(kPage - 1);
        g_region_range.push_back(SIZE_MAX);
        if (e <= b) continue;
        bool shared = false;  // (two views of one storage: one range)
        for (size_t q = 0; q < g_ranges.size(); ++q)
            if (g_ranges[q].begin == b) shared = true, g_region_range.back() = q;
        if (shared) continue;
        g_region_range.back() = g_ranges.size();
        Range g{b, (e - b) / kPage, total};
#if defined(_WIN32)
        MEMORY_BASIC_INFORMATION mi{};  // (RAM storage: one protection, read-write)
        if (VirtualQuery(reinterpret_cast<void*>(b), &mi, sizeof(mi)) && mi.Protect) g.access = mi.Protect;
#endif
        g_ranges.push_back(g);
        total += (e - b) / kPage;
    }
    g_open.assign(total, 0);
    g_seen.assign(total, 0);
    g_range_faults.assign(g_ranges.size(), 0);
    // (At least 256 pages (1 MB): a small storage, a diagonal, fits; every line across a gated stored
    // order touches more stored rows than that.)
    g_ring.assign(std::max<uint64_t>(static_cast<uint64_t>(window * static_cast<double>(total)), 256), 0);
    g_head = g_held = 0;
    g_last = ~uint64_t{0};
    g_cap = static_cast<uint64_t>(std::max(1.0, cap * static_cast<double>(total)));
    g_counts = Counts{};
    g_counts.stored_pages = total;
    g_declared = 0.0;
    hook();
    g_active = true;
    for (const Range& r : g_ranges)
        if (!set_access(r, r.begin, r.pages * kPage, false)) {
            const std::string why = last_error();
            g_active = false;
            open_all();
            unhook();
            throw std::runtime_error("read gate: page protection failed: " + why);
        }
}

Counts stop() {
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    const bool was = g_active;
    if (was) open_all();
    g_active = false;
    g_lock.clear(std::memory_order_release);
    if (was) unhook();
    Counts c = g_counts;
    c.declared = g_declared.load();
    for (const size_t q : g_region_range) c.per_region.push_back(q < g_range_faults.size() ? g_range_faults[q] : 0);
    g_ranges.clear();
    return c;
}

void declare(double passes) {
    if (!g_active.load(std::memory_order_acquire)) return;
    double now = g_declared.load(std::memory_order_relaxed);
    while (passes > now && !g_declared.compare_exchange_weak(now, passes, std::memory_order_relaxed)) {
    }
}

bool covers(const void* p, size_t bytes) {
    // (No gate running, the usual case: no lock. Every Plan::of asks.)
    if (!g_active.load(std::memory_order_acquire)) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    bool out = false;
    if (g_active)
        for (const Range& r : g_ranges) out |= a < r.begin + r.pages * kPage && r.begin < a + bytes;
    g_lock.clear(std::memory_order_release);
    return out;
}

#else

bool supported() { return false; }
void start(const std::vector<Region>&, double, double) {
    throw std::runtime_error("read gate: Linux and Windows only (page protection and a fault handler)");
}
bool covers(const void*, size_t) { return false; }
Counts stop() { return Counts{}; }
void declare(double) {}

#endif

}  // namespace pycauset::core::read_gate
