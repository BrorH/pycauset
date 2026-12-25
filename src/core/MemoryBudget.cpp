// The memory budget; see include/pycauset/core/MemoryBudget.hpp.
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/BufferPool.hpp"

#include "pycauset/core/Errors.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/WriteBehind.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace pycauset::core::budget {

namespace {
std::atomic<uint64_t> g_claimed{0};
std::atomic<uint64_t> g_held[3]{0, 0, 0};  // Held::dirty, Held::resident, Held::closing
std::atomic<uint64_t> g_limit{0};
thread_local int64_t t_request = -1;

// The live claims made for a mapped range's pages (Claim's `pages`): few, one per running plan.
std::mutex g_ranged_mutex;
std::vector<const Claim*> g_ranged;

uint64_t less(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// The pool's lent bytes when the running calls' claims began (the first of them): what the pool
// lends past it is taken as theirs, in the private memory already.
std::mutex g_base_mutex;
uint64_t g_lent_base = 0;

uint64_t claimed_untaken();

// The governor's figure less what is kept back, capped by the limit less what the process holds.
// Private allocations (PyCauset's objects and working memory) ask the commit room, file pages the
// available memory (MemoryGovernor::get_commit_room: the two differ on Windows only). Clean pages
// of a mapped file are the system's cache, reclaimed for free, not PyCauset's memory: the limit
// does not cap them (it caps what PyCauset holds; set_memory_limit(1) made every pass of a file
// that fits evict it and read it again). The machine's figure (a container's limit included,
// MemoryGovernor) still does; tests imitate a full machine with _set_available_override.
enum class For { allocations, file_pages, clean_pages };
// What the memory limit leaves PyCauset to take (no limit: everything).
uint64_t under_limit() {
    const uint64_t cap = g_limit.load(std::memory_order_relaxed);
    if (cap == 0) return UINT64_MAX;
    return less(cap, MemoryGovernor::instance().read_pressure().process_private + claimed_untaken());
}
uint64_t free_less(uint64_t keep, For what = For::allocations) {
    const MemoryGovernor& g = MemoryGovernor::instance();
    const uint64_t avail = less(what == For::allocations ? g.get_commit_room() : g.get_available_system_ram(), keep);
    return what == For::clean_pages ? avail : std::min(avail, under_limit());
}
}  // namespace

uint64_t held(Held kind) { return g_held[static_cast<int>(kind)].load(std::memory_order_relaxed); }
void hold(Held kind, uint64_t bytes) { g_held[static_cast<int>(kind)].store(bytes, std::memory_order_relaxed); }

namespace {
std::atomic<int> g_governing{0};
}  // namespace

void plan_governs(int delta) { g_governing.fetch_add(delta, std::memory_order_relaxed); }

bool calls_running() {
    return g_governing.load(std::memory_order_relaxed) > 0 || g_claimed.load(std::memory_order_relaxed) > 0;
}

uint64_t claimed() {
    return g_claimed.load(std::memory_order_relaxed) + held(Held::dirty) + held(Held::resident) + held(Held::closing);
}

namespace {
// claimed() with the running calls' claims counted past what they have taken from the pool: their
// buffers are in the process's private memory once taken, and counted twice under a limit, an LU
// at n = 6,000 under 800 MB left its files no room, so each write-behind pass dropped the
// operand's pages and the factor faulted them back (1.5 s against 1.2; 106k faults a call against
// 25k). Allocations other than the calls' own in the meantime are taken as theirs too, at most
// the claims: the limit stays a bound on what PyCauset takes, the machine's figure the hard one.
uint64_t claimed_untaken() {
    const uint64_t calls = g_claimed.load(std::memory_order_relaxed);
    uint64_t base;
    {
        std::lock_guard<std::mutex> lock(g_base_mutex);
        base = g_lent_base;
    }
    const uint64_t taken = std::min(calls, less(pool_in_use(), base));
    return calls - taken + held(Held::dirty) + held(Held::resident) + held(Held::closing);
}
}  // namespace

bool known() { return MemoryGovernor::instance().get_available_system_ram() != 0; }

namespace {
// What the available figure is still to lose to the claims and the held memory: the held resident
// parts (Windows) less what of them is in memory already, which is outside the figure. The one
// rule of room(), the export check and keep_resident. Counted twice, writing a 28.8 GB operand left 0.8 GB of room with 13 GB free
// (its 10.5 GB of resident pages taken off again) and every call past RAM after it was refused.
// The cap still counts them in full: they are pages PyCauset holds.
// The closing temporaries' pages are such pages too (resident file pages until their mapping
// goes): counted in full, a call straight after `del` of a large result found no room.
uint64_t kept_back() {
    const uint64_t in_memory = std::min(held(Held::resident) + held(Held::closing),
                                        MemoryGovernor::instance().read_pressure().process_file_resident);
    return less(claimed(), in_memory);
}
}  // namespace

uint64_t room() { return free_less(MemoryGovernor::instance().get_safety_margin() + kept_back()); }

uint64_t machine_room() {
    const MemoryGovernor& g = MemoryGovernor::instance();
    return less(g.get_commit_room(), g.get_safety_margin());
}

uint64_t room_for_files() { return free_less(MemoryGovernor::instance().get_safety_margin(), For::file_pages); }

uint64_t room_giving_back_files() {
    const uint64_t mine = MemoryGovernor::instance().read_pressure().process_file_resident;
    return std::min(std::max(room_for_files(), mine), under_limit());  // (the pages are no room under the limit)
}

uint64_t room_for_held() {
    // (The closing temporaries are not the write-behind's to give back.)
    return free_less(MemoryGovernor::instance().get_safety_margin() + g_claimed.load(std::memory_order_relaxed) +
                         held(Held::closing),
                     For::file_pages);
}

namespace {
// The memory kept back: the reserve, or for an export (Margin::half) half of it, at most half the
// default one (10% of the RAM, at most 2 GiB): a larger reserve set for PyCauset's own objects
// does not refuse a small export (157).
uint64_t margin_of(Margin margin) {
    const MemoryGovernor& g = MemoryGovernor::instance();
    if (margin == Margin::reserve) return g.get_safety_margin();
    return std::min({g.get_safety_margin(), g.get_total_system_ram() / 10, uint64_t{2} << 30}) / 2;
}
}  // namespace

bool fits(uint64_t bytes, Margin margin) {
    if (margin == Margin::half && bytes < kSmallBytes) return true;  // a small export: as a small object's placement
    return bytes < free_less(margin_of(margin) + kept_back());
}

std::string human(double b) {
    char out[32];
    if (b >= 1e9) std::snprintf(out, sizeof out, "%.1f GB", b / 1e9);
    else if (b >= 1e6) std::snprintf(out, sizeof out, "%.0f MB", b / 1e6);
    else std::snprintf(out, sizeof out, "%.0f bytes", b);
    return out;
}

void refuse(const std::string& what, uint64_t need, const char* why, const char* hint, Margin margin, uint64_t extra) {
    const MemoryGovernor& g = MemoryGovernor::instance();
    const uint64_t keep = margin_of(margin), ours = kept_back();
    const uint64_t free_now = g.get_commit_room();
    const uint64_t machine = less(free_now, keep + ours);
    const uint64_t cap = limit();
    const uint64_t holds = g.read_pressure().process_private + claimed();
    const uint64_t under_cap = less(cap, holds);
    const bool by_limit = cap != 0 && under_cap < machine;
    const uint64_t room_now = (by_limit ? under_cap : machine) + extra;
    auto h = [](uint64_t b) { return human(static_cast<double>(b)); };
    std::string msg = what + ": needs about " + h(need) + " of RAM";
    if (*why) msg += std::string(" (") + why + ")";
    msg += ", and about " + h(room_now) + " is free for it: ";
    const std::string machine_text = "the machine's free memory (" + h(free_now) + ") less the reserve kept for the system (" +
                                     h(keep) + ")" + (ours ? " and the " + h(ours) + " running calls hold" : std::string());
    // How much of what the process holds is PyCauset's: its storage and scratch from the pool
    // (the objects alive, the operands a pending result keeps included) and what running calls
    // claim or the engine holds. Said on both bounds: under the machine's alone, a solve refused
    // with 637 MB held by a pending `A + A.T`'s operand gave no hint of it (catalog 724).
    const uint64_t priv = g.read_pressure().process_private, mine = std::min(priv, pool_in_use());
    const std::string share = h(mine + claimed()) + " of it is PyCauset's storage, scratch and held memory (a pending " +
                              "result's operands included), " + h(less(priv, mine)) + " Python's, NumPy's and other libraries'";
    if (by_limit)
        msg += "set_memory_limit(" + h(cap) + ") less the " + h(holds) + " the process holds bounds it (the limit counts " +
               "the whole process: " + share + "; " + machine_text + " would leave " + h(machine) +
               "); refused, nothing was allocated";
    else
        msg += machine_text + " bounds it" +
               (cap ? " (set_memory_limit(" + h(cap) + ") would leave " + h(under_cap) + ")" : std::string()) +
               "; the process holds " + h(holds) + ", " + share + "; refused rather than swap the machine, nothing was allocated";
    if (*hint) msg += std::string(". ") + hint;
    throw pycauset::storage_error(msg);
}

void set_limit(uint64_t bytes) { g_limit.store(bytes, std::memory_order_relaxed); }
uint64_t limit() { return g_limit.load(std::memory_order_relaxed); }

int64_t set_thread_request(int64_t ram_up_to) {
    const int64_t previous = t_request;
    t_request = ram_up_to == kInRam ? kInRam : ram_up_to < 0 ? -1 : ram_up_to;
    return previous;
}
int64_t thread_request() { return t_request; }

bool place_in_ram(uint64_t bytes, bool claimed) {
    if (t_request >= 0 && bytes > static_cast<uint64_t>(t_request)) return false;
    if (claimed || t_request == kInRam) return true;
    if (bytes < kSmallBytes) return true;
    const uint64_t reserve = MemoryGovernor::instance().get_safety_margin();
    switch (MemoryGovernor::instance().read_pressure().level) {  // a reading at most 50 ms old
        case MemoryPressure::high: return bytes <= (uint64_t{64} << 20) && fits(bytes);
        case MemoryPressure::rising: return bytes < less(room(), reserve);
        default: return fits(bytes);
    }
}

namespace {
// The claims for pages of [p, p + bytes): each counted up to its overlap with the range.
uint64_t claimed_for(const void* p, uint64_t bytes) {
    const auto lo = reinterpret_cast<uintptr_t>(p), hi = lo + bytes;
    uint64_t sum = 0;
    std::lock_guard<std::mutex> lock(g_ranged_mutex);
    for (const Claim* c : g_ranged) {
        const auto b = reinterpret_cast<uintptr_t>(c->pages().p), e = b + c->pages().bytes;
        if (b < hi && lo < e) sum += std::min<uint64_t>(c->bytes(), std::min(hi, e) - std::max(lo, b));
    }
    return sum;
}
}  // namespace

uint64_t keep_resident(const void* p, uint64_t bytes, uint64_t in_flight) {
    const auto r = MemoryGovernor::instance().read_pressure();
    // The range's resident pages: outside the available figure on every system (MemoryGovernor),
    // so the room for them is that figure's room and theirs. (Linux counted them inside, twice:
    // a resident file kept "whole" past what the machine had, by the file's own size.)
    const uint64_t mine = resident_bytes(p, bytes);
    // The write-behind's resident part of the range (Windows) is held for it in the ledger: a
    // claim of this range, not against it (counted against it, an 11.7 GB file with 24 GB free
    // was let go at every pass of eigvalsh: 501 s against 170). Its part in memory is in `mine`
    // and, as every held page in memory, not kept back (kept_back): only the rest is given back.
    // So is a claim for the range's own pages (a plan's RAM route over the file).
    const uint64_t held_for_it = less(std::min<uint64_t>(resident_part(p, bytes), held(Held::resident)), mine) +
                                 std::min(claimed_for(p, bytes), claimed());
    const uint64_t others = less(r.process_file_resident, mine);
    const uint64_t cap = less(r.total, r.process_private + others + less(kept_back(), held_for_it));
    // Its pages and the free memory together, less the margin: a range that grew into the margin
    // gives that part back. (The margin taken off the free figure alone, clamped at 0, kept every
    // page the range had: S @ X of the 8.5 GB packed n = 46,000 on 15 GB with 10 GiB held elsewhere
    // kept 1.9, 2.3, 2.6, 3.0, 3.1 GB at its passes, its pages read ahead past the kept part counted
    // as kept, until the kept part no longer stayed: 8 GB read and 6-20 s a pass, against 4.)
    const uint64_t room = less(free_less(0, For::clean_pages) + mine, MemoryGovernor::instance().get_safety_margin() + kept_back());
    // A range that fits whole stays whole: the pages in flight are its own. Only a range kept in
    // part needs room for the panels read past the kept part (a 144 MB file fully resident in a
    // 367 MB container was kept at 9 MB, its 128 MB in flight taken from its own pages).
    // A range already in memory whole stays whole (mine >= bytes): only a part kept grows into the
    // margin and gives it back. (With its pages taken off by the margin too, a fully resident
    // 72 MB operand under a margin above the free memory was let go at every pass: eigvals_arnoldi
    // at n = 3000 833 s against 13.6, tests/scale/test_no_quadratic_ram.py hours on the runner.)
    const uint64_t fits = std::min(cap, (mine >= bytes ? mine : room) + held_for_it);
    return fits >= bytes ? bytes : less(fits, in_flight);
}

Claim::Claim(uint64_t min, uint64_t want, const char* what, Pages pages, Min floor) : pages_(pages), min_(min) {
    want = std::max(want, min);
    // Past the room, once, what is held by choice is given back first (give_back).
    if (min >= kSmallBytes && min > room()) give_back();
    uint64_t r = room();
    switch (MemoryGovernor::instance().pressure()) {
        case MemoryPressure::high: r = 0; break;
        case MemoryPressure::rising: r /= 2; break;
        default: break;
    }
    if (floor == Min::refused && min >= kSmallBytes && min > room()) refuse(what, min, "its working memory");
    bytes_ = std::clamp(r, min, want);
    {
        std::lock_guard<std::mutex> lock(g_base_mutex);
        if (g_claimed.fetch_add(bytes_, std::memory_order_relaxed) == 0) g_lent_base = pool_in_use();
    }
    if (pages_.bytes) {
        std::lock_guard<std::mutex> lock(g_ranged_mutex);
        g_ranged.push_back(this);
    }
}

Claim::~Claim() {
    if (pages_.bytes) {
        std::lock_guard<std::mutex> lock(g_ranged_mutex);
        g_ranged.erase(std::find(g_ranged.begin(), g_ranged.end(), this));
    }
    g_claimed.fetch_sub(bytes_, std::memory_order_relaxed);
}

}  // namespace pycauset::core::budget
