// The memory budget; see include/pycauset/core/MemoryBudget.hpp.
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/BufferPool.hpp"

#include "pycauset/core/Errors.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/LongRun.hpp"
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
std::atomic<int> g_governing{0};
thread_local int64_t t_request = -1;

// The live claims made for a mapped range's pages (Claim's `pages`): few, one per running plan.
std::mutex g_ranged_mutex;
std::vector<const Claim*> g_ranged;

// The pool's lent bytes when the running calls' claims began (the first of them): what the pool
// lends past it is taken as theirs.
std::mutex g_base_mutex;
uint64_t g_lent_base = 0;

uint64_t less(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// The one account (MEMORY_PLAN.md §3.1): one reading of the operating system and the engine's own
// ledger, taken together. Every figure of room below is arithmetic on it, and nothing else in the
// engine reads the OS's memory figures (MemoryGovernor is read here and by the write-behind's
// pressure level only). Room is conserved by construction: memory PyCauset takes moves from the
// OS's free figure to the process's (an allocation) or from a claim to an allocation (a claim
// drawn), so each byte held is taken off once (tests/engine/test_room_conservation.py). Before,
// five figures each combined the readings and the ledger in their own way, and each fix of the
// record (521, 607, 615, 638, 660, 688, 723, 831) restored one term of one of them.
struct Account {
    // The OS (one PressureReading).
    uint64_t total = 0;         // RAM the process may use (a cgroup's limit included)
    uint64_t free_private = 0;  // free for more private allocations (Windows: the commit room too)
    uint64_t free_pages = 0;    // free for more file pages (they charge no commit)
    uint64_t private_now = 0;   // the process's private memory
    uint64_t files_now = 0;     // the process's mapped file pages in memory
    // The engine's ledger.
    uint64_t reserve = 0;
    uint64_t cap = 0;      // set_memory_limit (0: none)
    uint64_t claims = 0;   // the running calls' claims
    uint64_t untaken = 0;  // of them, what the pool has not lent yet (what is lent is in private_now)
    uint64_t dirty = 0, resident = 0, closing = 0;  // the holds (Held)

    // What the OS's free figure is still to lose to the engine: the claims not drawn, the dirty
    // budget, and the held pages not in memory yet (once in, they are outside the free figure:
    // 638's and 660's double counts). Drawn claims are in the process's memory already (607).
    uint64_t owed() const { return untaken + dirty + less(resident + closing, files_now); }
    // The cap counts what the process holds in full: its private memory, every hold, and the
    // claims still to be drawn.
    uint64_t holds() const { return private_now + untaken + dirty + resident + closing; }
    uint64_t under_cap() const { return cap ? less(cap, holds()) : UINT64_MAX; }
};

Account account() {
    const MemoryGovernor& g = MemoryGovernor::instance();
    const PressureReading r = g.read_pressure();
    Account a;
    a.total = r.total;
    a.free_private = r.commit_room;
    a.free_pages = r.available;
    a.private_now = r.process_private;
    a.files_now = r.process_file_resident;
    a.reserve = g.get_safety_margin();
    a.cap = g_limit.load(std::memory_order_relaxed);
    a.claims = g_claimed.load(std::memory_order_relaxed);
    uint64_t base;
    {
        std::lock_guard<std::mutex> lock(g_base_mutex);
        base = g_lent_base;
    }
    a.untaken = a.claims - std::min(a.claims, less(pool_in_use(), base));
    a.dirty = g_held[0].load(std::memory_order_relaxed);
    a.resident = g_held[1].load(std::memory_order_relaxed);
    a.closing = g_held[2].load(std::memory_order_relaxed);
    return a;
}

// The room for private memory: the machine's free figure less `keep` and what is owed, within the
// cap. (The pool's kept blocks are in the process's memory, so outside both: a plan or a claim
// about to refuse gives them back first, give_back.)
uint64_t private_room(const Account& a, uint64_t keep) {
    return std::min(less(a.free_private, keep + a.owed()), a.under_cap());
}
}  // namespace

uint64_t held(Held kind) { return g_held[static_cast<int>(kind)].load(std::memory_order_relaxed); }
void hold(Held kind, uint64_t bytes) { g_held[static_cast<int>(kind)].store(bytes, std::memory_order_relaxed); }

void plan_governs(int delta) { g_governing.fetch_add(delta, std::memory_order_relaxed); }

bool calls_running() {
    return g_governing.load(std::memory_order_relaxed) > 0 || g_claimed.load(std::memory_order_relaxed) > 0;
}

uint64_t claims() { return g_claimed.load(std::memory_order_relaxed); }

uint64_t claimed() {
    return g_claimed.load(std::memory_order_relaxed) + held(Held::dirty) + held(Held::resident) + held(Held::closing);
}

bool known() { return MemoryGovernor::instance().get_available_system_ram() != 0; }

uint64_t room() {
    const Account a = account();
    return private_room(a, a.reserve);
}

uint64_t room_giving_back_held() {
    // What give_back(GiveBack::held) would leave: the resident parts and the closing temporaries
    // held by choice, not by any call (the pool's kept blocks are in the process's memory: not
    // counted, MEMORY_PLAN.md's open item).
    Account a = account();
    a.resident = a.closing = 0;
    return private_room(a, a.reserve);
}

uint64_t machine_room() {
    const Account a = account();
    return less(a.free_private, a.reserve);
}

uint64_t room_for_files() {
    // File pages: the available figure (no commit), the claims not drawn taken off at the cap only
    // (counted against the machine, a product's own claim made the write-behind release the
    // pages it was writing: 521).
    const Account a = account();
    return std::min(less(a.free_pages, a.reserve), a.under_cap());
}

uint64_t room_giving_back_files() {
    const Account a = account();
    return std::min(std::max(std::min(less(a.free_pages, a.reserve), a.under_cap()), a.files_now), a.under_cap());
}

uint64_t room_for_held() {
    // The room the holds may use: the files' room with the holds' own figures left out (the
    // closing temporaries are not the write-behind's to give back).
    const Account a = account();
    return std::min(less(a.free_pages, a.reserve + a.untaken + a.closing), a.under_cap());
}

namespace {
// The memory kept back: the reserve, or for an export (Margin::half) half of it, at most half the
// default one (10% of the RAM, at most 2 GiB): a larger reserve set for PyCauset's own objects
// does not refuse a small export (157).
uint64_t margin_of(const Account& a, Margin margin) {
    if (margin == Margin::reserve) return a.reserve;
    return std::min({a.reserve, a.total / 10, uint64_t{2} << 30}) / 2;
}
}  // namespace

bool fits(uint64_t bytes, Margin margin) {
    if (margin == Margin::half && bytes < kSmallBytes) return true;  // a small export: as a small object's placement
    const Account a = account();
    return bytes < private_room(a, margin_of(a, margin));
}

std::string human(double b) {
    char out[32];
    if (b >= 1e9) std::snprintf(out, sizeof out, "%.1f GB", b / 1e9);
    else if (b >= 1e6) std::snprintf(out, sizeof out, "%.0f MB", b / 1e6);
    else std::snprintf(out, sizeof out, "%.0f bytes", b);
    return out;
}

void refuse(const std::string& what, uint64_t need, const char* why, const char* hint, Margin margin, uint64_t extra) {
    const Account a = account();
    const uint64_t keep = margin_of(a, margin), ours = a.owed();
    const uint64_t free_now = a.free_private;
    const uint64_t machine = less(free_now, keep + ours);
    const uint64_t holds = a.holds();
    const uint64_t under_cap = a.under_cap();
    const bool by_limit = a.cap != 0 && under_cap < machine;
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
    const uint64_t mine = std::min(a.private_now, pool_in_use());
    const std::string share = h(mine + a.claims + a.dirty + a.resident + a.closing) +
                              " of it is PyCauset's storage, scratch and held memory (a pending " +
                              "result's operands included), " + h(less(a.private_now, mine)) + " Python's, NumPy's and other libraries'";
    if (by_limit)
        msg += "set_memory_limit(" + h(a.cap) + ") less the " + h(holds) + " the process holds bounds it (the limit counts " +
               "the whole process: " + share + "; " + machine_text + " would leave " + h(machine) +
               "); refused, nothing was allocated";
    else
        msg += machine_text + " bounds it" +
               (a.cap ? " (set_memory_limit(" + h(a.cap) + ") would leave " + h(under_cap) + ")" : std::string()) +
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
    const Account a = account();
    // The range's resident pages: outside the available figure on every system (MemoryGovernor),
    // so the room for them is that figure's room and theirs. (Linux counted them inside, twice:
    // a resident file kept "whole" past what the machine had, by the file's own size.)
    const uint64_t mine = resident_bytes(p, bytes);
    // The write-behind's resident part of the range (Windows) is held for it in the ledger: a
    // claim of this range, not against it (counted against it, an 11.7 GB file with 24 GB free
    // was let go at every pass of eigvalsh: 501 s against 170). Its part in memory is in `mine`
    // and, as every held page in memory, not owed: only the rest is given back.
    // So is a claim for the range's own pages (a plan's RAM route over the file).
    const uint64_t held_for_it = less(std::min<uint64_t>(resident_part(p, bytes), a.resident), mine) +
                                 std::min(claimed_for(p, bytes), a.claims);
    const uint64_t others = less(a.files_now, mine);
    const uint64_t cap = less(a.total, a.private_now + others + less(a.owed(), held_for_it));
    // Clean pages of a mapped file are the system's cache, not PyCauset's memory: the limit does
    // not cap them (set_memory_limit(1) made every pass of a file that fits evict it and read it
    // again).
    const uint64_t room_for_pages = less(a.free_pages, a.reserve + a.owed());
    // A range that fits whole stays whole: the pages in flight are its own. Only a range kept in
    // part needs room for the panels read past the kept part (a 144 MB file fully resident in a
    // 367 MB container was kept at 9 MB, its 128 MB in flight taken from its own pages).
    const uint64_t fits = std::min(cap, room_for_pages + held_for_it + mine);
    return fits >= bytes ? bytes : less(fits, in_flight);
}

Claim::Claim(uint64_t min, uint64_t want, Pages pages, Min floor) : pages_(pages), min_(min) {
    want = std::max(want, min);
    // Past the room, once, what is held by choice is given back first (give_back).
    if (min >= kSmallBytes && min > room()) give_back();
    uint64_t r = room();
    switch (MemoryGovernor::instance().pressure()) {
        case MemoryPressure::high: r = 0; break;
        case MemoryPressure::rising: r /= 2; break;
        default: break;
    }
    if (floor == Min::refused && min >= kSmallBytes && min > room()) refuse_claim(min);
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

namespace pycauset::core {

void refuse_claim(uint64_t bytes) {
    const char* call = operation_name(NameKey());
    budget::refuse(call ? call : "the call", bytes, "its working memory");
}

}  // namespace pycauset::core
