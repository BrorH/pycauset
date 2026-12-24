// The I/O ledger; see include/pycauset/core/IoLedger.hpp.
#include "pycauset/core/IoLedger.hpp"

#include <cstdlib>
#include <deque>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>

namespace pycauset::core::io_ledger {

namespace {
// The counts per storage, kept for the process while the ledger is on (an entry's address is
// stable: a deque). Lookups take the mutex; explicit reads and puts are pieces of KB to MB.
// A window records the entries first touched while it is open, with their counts before that
// touch, so opening one costs nothing however many storages the process has touched.
constexpr int kDepth = 8;  // windows open at once (deeper ones count into the outer ones only)
struct Counts {
    std::atomic<uint64_t> c[4] = {};
    uint64_t seen[kDepth] = {};  // the epoch of the window at each depth that last recorded it
};
struct Window {
    uint64_t epoch = 0;
    std::vector<std::pair<Counts*, Entry>> touched;  // (its counts before the window's first touch)
};
std::mutex g_m;
std::unordered_map<const void*, Counts*> g_index;
std::deque<Counts> g_store;
std::vector<Window> g_windows;
uint64_t g_epoch = 0;
std::atomic<bool> g_check{false};
std::vector<std::string> g_breaches;

bool env_check() {
    const char* v = std::getenv("PYCAUSET_IO_CHECK");
    return v && v[0] && v[0] != '0';
}

Entry entry_of(const void* s, const Counts& c) {
    return Entry{s, c.c[0].load(), c.c[1].load(), c.c[2].load(), c.c[3].load()};
}

struct Init {
    Init() {
        if (env_check()) g_check = true, g_on = true;
    }
};
}  // namespace

std::atomic<bool> g_on{false};
namespace {
const Init g_init;  // (after g_on: same unit, defined in order)
}

void add(Kind k, const void* storage, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_m);
    Counts*& c = g_index[storage];
    if (!c) c = &g_store.emplace_back();
    for (size_t d = 0; d < g_windows.size() && d < kDepth; ++d)
        if (c->seen[d] != g_windows[d].epoch) {
            c->seen[d] = g_windows[d].epoch;
            g_windows[d].touched.emplace_back(c, entry_of(storage, *c));
        }
    c->c[static_cast<int>(k)].fetch_add(bytes, std::memory_order_relaxed);
}

void start() {
    std::lock_guard<std::mutex> lk(g_m);
    g_windows.push_back(Window{++g_epoch, {}});
    g_on = true;
}

std::vector<Entry> stop() {
    std::lock_guard<std::mutex> lk(g_m);
    std::vector<Entry> out;
    if (g_windows.empty()) return out;
    const Window w = std::move(g_windows.back());
    g_windows.pop_back();
    for (const auto& [c, before] : w.touched) {
        Entry e = entry_of(before.storage, *c);
        e.read -= before.read, e.put -= before.put, e.written -= before.written, e.created -= before.created;
        if (e.read || e.put || e.written || e.created) out.push_back(e);
    }
    if (g_windows.empty() && !g_check) {  // nothing counts any more: forget the storages
        g_on = false;
        g_index.clear();
        g_store.clear();
    }
    return out;
}

Entry totals(const void* storage) {
    std::lock_guard<std::mutex> lk(g_m);
    const auto it = g_index.find(storage);
    return it == g_index.end() ? Entry{storage} : entry_of(storage, *it->second);
}

namespace {
std::set<std::string> g_seen;
}

void seen(const char* operation) {
    std::lock_guard<std::mutex> lk(g_m);
    g_seen.insert(operation);
}

std::vector<std::string> take_seen() {
    std::lock_guard<std::mutex> lk(g_m);
    std::vector<std::string> out(g_seen.begin(), g_seen.end());
    g_seen.clear();
    return out;
}

bool checking() { return g_check.load(std::memory_order_relaxed); }

void set_checking(bool on) {
    std::lock_guard<std::mutex> lk(g_m);
    g_check = on;
    g_on = on || !g_windows.empty();
}

void breach(const std::string& what) {
    std::lock_guard<std::mutex> lk(g_m);
    g_breaches.push_back(what);
}

std::vector<std::string> take_breaches() {
    std::lock_guard<std::mutex> lk(g_m);
    return std::exchange(g_breaches, {});
}

}  // namespace pycauset::core::io_ledger
