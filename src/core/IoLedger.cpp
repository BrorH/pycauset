// The I/O ledger; see include/pycauset/core/IoLedger.hpp.
#include "pycauset/core/IoLedger.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>

namespace pycauset::core::io_ledger {

namespace {
// The counts per storage, kept for the process while the ledger is on (an entry's address is
// stable: a deque). Lookups take the mutex; explicit reads and puts are pieces of KB to MB.
// A window records the entries first touched while it is open, with their counts before that
// touch, so opening one costs nothing however many storages the process has touched. Windows
// live in fixed slots (one per open window, any thread): a storage's seen[slot] is the epoch of
// the window in that slot that last recorded it.
constexpr int kSlots = 8;
struct Counts {
    std::atomic<uint64_t> c[kKinds] = {};
    std::atomic<uint64_t> size{0};
    std::atomic<const char*> route{""};
    uint64_t seen[kSlots] = {};
};
struct Window {
    uint64_t epoch = 0;  // 0: a free slot
    std::vector<std::pair<Counts*, Entry>> touched;  // (its counts before the window's first touch)
};
std::mutex g_m;
std::unordered_map<const void*, Counts*> g_index;
// Every file mapping's data range by its first byte (file_mapped), for add_within.
std::mutex g_files_m;
std::map<const char*, uint64_t> g_files;
std::unordered_map<const MemoryMapper*, const char*> g_file_of;  // (the same mappings, by storage)
std::deque<Counts> g_store;
Window g_windows[kSlots];
int g_open = 0;
uint64_t g_epoch = 0;
std::atomic<bool> g_check{false};
std::vector<std::string> g_breaches;

bool env_check() {
    const char* v = std::getenv("PYCAUSET_IO_CHECK");
    return v && v[0] && v[0] != '0';
}

Entry entry_of(const void* s, const Counts& c) {
    return Entry{s,         c.c[0].load(), c.c[1].load(), c.c[2].load(), c.c[3].load(),
                 c.c[4].load(), c.c[5].load(), c.size.load(), c.route.load()};
}

struct Init {
    Init() {
        if (env_check()) g_check = true, g_on = true;
    }
};

Counts& counts_of(const void* storage) {  // (under g_m)
    Counts*& c = g_index[storage];
    if (!c) c = &g_store.emplace_back();
    for (int d = 0; d < kSlots; ++d)
        if (g_windows[d].epoch && c->seen[d] != g_windows[d].epoch) {
            c->seen[d] = g_windows[d].epoch;
            g_windows[d].touched.emplace_back(c, entry_of(storage, *c));
        }
    return *c;
}
}  // namespace

std::atomic<bool> g_on{false};
namespace {
const Init g_init;  // (after g_on: same unit, defined in order)
}

void add(Kind k, const void* storage, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_m);
    Counts& c = counts_of(storage);
    c.c[static_cast<int>(k)].fetch_add(bytes, std::memory_order_relaxed);
    if (k == Kind::created && c.size.load(std::memory_order_relaxed) < bytes) c.size.store(bytes);
}

void add_within(Kind k, const void* at, uint64_t bytes) {
    const auto* p = static_cast<const char*>(at);
    const char* storage = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_files_m);
        auto it = g_files.upper_bound(p);
        if (it == g_files.begin()) return;
        --it;
        if (p >= it->first + it->second) return;
        storage = it->first;
    }
    std::lock_guard<std::mutex> lk(g_m);
    counts_of(storage).c[static_cast<int>(k)].fetch_add(bytes, std::memory_order_relaxed);
}

void add_mapped_read_of(const MemoryMapper* storage, uint64_t read) {
    const char* data = nullptr;
    uint64_t bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_files_m);
        const auto it = g_file_of.find(storage);
        if (it == g_file_of.end()) return;  // (RAM storage: no file mapping)
        data = it->second;
        bytes = g_files[data];
    }
    add_within(Kind::mapped_read, data, std::min(read, bytes));
}

void file_mapped(const MemoryMapper* storage, const void* data, uint64_t bytes) {
    if (!data || !bytes) return;
    std::lock_guard<std::mutex> lk(g_files_m);
    g_files[static_cast<const char*>(data)] = bytes;
    g_file_of[storage] = static_cast<const char*>(data);
}

void file_unmapped(const MemoryMapper* storage, const void* data) {
    std::lock_guard<std::mutex> lk(g_files_m);
    g_files.erase(static_cast<const char*>(data));
    g_file_of.erase(storage);
}

void routed(const void* storage, const char* reason) {
    if (!g_on.load(std::memory_order_relaxed) || !storage) return;
    std::lock_guard<std::mutex> lk(g_m);
    counts_of(storage).route.store(reason, std::memory_order_relaxed);
}

void sized(const void* storage, uint64_t bytes) {
    if (!g_on.load(std::memory_order_relaxed) || !storage) return;
    std::lock_guard<std::mutex> lk(g_m);
    Counts*& c = g_index[storage];
    if (!c) c = &g_store.emplace_back();
    if (c->size.load(std::memory_order_relaxed) < bytes) c->size.store(bytes);
}

int start() {
    std::lock_guard<std::mutex> lk(g_m);
    for (int d = 0; d < kSlots; ++d)
        if (!g_windows[d].epoch) {
            g_windows[d] = Window{++g_epoch, {}};
            ++g_open;
            g_on = true;
            return d;
        }
    return -1;
}

std::vector<Entry> stop(int slot) {
    std::lock_guard<std::mutex> lk(g_m);
    std::vector<Entry> out;
    if (slot == kNewest)
        for (int d = 0; d < kSlots; ++d)
            if (g_windows[d].epoch && (slot < 0 || g_windows[d].epoch > g_windows[slot].epoch)) slot = d;
    if (slot < 0 || slot >= kSlots || !g_windows[slot].epoch) return out;
    const Window w = std::exchange(g_windows[slot], Window{});
    --g_open;
    for (const auto& [c, before] : w.touched) {
        Entry e = entry_of(before.storage, *c);
        e.read -= before.read, e.put -= before.put, e.written -= before.written, e.created -= before.created;
        e.mapped_read -= before.mapped_read, e.mapped_written -= before.mapped_written;
        if (e.read || e.put || e.written || e.created || e.mapped_read || e.mapped_written) out.push_back(e);
    }
    if (g_open == 0 && !g_check) {  // nothing counts any more: forget the storages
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
    g_on = on || g_open > 0;
}

void breach(const std::string& what) {
    std::lock_guard<std::mutex> lk(g_m);
    g_breaches.push_back(what);
}

namespace {
// The running call on this thread (outermost operation name), under the check.
struct Call {
    int slot = -1;
    const char* op = nullptr;
    // Each storage's declared passes: the sum over the call's outermost plans, one after another
    // (a structure check's pass, then a solver's sixteen), each the most of its own nested plans
    // (a part's passes are its whole plan's).
    struct Declared {
        const void* storage;
        double settled, current;
        uint64_t plan;
    };
    std::vector<Declared> declared;
    uint64_t plan = 0;
    const int exceptions = std::uncaught_exceptions();
};
thread_local Call* t_call = nullptr;
constexpr double kSlack = 0.15;
constexpr uint64_t kSmall = uint64_t{1} << 20;  // (headers, scalars, vectors of a few pages: not judged)
constexpr uint64_t kSector = uint64_t{16} << 20;  // (sector rounding, a prefetch called off)
}  // namespace

void call_begin(const char* operation) noexcept {
    if (!g_check.load(std::memory_order_relaxed) || t_call) return;
    try {
        auto c = std::make_unique<Call>();
        c->op = operation;
        c->slot = start();
        if (c->slot < 0) return;
        t_call = c.release();
    } catch (...) {  // (noexcept: an unchecked call is reported by the coverage, not here)
    }
}

void plan_begin() noexcept {
    if (Call* c = t_call) ++c->plan;
}

void declare(const void* storage, double passes) {
    if (Call* c = t_call) {
        for (auto& d : c->declared)
            if (d.storage == storage) {
                if (d.plan != c->plan) d.settled += std::exchange(d.current, 0.0), d.plan = c->plan;
                return void(d.current = std::max(d.current, passes));
            }
        c->declared.push_back({storage, 0.0, passes, c->plan});
    }
}

void call_end() noexcept {
    Call* const c = t_call;
    if (!c) return;
    t_call = nullptr;
    const std::unique_ptr<Call> owned(c);
    // Stopped (Ctrl-C, an error) before its first write, a call has put nothing for a file it made.
    const bool stopped = std::uncaught_exceptions() > c->exceptions;
    try {
        for (const Entry& e : stop(c->slot)) {
            char line[360];
            line[0] = 0;
            double passes = 1.0;
            bool declared = false;
            for (const auto& d : c->declared)
                if (d.storage == e.storage) passes = d.settled + d.current, declared = true;
            const auto mib = [](uint64_t b) { return static_cast<double>(b) / double(1 << 20); };
            // (Sector rounding and a prefetch called off: at most kSector, at most a SLACK share.)
            const auto extra = [](uint64_t b) { return std::min(double(kSector), kSlack * static_cast<double>(b)); };
            if (e.size >= kSmall && static_cast<double>(e.read) > (passes + kSlack) * static_cast<double>(e.size) + extra(e.size))
                std::snprintf(line, sizeof line, "io check: %s read a storage of %.1f MiB %.2f times (%s %.2f)", c->op,
                              mib(e.size), static_cast<double>(e.read) / static_cast<double>(e.size),
                              declared ? "declared" : "undeclared: allowed", passes);
            else if (e.created >= kSmall && e.put == 0) {
                if (!stopped)
                    std::snprintf(line, sizeof line, "io check: %s made a file of %.1f MiB and wrote it past the shared writer",
                                  c->op, mib(e.created));
            } else if (e.created >= kSmall && static_cast<double>(e.put) > (1.0 + kSlack) * static_cast<double>(e.created) + extra(e.created))
                std::snprintf(line, sizeof line, "io check: %s wrote a file of %.1f MiB %.2f times", c->op, mib(e.created),
                              static_cast<double>(e.put) / static_cast<double>(e.created));
            if (line[0]) breach(line);
        }
    } catch (...) {  // (noexcept: a lost check line never changes a value)
    }
}

std::vector<std::string> take_breaches() {
    std::lock_guard<std::mutex> lk(g_m);
    return std::exchange(g_breaches, {});
}

}  // namespace pycauset::core::io_ledger
