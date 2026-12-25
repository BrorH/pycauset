// The plan at an operation's entry; see include/pycauset/core/MemoryPlan.hpp.
#include "pycauset/core/MemoryPlan.hpp"

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/ReadGate.hpp"

#include <algorithm>
#include <cassert>
#include <atomic>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace pycauset::core {

struct Plan::State {
    Route route;
    const char* op = "";
    std::unique_ptr<budget::Claim> claim;
    State* governing_before = nullptr;  // the thread's governing plan before this one (top-level only)
    bool governs = false;
    uint64_t bound = std::numeric_limits<uint64_t>::max();  // storage the call may create
    std::atomic<uint64_t> used{0};                        // storage it has created (workers too)
    std::atomic<uint64_t> unspent{0};                     // the claim's part for the result, not yet drawn
    // The claim's part for the route's work not yet drawn by a step (draw_work; shared: a token
    // gives its bytes back even after the plan).
    std::shared_ptr<std::atomic<uint64_t>> work_left = std::make_shared<std::atomic<uint64_t>>(0);
    bool spill = false;  // its declared storage did not fit beside the claim: the rest goes to files
    // writes(): the room at the plan less its claim, less the Mapped files' bytes drawn from it (a
    // share outlives the plan: a file freed after the call gives its bytes back to nobody).
    std::shared_ptr<std::atomic<uint64_t>> file_room = std::make_shared<std::atomic<uint64_t>>(0);
    // of(): one record per storage for the call, and the room its Resident files still have.
    std::mutex records_m;
    std::vector<std::pair<const MemoryMapper*, Residency>> records;
    uint64_t resident_room = 0;
    struct Kept {
        const void* p;
        uint64_t bytes, in_flight, keep;
    };
    std::mutex kept_m;
    std::vector<Kept> kept;  // keep()'s answers for the call (workers ask too)
    // Under the I/O check (core/IoLedger.hpp): the declared operands, their bytes and their reads
    // before the call, compared with their reads after it at the plan's end.
    struct Watched {
        const void* data;
        uint64_t bytes, before;
    };
    std::vector<Watched> watched;
    double passes = 1.0;
};

namespace {
// Per thread: an operation is planned on the thread that called it; its pool workers carry it for
// their chunks (OnWorker), a watched step's thread writes its caller's state.
thread_local Plan::State* t_governing = nullptr;

uint64_t sat_add(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

using budget::human;

const char* name_of(const Cost& c) {
    const char* name = operation_name();  // the call's own name (inv runs solve's entry: "inverse")
    return name ? name : c.op;
}

// The one rule (E4): RAM storage is Resident; a file is Resident if `bytes` of it fit in the room
// left, which it then draws down (pages are resident once however often they are read; two
// operands of 10 GB each in 12 GB of room are not both kept), else Streamed.
Residency classify(const MemoryMapper& m, uint64_t bytes, uint64_t& room_left) {
    if (m.is_heap()) return Residency::Resident;
    if (bytes >= room_left) return Residency::Streamed;
    room_left -= bytes;
    return Residency::Resident;
}

// The file ranges the running calls' plans hold resident (their Resident records): the run-time
// controllers (the write-behind's passes) act on none of them during the call
// (LAYER_ENFORCEMENT.md §4.10, "nothing acts on a call's memory but its plan": four times in the
// record a pass wrote out or released pages a kernel was using, one a freeze, 324 a dgemm at 236 s
// against 17). Few entries: one per resident operand of a running call.
struct HeldRange {
    const Plan::State* owner;
    const char* p;
    uint64_t bytes;
};
std::mutex g_held_m;
std::vector<HeldRange> g_held;

void hold_range(const Plan::State& s, const MemoryMapper& m, uint64_t bytes) {
    if (m.is_heap() || m.get_data() == nullptr || bytes == 0) return;
    std::lock_guard<std::mutex> lock(g_held_m);
    g_held.push_back({&s, static_cast<const char*>(m.get_data()), bytes});
}

// The record of `m` in the governing plan `s`, made now (against its room left) if it has none.
// Storage not made yet (a pending result, computed into its own place when first read) has no
// record until it is made: Resident meanwhile (nothing of it to read). Keyed by the storage's
// address for the call: a storage freed during the call and a new one made at the same address
// inherit its record. That steers a route only (every route reads the same values), and the record
// dies with the call.
Residency record(Plan::State& s, const MemoryMapper& m, uint64_t bytes) {
    if (m.is_pending()) return Residency::Resident;
    std::lock_guard<std::mutex> lock(s.records_m);
    for (const auto& [k, r] : s.records)
        if (k == &m) return r;
    const Residency r = classify(m, bytes, s.resident_room);
    s.records.emplace_back(&m, r);
    if (r == Residency::Resident) hold_range(s, m, bytes);
    return r;
}
}  // namespace

Plan::Plan() = default;
Plan::Plan(Plan&&) noexcept = default;
Plan& Plan::operator=(Plan&& o) noexcept {
    if (this != &o) {
        Plan dropped(std::move(*this));  // this plan ends first
        s_ = std::move(o.s_);
    }
    return *this;
}

Plan::Plan(const Cost& cost) : s_(std::make_unique<State>()) {
    State& s = *s_;
    s.op = name_of(cost);
    const bool known = budget::known();
    State* const outer = t_governing;
    // A nested plan draws from its caller's claim where that covers it.
    const uint64_t outer_claim = outer && outer->claim ? outer->claim->bytes() : 0;

    // The route: the first (the RAM route) while it and the result fit; otherwise the fewest
    // passes among the routes whose minimum fits and that work with the result in a file (the
    // result then goes where the room puts it, a file past it); none: what is held by choice given
    // back once (budget::give_back) and the room read again, then refused with the numbers. A
    // route whose minimum is below budget::kSmallBytes always fits (as a small object is placed in
    // RAM whatever the room).
    // (A route's passes at the work it would be granted: its want, or what is there past its minimum.)
    // (A route that needs its result in RAM: only where the thread's placement request lets the
    // result be in RAM (storage="disk" does not), and the result in this plan's own room, which its
    // claim then holds, not in a caller's claim, which does not place it.)
    const int64_t request = budget::thread_request();
    const bool in_ram = !cost.routes[0].result_in_ram ||
                        (request < 0 || cost.result_bytes <= static_cast<uint64_t>(request));
    // The RAM route with its result in a file: the file's writer holds its least stripes beside
    // what the route still holds while it writes (RangeWriter::least_held, Route::work_writing; a
    // qr of 3,000 whose Q and R went to files was OOM-killed in a 225 MB container, about 50 MB of
    // stripes past its claim: catalog 810). The out-of-core routes declare their own writes.
    const auto with_writer = [&](int i) {
        const Route& r = cost.routes[i];
        if (i != 0 || !cost.result_file) return r.work_min;
        return std::max(r.work_min, sat_add(std::min(r.work_writing, r.work_min), RangeWriter::least_held(cost.result_bytes)));
    };
    uint64_t room = 0, avail = 0;
    double passes[4];
    int pick = -1;
    for (int attempt = 0; attempt < 3 && pick < 0; ++attempt) {  // (then what is held by choice, then file pages)
        if (attempt && !budget::give_back(attempt == 1 ? budget::GiveBack::held : budget::GiveBack::files)) continue;
        room = budget::room();
        avail = sat_add(room, outer_claim);
        for (int i = 0; i < cost.n_routes; ++i) {
            const Route& r = cost.routes[i];
            passes[i] = r.passes_at ? r.passes_at(std::min(r.work_want, std::max(r.work_min, avail))) : r.passes;
        }
        const uint64_t first = cost.routes[0].result_in_ram ? room : avail;
        const uint64_t ram_need = sat_add(cost.routes[0].work_want,
                                          sat_add(cost.result_bytes, cost.routes[0].temps_in_ram ? cost.routes[0].temp_bytes : 0));
        if (in_ram && (!known || ram_need <= first)) pick = 0;
        if (pick < 0) {
            for (int i = 0; i < cost.n_routes; ++i)
                if (!cost.routes[i].result_in_ram &&
                    (cost.routes[i].work_min < budget::kSmallBytes || with_writer(i) <= avail) &&
                    (!cost.routes[i].temps_in_ram || sat_add(with_writer(i), cost.routes[i].temp_bytes) <= avail) &&
                    (pick < 0 || passes[i] < passes[pick]))
                    pick = i;
        }
    }
    if (pick < 0) {
        uint64_t need = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < cost.n_routes; ++i)
            if (!cost.routes[i].result_in_ram) need = std::min(need, with_writer(i));
        if (need == std::numeric_limits<uint64_t>::max()) need = sat_add(cost.routes[0].work_want, cost.result_bytes);
        budget::refuse(s.op, need, cost.why, cost.hint, budget::Margin::reserve, outer_claim);
    }
    s.route = cost.routes[pick];
    s.route.passes = passes[pick];
    read_gate::declare(s.route.passes);  // (the read check's: a routine reading past them decides its passes itself)

    // The claim: the route's working memory, and the result beside it on the RAM route while
    // they fit (the result's storage is then drawn from it: placed in RAM), its declared
    // temporaries too while all of it fits. When they do not, the call's storage past the claim
    // goes to files (spill): placed one by one on the room, each new storage's pages untouched
    // until written, every one saw the same room (an int64 split product's nine buffers, all in
    // RAM, OOM-killed in a 300 MB container: catalog 696; an svd's U and V^H, placed in RAM
    // beside gesdd's workspace on the room read before it: catalog 810).
    const uint64_t storage = sat_add(cost.result_bytes, s.route.temp_bytes);
    const bool all_in = pick == 0 && sat_add(s.route.work_want, storage) <= room;
    const uint64_t result_in = all_in ? storage
                               : pick == 0 && sat_add(s.route.work_want, cost.result_bytes) <= room ? cost.result_bytes
                                                                                                    : 0;
    const uint64_t want = sat_add(s.route.work_want, result_in);
    if (known && want > 0 && !(outer && outer_claim >= s.route.work_want)) {
        const uint64_t min = std::min(s.route.work_min, room);  // (a nested plan's rest is its caller's)
        s.claim = std::make_unique<budget::Claim>(min, want, s.op, budget::Pages{s.route.pages, s.route.pages_bytes});
    }
    // The result's file past the memory (where it is not claimed) checked against the backing
    // directory's disk before it is made (E6d): every call's governing plan whose result is a new
    // file there (Cost::result_file; the entry points' too: an element-wise result, a gather, a
    // scan), with no destination (A += x, out=). Not its declared temporaries: they bound what the
    // route may write (a matvec allows twice its operands), not what it writes, and a bound
    // checked against the disk refused calls that write nothing (a lazy 33,000-wide closure's
    // matvec, on a 26 GB disk); only those the call declares it writes for sure (temps_written).
    if (!outer && cost.result_file && !Destination::open()) {
        const uint64_t files = result_in ? 0 : sat_add(cost.result_bytes, cost.temps_written);
        if (files >= budget::kSmallBytes) pycauset::require_storage_room(files, s.op);
    }
    if (!outer) {
        s.governs = true;
        budget::plan_governs(1);
        s.unspent = claimed() > s.route.work_want ? claimed() - s.route.work_want : 0;
        s.work_left->store(std::min(claimed(), s.route.work_want));
        s.spill = known && !all_in;
        if (cost.bound_storage)
            s.bound = std::max(sat_add(cost.result_bytes, s.route.temp_bytes), room);
        s.file_room->store(room > claimed() ? room - claimed() : 0);
        s.governing_before = t_governing;
        t_governing = &s;
        s.resident_room = room > claimed() ? room - claimed() : 0;
    }
    // The operands' records: in the governing plan (a nested plan's go to its caller's: it inherits
    // and only narrows), the larger declared range of a storage declared twice (A + A, A @ A.T).
    State& gov = outer ? *outer : s;
    for (int i = 0; i < cost.n_operands; ++i) {
        const Operand& o = cost.operands[i];
        if (!o.storage) continue;
        uint64_t bytes = o.bytes;
        for (int j = i + 1; j < cost.n_operands; ++j)
            if (cost.operands[j].storage == o.storage) bytes = std::max(bytes, cost.operands[j].bytes);
        record(gov, *o.storage, bytes);
    }
    if (io_ledger::checking()) {
        s.passes = s.route.passes_at ? s.route.passes_at(working()) : s.route.passes;
        for (int i = 0; i < cost.n_operands; ++i) {
            const Operand& o = cost.operands[i];
            if (!o.storage || !o.bytes || o.storage->is_pending() || o.storage->is_heap()) continue;
            const void* d = o.storage->get_data();
            bool seen = false;
            for (const State::Watched& w : s.watched) seen |= w.data == d;
            if (!seen) s.watched.push_back({d, o.bytes, io_ledger::totals(d).read});
            io_ledger::declare(d, s.passes);  // (the call boundary holds it to these passes, not one)
        }
    }
    if (debug_trace::logging()) {
        char line[256];
        std::snprintf(line, sizeof line, "plan: %s; route %s; claim %llu; result %llu; passes %.2f", s.op,
                      s.route.name, static_cast<unsigned long long>(claimed()),
                      static_cast<unsigned long long>(cost.result_bytes), s.route.passes);
        debug_trace::log_only(line);
    }
}

Plan::~Plan() {
    // The I/O check: an operand read past its declared passes and one more (a sector's rounding,
    // a prefetch called off) is a breach, recorded and logged; nothing else changes.
    if (s_ && !s_->watched.empty() && io_ledger::checking())
        for (const State::Watched& w : s_->watched) {
            const uint64_t read = io_ledger::totals(w.data).read - w.before;
            const double allowed = (s_->passes + 1.0) * static_cast<double>(w.bytes) + double(uint64_t{16} << 20);
            if (static_cast<double>(read) <= allowed) continue;
            char line[320];
            std::snprintf(line, sizeof line,
                          "io check: %s read an operand of %llu bytes %.2f times (declared %.2f passes; route %s)",
                          s_->op, static_cast<unsigned long long>(w.bytes),
                          static_cast<double>(read) / static_cast<double>(w.bytes), s_->passes, s_->route.name);
            io_ledger::breach(line);
            debug_trace::log_only(line);
        }
    if (s_) {
        std::lock_guard<std::mutex> lock(g_held_m);
        g_held.erase(std::remove_if(g_held.begin(), g_held.end(), [&](const HeldRange& h) { return h.owner == s_.get(); }),
                     g_held.end());
    }
    if (s_ && s_->governs) budget::plan_governs(-1);
    if (s_ && s_->governs && t_governing == s_.get()) t_governing = s_->governing_before;
}

const Route& Plan::route() const {
    static const Route none{};
    return s_ ? s_->route : none;
}

uint64_t Plan::claimed() const { return s_ && s_->claim ? s_->claim->bytes() : 0; }
uint64_t Plan::floor() const { return s_ && s_->claim ? s_->claim->min() : 0; }

uint64_t Plan::working() const { return !s_ ? 0 : s_->claim ? s_->claim->bytes() : s_->route.work_want; }

namespace {
thread_local bool t_serves = false;  // a thread that runs no operation (serve_only)

// The bytes charged to the governing plan `s`: throws past its bound; true when its claim covers them.
bool charge(Plan::State& s, uint64_t bytes) {
    uint64_t used = s.used.load(std::memory_order_relaxed);
    while (!s.used.compare_exchange_weak(used, sat_add(used, bytes), std::memory_order_relaxed)) {
    }
    used = sat_add(used, bytes);
    if (used > s.bound) {
        throw pycauset::storage_error(
            std::string(s.op) + ": refused: computing it this way would create " + human(static_cast<double>(used)) +
            " of storage, more than its plan declared (the limit is " + human(static_cast<double>(s.bound)) +
            ": its result, its temporaries and the memory free at the plan): it would fill the machine's memory "
            "and disk. Nothing was computed (please report the call: the route does not scale to this size)");
    }
    uint64_t left = s.unspent.load(std::memory_order_relaxed);
    do {
        if (bytes > left) return false;
    } while (!s.unspent.compare_exchange_weak(left, left - bytes, std::memory_order_relaxed));
    return true;
}
}  // namespace

namespace {
thread_local int t_outside_depth = 0;  // (Plan::Outside's)
thread_local Plan::State* t_outside_saved = nullptr;
}  // namespace

bool Plan::place(uint64_t bytes) {
    assert(!t_serves && "a placement asked on a thread that runs no operation");
    State* const s = t_governing;
    // The I/O check: storage of 1 MiB or more placed inside an operation with no governing plan
    // (and not the user's: Outside) is a result or temporary nobody planned (core/IoLedger.hpp).
    if (!s && bytes >= (uint64_t{1} << 20) && t_outside_depth == 0 && io_ledger::checking())
        if (const char* op = operation_name()) {
            char line[200];
            std::snprintf(line, sizeof line, "unplanned: %s placed %llu bytes with no plan", op,
                          static_cast<unsigned long long>(bytes));
            io_ledger::breach(line);
        }
    const bool covered = s && charge(*s, bytes);
    if (s && !covered && s->spill && bytes >= budget::kSmallBytes && budget::thread_request() != budget::kInRam)
        return false;  // (the call's storage past its claim: a file, see the constructor)
    return budget::place_in_ram(bytes, covered);
}

Writes Plan::writes(uint64_t bytes, std::shared_ptr<void>& share) {
    const State* const s = t_governing;
    if (!s) return budget::fits(bytes) ? Writes::Mapped : Writes::Explicit;
    std::atomic<uint64_t>& left = *s->file_room;
    uint64_t now = left.load(std::memory_order_relaxed);
    do {
        if (bytes >= now) return Writes::Explicit;
    } while (!left.compare_exchange_weak(now, now - bytes, std::memory_order_relaxed));
    std::shared_ptr<std::atomic<uint64_t>> from = s->file_room;
    share = std::shared_ptr<void>(nullptr, [from, bytes](void*) { from->fetch_add(bytes, std::memory_order_relaxed); });
    return Writes::Mapped;
}

uint64_t Plan::held(const void* p, uint64_t bytes) {
    const auto* lo = static_cast<const char*>(p);
    const char* hi = lo + bytes;
    uint64_t sum = 0;
    std::lock_guard<std::mutex> lock(g_held_m);
    for (const HeldRange& h : g_held) {
        const char* b = std::max(lo, h.p);
        const char* e = std::min(hi, h.p + h.bytes);
        if (b < e) sum += static_cast<uint64_t>(e - b);
    }
    return sum;
}

Residency Plan::of(const MemoryMapper& storage) { return of(storage, storage.get_data_size()); }

Residency Plan::of(const MemoryMapper& storage, uint64_t bytes) {
    // (The read gate measures a storage as if past the memory: tests/atlas/reads.py.)
    if (read_gate::covers(storage.get_data(), storage.get_data_size())) return Residency::Streamed;
    State* const s = t_governing;
    if (!s) {
        const bool in_memory = storage.is_pending() || storage.is_heap() || budget::fits(bytes);
        return in_memory ? Residency::Resident : Residency::Streamed;
    }
    return storage.is_pending() ? Residency::Resident : record(*s, storage, bytes);
}

void Plan::require_export(const std::string& what, uint64_t bytes, const char* hint) {
    const auto fits = [&] { return budget::fits(bytes, budget::Margin::half); };
    if (!fits() && !(budget::give_back() && fits()) && !(budget::give_back(budget::GiveBack::files) && fits()))
        budget::refuse(what, bytes, "the new array", hint, budget::Margin::half);
}

Plan Plan::step(const char* op, uint64_t min, uint64_t useful, uint64_t want) {
    Plan p;
    // The floor is granted past the room (other claims), never past the machine: at most half of
    // what giving back PyCauset's own file pages leaves (with 120 MB available an 786 MB floor took
    // 972 MB: m523; past the memory 8 MB is available beside 3.4 GB of those pages).
    if (min) min = std::min({min, want, budget::room_giving_back_files() / 2});
    if (min <= useful) min = 0;
    const uint64_t more = std::min(want, budget::room() / 2);
    if (more <= useful && !min) return p;
    auto claim = std::make_unique<budget::Claim>(min, more > useful ? more : min, op, budget::Pages{},
                                                 budget::Min::overdraft);
    if (claim->bytes() <= useful && !min) return p;
    if (State* gov = t_governing) {
        const std::lock_guard<std::mutex> lock(gov->records_m);
        gov->resident_room -= std::min(gov->resident_room, claim->bytes());
    }
    p.s_ = std::make_unique<State>();
    p.s_->op = op;
    p.s_->route.name = op;
    p.s_->claim = std::move(claim);
    return p;
}
std::shared_ptr<void> Plan::draw_work(uint64_t bytes) {
    State* const gov = t_governing;
    if (!gov || !bytes) return nullptr;
    const std::shared_ptr<std::atomic<uint64_t>> left = gov->work_left;
    uint64_t have = left->load(std::memory_order_relaxed);
    do {
        if (bytes > have) return nullptr;
    } while (!left->compare_exchange_weak(have, have - bytes, std::memory_order_relaxed));
    return std::shared_ptr<void>(left.get(), [left, bytes](void*) { left->fetch_add(bytes, std::memory_order_relaxed); });
}

bool Plan::derived_fits(uint64_t bytes) { return bytes <= budget::room() / 2; }

uint64_t Plan::keep(const void* p, uint64_t bytes, uint64_t in_flight) {
    State* const s = t_governing;
    if (!s) return budget::keep_resident(p, bytes, in_flight);
    std::lock_guard<std::mutex> lock(s->kept_m);  // (held while asking: one scan of a range, not one a worker)
    for (const State::Kept& k : s->kept)
        if (k.p == p && k.bytes == bytes && k.in_flight == in_flight) return k.keep;
    const uint64_t keep = budget::keep_resident(p, bytes, in_flight);
    s->kept.push_back({p, bytes, in_flight, keep});
    return keep;
}

void Plan::serve_only() { t_serves = true; }

Plan::State* Plan::governing_state() { return t_governing; }

Plan::OnWorker::OnWorker(State* s) : saved_(t_governing) { t_governing = s; }
Plan::OnWorker::~OnWorker() { t_governing = saved_; }


Plan::Outside::Outside() {
    if (t_outside_depth++ == 0) {
        t_outside_saved = t_governing;
        t_governing = nullptr;
    }
}

Plan::Outside::~Outside() {
    if (--t_outside_depth == 0) t_governing = t_outside_saved;
}

}  // namespace pycauset::core
