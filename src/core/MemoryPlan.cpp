// The plan at an operation's entry; see include/pycauset/core/MemoryPlan.hpp.
#include "pycauset/core/MemoryPlan.hpp"

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"

#include <algorithm>
#include <cassert>
#include <atomic>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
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
    // writes(): the room at the plan less its claim, less the Mapped files' bytes drawn from it (a
    // share outlives the plan: a file freed after the call gives its bytes back to nobody).
    std::shared_ptr<std::atomic<uint64_t>> file_room = std::make_shared<std::atomic<uint64_t>>(0);
    struct Kept {
        const void* p;
        uint64_t bytes, in_flight, keep;
    };
    std::mutex kept_m;
    std::vector<Kept> kept;  // keep()'s answers for the call (workers ask too)
};

namespace {
// Per thread: an operation is planned on the thread that called it; its pool workers carry it for
// their chunks (OnWorker), a watched step's thread writes its caller's state.
thread_local Plan::State* t_governing = nullptr;

uint64_t sat_add(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

std::string human(double b) {
    char out[32];
    if (b >= 1e9) std::snprintf(out, sizeof out, "%.1f GB", b / 1e9);
    else std::snprintf(out, sizeof out, "%.0f MB", b / 1e6);
    return out;
}

const char* name_of(const Cost& c) {
    const char* name = operation_name();  // the call's own name (inv runs solve's entry: "inverse")
    return name ? name : c.op;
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
    const uint64_t room = budget::room();
    State* const outer = t_governing;
    // A nested plan draws from its caller's claim where that covers it.
    const uint64_t outer_claim = outer && outer->claim ? outer->claim->bytes() : 0;
    const uint64_t avail = sat_add(room, outer_claim);

    // The route: the first (the RAM route) while it and the result fit; otherwise the fewest
    // passes among the routes whose minimum fits (the result then goes where the room puts it, a
    // file past it); none: refused with the numbers. A route whose minimum is below
    // budget::kSmallBytes always fits (as a small object is placed in RAM whatever the room).
    int pick = -1;
    if (!known || sat_add(cost.routes[0].work_want, cost.result_bytes) <= avail) pick = 0;
    if (pick < 0) {
        for (int i = 0; i < cost.n_routes; ++i)
            if ((cost.routes[i].work_min < budget::kSmallBytes || cost.routes[i].work_min <= avail) &&
                (pick < 0 || cost.routes[i].passes < cost.routes[pick].passes))
                pick = i;
    }
    if (pick < 0) {
        uint64_t need = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < cost.n_routes; ++i) need = std::min(need, cost.routes[i].work_min);
        std::string msg = std::string(s.op) + ": needs about " + human(static_cast<double>(need)) + " of RAM";
        if (*cost.why) msg += std::string(" (") + cost.why + ")";
        msg += ", and about " + human(static_cast<double>(avail)) +
               " are free above the memory reserve; refused rather than swap the machine (nothing was allocated)";
        if (*cost.hint) msg += std::string(". ") + cost.hint;
        throw pycauset::storage_error(msg);
    }
    s.route = cost.routes[pick];

    // The claim: the route's working memory, and the result beside it on the RAM route while
    // they fit (the result's storage is then drawn from it: placed in RAM).
    const uint64_t result_in = pick == 0 && sat_add(s.route.work_want, cost.result_bytes) <= room ? cost.result_bytes : 0;
    const uint64_t want = sat_add(s.route.work_want, result_in);
    if (known && want > 0 && !(outer && outer_claim >= s.route.work_want)) {
        const uint64_t min = std::min(s.route.work_min, room);  // (a nested plan's rest is its caller's)
        s.claim = std::make_unique<budget::Claim>(min, want, s.op, budget::Pages{s.route.pages, s.route.pages_bytes});
    }
    if (!outer) {
        s.governs = true;
        s.unspent = claimed() > s.route.work_want ? claimed() - s.route.work_want : 0;
        if (cost.bound_storage)
            s.bound = std::max(sat_add(cost.result_bytes, s.route.temp_bytes), room);
        s.file_room->store(room > claimed() ? room - claimed() : 0);
        s.governing_before = t_governing;
        t_governing = &s;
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
    if (s_ && s_->governs && t_governing == s_.get()) t_governing = s_->governing_before;
}

const Route& Plan::route() const {
    static const Route none{};
    return s_ ? s_->route : none;
}

uint64_t Plan::claimed() const { return s_ && s_->claim ? s_->claim->bytes() : 0; }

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

bool Plan::place(uint64_t bytes) {
    assert(!t_serves && "a placement asked on a thread that runs no operation");
    State* const s = t_governing;
    return budget::place_in_ram(bytes, s && charge(*s, bytes));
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

bool Plan::export_fits(uint64_t bytes) { return budget::fits(bytes, budget::Margin::half); }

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

namespace {
thread_local int t_outside_depth = 0;
thread_local Plan::State* t_outside_saved = nullptr;
}  // namespace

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
