// The plan at an operation's entry; see include/pycauset/core/MemoryPlan.hpp.
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/InMemory.hpp"  // refuse_line

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/ReadGate.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace pycauset::core {

struct AccountWatch;

struct Plan::State {
    // The memory account's check of a governing plan (last_account): ended by ~State, while the
    // claim is still held (a member destroyed after the body), and also when the constructor throws.
    AccountWatch* account = nullptr;
    ~State();
    bool unplanned = false;    // no plan: a thread's own grant, for its calls that made none (Unplanned)
    uint64_t preview = 0;      // that thread's preview (Plan::Steps), for its pool workers
    Grant* grant = nullptr;    // the governing plan's own; another's: the one its claim widens
    uint64_t work = 0;         // its claim's working memory (Plan::working)
    uint64_t granted = 0;      // what of its claims is scratch: that and the declared
    uint64_t per_part = 0, shared = 0;  // a loop()'s granted less than it asked; the one around it on its thread
    State* loop_around = nullptr;
    Route route;
    int route_index = 0;
    const char* op = "";
    std::unique_ptr<budget::Claim> claim;
    std::unique_ptr<budget::Claim> scratch;  // the declared scratch's (Stores::scratch)
    State* governing_before = nullptr;  // the thread's governing plan before this one (top-level only)
    bool governs = false;
    std::atomic<uint64_t> bound{std::numeric_limits<uint64_t>::max()};  // storage the call may create
    std::atomic<uint64_t> used{0};                        // storage it has created (workers too)
    std::atomic<uint64_t> unspent{0};                     // the claim's part for the result, not yet drawn
    bool spill = false;  // its declared storage did not fit beside the claim: the rest goes to files
    // writes(): the room at the plan less its claim, less the Mapped files' bytes drawn from it (a
    // share outlives the plan: a file freed after the call gives its bytes back to nobody).
    std::shared_ptr<std::atomic<uint64_t>> file_room = std::make_shared<std::atomic<uint64_t>>(0);
    // of(): one record per storage for the call, and the room its Resident files still have.
    std::mutex records_m;
    struct Record {
        const MemoryMapper* first;
        Residency second;
        const char* p;  // a file's bytes, taken when recorded: a temporary may be gone before the
        uint64_t bytes; // call ends, and its mapper is not read again (null: RAM storage)
    };
    std::vector<Record> records;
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
        double passes;  // its predicted reads past the memory, in multiples of its bytes
    };
    std::vector<Watched> watched;
    double passes = 1.0;
    Decision decision;  // (Decision.hpp's record; where it puts what the plan makes: Stores::Declared::kept)
    // The reads past the memory the decision predicted of each storage the plan makes (the I/O check's).
    std::array<double, Stores::kMost> made_passes{};
    // A composed plan's parts: for each, the part's operands as the decision's storages (Part::map).
    std::vector<std::vector<int>> part_maps, part_makes;  // (and as the composed cost's own: Model::P::makes)
    bool is_part = false;      // a nested plan that took its part's decision
    uint64_t part_work = 0;    // (its work)
    size_t part = 0;
    Plan* whole = nullptr;     // (the governing plan whose decision it took)
};

// The memory account's check (Plan::last_account): one sampler thread reads the process's private
// memory while governing plans live, and raises each live plan's figures.
struct AccountWatch {
    Plan::AccountRecord r;
    ProcessPrivate start;
    uint64_t claims0 = 0, pool0 = 0;
};

namespace {
struct Sampler {
    std::mutex m;
    std::condition_variable wake;
    std::vector<AccountWatch*> watches;
    bool started = false;
    Plan::AccountRecord last, worst;
};
Sampler& sampler() {
    static Sampler* s = new Sampler;  // (never destroyed: the detached thread reads it to the end)
    return *s;
}
std::atomic<int> g_account_every{-1};  // -1: not read yet (PYCAUSET_ACCOUNT_CHECK)

bool account_every() {
    int v = g_account_every.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("PYCAUSET_ACCOUNT_CHECK");
        v = e && *e && *e != '0' ? 1 : 0;
        int expected = -1;
        g_account_every.compare_exchange_strong(expected, v, std::memory_order_relaxed);
        v = g_account_every.load(std::memory_order_relaxed);
    }
    return v == 1;
}

uint64_t growth(uint64_t now, uint64_t was, int64_t pool_growth) {
    const int64_t g = static_cast<int64_t>(now) - static_cast<int64_t>(was) - pool_growth;
    return g > 0 ? static_cast<uint64_t>(g) : 0;
}

// One reading for every live watch (the sampler's mutex held). The pool's kept blocks are the
// engine's: grown, they are memory a call freed into the pool; fallen, a block lent again (to a
// claim, which counts it).
void sample(Sampler& s) {
    const ProcessPrivate p = read_process_private();
    const uint64_t claims = budget::claims(), pool = pool_held();
    for (AccountWatch* w : s.watches) {
        const uint64_t c = claims - std::min(claims, w->claims0);
        const int64_t dp = static_cast<int64_t>(pool) - static_cast<int64_t>(w->pool0);
        const uint64_t g = growth(p.committed, w->start.committed, dp), r = growth(p.resident, w->start.resident, dp);
        Plan::AccountRecord& a = w->r;
        a.claimed = std::max(a.claimed, c);
        a.grown = std::max(a.grown, g);
        a.unaccounted = std::max(a.unaccounted, g - std::min(g, c));
        a.unaccounted_resident = std::max(a.unaccounted_resident, r - std::min(r, c));
        ++a.samples;
    }
}

void run_sampler(Sampler& s) {
    Plan::serve_only();
    std::unique_lock<std::mutex> lk(s.m);
    for (;;) {
        s.wake.wait(lk, [&] { return !s.watches.empty(); });
        s.wake.wait_for(lk, std::chrono::milliseconds(5));
        if (!s.watches.empty()) sample(s);
    }
}

// (`own`: the plan's own claim, made before the watch begins: the claims' start leaves it out)
AccountWatch* watch_begin(const char* op, uint64_t own) {
    auto* w = new AccountWatch;
    w->r.op = op ? op : "";
    Sampler& s = sampler();
    std::lock_guard<std::mutex> lk(s.m);
    w->start = read_process_private();
    w->claims0 = budget::claims() - std::min(budget::claims(), own);
    w->pool0 = pool_held();
    s.watches.push_back(w);
    if (!s.started) {
        s.started = true;
        std::thread([&s] { run_sampler(s); }).detach();
    }
    s.wake.notify_all();
    return w;
}

int64_t past_tolerance(const Plan::AccountRecord& r) {
    return static_cast<int64_t>(r.unaccounted) - static_cast<int64_t>(r.tolerance());
}

// Past its tolerance, or the most it took within it (two calls within it: the larger, not the one of the smaller claim).
std::pair<int64_t, uint64_t> furthest(const Plan::AccountRecord& r) { return {std::max<int64_t>(past_tolerance(r), 0), r.unaccounted}; }

void watch_end(AccountWatch* w) {
    Plan::AccountRecord r;
    {
        Sampler& s = sampler();
        std::lock_guard<std::mutex> lk(s.m);
        sample(s);  // (the end: the claim still held, the result in it)
        s.watches.erase(std::find(s.watches.begin(), s.watches.end(), w));
        r = w->r;
        s.last = r;
        if (s.worst.op.empty() || furthest(r) > furthest(s.worst)) s.worst = r;
    }
    delete w;
    if (!r.within() && debug_trace::logging()) {
        char line[320];
        std::snprintf(line, sizeof line,
                      "account check: %s took %llu bytes of private memory past its claims (claimed %llu, grown %llu, "
                      "resident past them %llu; tolerance %llu)",
                      r.op.c_str(), static_cast<unsigned long long>(r.unaccounted),
                      static_cast<unsigned long long>(r.claimed), static_cast<unsigned long long>(r.grown),
                      static_cast<unsigned long long>(r.unaccounted_resident),
                      static_cast<unsigned long long>(r.tolerance()));
        debug_trace::log_only(line);
    }
}
}  // namespace

Plan::State::~State() {
    if (account) watch_end(account);
}

Plan::AccountRecord Plan::last_account(NameKey, bool worst, bool reset) {
    Sampler& s = sampler();
    std::lock_guard<std::mutex> lk(s.m);
    AccountRecord r = worst ? s.worst : s.last;
    if (reset) s.last = s.worst = {};
    return r;
}

void Plan::check_account(bool every) { g_account_every.store(every ? 1 : 0, std::memory_order_relaxed); }

namespace {
// Per thread: an operation is planned on the thread that called it; its pool workers carry it for
// their chunks (OnWorker), a watched step's thread writes its caller's state.
thread_local Plan::State* t_governing = nullptr;
thread_local Plan::State* t_loop = nullptr;  // the innermost Plan::loop this thread holds
}  // namespace

// The scratch of a call (BufferPool.hpp): what its claims allow and what its threads hold of it. Kept until the
// plans that widen it and the buffers out of it are gone (a buffer may outlive its call).
struct Grant {
    static constexpr uint64_t kPlan = uint64_t{1} << 48;  // a plan's hold on it, above the bytes in use
    std::atomic<uint64_t> held{kPlan};                    // plans * kPlan + bytes in use
    std::atomic<uint64_t> allowed{0};
    std::atomic<uint64_t> work{0};                        // of it, the governing plan's work no reader has drawn (Plan::draw_work)
    std::atomic<uint64_t> most_held{0}, most_allowed{0};  // (the meter's: Plan::last_scratch)
    std::atomic<uint64_t> late{0};
    bool unplanned = false;  // a thread's own, with no plan to end it
    std::mutex m;
    std::vector<std::unique_ptr<budget::Claim>> more;  // claimed past the plan's, while anything of it is in use

    static void raise(std::atomic<uint64_t>& most, uint64_t v) {
        uint64_t cur = most.load(std::memory_order_relaxed);
        while (v > cur && !most.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
    }
    void widen(uint64_t bytes) { raise(most_allowed, allowed.fetch_add(bytes, std::memory_order_relaxed) + bytes); }
    void narrow(uint64_t bytes) { allowed.fetch_sub(bytes, std::memory_order_relaxed); }
    void drop(uint64_t what) {
        if (held.fetch_sub(what, std::memory_order_acq_rel) == what) delete this;
    }
    uint64_t left() const {
        const uint64_t a = allowed.load(), h = held.load(std::memory_order_relaxed) % kPlan;
        return a > h ? a - h : 0;
    }
};

namespace {
std::atomic<uint64_t> g_unplanned_most{0};  // (the meter's: the most one thread's calls with no plan held)
std::atomic<uint64_t> g_late{0};
std::mutex g_last_scratch_m;
Plan::ScratchRecord g_last_scratch;

// The grant of a thread's calls that made no plan (small ones), a call at a time: in a state that stands in for
// the plan where the pool's workers carry it (governing_state), or 16 threads' small calls would share one slack and
// refuse each other where memory is short. Freed with the thread, or with the last buffer out of it.
struct Unplanned {
    Plan::State s;
    Unplanned() {
        s.unplanned = true;
        s.grant = new Grant;
        s.grant->unplanned = true;
    }
    ~Unplanned() { s.grant->drop(Grant::kPlan); }
};
thread_local Unplanned t_own;
thread_local Plan::State* t_carried = nullptr;  // (a worker's: its caller's t_own)

Plan::State* governing_or_own() { return t_governing ? t_governing : t_carried ? t_carried : &t_own.s; }
void govern(Plan::State* s) {
    const bool plan = s && !s->unplanned;
    t_governing = plan ? s : nullptr;
    t_carried = plan ? nullptr : s;
}
Grant* governing_grant() {
    Grant* const g = governing_or_own()->grant;
    return g ? g : t_own.s.grant;
}
// Whether a step's declared buffers need a claim: 1 MiB or more, or less than that on top of what the call holds already
// (a gather's 800 KB of points beside its reader's 260 KB a thread are small each, and late together).
bool past_small(uint64_t bytes) {
    if (bytes >= budget::kSmallBytes || !bytes) return bytes != 0;
    const Grant& g = *governing_grant();
    return g.held.load(std::memory_order_relaxed) % Grant::kPlan + bytes > g.allowed.load(std::memory_order_relaxed) + budget::kSmallBytes;
}

uint64_t sat_add(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

using budget::human;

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
    if (m.is_heap() || m.get_data(PYCAUSET_READ) == nullptr || bytes == 0) return;
    std::lock_guard<std::mutex> lock(g_held_m);
    g_held.push_back({&s, static_cast<const char*>(m.get_data(PYCAUSET_READ)), bytes});
}

Plan::State::Record record_entry(const MemoryMapper& m, Residency r) {
    if (m.is_heap()) return {&m, r, nullptr, 0};
    return {&m, r, static_cast<const char*>(m.get_data(PYCAUSET_READ)), m.get_data_size()};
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
    for (const auto& k : s.records)
        if (k.first == &m) return k.second;
    const Residency r = classify(m, bytes, s.resident_room);
    s.records.push_back(record_entry(m, r));
    if (r == Residency::Resident) hold_range(s, m, bytes);
    return r;
}

// A storage the governing plan `s` made and put in a file: read past the memory however much room is left, its
// reads held to the decision's `passes` under the I/O check, as an operand's are.
void record_made(Plan::State& s, const MemoryMapper& m, double passes) {
    if (m.is_heap()) return;  // (the thread's request for RAM won)
    std::lock_guard<std::mutex> lock(s.records_m);
    std::erase_if(s.records, [&](const Plan::State::Record& k) { return k.first == &m; });  // (a freed storage's, at its address)
    s.records.push_back(record_entry(m, Residency::Streamed));
    if (io_ledger::checking()) io_ledger::declare(m.get_data(PYCAUSET_READ), std::max(1.0, passes));
}
}  // namespace

Plan::Plan() = default;
Plan::Plan(Plan&&) noexcept = default;
Plan& Plan::operator=(Plan&& o) noexcept {
    if (this != &o) {
        Plan dropped(std::move(*this));  // this plan ends first
        s_ = std::move(o.s_);
        stores_ = o.stores_, small_work_ = o.small_work_;
    }
    return *this;
}

namespace {
// The figures one decision reads (the constructor's from the budget; preview's given).
struct Figures {
    uint64_t room = 0;   // what the plan may claim and keep
    uint64_t avail = 0;  // the room and a caller's claim (a nested plan's)
    bool known = true;   // the budget knows the machine (else everything in memory, route 0)
    int64_t request = -1;  // the thread's placement request (budget::thread_request)
};

// The call's storages, as the decision places them.
struct Store_ {
    const char* name = "";
    Store kind = Store::Operand;
    uint64_t bytes = 0;
    const MemoryMapper* mapper = nullptr;
    bool free = false;      // an operand in RAM or not made yet: nothing to read, no room taken
    bool keepable = true;   // may be in memory (the thread's request for files says no)
    bool anon = false;      // the route's undeclared temporaries (its temp_bytes: a bound)
    bool into = false;      // a result in the destination's storage: written, no new storage
    int made = -1;          // its index in the cost's Stores
};

struct Model {
    std::vector<Store_> stores;
    struct P {
        const Cost* cost;
        std::vector<int> map;    // the part's storage index -> stores (-1: not one of them)
        std::vector<int> makes;  // a composed cost's part: its declared storage -> the composed cost's (-1: its own)
    };
    std::vector<P> parts;
    std::vector<int> own;  // a composed cost's storages that no part names
    int anon = -1, result = -1;
};

double passes_of(const Route& r, uint64_t w) { return r.passes_at ? r.passes_at(w) : r.passes; }

// A part's route's traffic past the memory of its storage `i` (Cost::index), Route::sweeps' or the defaults.
Sweeps sweeps_of(const Cost& k, const Route& r, int i, uint64_t w) {
    const int d = i - k.n_operands, main = k.main_result();  // (what it declares, the first result last)
    const bool last = i + 1 == k.n_storages();
    const Store kind = i < k.n_operands ? Store::Operand
                       : last           ? Store::Result
                                        : k.store(d + (main >= 0 && d >= main ? 1 : 0)).kind;
    if (kind == Store::Result && !last) return {0, 1};
    if (r.sweeps) return r.sweeps(i, w);
    if (kind == Store::Operand) return {passes_of(r, w), 0};
    return kind == Store::Temp ? Sweeps{1, 1} : Sweeps{0, 1};
}

Model model_of(const Cost& c, const Figures& f) {
    Model m;
    auto keepable = [&](uint64_t b) { return f.request < 0 || b <= static_cast<uint64_t>(f.request); };
    std::vector<int> op_index(static_cast<size_t>(std::max(c.n_operands, 0)));
    for (int i = 0; i < c.n_operands; ++i) {
        const Operand& o = c.operand(i);
        int at = -1;
        if (o.storage)
            for (int j = 0; j < i; ++j)
                if (c.operand(j).storage == o.storage) at = op_index[static_cast<size_t>(j)];
        if (at >= 0) {  // (a storage declared twice, A + A: the larger range)
            m.stores[static_cast<size_t>(at)].bytes = std::max(m.stores[static_cast<size_t>(at)].bytes, o.bytes);
        } else {
            Store_ st;
            st.name = "operand";
            st.bytes = o.bytes;
            st.mapper = o.storage;
            st.free = o.storage && (o.storage->is_heap() || o.storage->is_pending());
            at = static_cast<int>(m.stores.size());
            m.stores.push_back(st);
        }
        op_index[static_cast<size_t>(i)] = at;
    }
    uint64_t declared = 0;
    const int first_made = static_cast<int>(m.stores.size());
    const auto made = [&](int i) {
        const Stores::Declared& d = c.store(i);
        Store_ st;
        st.name = d.name;
        st.kind = d.kind;
        st.bytes = d.bytes;
        st.free = d.into && d.into_ram;
        st.keepable = !d.into && keepable(d.bytes);
        st.into = d.into;
        st.made = i;
        return st;
    };
    const int result = c.main_result();  // (a later one is a storage of its own, written once)
    for (int i = 0; i < c.stores(); ++i) {
        if (i == result) continue;
        if (c.store(i).kind == Store::Temp) declared = sat_add(declared, c.store(i).bytes);
        m.stores.push_back(made(i));
    }
    const int n_made = static_cast<int>(m.stores.size()) - first_made;
    if (!c.n_parts && c.routes[0].temp_bytes > declared) {  // (route 0's only)
        Store_ st;
        st.name = "temporaries";
        st.kind = Store::Temp;
        st.bytes = c.routes[0].temp_bytes - declared;
        st.keepable = keepable(st.bytes);
        st.anon = true;
        m.anon = static_cast<int>(m.stores.size());
        m.stores.push_back(st);
    }
    {
        Store_ st;
        st.name = "result";
        st.kind = Store::Result;
        st.bytes = c.result_bytes;
        st.keepable = keepable(st.bytes);
        if (result >= 0) st = made(result);
        m.result = static_cast<int>(m.stores.size());
        m.stores.push_back(st);
    }
    // (an index of c's own storages: Cost::index)
    const auto store_at = [&](int i) {
        return i < c.n_operands ? op_index[static_cast<size_t>(i)] : i < c.n_operands + n_made ? first_made + (i - c.n_operands) : m.result;
    };
    if (!c.n_parts) {
        Model::P part{&c, std::vector<int>(static_cast<size_t>(c.n_storages()), -1), {}};
        for (size_t i = 0; i < part.map.size(); ++i) part.map[i] = store_at(static_cast<int>(i));
        m.parts.push_back(std::move(part));
        return m;
    }
    std::vector<char> named(m.stores.size(), 0);
    for (int p = 0; p < c.n_parts; ++p) {
        const Cost& k = *c.parts[p].cost;
        Model::P part{&k, std::vector<int>(static_cast<size_t>(k.n_storages()), -1), std::vector<int>(static_cast<size_t>(k.stores()), -1)};
        for (size_t i = 0; i < part.map.size(); ++i) {
            const int to = c.parts[p].map ? c.parts[p].map[i] : -1;
            if (to < 0) continue;
            part.map[i] = store_at(to);
            named[static_cast<size_t>(part.map[i])] = 1;
        }
        for (int j = 0; j < k.stores(); ++j) {
            const int to = part.map[static_cast<size_t>(k.index({j}))];
            if (to < 0) continue;
            if (m.stores[static_cast<size_t>(to)].made < 0 || m.stores[static_cast<size_t>(to)].bytes != k.store(j).bytes)
                throw std::logic_error("Plan: a part makes a storage its composed cost declares otherwise");
            part.makes[static_cast<size_t>(j)] = m.stores[static_cast<size_t>(to)].made;
        }
        m.parts.push_back(std::move(part));
    }
    for (size_t i = 0; i < named.size(); ++i)
        if (!named[i] && m.stores[i].kind != Store::Operand) m.own.push_back(static_cast<int>(i));
    return m;
}

// One candidate: a route per part, the work, what is kept, and its predicted device bytes.
struct Candidate {
    bool ok = false;
    std::vector<int> routes;
    uint64_t work = 0, kept_bytes = 0;
    std::vector<char> kept;
    std::vector<double> read, write;  // per store, predicted bytes
    std::vector<double> streamed;     // per store, its reads past the memory (multiples): the I/O check's
    double bytes = 0;
};

// The RAM route's least working memory with its result in a file: the writer's stripes beside
// what it still holds while writing (RangeWriter::least_held, Route::work_writing; a qr of 3,000
// whose Q and R went to files was OOM-killed in a 225 MB container: catalog 810).
uint64_t with_writer(const Cost& k, int r) {
    const Route& route = k.routes[r];
    if (r != 0 || !k.result_file) return route.work_min;
    uint64_t most = k.main_result() < 0 ? k.result_bytes : 0;  // (each result by its own writer, one after the other)
    for (int i = 0; i < k.stores(); ++i)
        if (k.store(i).kind == Store::Result) most = std::max(most, k.store(i).bytes);
    return std::max(route.work_min, sat_add(std::min(route.work_writing, route.work_min), RangeWriter::least_held(most)));
}

// Whether f(i) for a result of the part, the call's storage i.
template <typename F>
bool any_result(const Model& m, const Model::P& part, const F& f) {
    const int last = part.map.back();
    if (last >= 0 && f(static_cast<size_t>(last))) return true;
    for (size_t i = static_cast<size_t>(part.cost->n_operands); i + 1 < part.map.size(); ++i)
        if (const int to = part.map[i]; to >= 0 && m.stores[static_cast<size_t>(to)].kind == Store::Result && f(static_cast<size_t>(to))) return true;
    return false;
}

// The candidate of routes `rs` at work `w`: keeps, in this order, what its routes need in memory
// (a result factored in place), then what saves the most device bytes per byte kept (the swept
// most stays; the written once goes to disk first), then, with what room is left, what saves
// nothing (a storage read once: the pages stay, as they would); evaluates its bytes.
Candidate evaluate(const Model& m, const Figures& f, const std::vector<int>& rs, uint64_t w) {
    Candidate c;
    c.routes = rs;
    c.work = w;
    const size_t n = m.stores.size();
    std::vector<double> sr(n, 0), sw(n, 0);  // traffic past the memory, multiples
    std::vector<char> forced(n, 0);
    bool small = true;  // every part's minimum small (it always fits)
    for (size_t p = 0; p < m.parts.size(); ++p) {
        const Cost& k = *m.parts[p].cost;
        const Route& r = k.routes[rs[p]];
        const uint64_t wp = std::min(w, std::max(r.work_want, r.work_min));
        if (r.work_min >= budget::kSmallBytes) small = false;
        if (wp < r.work_min && r.work_min >= budget::kSmallBytes) return c;
        for (size_t i = 0; i < m.parts[p].map.size(); ++i) {
            const int to = m.parts[p].map[i];
            if (to < 0) continue;
            const Store_& st = m.stores[static_cast<size_t>(to)];
            const Sweeps sw_i = st.anon ? Sweeps{} : sweeps_of(k, r, static_cast<int>(i), wp);
            sr[static_cast<size_t>(to)] += sw_i.reads;
            sw[static_cast<size_t>(to)] += sw_i.writes;
        }
        if (r.result_in_ram) {
            const int res = m.parts[p].map.back();
            if (res < 0 || !m.stores[static_cast<size_t>(res)].keepable) return c;
            forced[static_cast<size_t>(res)] = 1;
        }
    }
    for (const int i : m.own) {
        sr[static_cast<size_t>(i)] = m.stores[static_cast<size_t>(i)].kind == Store::Temp ? 1 : 0;
        sw[static_cast<size_t>(i)] = 1;
    }
    if (f.known && w > f.avail && !small) return c;
    auto kept_cost = [&](size_t i) {
        const Store_& st = m.stores[i];
        if (st.free) return 0.0;
        if (st.kind == Store::Operand) return std::min(1.0, sr[i]) * double(st.bytes);
        return 0.0;
    };
    auto streamed_cost = [&](size_t i) {
        const Store_& st = m.stores[i];
        return st.free ? 0.0 : (sr[i] + sw[i]) * double(st.bytes);
    };
    c.kept.assign(n, 0);
    const bool route0 = m.parts.size() == 1 && rs[0] == 0;
    uint64_t left = f.avail > w ? f.avail - w : 0;
    // (what a route needs in memory: in this plan's own room, not a caller's claim)
    uint64_t own = f.room > w ? f.room - w : 0;
    for (size_t i = 0; i < n; ++i) {
        if (!forced[i]) continue;
        const uint64_t b = m.stores[i].bytes;
        if (f.known && (b > left || b > own)) return c;
        c.kept[i] = 1;
        left -= std::min(left, b);
        own -= std::min(own, b);
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < n; ++i)
        if (!c.kept[i]) order.push_back(i);
    auto saving = [&](size_t i) { return streamed_cost(i) - kept_cost(i); };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const double da = saving(a) / double(std::max<uint64_t>(m.stores[a].bytes, 1));
        const double db = saving(b) / double(std::max<uint64_t>(m.stores[b].bytes, 1));
        return da > db;
    });
    // The RAM route with its result in a file holds the writer's stripes beside what it still
    // holds while writing: in the room left (they are the writer's, not the route's work).
    const auto writer_fits = [&] {
        for (size_t p = 0; p < m.parts.size() && f.known; ++p) {
            const Cost& k = *m.parts[p].cost;
            if (rs[p] != 0 || k.routes[0].work_min < budget::kSmallBytes) continue;
            const uint64_t need = with_writer(k, 0);  // (of the claim, the largest part's)
            if (need > w && need - w > left && any_result(m, m.parts[p], [&](size_t i) { return !c.kept[i]; })) return false;
        }
        return true;
    };
    for (size_t from = 0;; ++from) {
        for (size_t at = from; at < order.size(); ++at) {
            const size_t i = order[at];
            const Store_& st = m.stores[i];
            if (st.free) {
                c.kept[i] = 1;
                continue;
            }
            if (c.kept[i] || !st.keepable || (st.anon && !route0)) continue;
            if (f.known && st.bytes > left) continue;
            c.kept[i] = 1;
            left -= std::min(left, st.bytes);
        }
        if (writer_fits()) break;
        // Not in what is left: without the storage worth the most, in whose room the result may stay (an
        // inverse's identity), or its writer; none left to give up: no candidate.
        while (from < order.size() && (!c.kept[order[from]] || m.stores[order[from]].free)) ++from;
        if (from == order.size()) return c;
        c.kept[order[from]] = 0;
        left += m.stores[order[from]].bytes;
    }
    c.read.assign(n, 0);
    c.write.assign(n, 0);
    c.streamed = sr;
    for (size_t i = 0; i < n; ++i) {
        const Store_& st = m.stores[i];
        if (c.kept[i]) {
            c.read[i] = kept_cost(i);
            if (!st.free) c.kept_bytes = sat_add(c.kept_bytes, st.bytes);
        } else if (!st.free) {
            c.read[i] = sr[i] * double(st.bytes);
            c.write[i] = sw[i] * double(st.bytes);
        }
        c.bytes += c.read[i] + c.write[i];
    }
    c.ok = true;
    return c;
}

// The decision for `cost` on figures `f` (the pure part of the constructor; Plan::preview).
// Every candidate (a route for each part, a working memory, what is kept) is evaluated by its
// predicted device bytes, the RAM route included; the fewest win. A tie (within a MiB, or a
// millionth) goes to the earlier routes, then the larger work, then (by the fill) more kept.
Candidate decide(const Model& m, const Figures& f) {
    const size_t np = m.parts.size();
    std::vector<int> rs(np, 0);
    Candidate best;
    // (The RAM route with its result in a file loses a tie: the RAM route is the one for a call
    // that fits with its result, the out-of-core routes are built to write theirs; as the plan
    // chose before it weighed bytes.)
    auto spills = [&](const Candidate& c) {
        for (const int r : c.routes)
            if (r != 0) return false;
        for (size_t i = 0; i < m.stores.size(); ++i)
            if (m.stores[i].kind == Store::Result && !c.kept[i] && m.stores[i].bytes >= budget::kSmallBytes) return true;
        return false;
    };
    // The candidate at work `w`, taken where it is better. True: no other can be (it keeps the results, and moves
    // fewer bytes than a tie is wide), as for every call with room for all it wants.
    const auto consider = [&](uint64_t w) {
        Candidate c = evaluate(m, f, rs, w);
        if (!c.ok) return false;
        const double tol = std::max(double(uint64_t{1} << 20), 1e-6 * best.bytes);
        if (!best.ok || c.bytes < best.bytes - tol || (c.bytes <= best.bytes + tol && spills(best) && !spills(c)))
            best = std::move(c);
        return best.bytes <= double(uint64_t{1} << 20) && !spills(best);
    };
    for (;;) {
        // The works worth trying: each part's least and wanted (the most first), the RAM route's with its writer,
        // and the room less each prefix of the storages in the order they would be kept.
        uint64_t lo = 0, hi = 0;
        for (size_t p = 0; p < np; ++p) {
            const Route& r = m.parts[p].cost->routes[rs[p]];
            lo = std::max(lo, r.work_min);
            hi = std::max(hi, std::max(r.work_want, r.work_min));
        }
        if (consider(hi)) return best;
        std::vector<uint64_t> ws;
        for (size_t p = 0; p < np; ++p) {
            const Cost& k = *m.parts[p].cost;
            const Route& r = k.routes[rs[p]];
            ws.push_back(r.work_min);
            ws.push_back(r.work_want);
            if (rs[p] == 0) ws.push_back(with_writer(k, 0));
        }
        if (!f.known) {
            ws.clear();
        } else {
            // (the storages that could be kept, largest first: the room past each prefix of them,
            // and past each one alone)
            std::vector<uint64_t> sizes;
            for (const Store_& st : m.stores)
                if (!st.free && st.keepable) sizes.push_back(st.bytes);
            std::sort(sizes.begin(), sizes.end(), std::greater<uint64_t>());
            ws.push_back(f.avail);
            uint64_t prefix = 0;
            for (const uint64_t b : sizes) {
                prefix = sat_add(prefix, b);
                if (prefix < f.avail) ws.push_back(f.avail - prefix);
                if (b < f.avail) ws.push_back(f.avail - b);
            }
        }
        for (uint64_t& w : ws) w = std::clamp(w, lo, hi);
        std::sort(ws.begin(), ws.end(), std::greater<uint64_t>());
        ws.erase(std::unique(ws.begin(), ws.end()), ws.end());
        for (const uint64_t w : ws)
            if (w != hi && consider(w)) return best;
        size_t p = 0;  // (the next combination of routes)
        for (; p < np; ++p) {
            if (++rs[p] < m.parts[p].cost->n_routes) break;
            rs[p] = 0;
        }
        if (p == np) break;
    }
    return best;
}

Decision record_of(const Model& m, const Candidate& c, const Figures& f) {
    Decision d;
    d.n_parts = static_cast<int>(std::min<size_t>(m.parts.size(), 4));
    for (int p = 0; p < d.n_parts; ++p) {
        const Cost& k = *m.parts[static_cast<size_t>(p)].cost;
        const Route& r = k.routes[c.routes[static_cast<size_t>(p)]];
        Decision::PartPick& pick = d.parts[p];
        pick.label = k.label;
        pick.route = c.routes[static_cast<size_t>(p)];
        pick.route_name = r.name;
        pick.work = std::min(c.work, std::max(r.work_want, r.work_min));
        pick.passes = passes_of(r, pick.work);
        pick.arithmetic = r.arithmetic ? r.arithmetic(pick.work) : 0;
        d.arithmetic += pick.arithmetic;
    }
    d.work = c.work;
    d.peak = sat_add(c.work, c.kept_bytes);
    for (size_t i = 0; i < m.stores.size(); ++i) {
        const Store_& st = m.stores[i];
        Decision::Storage s;
        s.name = st.name;
        s.kind = st.kind;
        s.bytes = st.bytes;
        s.kept = c.kept[i];
        s.read = c.read[i];
        s.write = c.write[i];
        d.read += s.read;
        d.write += s.write;
        d.storages.push_back(s);
        if (st.kind == Store::Result && !st.free && !c.kept[i]) d.writing = sat_add(d.writing, RangeWriter::most_held(st.bytes));
    }
    if (f.known) d.writing = std::min(d.writing, f.avail > d.peak ? f.avail - d.peak : 0);  // (it claims what is left)
    d.peak = sat_add(d.peak, d.writing);
    return d;
}

// The least working memory any route of the cost needs (a refusal's figure).
uint64_t least_need(const Cost& cost) {
    uint64_t need = 0;
    const int np = cost.n_parts ? cost.n_parts : 1;
    for (int p = 0; p < np; ++p) {
        const Cost& k = cost.n_parts ? *cost.parts[p].cost : cost;
        uint64_t part = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < k.n_routes; ++i)
            if (!k.routes[i].result_in_ram) part = std::min(part, with_writer(k, i));
        if (part == std::numeric_limits<uint64_t>::max()) part = sat_add(k.routes[0].work_want, k.result_bytes);
        need = std::max(need, part);
    }
    return need;
}

thread_local Plan::Steps* t_steps = nullptr;
thread_local int t_outside_depth = 0;  // (Plan::Outside's)
}  // namespace

std::atomic<int> Plan::g_steps{0};

std::string Decision::text() const {
    std::string out;
    char buf[200];
    for (int p = 0; p < n_parts; ++p) {
        std::snprintf(buf, sizeof buf, "%s%s%s%s (work %s, passes %.2f)", p ? "; " : "", parts[p].label,
                      *parts[p].label ? ": " : "", parts[p].route_name, budget::human(double(parts[p].work)).c_str(), parts[p].passes);
        out += buf;
    }
    for (const Storage& s : storages) {
        std::snprintf(buf, sizeof buf, "; %s %s %s", s.name, budget::human(double(s.bytes)).c_str(),
                      s.kept ? "kept" : "streamed");
        out += buf;
    }
    std::snprintf(buf, sizeof buf, "; predicted read %s, written %s, peak %s", budget::human(read).c_str(),
                  budget::human(write).c_str(), budget::human(double(peak)).c_str());
    out += buf;
    if (writing > 0) {
        std::snprintf(buf, sizeof buf, " (the file writer's %s in it)", budget::human(double(writing)).c_str());
        out += buf;
    }
    if (arithmetic > 0) {
        std::snprintf(buf, sizeof buf, ", arithmetic %.3g", arithmetic);
        out += buf;
    }
    return out;
}

Decision Plan::preview(const Cost& cost, uint64_t room) {
    Figures f;
    f.room = f.avail = room;
    const Model m = model_of(cost, f);
    const Candidate c = decide(m, f);
    if (!c.ok) {
        Decision d;
        d.refused = true;
        d.work = least_need(cost);
        return d;
    }
    return record_of(m, c, f);
}

static std::atomic<uint64_t> g_steps_made{0};
Plan::Steps::Steps() : previews_(false), id_(++g_steps_made), room_(0), saved_(t_steps) { t_steps = this, ++g_steps; }
Plan::Steps::Steps(uint64_t room) : previews_(true), id_(++g_steps_made), room_(room), saved_(t_steps) {
    t_steps = this, ++g_steps;
    t_own.s.preview = id_;
}
Plan::Steps::~Steps() {
    t_steps = saved_, --g_steps;
    t_own.s.preview = previewing();
}

void Plan::Steps::add(Decision&& d, const Stores& made) {
    result_ = {}, in_ram_ = false;
    if (const int i = made.main_result(); i >= 0 && !d.refused) {
        const Stores::Declared& r = made.store(i);
        result_ = r.shape;
        in_ram_ = r.into ? r.into_ram : d.storages.back().kept;  // (record_of: the first result is the last storage)
    }
    if (around_ >= 0 && t_outside_depth == 0) return void(decisions_[static_cast<size_t>(around_)].refused |= d.refused);
    d.at_most = assumed_;
    d.peak = sat_add(d.peak, held_->load());
    decisions_.push_back(std::move(d));
}

Plan::Around::Around(const std::function<Plan()>& plan) {
    try {
        plan_ = std::make_unique<Plan>(plan());
    } catch (const Previewed& p) {
        if (!p.planned) throw;
        go_on(false);
        in_ = t_steps;
        before_ = std::exchange(in_->around_, static_cast<int>(in_->decisions_.size()) - 1);
        kept_ = in_->decisions_.back().peak - in_->decisions_.back().writing;
    }
}
Plan::Around::~Around() {
    if (in_) in_->around_ = before_;
}
bool Plan::Around::holds(uint64_t bytes) {
    if (in_) {
        Decision& d = in_->decisions_[static_cast<size_t>(in_->around_)];
        d.peak = std::max(d.peak, sat_add(kept_, sat_add(in_->held_->load(), bytes)));
    }
    return previews();
}

// The governing plan of a previewed step (its constructor's other way, out of line): decided, recorded, unwound.
[[noreturn]] PYCAUSET_NOINLINE void Plan::Steps::preview(const Cost& cost, uint64_t scratch) {
    add(Plan::preview(cost, room() - std::min(room(), scratch)), cost);
    // The lazy operands the step computes inside it are steps of their own.
    const Shape result = result_;
    const bool in_ram = in_ram_;
    for (int i = 0; i < cost.n_operands && !decisions_.back().refused; ++i)
        if (const MemoryMapper* const x = cost.operand(i).storage; x && x->is_pending()) x->ensure();
    result_ = result, in_ram_ = in_ram;
    throw Previewed{true};
}

void Plan::go_on(bool assumed) {
    Steps* const s = t_steps;
    if (!s || !s->previews_ || s->decisions_.empty() || s->decisions_.back().refused) throw;
    s->assumed_ |= assumed;
}

uint64_t Plan::previewing() { return t_steps ? (t_steps->previews_ ? t_steps->id_ : 0) : t_carried ? t_carried->preview : 0; }

// What holds a result of `bytes` in memory: off the later steps' room while it lives.
static std::shared_ptr<void> held_while(uint64_t bytes, bool in_ram, const std::shared_ptr<std::atomic<uint64_t>>& held) {
    if (!in_ram) return nullptr;
    held->fetch_add(bytes);
    return std::shared_ptr<void>(nullptr, [held, bytes](void*) { held->fetch_sub(bytes); });
}

static std::shared_ptr<MemoryMapper> imagined_storage(const Shape& shape, bool in_ram, const std::shared_ptr<std::atomic<uint64_t>>& held) {
    const uint64_t bytes = ObjectFactory::storage_bytes(shape);
    return MemoryMapper::imagined(bytes, in_ram, held_while(bytes, in_ram, held));
}

void Plan::imagine(MemoryMapper& storage, const std::function<void()>& compute) {
    try {
        compute();
    } catch (const Previewed& p) {
        if (!p.planned) throw;
        go_on(false);
        const Shape r = std::exchange(t_steps->result_, {});
        if (r.dtype == DataType::UNKNOWN) throw;
        const uint64_t bytes = ObjectFactory::storage_bytes(r);
        storage.imagine(bytes, t_steps->in_ram_, held_while(bytes, t_steps->in_ram_, t_steps->held_), t_steps->id_);
    }
}

std::unique_ptr<MatrixBase> Plan::imagined_matrix() {
    go_on(false);
    const Shape r = std::exchange(t_steps->result_, {});
    if (r.dtype == DataType::UNKNOWN || r.structure == Structure::VECTOR) throw;  // (the call says more than its plan did)
    MatrixOptions opts;
    opts.has_diagonal = r.has_diagonal;
    return adopt_matrix(r.structure, r.dtype, imagined_storage(r, t_steps->in_ram_, t_steps->held_), r.rows, r.cols, opts);
}

std::unique_ptr<VectorBase> Plan::imagined_vector() {
    go_on(false);
    const Shape r = std::exchange(t_steps->result_, {});
    if (r.dtype == DataType::UNKNOWN || r.structure != Structure::VECTOR) throw;
    return ObjectFactory::clone_vector(imagined_storage(r, t_steps->in_ram_, t_steps->held_), r.rows, 1, r.dtype, r.structure);
}

const Decision& Plan::decision() const {
    static const Decision none{};
    if (!s_) return none;
    return s_->is_part ? s_->whole->s_->decision : s_->decision;
}

// The running call's name: this thread's, or on a pool worker, which has none, the governing plan's.
static const char* call_name(NameKey key) {
    const char* name = operation_name(key);
    return name ? name : t_governing ? t_governing->op : nullptr;
}

const char* Plan::name_of(const Cost& cost) {
    const char* name = call_name(NameKey());
    return name ? name : *cost.label ? cost.label : "the call";
}

// `held` bytes of `g` in use, more than it allows, `bytes` of them not allocated yet.
void Plan::take_late(Grant& g, uint64_t held, uint64_t bytes) {
    const std::lock_guard<std::mutex> lock(g.m);
    const uint64_t allowed = g.allowed.load(std::memory_order_relaxed);
    if (held <= allowed + budget::kSmallBytes) return;  // (another thread's late claim covers it)
    if (!budget::known()) return;
    const uint64_t past = std::max(held - allowed, budget::kSmallBytes);
    g_late.fetch_add(past, std::memory_order_relaxed);  // (said first: the claim may refuse the call)
    const char* name = call_name(NameKey());
    char line[240];
    std::snprintf(line, sizeof line, "late: %s took a buffer of %llu bytes, %llu past the scratch its plan granted (%llu)",
                  name ? name : "a call", static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(past),
                  static_cast<unsigned long long>(allowed));
    if (io_ledger::checking()) io_ledger::breach(line);
    debug_trace::log_only(line);
    g.more.push_back(std::make_unique<budget::Claim>(past, past));  // (or refused here)
    g.allowed.fetch_add(past, std::memory_order_relaxed);
    g.late.fetch_add(past, std::memory_order_relaxed);
}

Grant* grant_take(size_t bytes) {
    Grant* const g = governing_grant();
    const uint64_t held = (g->held.fetch_add(bytes) + bytes) % Grant::kPlan;
    std::atomic<uint64_t>& most = g->unplanned ? g_unplanned_most : g->most_held;
    if (held > most.load(std::memory_order_relaxed)) Grant::raise(most, held);
    if (held > g->allowed.load() + budget::kSmallBytes) [[unlikely]] {
        try {
            Plan::take_late(*g, held, bytes);
        } catch (...) {
            g->drop(bytes);
            throw;
        }
    }
    return g;
}

void grant_give(Grant* g, size_t bytes) {
    if (g->unplanned && g->late.load(std::memory_order_relaxed)) [[unlikely]] {
        // No plan ends for it: its late claims go with the last buffer. Taken off first, then asked whether a buffer
        // is held: one taken meanwhile sees the smaller grant, or is seen here and the claims stay.
        const std::lock_guard<std::mutex> lock(g->m);
        uint64_t claims = 0;
        for (const auto& c : g->more) claims += c->bytes();
        g->allowed.fetch_sub(claims);
        if (g->held.load() % Grant::kPlan == bytes) g->more.clear(), g->late.store(0, std::memory_order_relaxed);
        else g->allowed.fetch_add(claims);
    }
    g->drop(bytes);
}

void refuse_claim(uint64_t bytes) {
    const char* name = call_name(NameKey());
    budget::refuse(name ? name : "the call", bytes, "its working memory");
}

Plan::Handed Plan::part(size_t i) {
    return s_ && s_->governs && i < s_->part_maps.size() ? Handed(this, i) : Handed();
}

// A part handed over by the governing plan (an inverse's factor, then its solve): takes the part's
// decision (route and work) and claims nothing; the call never re-decides halfway. (Its own function:
// in the constructor it cost every plan the inlining of two small helpers, 90 instructions an inverse.)
PYCAUSET_NOINLINE void Plan::take_part(const Cost& cost, Handed handed) {
    State& s = *s_;
    State* const whole = handed.of_->s_.get();
    const size_t p = handed.part_;
    const Decision::PartPick& pick = whole->decision.parts[p];
    if (pick.route >= cost.n_routes) throw std::logic_error("Plan: a part planned with another cost than its own");
    s.is_part = true;
    s.whole = handed.of_;
    s.part = p;
    s.route = cost.routes[pick.route];
    s.route_index = pick.route;
    s.route.passes = pick.passes;
    s.part_work = pick.work;
    // (its operands that exist now, the factor an earlier part made: where the decision put them)
    const std::vector<int>& map = whole->part_maps[p];
    for (int i = 0; i < cost.n_operands && static_cast<size_t>(i) < map.size(); ++i) {
        const Operand& o = cost.operand(i);
        if (!o.storage || o.storage->is_pending() || map[static_cast<size_t>(i)] < 0) continue;
        const bool kept = whole->decision.storages[static_cast<size_t>(map[static_cast<size_t>(i)])].kept;
        const std::lock_guard<std::mutex> lock(whole->records_m);
        bool seen = false;
        for (const auto& r : whole->records) seen |= r.first == o.storage;
        if (!seen)
            whole->records.push_back(record_entry(
                *o.storage, kept || o.storage->is_heap() ? Residency::Resident : Residency::Streamed));
    }
    if (debug_trace::logging()) {
        char line[256];
        std::snprintf(line, sizeof line, "plan: %s; route %s; claim 0; result %llu; passes %.2f | part %s of the call's plan",
                      s.op, s.route.name, static_cast<unsigned long long>(cost.result_bytes), s.route.passes, cost.label);
        debug_trace::log_only(line);
    }
}

Plan::Plan(const Cost& cost, Handed handed) : s_(std::make_unique<State>()), stores_(cost) {
    State& s = *s_;
    s.op = name_of(cost);
    State* const outer = t_governing;
    if (handed.of_) {
        take_part(cost, handed);
        return;
    }
    Steps* const steps = !outer && g_steps.load(std::memory_order_relaxed) ? t_steps : nullptr;
    const bool known = budget::known();
    // Its scratch first: the room read below is what it leaves.
    uint64_t scratch = 0;
    for (int p = 0; p < cost.n_parts; ++p) scratch = std::max(scratch, cost.parts[p].cost->scratch_bytes());
    scratch += cost.scratch_bytes();
    if (steps && steps->previews_) steps->preview(cost, scratch);
    if (known && past_small(scratch))
        s.scratch = std::make_unique<budget::Claim>(scratch, scratch, budget::Min::overdraft);
    // A nested plan draws from its caller's claim where that covers it.
    const uint64_t outer_claim = outer && outer->claim ? outer->claim->bytes() : 0;

    // The decision (decide(): the fewest predicted device bytes over every route, work and what
    // is kept); none fits: what is held by choice given back once (budget::give_back) and the
    // room read again, then refused with the numbers. A route whose minimum is below
    // budget::kSmallBytes always fits (as a small object is placed in RAM whatever the room).
    Figures f;
    f.known = known;
    f.request = budget::thread_request();
    Model model;
    Candidate pick;
    uint64_t room = 0;
    for (int attempt = 0; attempt < 3 && !pick.ok; ++attempt) {  // (then what is held by choice, then file pages)
        if (attempt && !budget::give_back(attempt == 1 ? budget::GiveBack::held : budget::GiveBack::files)) continue;
        // (with what is held by choice: given back below when the pick needs it)
        room = attempt ? budget::room() : budget::room_giving_back_held();
        f.room = room;
        f.avail = sat_add(room, outer_claim);
        model = model_of(cost, f);
        pick = decide(model, f);
    }
    if (!pick.ok)
        budget::refuse(s.op, least_need(cost), cost.why, cost.hint, budget::Margin::reserve, outer_claim);
    // The claim: the work, and every temporary and the result the decision keeps (their storage is
    // then drawn from it: placed in RAM).
    const auto wanted = [&] {
        uint64_t kept = pick.work;
        for (size_t i = 0; i < model.stores.size(); ++i)
            if (model.stores[i].kind != Store::Operand && !model.stores[i].into && pick.kept[i])
                kept = sat_add(kept, model.stores[i].bytes);
        return kept;
    };
    // The pick took memory held by choice (room_giving_back_held): given back before it is claimed.
    if (known && !outer && wanted() > budget::room()) budget::give_back(budget::GiveBack::held);
    if (known && wanted() > 0 && !(outer && outer_claim >= pick.work && outer->grant->left() >= pick.work)) {
        uint64_t work_min = 0;
        for (size_t p = 0; p < model.parts.size(); ++p)
            work_min = std::max(work_min, model.parts[p].cost->routes[pick.routes[p]].work_min);
        const uint64_t min = std::min(work_min, room);  // (a nested plan's rest is its caller's)
        s.claim = std::make_unique<budget::Claim>(min, wanted());
        // Granted less than the decision needs (the machine's free memory fell since it was read):
        // decided again within the grant, which is the call's now. The work is grown to fill the
        // room, so any fall, however small, left a kept storage uncovered: it went to a file while
        // its route was still the one for RAM, with a RAM route's few MB of work, and the factor
        // of an inverse was read back from the disk at every slab.
        if (const uint64_t got = s.claim->bytes(); got < wanted()) {
            Figures g = f;
            g.room = got;
            g.avail = sat_add(got, outer_claim);
            Model again_model = model_of(cost, g);
            if (Candidate again = decide(again_model, g); again.ok) {
                f = g, room = got;
                model = std::move(again_model), pick = std::move(again);
            }
        }
    }
    s.decision = record_of(model, pick, f);
    if (steps) steps->add(Decision(s.decision), cost);
    const Cost& first = cost.n_parts ? *cost.parts[0].cost : cost;
    s.route = first.routes[pick.routes[0]];
    s.route_index = pick.routes[0];
    // (The passes over the call's operands: of the parts that read one; an inverse's solve reads
    // the factor, the call's temporary. The read check's: a routine reading past them decides its
    // passes itself; a part's own plan declares nothing more.)
    s.route.passes = s.decision.parts[0].passes;
    for (int p = 1; p < s.decision.n_parts; ++p) {
        bool reads_operand = false;
        for (const int to : model.parts[static_cast<size_t>(p)].map)
            reads_operand |= to >= 0 && model.stores[static_cast<size_t>(to)].kind == Store::Operand;
        if (reads_operand) s.route.passes = std::max(s.route.passes, s.decision.parts[p].passes);
    }
    read_gate::declare(s.route.passes);
    if (cost.n_parts)
        for (const Model::P& part : model.parts) {
            s.part_maps.emplace_back(part.map.begin(), part.map.begin() + part.cost->n_operands);
            s.part_makes.push_back(part.makes);
        }

    // What the claim does not keep goes to files (spill: placed one by one on the room, each new
    // storage's pages untouched until written, every one saw the same room: an int64 split product's nine buffers, all in RAM, OOM-killed in a 300 MB
    // container: catalog 696; an svd's U and V^H, placed in RAM beside gesdd's workspace on the
    // room read before it: catalog 810).
    uint64_t declared = 0, files = 0;  // (files: what it declares and does not keep)
    bool all_in = true;
    for (size_t i = 0; i < model.stores.size(); ++i) {
        const Store_& st = model.stores[i];
        if (st.kind == Store::Operand || st.into) continue;  // (a destination's storage is there already)
        if (!st.anon) declared = sat_add(declared, st.bytes);
        if (!pick.kept[i]) all_in = false, files = sat_add(files, st.anon ? 0 : st.bytes);
        if (st.made < 0) continue;
        stores_.at_[st.made].kept = pick.kept[i] ? 1 : 0;
        s.made_passes[static_cast<size_t>(st.made)] = pick.streamed[i];
    }
    const uint64_t want = wanted();
    // What it declares and does not keep, its results' and temporaries' files, checked against the backing
    // directory's disk before any is made (E6d): every call's governing plan whose result is a new
    // file there (Cost::result_file; the entry points' too: an element-wise result, a gather, a
    // scan; a destination's storage is there already). Not the routes' bounds on temporaries: they bound
    // what the route may write (a matvec allows twice its operands), not what it writes, and a bound
    // checked against the disk refused calls that write nothing (a lazy 33,000-wide closure's
    // matvec, on a 26 GB disk).
    if (!outer && cost.result_file && files >= budget::kSmallBytes)
        pycauset::require_storage_room(files, s.op);
    s.unspent = claimed() > pick.work ? claimed() - pick.work : 0;
    // The storage the call may create: what it declares, and its routes' bound on what they write beside it.
    uint64_t temp_bound = 0;
    for (int p = 0; p < s.decision.n_parts; ++p) {
        const Cost& k = cost.n_parts ? *cost.parts[p].cost : cost;
        temp_bound = std::max(temp_bound, k.routes[pick.routes[static_cast<size_t>(p)]].temp_bytes);
    }
    const uint64_t storage = sat_add(cost.result_bytes, std::max(temp_bound, declared - std::min(declared, cost.result_bytes)));
    // A plan counts its own storage only. What a step inside the call creates is in the
    // step's plan, and charged to the call like the rest (charge), so it is added to what the call may create
    // (cumsum(C + C.T) past the memory was refused for the mirrored bits its reader writes).
    if (outer) {
        uint64_t bound = outer->bound.load(std::memory_order_relaxed);
        while (!outer->bound.compare_exchange_weak(bound, sat_add(bound, storage), std::memory_order_relaxed)) {
        }
    }
    if (!outer) {
        s.governs = true;
        budget::plan_governs(1);
        bool ram_routes = true;  // (an out-of-core route places what it did not declare in files)
        for (const int r : pick.routes) ram_routes &= r == 0;
        s.spill = known && (!all_in || !ram_routes);
        s.bound = std::max(storage, room);
        s.file_room->store(room > claimed() ? room - claimed() : 0);
        s.grant = new Grant;
        s.grant->work.store(std::min(claimed(), pick.work), std::memory_order_relaxed);
        // (The buffers a step has declared before the plan and not taken yet are out of this grant from here on: a pass
        // over rows made on demand, ahead of its family's plan.)
        s.grant->widen(governing_grant()->left());
        s.governing_before = t_governing;
        t_governing = &s;
        constexpr uint64_t kWatched = uint64_t{64} << 20;
        if (account_every() || want >= kWatched || cost.result_bytes >= kWatched)
            s.account = watch_begin(s.op, claimed());
        s.resident_room = room > claimed() ? room - claimed() : 0;
    }
    // Its working memory is the call's scratch (a nested plan's own claim widens its caller's).
    s.work = std::min(claimed(), pick.work);
    widen(outer ? outer->grant : s.grant, s.work + (s.scratch ? scratch : 0));
    // The operands' records, as the decision placed them; the kept ones draw its room. A nested
    // plan's go to its caller's, against what is left there (it inherits and only narrows).
    if (outer) {
        for (const Store_& st : model.stores)
            if (st.kind == Store::Operand && st.mapper) record(*outer, *st.mapper, st.bytes);
    } else {
        State& gov = s;
        const std::lock_guard<std::mutex> lock(gov.records_m);
        for (size_t i = 0; i < model.stores.size(); ++i) {
            const Store_& st = model.stores[i];
            if (st.kind != Store::Operand || !st.mapper || st.mapper->is_pending()) continue;
            bool seen = false;
            for (const auto& r : gov.records) seen |= r.first == st.mapper;
            if (seen) continue;
            const bool kept = pick.kept[i] || st.mapper->is_heap();
            if (kept && !st.mapper->is_heap()) gov.resident_room -= std::min(gov.resident_room, st.bytes);
            gov.records.push_back(record_entry(*st.mapper, kept ? Residency::Resident : Residency::Streamed));
        }
    }
    if (io_ledger::checking()) {
        if (!outer) io_ledger::plan_begin();
        s.passes = s.route.passes;
        for (size_t i = 0; i < model.stores.size(); ++i) {
            const Store_& st = model.stores[i];
            if (st.kind != Store::Operand || !st.mapper || !st.bytes || st.mapper->is_pending() || st.mapper->is_heap())
                continue;
            const void* d = st.mapper->get_data(PYCAUSET_READ);
            bool seen = false;
            for (const State::Watched& w : s.watched) seen |= w.data == d;
            // (allowed: its reads past the memory, whatever the decision kept: a kept operand is
            // read through its mapping, which the ledger does not count)
            const double allowed = std::max(pick.streamed[i], s.passes);
            if (!seen) s.watched.push_back({d, st.bytes, io_ledger::totals(d).read, allowed});
            io_ledger::declare(d, allowed);  // (the call boundary holds it to these passes, not one)
        }
    }
    if (debug_trace::logging()) {
        char line[256];
        std::snprintf(line, sizeof line, "plan: %s; route %s; claim %llu; result %llu; passes %.2f | decision: ", s.op,
                      s.route.name, static_cast<unsigned long long>(claimed()),
                      static_cast<unsigned long long>(cost.result_bytes), s.route.passes);
        debug_trace::log_only((line + s.decision.text()).c_str());
    }
}

Plan::~Plan() {
    // The I/O check: an operand read past its declared passes and one more (a sector's rounding,
    // a prefetch called off) is a breach, recorded and logged; nothing else changes.
    if (s_ && !s_->watched.empty() && io_ledger::checking())
        for (const State::Watched& w : s_->watched) {
            const uint64_t now = io_ledger::totals(w.data).read;  // (less than before: another file's, mapped there since)
            const uint64_t read = now > w.before ? now - w.before : 0;
            const double allowed = (w.passes + 1.0) * static_cast<double>(w.bytes) + double(uint64_t{16} << 20);
            if (static_cast<double>(read) <= allowed) continue;
            char line[320];
            std::snprintf(line, sizeof line,
                          "io check: %s read an operand of %llu bytes %.2f times (declared %.2f passes; route %s)",
                          s_->op, static_cast<unsigned long long>(w.bytes),
                          static_cast<double>(read) / static_cast<double>(w.bytes), w.passes, s_->route.name);
            io_ledger::breach(line);
            debug_trace::log_only(line);
        }
    if (s_) {
        std::lock_guard<std::mutex> lock(g_held_m);
        g_held.erase(std::remove_if(g_held.begin(), g_held.end(), [&](const HeldRange& h) { return h.owner == s_.get(); }),
                     g_held.end());
    }
    if (s_ && s_->per_part)
        for (State** at = &t_loop; *at; at = &(*at)->loop_around)
            if (*at == s_.get()) {
                *at = s_->loop_around;
                break;
            }
    if (s_ && s_->grant) {
        Grant& g = *s_->grant;
        g.narrow(s_->granted);
        if (s_->governs) {
            std::lock_guard<std::mutex> lock(g_last_scratch_m);
            g_last_scratch.op = s_->op ? s_->op : "";
            g_last_scratch.claimed = g.most_allowed.load(std::memory_order_relaxed);
            g_last_scratch.peak = g.most_held.load(std::memory_order_relaxed);
        }
        g.drop(Grant::kPlan);
    }
    if (s_ && s_->governs) budget::plan_governs(-1);
    if (s_ && s_->governs && t_governing == s_.get()) t_governing = s_->governing_before;
}

const Route& Plan::route() const {
    static const Route none{};
    return s_ ? s_->route : none;
}

int Plan::route_index() const { return s_ ? s_->route_index : 0; }

// `bytes` of this plan's claim are scratch for `grant` (its own: made with its hold) while the plan lives.
void Plan::widen(Grant* grant, uint64_t bytes) {
    State& s = *s_;
    if (!s.governs) {
        if (!bytes) return;
        grant->held.fetch_add(Grant::kPlan, std::memory_order_relaxed);
    }
    s.grant = grant, s.granted = bytes;
    grant->widen(bytes);
}

uint64_t Plan::claimed() const { return s_ && s_->claim ? s_->claim->bytes() : 0; }
uint64_t Plan::floor() const { return s_ && s_->claim ? s_->claim->min() : 0; }

uint64_t Plan::working() const {
    if (!s_) return small_work_;
    if (s_->is_part) return s_->part_work;
    return s_->claim ? s_->work : s_->route.work_want;
}

namespace {
thread_local bool t_serves = false;  // a thread that runs no operation (serve_only)

// The storage a plan is making on this thread (Plan::make), while it makes it.
struct Making {
    Plan::State* by;
    int kept;  // Stores::Declared::kept
    const Making* before;
};
thread_local const Making* t_making = nullptr;

// `bytes` of the plan's claim for its results and temporaries, where they are left.
bool draw(Plan::State& s, uint64_t bytes) {
    uint64_t left = s.unspent.load(std::memory_order_relaxed);
    do {
        if (bytes > left) return false;
    } while (!s.unspent.compare_exchange_weak(left, left - bytes, std::memory_order_relaxed));
    return true;
}

// The bytes charged to the governing plan `s`: throws past its bound.
void charge(Plan::State& s, uint64_t bytes) {
    uint64_t used = s.used.load(std::memory_order_relaxed);
    while (!s.used.compare_exchange_weak(used, sat_add(used, bytes), std::memory_order_relaxed)) {
    }
    used = sat_add(used, bytes);
    const uint64_t bound = s.bound.load(std::memory_order_relaxed);
    if (used > bound) {
        throw pycauset::storage_error(
            std::string(s.op) + ": refused: computing it this way would create " + human(static_cast<double>(used)) +
            " of storage, more than its plan declared (the limit is " + human(static_cast<double>(bound)) +
            ": its result, its temporaries and the memory free at the plan): it would fill the machine's memory "
            "and disk. Nothing was computed (please report the call: the route does not scale to this size)");
    }
}
}  // namespace

namespace {
thread_local Plan::State* t_outside_saved = nullptr;
}  // namespace

bool Plan::place(uint64_t bytes) {
    assert(!t_serves && "a placement asked on a thread that runs no operation");
    State* const s = t_governing;
    const Making* const m = t_making;
    // The I/O check: storage of 1 MiB or more placed inside an operation with no governing plan
    // (and not the user's: Outside) is a result or temporary nobody planned; under a plan, one no plan
    // made (core/IoLedger.hpp).
    if ((!s || !m) && bytes >= (uint64_t{1} << 20) && t_outside_depth == 0 && io_ledger::checking())
        if (const char* op = s ? s->op : operation_name(NameKey())) {
            char line[200];
            std::snprintf(line, sizeof line, s ? "undeclared: %s placed %llu bytes its plan did not declare"
                                               : "unplanned: %s placed %llu bytes with no plan",
                          op, static_cast<unsigned long long>(bytes));
            io_ledger::breach(line);
        }
    // (Small storage is not charged: a step's trivial plan states none of it.)
    if (s && bytes >= budget::kSmallBytes) {
        charge(*s, bytes);
        // Where the plan that makes it put it: kept (drawn from the claim below), or in a file.
        if (m && m->kept == 0) return budget::thread_request() == budget::kInRam;
    }
    const bool covered = s && (draw(*s, bytes) || (m && m->by != s && draw(*m->by, bytes)));
    if (s && !covered && s->spill && bytes >= budget::kSmallBytes && budget::thread_request() != budget::kInRam)
        return false;  // (the call's storage past its claim: a file, see the constructor)
    return budget::place_in_ram(bytes, covered);
}

template <typename Build>
auto Plan::making(StoreId id, const Build& build) {
    const int kept = id.at >= 0 && id.at < stores_.n_ ? stores_.at_[id.at].kept : -1;
    const Making now{s_.get(), kept, t_making};
    struct Until {  // (the class's constructor throws for a shape past what can be stored)
        ~Until() { t_making = t_making->before; }
    };
    t_making = &now;
    const Until until;
    auto made = build();
    if (kept == 0 && s_.get() == t_governing) record_made(*s_, *made->require_mapper(), s_->made_passes[static_cast<size_t>(id.at)]);
    return made;
}

bool Plan::in_ram(StoreId id) const {
    const Stores::Declared& d = stores_.at_[id.at];
    return d.kept < 0 ? budget::place_in_ram(d.bytes, false) : d.kept == 1 || budget::thread_request() == budget::kInRam;
}

// The composed cost's storage that `id` of this part is (-1: the part's own).
int Plan::of_whole(StoreId id) const {
    if (id.at < 0 || id.at >= stores_.n_) return -1;
    return s_->whole->s_->part_makes[s_->part][static_cast<size_t>(id.at)];
}

std::unique_ptr<MatrixBase> Plan::make_in_ram(StoreId id) {
    struct InRam {
        int64_t before = budget::set_thread_request(budget::kInRam);
        ~InRam() { budget::set_thread_request(before); }
    } const in_ram;
    return make(id);
}

std::unique_ptr<MatrixBase> Plan::make(StoreId id) {
    if (!s_) return stores_.build(id);  // (the trivial plan: a small storage, in RAM)
    if (s_->is_part)
        if (const int at = of_whole(id); at >= 0) return s_->whole->make({at});
    return making(id, [&] { return stores_.build(id); });
}

std::unique_ptr<VectorBase> Plan::make_vector(StoreId id, DataType as) {
    if (!s_) return stores_.build_vector(id, as);
    if (s_->is_part)
        if (const int at = of_whole(id); at >= 0) return s_->whole->make_vector({at}, as);
    return making(id, [&] { return stores_.build_vector(id, as); });
}

std::shared_ptr<MatrixBase> Plan::make_words(StoreId id, void*& data) {
    std::shared_ptr<MatrixBase> storage = make(id);
    data = storage->require_mapper()->get_data(PYCAUSET_RAW);
    return storage;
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
    if (read_gate::covers(storage.get_data(PYCAUSET_READ), storage.get_data_size())) return Residency::Streamed;
    State* const s = t_governing;
    if (!s) {
        const bool in_memory = storage.is_pending() || storage.is_heap() || budget::fits(bytes);
        return in_memory ? Residency::Resident : Residency::Streamed;
    }
    return storage.is_pending() ? Residency::Resident : record(*s, storage, bytes);
}

void Plan::require_export(uint64_t bytes, budget::Margin margin, const char* hint) {
    const auto fits = [&] { return budget::fits(bytes, margin); };
    if (!fits() && !(budget::give_back() && fits()) && !(budget::give_back(budget::GiveBack::files) && fits()))
        budget::refuse("Export to NumPy", bytes, "the new array", hint, margin);
}

Plan Plan::loop(uint64_t parts, uint64_t per_part, uint64_t shared) {
    const uint64_t at_once = std::min<uint64_t>(parts, std::max<size_t>(ThreadPool::get_num_threads(), 1));
    const uint64_t need = at_once * per_part + shared;
    if (!past_small(need)) return Plan();  // (a small call reads no figure, as entry_plan's)
    // One part is granted whatever the room (an overdraft, as a step's floor); past it the parts that run side by
    // side follow the claim (side_by_side()).
    const uint64_t least = std::min(need, std::max(shared + per_part, budget::room_giving_back_files() / 2));
    Plan p = holding(least, std::min(need, budget::room() / 2));
    if (per_part && p.claimed() < need) {  // (granted whole, nothing holds its threads back)
        State& s = *p.s_;
        s.per_part = per_part, s.shared = shared;
        s.loop_around = std::exchange(t_loop, &s);
    }
    return p;
}

size_t Plan::side_by_side() {
    const State* const s = t_loop;
    if (!s) return std::numeric_limits<size_t>::max();
    const uint64_t claim = s->claim->bytes();
    return static_cast<size_t>(std::max<uint64_t>((std::max(claim, s->shared) - s->shared) / s->per_part, 1));
}

bool Plan::all_small(const Stores& makes, uint64_t work) {
    const int64_t request = budget::thread_request();
    return std::max(makes.largest(), work) < budget::kSmallBytes && (request < 0 || static_cast<uint64_t>(request) >= budget::kSmallBytes);
}

bool Plan::small_read(const Operand& o) { return o.bytes < budget::kSmallBytes && !(o.storage && o.storage->is_imagined()); }

Plan::Plan(const Stores& stores, uint64_t work) : stores_(stores), small_work_(work) {
    if (const uint64_t scratch = stores.scratch_bytes(); past_small(scratch) && budget::known())
        s_ = std::move(holding(scratch, scratch).s_), s_->work = work;  // (the scratch is none of a route's to size by)
}

// A step of a claim alone: off the room the governing plan's Resident records still have, its buffers out of it.
// `min` is granted past the room; with none, at most `useful` is no claim.
Plan Plan::holding(uint64_t min, uint64_t want, uint64_t useful) {
    auto claim = std::make_unique<budget::Claim>(min, want, budget::Min::overdraft);
    if (claim->bytes() <= useful && !min) return Plan();
    if (State* gov = t_governing) {
        const std::lock_guard<std::mutex> lock(gov->records_m);
        gov->resident_room -= std::min(gov->resident_room, claim->bytes());
    }
    Plan p;
    p.s_ = std::make_unique<State>();
    p.s_->claim = std::move(claim);
    p.s_->work = p.claimed();
    p.widen(governing_grant(), p.s_->work);
    return p;
}

Plan Plan::step(const char*, uint64_t min, uint64_t useful, uint64_t want) {
    Plan p;
    if (want <= useful) return p;  // (nothing claimed whatever the room: no figure read)
    // The floor is granted past the room (other claims), never past the machine: at most half of
    // what giving back PyCauset's own file pages leaves (with 120 MB available an 786 MB floor took
    // 972 MB: m523; past the memory 8 MB is available beside 3.4 GB of those pages).
    if (min) min = std::min({min, want, budget::room_giving_back_files() / 2});
    if (min <= useful) min = 0;
    const uint64_t more = std::min(want, budget::room() / 2);
    if (more <= useful && !min) return p;
    return holding(min, more > useful ? more : min, useful);
}

std::shared_ptr<void> Plan::draw_work(uint64_t bytes) {
    if (!t_governing || !bytes) return nullptr;
    Grant* const g = governing_grant();
    // (Of the governing plan's work alone: what a step or a loop granted is for the buffers it names.)
    if (g->left() < bytes) return nullptr;
    uint64_t left = g->work.load(std::memory_order_relaxed);
    do {
        if (bytes > left) return nullptr;
    } while (!g->work.compare_exchange_weak(left, left - bytes, std::memory_order_relaxed));
    const uint64_t held = (g->held.fetch_add(bytes, std::memory_order_relaxed) + bytes) % Grant::kPlan;
    Grant::raise(g->most_held, held);
    return std::shared_ptr<void>(g, [bytes](void* p) {
        static_cast<Grant*>(p)->work.fetch_add(bytes, std::memory_order_relaxed);
        static_cast<Grant*>(p)->drop(bytes);
    });
}

bool Plan::derived_fits(uint64_t bytes) { return bytes <= budget::room() / 2; }

Plan::ScratchRecord Plan::last_scratch(NameKey, bool reset) {
    std::lock_guard<std::mutex> lock(g_last_scratch_m);
    ScratchRecord r = g_last_scratch;
    r.unplanned = g_unplanned_most.load(std::memory_order_relaxed);
    r.over = g_late.load(std::memory_order_relaxed);
    if (reset) {
        g_unplanned_most.store(0);
        g_late.store(0);
        g_last_scratch = {};
    }
    return r;
}

namespace {
// Whether [p, p + bytes) lies in a storage the governing plan `s` recorded as Streamed.
bool streamed_range(Plan::State& s, const void* p, uint64_t bytes) {
    const auto* q = static_cast<const char*>(p);
    const std::lock_guard<std::mutex> lock(s.records_m);
    for (const auto& r : s.records)
        if (r.second == Residency::Streamed && r.p && q >= r.p && q + bytes <= r.p + r.bytes) return true;
    return false;
}
}  // namespace

uint64_t Plan::keep(const void* p, uint64_t bytes, uint64_t in_flight) {
    State* const s = t_governing;
    if (!s) return budget::keep_resident(p, bytes, in_flight);
    std::lock_guard<std::mutex> lock(s->kept_m);  // (held while asking: one scan of a range, not one a worker)
    for (const State::Kept& k : s->kept)
        if (k.p == p && k.bytes == bytes && k.in_flight == in_flight) return k.keep;
    // A storage the plan streams keeps nothing between its uses: the plan placed the call's claim
    // and its kept storages in the room that storage would have taken, and its passes are the
    // plan's prediction. The machine's room now (keep_resident) kept all of a streamed 23.3 GB
    // operand beside a 24.9 GB claim on the PC (54k inv): 13 GB of its pages in the working set
    // on top of 15 GB private, available at 0.6 GB once the write-behind's passes were off.
    const uint64_t keep = streamed_range(*s, p, bytes) ? 0 : budget::keep_resident(p, bytes, in_flight);
    s->kept.push_back({p, bytes, in_flight, keep});
    return keep;
}

void Plan::serve_only() { t_serves = true; }

Plan::State* Plan::governing_state() { return governing_or_own(); }

Plan::OnWorker::OnWorker(State* s) : saved_(t_governing ? t_governing : t_carried) { govern(s); }
Plan::OnWorker::~OnWorker() { govern(saved_); }


Plan::Outside::Outside() {
    if (t_outside_depth++ == 0) {
        t_outside_saved = t_governing;
        t_governing = nullptr;
    }
}

Plan::Outside::~Outside() {
    if (--t_outside_depth == 0) t_governing = t_outside_saved;
}

void Composed::add(const Cost& part, std::initializer_list<int> reads, std::initializer_list<Makes> makes) {
    if (n_parts >= kMostParts || static_cast<int>(reads.size()) != part.n_operands || part.n_operands > 4)
        throw std::logic_error("Plan: a composed cost's part with other operands than it was given");
    int* const map = maps_[n_parts];
    std::fill_n(map, part.n_storages(), -1);
    std::copy(reads.begin(), reads.end(), map);
    for (const Makes& m : makes) map[part.index(m.part)] = index(m.here);
    parts_[n_parts++] = {&part, map};
    why = part.why;
}

void refuse_line(uint64_t bytes) {
    throw std::logic_error("a line of " + std::to_string(bytes) + " bytes held in memory: past " + std::to_string(kMostLineBytes) +
                           " bytes the routine has to work in pieces (core/InMemory.hpp)");
}

}  // namespace pycauset::core
