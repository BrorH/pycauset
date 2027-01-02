#pragma once
// The plan made at an operation's entry (documentation/dev/design/MEMORY_PLAN.md §3.2).
//
// An entry declares its cost as data (the result's size, and per route its working memory, the
// storage it writes out for itself and its passes over the operands) and makes a Plan on the
// calling thread before its first allocation. The plan picks the route, claims its working
// memory from the budget (MemoryBudget.hpp) and holds it for the call, or refuses past every
// route's minimum with the numbers, before anything is allocated (pycauset::storage_error:
// MemoryError). Values never depend on the plan; only routes and places do.
//
// While a plan lives, the call's new storage (PersistentObject's) is drawn from its claim first,
// so a result counted in the claim is placed in RAM; and the storage the call creates is bounded
// by what it declared (its result and temporaries) or, past that, by the room at the plan:
// a route that would write an undeclared copy of its operands to disk (the bits of C written out
// as int64 for a product: 320 GB at n = 200,000) is refused instead of filling the disk. The
// outermost plan on a thread governs; a nested one (a solve inside an inverse) draws from its
// caller's claim when that covers it. The user's storage made inside a call (a lazy result
// realized) is not the call's: Plan::Outside.

#include "pycauset/core/Doors.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <atomic>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/Types.hpp"

class MemoryMapper;
namespace pycauset {
class MatrixBase;
class VectorBase;
}  // namespace pycauset

namespace pycauset::core::budget {
enum class Margin;  // (MemoryBudget.hpp)
}
namespace pycauset::core {
struct Grant;   // MemoryPlan.cpp: the scratch of a call
class NameKey;  // LongRun.hpp: a record that names its operation is given for the key

// How a new file is written (E4 step 2: a result's write route is its call's plan's).
enum class Writes : uint8_t {
    Mapped,    // it fits in memory: written through the mapping, its pages written back once by the system
    Explicit,  // past the memory: written by the sink (RangeWriter's explicit route), nothing faulted
};

// Where a storage the call reads is for the call (E4, "the plan decides resident or streamed"):
// its pages may stay in memory (Resident), or it is read past the memory and only a part of it
// kept (Streamed). Decided once a call per storage, by the plan, from one reading of the room.
enum class Residency : uint8_t { Resident, Streamed };

// A storage the call reads, declared in its Cost: the bytes of it that it reads. `storage` may be
// null for one that is not made yet when the cost is (a part's operand that an earlier part makes:
// an inverse's factor, read by its solve).
struct Operand {
    const MemoryMapper* storage = nullptr;
    uint64_t bytes = 0;
};

// What a storage is to the call: read (an operand), made and used for the call only (a
// temporary: an inverse's factor), or returned (the result).
enum class Store : uint8_t { Operand, Temp, Result };

// The device traffic of one storage when it is NOT kept in memory, in multiples of its bytes:
// reads from its file and writes to it (a temporary written once and read three times: {3, 1}).
// A kept storage costs its load instead (an operand read in once; a temporary or result in
// memory: nothing).
struct Sweeps {
    double reads = 0, writes = 0;
};

// How the call writes a storage the plan makes for it (Plan::make): the plan clears its memory or not.
enum class How : uint8_t {
    Once,    // every stored byte, padding included, written once by the call: not cleared first
    Placed,  // some values placed among zeros, or none at all: cleared first
};

// How the call reads its operands while it writes its result: whether the result may go over the storage of one
// (Destination.hpp: A += x, out=).
enum class Reads : uint8_t {
    ByElement,  // each element is read before the result's at its place is written: over an operand of its own layout
    Whole,      // any element of an operand may be read after any of the result is written (a product): over none
};

// What a new storage holds: a matrix of a class (`has_diagonal`: a triangle's), or a vector of rows values.
struct Shape {
    uint64_t rows = 0, cols = 1;
    DataType dtype = DataType::UNKNOWN;
    Structure structure = Structure::DENSE;
    bool has_diagonal = false;
    static Shape vector(uint64_t n, DataType dtype) { return {n, 1, dtype, Structure::VECTOR, false}; }
    // The same for a kernel's own element type T.
    template <typename T>
    static Shape of(uint64_t rows, uint64_t cols, Structure structure = Structure::DENSE, bool has_diagonal = false) {
        return {rows, cols, MatrixTraits<T>::data_type, structure, has_diagonal};
    }
    template <typename T>
    static Shape vector(uint64_t n) { return vector(n, MatrixTraits<T>::data_type); }
};

// Whether a call holds one of a declared scratch buffer, or one on each of its threads (Stores::scratch).
enum class Per : uint8_t { Call, Thread };

// A storage declared in a cost, asked of its plan (Plan::make).
struct StoreId {
    int at = -1;
};

// The storages a call makes, declared before its plan: the declaration is the request (MEMORY_PLAN.md §3.6).
//
//     const core::StoreId out = cost.result({rows, cols, dtype, structure, has_diagonal}, core::How::Once, in);
//     core::Plan plan = entry_plan(cost);  // decides, claims, or refuses before anything is made
//     auto m = plan.make(out);
//
// Their bytes are the class's own (ObjectFactory::storage_bytes), asked once here for the claim, the bound and the
// placement: nothing is matched by size afterwards.
class Stores {
public:
    static constexpr int kMost = 8;
    struct Declared {
        Shape shape;
        uint64_t bytes;    // its storage's (a destination's too)
        const char* name;
        Store kind;
        How how;
        bool into, into_ram;  // the result goes into the open destination's storage (no new bytes), in RAM already
        bool made;
        int8_t kept;       // the plan's decision: in RAM, or a file (-1: none, the trivial plan's or a part's)
    };
    Stores() {}
    Stores(const Stores& o) { *this = o; }
    Stores& operator=(const Stores& o) {
        result_bytes = o.result_bytes, scratch_ = o.scratch_, n_ = o.n_;
        for (int i = 0; i < n_; ++i) at_[i] = o.at_[i];  // (one or two: no call for it)
        return *this;
    }
    // The call's result. The open destination is asked first (Destination.hpp: `A += x`, out=, a save's section):
    // where it takes the result, the call declares no new bytes. `reads`: the operands read while it is written, as
    // `as` says. A second result is new storage.
    StoreId result(const Shape& shape, How how, std::span<const MatrixBase* const> reads, Reads as = Reads::ByElement);
    // A result that is never a destination's storage: one of several (svd's U, s and V^H), or one returned as
    // another view of what is stored (lu_factor's F, its columns the stored rows).
    StoreId returned(const char* name, const Shape& shape, How how);
    // `bytes` of a storage there already, which the call writes over (an assignment's): no new bytes, nothing to make.
    void over(uint64_t bytes, bool in_ram);
    // A temporary the call makes, writes and reads.
    StoreId temp(const char* name, const Shape& shape, How how);
    // (A matrix a kernel works on in memory is none of these: a PoolScratch of its route's `work`, or an operand or a result
    // held there: core/InMemory.hpp.)
    // A temporary of rows x cols words of a type no matrix holds (int128 sums): Plan::make_block.
    template <typename T>
    StoreId block(const char* name, uint64_t rows, uint64_t cols, How how) {
        static_assert(sizeof(T) % sizeof(int64_t) == 0);
        return temp(name, Shape::of<int64_t>(rows, cols * (sizeof(T) / sizeof(int64_t))), how);
    }
    // A kernel's working buffers of a fixed size (its tiles, a row, a vector's copy): `count` T. The kernel takes them
    // as core::PoolScratch out of the plan's grant. They are held whatever the room, so they are counted whatever the room
    // (an overdraft); working memory the call can size or must refuse without is its route's `work`.
    template <typename T>
    void scratch(uint64_t count, Per per = Per::Call) { add_scratch(count, sizeof(T), per); }
    uint64_t scratch_bytes() const { return scratch_; }
    int stores() const { return n_; }
    const Declared& store(int i) const { return at_[i]; }
    // The first result declared, the one a route's `sweeps` and `result_in_ram` speak of; -1: none.
    int main_result() const {
        for (int i = 0; i < n_; ++i)
            if (at_[i].kind == Store::Result) return i;
        return -1;
    }
    // The largest storage the call writes, new or not.
    uint64_t largest() const {
        uint64_t b = 0;
        for (int i = 0; i < n_; ++i) b = std::max(b, at_[i].bytes);
        return b;
    }
    // The new bytes of its results.
    uint64_t result_bytes = 0;

private:
    friend class Plan;
    StoreId add(const Shape& shape, How how, Store kind, const char* name);
    void add_scratch(uint64_t count, uint64_t size, Per per);
    Declared& take(StoreId id);  // to be made now, once
    std::unique_ptr<MatrixBase> build(StoreId id);
    std::unique_ptr<VectorBase> build_vector(StoreId id, DataType as);
    union {
        Declared at_[kMost];  // (the first n_; not set up before: a small call has a few hundred instructions for it all)
    };
    uint64_t scratch_ = 0;
    int n_ = 0;
};

// A declared block of words (Stores::block), row by row, while it lives.
template <typename T>
class Block {
public:
    T* data() const { return data_; }

private:
    friend class Plan;
    Block(std::shared_ptr<MatrixBase> storage, void* data) : storage_(std::move(storage)), data_(static_cast<T*>(data)) {}
    std::shared_ptr<MatrixBase> storage_;
    T* data_;
};

struct Route {
    const char* name = "ram";
    uint64_t work_min = 0, work_want = 0;  // working memory claimed for the call, bytes
    uint64_t temp_bytes = 0;               // storage the route may write out beside its result (a bound)
    double passes = 1.0;                   // reads of the operands' storage (the default sweeps)
    // The passes at a given working memory, for a route whose reads depend on what it holds (the
    // tiled product's held strips): the plan asks it at the work it would claim, so the cost asks
    // the budget nothing. None: `passes` at any work.
    std::function<double(uint64_t work)> passes_at = nullptr;
    // The route's traffic of each storage of its cost (Cost::index: operands, temporaries, the first
    // result) when that storage is not kept in memory, at the work the plan would grant. None: an operand
    // read `passes` (passes_at) times, a temporary written once and read once, the result written
    // once. A result after the first is written once, and `sweeps` is not asked about it.
    // The plan sums these over every storage to compare routes (Plan::preview).
    std::function<Sweeps(int store, uint64_t work)> sweeps = nullptr;
    // The route's arithmetic at the work the plan would grant, in the operation's own units (m n k
    // multiply-adds for a product, about n^3 / 3 for a factorization): recorded in the decision
    // beside its bytes (the progress line's estimate reads it; LAYER_ENFORCEMENT.md 4.9), not
    // weighed by the choice. None: not declared.
    std::function<double(uint64_t work)> arithmetic = nullptr;
    // The route works only with its result in RAM (the result's storage is its working memory: the
    // slab LU's factor F, factored in place): the plan keeps the result in memory for it or does not
    // take it, so a file result takes a route that claims the buffers it then needs (catalog 658).
    bool result_in_ram = false;
    // The working memory still held while the result is written, where it is less than work_min
    // (a LAPACK routine's workspace is freed before its factors are written out): the RAM route
    // with its result in a file holds this beside the writer's stripes. Unset: work_min.
    uint64_t work_writing = UINT64_MAX;
};

struct Cost;

// A part of a composed cost (an inverse: the factor, then the solve): the part's own cost (an
// entry's, whose plan is made inside the call as a nested plan, handed this part's decision
// (Plan::part) instead of deciding again) and, for each of the part's storages (Cost::index), the index of the composed
// cost's storage it is (-1: the part's own, kept in the part's working memory). Parts run one after
// the other and share the claim; a storage they share is placed once for the call, and made once: the
// part's plan makes the composed cost's (Plan::make). A storage of the composed cost that no part names
// is the call's own, between or after its parts: a temporary written and read once, a result written once.
struct Part {
    const Cost* cost = nullptr;
    const int* map = nullptr;
};

struct Cost : Stores {
    // The routine's own label, written by the function that states its cost: printed in the trace,
    // never compared (a refusal names the call: operation_name; the label only outside every call).
    const char* label = "";
    Route routes[4];
    int n_routes = 1;
    // (Every storage of the call is declared in its Stores and made by its plan, or by a step's: one of 1 MiB or more
    // placed any other way is a breach of the I/O check, "undeclared", core/IoLedger.hpp; past what they declared
    // and the room, refused.)
    // The result, where it is not placed in RAM, is a new file in the backing directory: checked
    // against that directory's disk before it is made (E6d). False for a result written elsewhere
    // (save's payload: a section of the file being saved).
    bool result_file = true;
    const char* why = "";       // a refusal's explanation, after the need ("LAPACK works ...")
    const char* hint = "";      // what to do instead, a sentence at the refusal's end
    const Operand* operands = nullptr;  // the storages it reads (any number; a storage once or more)
    int n_operands = 0;
    // Up to four operands held by the cost itself (add_operand), for a cost returned by value: used
    // where `operands` is null. operand(i) reads either.
    Operand held[4];
    void add_operand(const MemoryMapper* storage, uint64_t bytes) {
        if (operands || n_operands >= 4) return;
        held[n_operands++] = {storage, bytes};
    }
    const Operand& operand(int i) const { return operands ? operands[i] : held[i]; }
    // The index of a storage it declares: its operands come first, then what it declares in that order but
    // the first result, which is the last.
    int index(StoreId id) const {
        const int main = main_result();
        if (id.at == main) return n_storages() - 1;
        return n_operands + id.at - (main >= 0 && id.at > main ? 1 : 0);
    }
    int n_storages() const { return n_operands + stores() + (main_result() < 0 ? 1 : 0); }
    // A composed cost (Part): its routes are its parts' (routes and n_routes unused).
    const Part* parts = nullptr;
    int n_parts = 0;
};

// The cost of a routine with one route, which holds `work` bytes of working memory while it runs.
inline Cost one_route(const char* label, const char* route, uint64_t work, double passes, const char* why) {
    Cost c;
    c.label = label;
    c.routes[0] = Route{route, work, work, 0, passes};
    c.why = why;
    return c;
}

// A cost with the names of the storages it declares, `Ids` a struct of StoreIds (an LU's factor and interchanges): the
// routine asks its plan for them by these.
template <typename Ids>
struct CostOf : Cost, Ids {};

// A composed cost (Cost::parts), which holds what its parts' maps say. Declare its operands and storages first, then
// add the parts in the order they run. Not copied: its plan points into it.
class Composed : public Cost {
public:
    explicit Composed(const char* name) {
        label = name;
        parts = parts_;
    }
    Composed(const Composed&) = delete;
    Composed& operator=(const Composed&) = delete;
    // One the part makes, as this cost's storage.
    struct Makes {
        StoreId part, here;
    };
    // `reads`: the index here (Cost::index) of each of the part's operands, in their order. A storage of the part's
    // that is not named is its own. A refusal says the last part's `why`.
    void add(const Cost& part, std::initializer_list<int> reads, std::initializer_list<Makes> makes);

private:
    static constexpr int kMostParts = 4;
    Part parts_[kMostParts];
    int maps_[kMostParts][4 + kMost + 1];  // (Cost::held, its storages, a result not declared)
};

// The plan's decision (one record: the ledger compares against it, the trace prints it,
// Plan::preview returns it).
struct Decision {
    struct Storage {
        const char* name = "";
        Store kind = Store::Operand;
        uint64_t bytes = 0;
        bool kept = false;           // in memory for the call (an operand: Resident)
        double read = 0, write = 0;  // predicted device bytes
    };
    struct PartPick {
        const char* label = "";  // Cost::label
        int route = 0;
        const char* route_name = "";
        uint64_t work = 0;
        double passes = 1.0;  // the route's passes over its operands at that work
        double arithmetic = 0;  // Route::arithmetic at that work (0: not declared)
    };
    bool refused = false;
    PartPick parts[4];
    int n_parts = 1;
    uint64_t work = 0;   // the working memory claimed (the largest part's)
    uint64_t writing = 0;  // the file writer's stripes, a result in a file (RangeWriter::most_held, as the room goes)
    uint64_t peak = 0;   // work, every kept storage and `writing`
    double read = 0, write = 0;
    double arithmetic = 0;  // the parts' together
    bool at_most = false;   // a preview's step after one whose answer it assumed (Plan::answer): no run has more
    std::vector<Storage> storages;
    std::string text() const;  // one line: routes, each storage's place, the predicted bytes
};

class Plan {
public:
    struct State;
    Plan();  // no plan (to be assigned one)
    // A part of a composed plan (Cost::parts), handed to the routine that runs it: a plan made with it
    // takes that part's route and work and decides nothing. Empty: a plan of its own.
    class Handed {
    public:
        Handed() : Handed(nullptr, 0) {}
        explicit operator bool() const { return of_ != nullptr; }

    private:
        friend class Plan;
        Handed(Plan* of, size_t part) : of_(of), part_(part) {}
        Plan* of_;
        size_t part_;
    };
    PYCAUSET_DOOR(plan) explicit Plan(const Cost& cost, Handed handed = {});
    // The trivial plan (no state) of a call whose storages and working memory (`work`) are all small (entry_plan): its
    // declared scratch is granted, no more.
    PYCAUSET_DOOR(plan) explicit Plan(const Stores& stores, uint64_t work = 0);
    // Whether what a call makes and holds (`work`) is small, each below budget::kSmallBytes, and no request puts it in a file.
    static bool all_small(const Stores& makes, uint64_t work);
    // Whether what it reads is: below budget::kSmallBytes, and there to read (a storage an earlier step of a preview would
    // have made is not: the call is then a step of the preview too, which goes on).
    static bool small_read(const Operand& o);
    // Part `i` of this composed plan (empty when it is itself nested in another call's plan: the
    // parts then decide in what that call leaves). It must not outlive this plan, nor the plan move meanwhile.
    Handed part(size_t i);
    Plan(Plan&&) noexcept;
    Plan& operator=(Plan&&) noexcept;
    ~Plan();

    // The storage `id` of the plan's cost, made now where the decision put it (or the destination's, seen as the
    // result): new storage has no other way in for the call. Once an id, on the thread that made the plan;
    // logic_error for an id made already or not declared. A part's plan makes a storage the composed cost
    // declared as that cost's own.
    std::unique_ptr<MatrixBase> make(StoreId id);
    // The same for a declared vector. `as`: its dtype where it is known only now (an exact sum's int64 or uint64),
    // of the declared bytes.
    std::unique_ptr<VectorBase> make_vector(StoreId id, DataType as = DataType::UNKNOWN);
    // The same for a declared block of T (Stores::block).
    template <typename T>
    Block<T> make_block(StoreId id) {
        void* data = nullptr;
        auto storage = make_words(id, data);
        return {std::move(storage), data};
    }

    // make(id) in RAM whatever the room: an export's values, which require_export let through.
    std::unique_ptr<MatrixBase> make_in_ram(StoreId id);
    // Whether `id` goes in RAM, for a caller that opens another file for it otherwise (a save's section).
    bool in_ram(StoreId id) const;

    const Route& route() const;
    int route_index() const;  // its index in the cost (Cost::routes); 0 with no plan
    uint64_t claimed() const;  // the working memory this plan holds
    uint64_t floor() const;    // of it, granted past the room (a step's min: step())
    // The working memory the route may use: its claim less the storages', or, a nested plan whose caller's claim covers
    // the route (no claim of its own), the route's want; a part of a composed plan, its part's work; the trivial plan, all
    // of it.
    uint64_t working() const;
    // The decision this plan made (a part of a composed plan: the governing plan's).
    const Decision& decision() const;

    // The plan's decision as a pure function of the cost and the room (bytes of memory it may
    // use): what the constructor decides when the budget reads `room`. Reads no data and claims
    // nothing (CI previews the plan at sizes it cannot run: n = 54,000 on a small machine).
    static Decision preview(const Cost& cost, uint64_t room);
    // The steps of the calls made on this thread while it lives: the decision of every governing plan, in order.
    // Steps() records them as the calls run. Steps(room) previews them: each governing plan decides at `room` bytes
    // and throws Previewed, so its step unwinds before any work, and whoever asked for the step (answer, outcome
    // below) goes on to the next with what the step would have given. Nested ones nest.
    class Steps {
    public:
        Steps();
        explicit Steps(uint64_t room);
        ~Steps();
        Steps(const Steps&) = delete;
        Steps& operator=(const Steps&) = delete;
        const std::vector<Decision>& decisions() const { return decisions_; }
        bool assumed() const { return assumed_; }  // the call went on with an answer nobody has (Plan::answer)

    private:
        friend class Plan;
        void add(Decision&& d, const Stores& made);
        [[noreturn]] void preview(const Cost& cost, uint64_t scratch);
        uint64_t room() const { return room_ - std::min(room_, held_->load()); }
        const bool previews_;
        const uint64_t id_;
        const uint64_t room_;
        // What earlier steps' results, alive, hold in memory (shared with them).
        std::shared_ptr<std::atomic<uint64_t>> held_ = std::make_shared<std::atomic<uint64_t>>(0);
        std::vector<Decision> decisions_;
        Shape result_{};       // the last step's (rows, cols and dtype of none: UNKNOWN)
        bool in_ram_ = false;  // where that step's decision put it
        bool assumed_ = false;
        int around_ = -1;  // the step an Around holds open: a plan inside it is none of its own
        Steps* saved_;
    };
    // A call's plan held around several of the engine's calls (a save's panels), which draw on it or plan for themselves. In a
    // preview its step is recorded and the calls inside it go on, previewed.
    class Around {
    public:
        explicit Around(const std::function<Plan()>& plan);
        ~Around();
        Around(const Around&) = delete;
        Around& operator=(const Around&) = delete;
        // `bytes` the call holds now that no plan claims (the arrays of a panel on its way out): in a preview part of the
        // step's peak, and true: nothing is done with them. False in a run.
        bool holds(uint64_t bytes);

    private:
        std::unique_ptr<Plan> plan_;
        Steps* in_ = nullptr;
        int before_ = -1;
        uint64_t kept_ = 0;  // what its step keeps in memory
    };
    struct Previewed {  // thrown by a governing plan in a preview (`planned`), and by a read of a storage only imagined there
        bool planned = false;
    };

    // Whether this thread previews (`id`: in that Steps).
    static uint64_t preview_id() { return g_steps.load(std::memory_order_relaxed) == 0 ? 0 : previewing(); }  // (a pool worker's: its caller's)
    static bool previews() { return preview_id() != 0; }
    // On a thread that previews: a lazy result's storage computed by `compute`, which its plan unwinds: `storage` is then
    // imagined (MemoryMapper::imagine) where the decision put it.
    static void imagine(MemoryMapper& storage, const std::function<void()>& compute);
    // (Both are a handler only: a call that is not previewed runs f and pays nothing.)
    // A step whose answer the rest of the call is planned by (a mask's count, a matrix's extremes, a check): f(). In a
    // preview, where f's plan unwinds it, most(): the answer whose rest costs the most, and the steps after it are `at_most`.
    template <typename F, typename Most, typename R = std::invoke_result_t<F>>
    static R answer(F&& f, const Most& most) {
        try {
            return f();
        } catch (const Previewed&) {
            go_on(/*assumed=*/true);
        }
        return most();
    }
    // A step whose result the rest of the call reads: f(). In a preview a matrix or vector of the declared shape where
    // the decision put it, with no values (reading them unwinds the call); 1 for a number; any other result unwinds the call.
    template <typename F, typename R = std::invoke_result_t<F>>
    static R outcome(F&& f) {
        try {
            return f();
        } catch (const Previewed& p) {
            if constexpr (std::is_void_v<R>) return go_on(false);
            if (!p.planned) throw;  // (it read what is only imagined, outside a step)
            if constexpr (std::is_constructible_v<R, std::unique_ptr<MatrixBase>>) return R(imagined_matrix());
            else if constexpr (std::is_constructible_v<R, std::unique_ptr<VectorBase>>) return R(imagined_vector());
            else if constexpr (std::is_constructible_v<R, int> && !std::is_aggregate_v<R>) return go_on(true), R(1);
            else throw;
        }
    }

    // The one placement of a new storage of `bytes` made on this thread: true for RAM, false for a
    // file. One a plan is making (make): where that plan's decision put it. Under the thread's governing plan (carried into the pool's workers) the bytes are charged
    // to it: refused past its bound (pycauset::storage_error), placed in RAM when its claim covers
    // them. With none (the trivial plan: outside any operation, or Outside) the budget's room and
    // the thread's placement request decide (budget::place_in_ram). A plan whose declared storage
    // (result and temporaries) did not fit beside its claim places what its claim does not cover
    // in files (from 1 MiB; a thread's in-RAM request still wins). Not on a service thread.
    static bool place(uint64_t bytes);
    // How a new file of `bytes` is written, decided once, when it is mapped (MemoryMapper keeps the
    // answer: it pre-faults a Mapped file, keeps a write handle for an Explicit one, and RangeWriter
    // writes it by the same answer). Under the governing plan: Mapped while it fits in what is left
    // of the room the plan read, less its claim; its bytes are then drawn from that remainder, held
    // by `share` and given back when `share` goes (the file unmapped), so a call's Mapped files
    // together stay within one reading (two results of 0.6 of it each, QR's Q and R, both went
    // Mapped). Explicit past it. The map and the write each read the budget before, a moment
    // apart, and disagreed: a result mapped as fitting and written as not went through the mapping
    // on Linux and explicitly on Windows. With no plan, the budget's room now (the same rule) and
    // nothing drawn. Any thread may ask (no placement).
    PYCAUSET_DOOR(budget) static Writes writes(uint64_t bytes, std::shared_ptr<void>& share);
    // Where `storage` is for the call (Residency): the governing plan's record, made when the plan
    // was (its declared operands, against the room it read less its claim, each Resident one
    // drawing that room down), or on the first ask for a storage it did not declare (a result
    // read back, a nested plan's operand: against what is left), then kept for the call: a call
    // never re-decides halfway. RAM storage is Resident. With no plan, the budget's room now
    // (the same rule). Any thread may ask (no placement).
    static Residency of(const MemoryMapper& storage);
    // The same for a call that reads `bytes` of `storage` (a view's window of a larger file: the
    // window is what must stay in memory, not the file).
    static Residency of(const MemoryMapper& storage, uint64_t bytes);
    // Refuses (pycauset::storage_error, the budget's one text with `hint`) an
    // allocation of `bytes` that is not PyCauset's own (an export into NumPy) unless it fits: the
    // trivial plan of a result in RAM that may use half the reserve (budget::Margin::half), or all
    // the machine has free (Margin::none).
    static void require_export(uint64_t bytes, budget::Margin margin, const char* hint);
    // Working memory a step of the call holds beside the plan's own claim (a band's rows past
    // 64 MB: access::bands): up to `want`, at most half the room now, claimed (a budget::Claim:
    // the write-behind, the derived cache and placements see it) and taken off the
    // room the governing plan's Resident records still have (E4 sites 34-35: it was claimed
    // outside the plan, and a gather's dropped at once). A plan of that claim alone, held for the
    // step (never governing). `min` is granted past the room if need be, within half of
    // budget::room_giving_back_files (what the machine has, or PyCauset's own file pages in
    // memory, other claims not taken off; under the memory limit): an overdraft the claim records as its min:
    // claimed() and the Resident records see it; below it the step would read its operand several
    // times over: catalog 487); more than `min` only when more than `useful` fits. claimed() 0 when
    // neither is granted.
    // `label` says what the step holds, for whoever reads the call: nothing reads or prints it.
    PYCAUSET_DOOR(step) static Plan step(const char* label, uint64_t min, uint64_t useful, uint64_t want);
    // Working memory of `bytes` drawn from the governing plan's claim for its route's work (the
    // route declared it: the panel product's two panels), held while the token lives and given back
    // when it goes; null where the claim's work part does not cover it (or no plan governs), so the
    // caller claims it itself. A step inside the call (the stored-rows source's read buffers) was
    // a second claim on room the plan already held: refused, it read in the mapping (a
    // matrix-vector product of a 72 MB file past the memory, every byte a page fault).
    static std::shared_ptr<void> draw_work(uint64_t bytes);
    // The pool scratch of a loop on the thread pool (LAYER_ENFORCEMENT.md §2.3): `parts` parts,
    // each holding at most `per_part` bytes while it runs, and `shared` held for the whole loop,
    // claimed as a step (above) so the call's claims cover it: a part's buffers are as many times
    // over as the threads that run parts at once (20 on the PC), which no fixed slack covers. Every
    // family's parallel loop whose parts take PoolScratch claims it here. The trivial plan under
    // budget::kSmallBytes, as entry_plan's: a loop of a few microseconds reads no memory figure.
    PYCAUSET_DOOR(step) static Plan loop(uint64_t parts, uint64_t per_part, uint64_t shared = 0);
    // The parts that may run side by side in what the innermost of those claims on this thread holds (at least one; no
    // limit outside them): a parallel loop asks it each time it starts (ParallelUtils.cpp), a walk so at each band.
    static size_t side_by_side();
    // Whether storage of `bytes` built only to make the passes that follow faster (bits built from
    // points, from a closure's pairs) is built: when it takes at most half the room, the rest left
    // to the work itself. One rule for every planner that builds such storage (order/RelationMatrix).
    static bool derived_fits(uint64_t bytes);
    // The scratch a call held of its grant (BufferPool.hpp, PoolScratch), for the meter: the last governing plan's,
    // recorded when it ended. `claimed`: the most its plan and its steps granted at once; `peak`: the most its
    // threads held at once; `over`: the bytes claimed past a grant by any call since the last reset (0: every
    // declaration covers its buffers). `unplanned`: the most held at once by threads with no governing plan since the
    // last reset. A reset also forgets the record, so a call that makes no plan reads as an empty `op`.
    struct ScratchRecord {
        std::string op;
        uint64_t claimed = 0, peak = 0, over = 0, unplanned = 0;
    };
    static ScratchRecord last_scratch(NameKey, bool reset = false);
    // The memory account checked against the machine (MEMORY_PLAN.md §10 step 1). While a
    // governing plan lives, the process's private memory (MemoryGovernor.hpp's ProcessPrivate:
    // Windows commit charge and private working set, Linux RssAnon) is sampled every 5 ms, at its
    // start and at its end, beside the engine's claims (budget::claims: the call's plan, its steps,
    // its nested plans and any other claim) and the buffer pool's kept blocks. Per sample, the
    // private memory's growth since the plan began, less the pool's growth, is what the call
    // took; past the claims' growth it is memory the account does not hold. The record keeps the
    // largest of each over the call. Watched: every governing plan whose claim or result is
    // 64 MiB or more (a few microseconds a call), and every one once check_account(true) is set
    // (the tests' gate; env PYCAUSET_ACCOUNT_CHECK=1). Records only: nothing is decided by it.
    struct AccountRecord {
        std::string op;
        uint64_t claimed = 0;      // the most the claims stood above their start
        uint64_t grown = 0;        // the most the committed private memory grew (the pool's growth off)
        uint64_t unaccounted = 0;  // the most it stood past the claims' growth at one sample
        uint64_t unaccounted_resident = 0;  // the same for the resident private memory
        uint64_t samples = 0;
        // The gate: measured <= claimed + max(64 MiB, 3%) (§10 step 1).
        uint64_t tolerance() const { return std::max<uint64_t>(uint64_t{64} << 20, claimed / 100 * 3); }
        bool within(bool resident = false) const { return (resident ? unaccounted_resident : unaccounted) <= tolerance(); }
    };
    // The last watched plan's record; `worst`: of the records since the last reset, the one
    // furthest past its tolerance (committed figure), or the largest one within it. A reset forgets both.
    static AccountRecord last_account(NameKey, bool worst = false, bool reset = false);
    static void check_account(bool every);
    // The bytes of a file's range [p, p + bytes) that stay in memory between its uses
    // (budget::keep_resident), asked once per call: under the governing plan the first answer for
    // a range is the call's (E4: the plan decides, a call never re-decides halfway), so a routine
    // that asks per panel or per operand pays one page scan of the range, not one each time (the
    // page scan of a 16 GB file is 60 ms: (A + A) @ v spent 30 s of 44 asking it per 64 MB panel).
    // A range of a storage the governing plan streams (its Residency record) keeps nothing: the
    // plan sized the call by streaming it, and a walk lets its pages go after their use.
    // With no plan, the budget's answer now. The answer is keyed by (p, bytes, in_flight) and kept
    // for the call: a range freed and mapped again at the same address in a long call gets the first
    // answer, and pressure that rises mid-call is not seen. Both move reads only, never values.
    PYCAUSET_DOOR(budget) static uint64_t keep(const void* p, uint64_t bytes, uint64_t in_flight);
    // The bytes of [p, p + bytes) that a running call's plan holds resident (its operands' Resident
    // records): the run-time controllers write such pages but never release them during the call
    // (the write-behind's passes; LAYER_ENFORCEMENT.md §4.10). 0 outside every call.
    static uint64_t held(const void* p, uint64_t bytes);
    // Marks the calling thread as one that runs no operation (the write-behind's, the closer's):
    // asking it for a placement is a bug (asserted in debug builds), not the trivial plan.
    static void serve_only();

    // The thread pool carries the calling thread's governing plan into the workers running its
    // loop's chunks, for the chunk (storage is created and sources are opened on workers too: a
    // worker with no plan was a second decider). The caller outlives its chunks (ParallelUtils).
    static State* governing_state();
    class OnWorker {
    public:
        explicit OnWorker(State* s);
        ~OnWorker();
        OnWorker(const OnWorker&) = delete;
        OnWorker& operator=(const OnWorker&) = delete;

    private:
        State* saved_;
    };

    // Storage made inside a call that is the user's, not the call's (a lazy result realized).
    class Outside {
    public:
        Outside();
        ~Outside();
        Outside(const Outside&) = delete;
        Outside& operator=(const Outside&) = delete;
    };

private:
    static std::atomic<int> g_steps;  // the Steps alive in the process
    // In the handler of a Previewed: rethrows it where the call cannot go on (refused, or nothing was previewed).
    static void go_on(bool assumed);
    static uint64_t previewing();
    static std::unique_ptr<MatrixBase> imagined_matrix();
    static std::unique_ptr<VectorBase> imagined_vector();
    // The name in a call's refusals, trace and records: its own (inv runs solve's entry: "inverse"),
    // the cost's label outside every call.
    static const char* name_of(const Cost& cost);
    void take_part(const Cost& cost, Handed handed);
    void widen(Grant* grant, uint64_t bytes);
    friend Grant* grant_take(size_t bytes);
    static void take_late(Grant& g, uint64_t held, uint64_t bytes);
    static Plan holding(uint64_t min, uint64_t want, uint64_t useful = 0);
    int of_whole(StoreId id) const;
    std::shared_ptr<MatrixBase> make_words(StoreId id, void*& data);
    template <typename Build>
    auto making(StoreId id, const Build& build);
    std::unique_ptr<State> s_;
    Stores stores_;  // the cost's, for make
    uint64_t small_work_ = 0;  // the trivial plan's working memory
};

}  // namespace pycauset::core
