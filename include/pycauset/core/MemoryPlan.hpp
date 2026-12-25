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

#include <cstdint>
#include <functional>
#include <string>
#include <memory>

class MemoryMapper;

namespace pycauset::core {

// How a new file is written (E4 step 2: a result's write route is its call's plan's).
enum class Writes : uint8_t {
    Mapped,    // it fits in memory: written through the mapping, its pages written back once by the system
    Explicit,  // past the memory: written by the sink (RangeWriter's explicit route), nothing faulted
};

// Where a storage the call reads is for the call (E4, "the plan decides resident or streamed"):
// its pages may stay in memory (Resident), or it is read past the memory and only a part of it
// kept (Streamed). Decided once a call per storage, by the plan, from one reading of the room.
enum class Residency : uint8_t { Resident, Streamed };

// A storage the call reads, declared in its Cost: the bytes of it that it reads.
struct Operand {
    const MemoryMapper* storage = nullptr;
    uint64_t bytes = 0;
};

struct Route {
    const char* name = "ram";
    uint64_t work_min = 0, work_want = 0;  // working memory claimed for the call, bytes
    uint64_t temp_bytes = 0;               // storage the route writes out beside its result
    double passes = 1.0;                   // reads of the operands' storage
    bool single_scan = false;              // one front-to-back pass over every file: safe on a mapping
    // The mapped operand whose pages the working memory is (a RAM route over a file), named on the
    // claim so that keeping those pages (budget::keep_resident) does not count it against them.
    const void* pages = nullptr;
    uint64_t pages_bytes = 0;
    // The passes at a given working memory, for a route whose reads depend on what it holds (the
    // tiled product's held strips): the plan asks it at the work it would claim, so the cost asks
    // the budget nothing. None: `passes` at any work.
    std::function<double(uint64_t work)> passes_at = nullptr;
    // The route works only with its result in RAM (the result's storage is its working memory: the
    // slab LU's factor F, factored in place): past the room it is no candidate, so a file result
    // takes a route that claims the buffers it then needs (catalog 658).
    bool result_in_ram = false;
    // The route reads its declared temporaries many times (the slab solves' factor, once a group of
    // X's blocks): the RAM route only while they fit in memory beside its result, else a route
    // past it, which sizes its groups from its claim (an inverse at n = 54,000 took the RAM route
    // with X in RAM and its 23 GB factor in a file, read 7 times: catalog 852).
    bool temps_in_ram = false;
    // The working memory still held while the result is written, where it is less than work_min
    // (a LAPACK routine's workspace is freed before its factors are written out): the RAM route
    // with its result in a file holds this beside the writer's stripes. Unset: work_min.
    uint64_t work_writing = UINT64_MAX;
};

struct Cost {
    const char* op = "";      // the operation, in a refusal and the trace (the call's own name wins)
    uint64_t result_bytes = 0;
    Route routes[4];
    int n_routes = 1;
    bool bound_storage = true;  // refuse the call's storage past result + temporaries and the room
    // Temporaries the call writes whatever its route (lu's factor and its dense L and U), beside a
    // route's own bound (temp_bytes, what it may write): checked against the disk with the result
    // when the result is past the memory (Plan's E6d check), so the call refuses before its work.
    uint64_t temps_written = 0;
    // The result, where it is not placed in RAM, is a new file in the backing directory: checked
    // against that directory's disk before it is made (E6d). False for a result written elsewhere
    // (save's payload: a section of the file being saved).
    bool result_file = true;
    const char* why = "";       // a refusal's explanation, after the need ("LAPACK works ...")
    const char* hint = "";      // what to do instead, a sentence at the refusal's end
    const Operand* operands = nullptr;  // the storages it reads (any number; a storage once or more)
    int n_operands = 0;
};

class Plan {
public:
    struct State;
    Plan();  // no plan (to be assigned one)
    explicit Plan(const Cost& cost);
    Plan(Plan&&) noexcept;
    Plan& operator=(Plan&&) noexcept;
    ~Plan();

    const Route& route() const;
    uint64_t claimed() const;  // the working memory this plan holds
    uint64_t floor() const;    // of it, granted past the room (a step's min: step())
    // The working memory the route may use: its claim, or, a nested plan whose caller's claim covers
    // the route (no claim of its own), the route's want.
    uint64_t working() const;

    // The one placement of a new storage of `bytes` made on this thread: true for RAM, false for a
    // file. Under the thread's governing plan (carried into the pool's workers) the bytes are charged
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
    static Writes writes(uint64_t bytes, std::shared_ptr<void>& share);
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
    // Refuses (pycauset::storage_error, the budget's one text naming `what` and `hint`) an
    // allocation of `bytes` that is not PyCauset's own (an export into NumPy) unless it fits: the
    // trivial plan of a result in RAM that may use half the reserve (budget::Margin::half).
    static void require_export(const std::string& what, uint64_t bytes, const char* hint);
    // Working memory a step of the call holds beside the plan's own claim (a band's rows past
    // 64 MB: access::bands): up to `want`, at most half the room now, claimed (a budget::Claim
    // named `op`: the write-behind, the derived cache and placements see it) and taken off the
    // room the governing plan's Resident records still have (E4 sites 34-35: it was claimed
    // outside the plan, and a gather's dropped at once). A plan of that claim alone, held for the
    // step (never governing). `min` is granted past the room if need be, within half of
    // budget::room_giving_back_files (what the machine has, or PyCauset's own file pages in
    // memory, other claims not taken off; under the memory limit): an overdraft the claim records as its min:
    // claimed() and the Resident records see it; below it the step would read its operand several
    // times over: catalog 487); more than `min` only when more than `useful` fits. claimed() 0 when
    // neither is granted.
    static Plan step(const char* op, uint64_t min, uint64_t useful, uint64_t want);
    // Working memory of `bytes` drawn from the governing plan's claim for its route's work (the
    // route declared it: the panel product's two panels), held while the token lives and given back
    // when it goes; null where the claim's work part does not cover it (or no plan governs), so the
    // caller claims it itself. A step inside the call (the stored-rows source's read buffers) was
    // a second claim on room the plan already held: refused, it read in the mapping (a
    // matrix-vector product of a 72 MB file past the memory, every byte a page fault).
    static std::shared_ptr<void> draw_work(uint64_t bytes);
    // Whether storage of `bytes` built only to make the passes that follow faster (bits built from
    // points, from a closure's pairs) is built: when it takes at most half the room, the rest left
    // to the work itself. One rule for every planner that builds such storage (order/RelationMatrix).
    static bool derived_fits(uint64_t bytes);
    // The bytes of a file's range [p, p + bytes) that stay in memory between its uses
    // (budget::keep_resident), asked once per call: under the governing plan the first answer for
    // a range is the call's (E4: the plan decides, a call never re-decides halfway), so a routine
    // that asks per panel or per operand pays one page scan of the range, not one each time (the
    // page scan of a 16 GB file is 60 ms: (A + A) @ v spent 30 s of 44 asking it per 64 MB panel).
    // With no plan, the budget's answer now. The answer is keyed by (p, bytes, in_flight) and kept
    // for the call: a range freed and mapped again at the same address in a long call gets the first
    // answer, and pressure that rises mid-call is not seen. Both move reads only, never values.
    static uint64_t keep(const void* p, uint64_t bytes, uint64_t in_flight);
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
    std::unique_ptr<State> s_;
};

}  // namespace pycauset::core
