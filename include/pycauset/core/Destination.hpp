#pragma once
// The storage a call writes its result into (documentation/dev/design/MEMORY_PLAN.md §3.6): the
// operand of an in-place operator (`A += x`) or an `out=`. One rule for every operation, asked where
// a call declares its result (core::Stores::result, MemoryPlan.hpp), before its plan: an operation
// does not know whether it has a destination, and its plan does not count new storage for one.
//
// A fresh destination (save's payload section, save_npy's: storage nothing holds values in yet,
// zeros, that no operand reads) is taken at one more point, the one where every new storage is
// made (PersistentObject::initialize_storage): the first new storage of exactly its class, dtype,
// shape and bytes created on the thread outside an Aside is the destination's storage. So a
// routine computing a result that ends in a file writes it there once, whichever routine it is
// and whether or not it declares its result to its plan (catalog 853: the causal bits of a saved causal set were
// built into a temporary file and then copied into the save: 2x the file written). A routine
// that makes a scratch of the result's exact class and shape before its result takes the
// destination with the scratch: the save sees another storage come back and writes the result
// as it writes any storage (correct, the old cost; tests/engine/test_written_once.py finds it).
//
// While a Destination lives on a thread, the first result declared there of exactly the
// destination's class, dtype, shape (and stored diagonal) is a new object over the destination's
// storage, so the family writes the values straight into it: no new storage, no copy. The
// destination must be its storage's only holder (a copy-on-write sharer keeps its values), in its
// storage's orientation and whole (no transpose, window, view over bits or grid; a factor or a
// conjugation goes: the storage gets the values), not a loaded snapshot (its written pages would be
// private memory: a new storage is written instead), and written whole by the family. An operand
// that reads the same storage must read it at the same positions (the family reads each
// element before it writes it; `A += A.T` reads elements another task has written): otherwise
// the result goes to a new storage, which the destination then takes (`assign`).

#include <cstdint>
#include <memory>
#include <span>

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/MemoryPlan.hpp"  // Shape, How
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset::core {

class PYCAUSET_DOOR(destination) Destination {
public:
    enum class Fresh : bool { No, Yes };
    // none when m cannot be written into (see above); Fresh::Yes: m's storage is new (above)
    explicit Destination(MatrixBase& m, Fresh fresh = Fresh::No);
    ~Destination();
    // The destination's storage if a family wrote its result into it, else null.
    std::shared_ptr<MemoryMapper> taken() const;
    // Whether a Destination lives on this thread (writable or not): a call there computes its
    // result now (a lazy sum declines: the destination is written now).
    PYCAUSET_DOOR(destination) static bool open();
    Destination(const Destination&) = delete;
    Destination& operator=(const Destination&) = delete;

    // Takes the destination for a result of `shape`, written as `how` says while `operands` are read as `reads`
    // says: its storage, or null (no destination on this thread, taken already, or not this result). result() is
    // then the matrix over it.
    PYCAUSET_DOOR(destination) static MemoryMapper* claim(const Shape& shape, How how, std::span<const MatrixBase* const> operands,
                                                          Reads reads = Reads::ByElement);
    PYCAUSET_DOOR(destination) static std::unique_ptr<MatrixBase> result();

    // A new storage of `bytes` for a (structure, dtype, rows x cols) object: the fresh
    // destination's storage when one lives on this thread, untaken and not set aside, of exactly
    // that class, shape and size; else null (PersistentObject::initialize_storage asks it).
    static std::shared_ptr<MemoryMapper> take_new_storage(Structure structure, DataType dtype, uint64_t rows,
                                                          uint64_t cols, uint64_t bytes);

    // The thread's destination set aside while this lives: nothing inside takes it (a lazy
    // result computed inside a call, a product's operand copies). Restored on destruction.
    class PYCAUSET_DOOR(destination) Aside {
    public:
        // Keep::Fresh: a fresh destination stays (only one that holds values is set aside): a call
        // whose steps may not read or write the destination's values (a product: A @= B) but
        // whose result, whichever route makes it, may be written into new storage.
        enum class Keep : bool { None, Fresh };
        explicit Aside(Keep keep = Keep::None);
        ~Aside();
        Aside(const Aside&) = delete;
        Aside& operator=(const Aside&) = delete;

    private:
        MatrixBase* held_;
        bool held_taken_;
        bool held_fresh_;
        bool kept_;
    };

private:
    // The destination as it was when the scope opened (a view of it): families ask it for its
    // storage without the GIL, and a write from another Python thread replaces m's own (catalog 866).
    std::unique_ptr<MatrixBase> view_;
    MatrixBase* prev_;
    bool prev_taken_;
    bool prev_fresh_;
};

// `dest` takes the state of `result`, a matrix or vector of its class, dtype and shape (the
// caller checked them): its storage, factor, conjugation and orientation. False when the two
// differ in what a state cannot carry over (a window, a bit view, a grid, another layout):
// the caller writes the values instead. A storage the result shares with `dest` (a family wrote
// into it) is `dest`'s own already: its version moves (the derived values of the old ones go).
// `taken`: Destination::taken(). (Another storage than dest's when another thread wrote dest during
// the call, which copied it: the result still becomes dest's.)
bool assign(MatrixBase& dest, const MatrixBase& result, const std::shared_ptr<MemoryMapper>& taken);
bool assign(VectorBase& dest, const VectorBase& result);

// dest = compute(), written over dest's storage where the result can go there. Null: dest holds it; else the result, of
// another class, dtype or shape than dest's.
template <typename F>
std::unique_ptr<MatrixBase> compute_into(MatrixBase& dest, const F& compute) {
    std::unique_ptr<MatrixBase> result;
    std::shared_ptr<MemoryMapper> taken;
    {
        const Destination into(dest);
        result = compute();
        taken = into.taken();
    }
    if (assign(dest, *result, taken)) return nullptr;
    return result;
}

}  // namespace pycauset::core
