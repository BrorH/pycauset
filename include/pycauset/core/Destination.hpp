#pragma once
// The storage a call writes its result into (documentation/dev/design/MEMORY_PLAN.md §3.6): the
// operand of an in-place operator (`A += x`) or an `out=`. One rule for every operation, at the
// two points where the element-wise families create their result (zip::run, map::run): an
// operation does not know whether it has a destination.
//
// While a Destination lives on a thread, the first result a family creates there of exactly the
// destination's class, dtype, shape (and stored diagonal) is a new object over the destination's
// storage, so the family writes the values straight into it: no new storage, no copy. The
// destination must be its storage's only holder (a copy-on-write sharer keeps its values), in its
// storage's orientation and whole (no transpose, window, view over bits or grid; a factor or a
// conjugation goes: the storage gets the values), not a loaded snapshot (its written pages would be
// private memory: a new storage is written instead), and written whole by the family. An operand
// that reads the same storage must read it at the same positions (the family reads each
// element before it writes it; `A += A.T` reads elements another task has written): otherwise
// the result goes to a new storage, which the destination then takes (`assign`).

#include <memory>
#include <span>

#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset::core {

class Destination {
public:
    explicit Destination(MatrixBase& m);  // none when m cannot be written into (see above)
    ~Destination();
    bool taken() const;  // a family wrote its result into the destination's storage
    // Whether a Destination lives on this thread (writable or not): a call there computes its
    // result now (a lazy sum declines: the destination is written now).
    static bool open();
    Destination(const Destination&) = delete;
    Destination& operator=(const Destination&) = delete;

    // A family's result over the destination's storage, or null (no destination on this thread,
    // already taken, or not this result).
    static std::unique_ptr<MatrixBase> take(uint64_t rows, uint64_t cols, DataType dtype, Structure structure,
                                            bool has_diagonal, bool written_whole,
                                            std::span<const MatrixBase* const> operands);

    // The thread's destination set aside while this lives: nothing inside takes it (a lazy
    // result computed inside a call, a product's operand copies), except through take(), for
    // a call whose result reads its operands whole (a product: none may be the destination's
    // storage). Restored on destruction, taken if take() took it.
    class Aside {
    public:
        Aside();
        ~Aside();
        Aside(const Aside&) = delete;
        Aside& operator=(const Aside&) = delete;
        std::unique_ptr<MatrixBase> take(uint64_t rows, uint64_t cols, DataType dtype, Structure structure,
                                         bool has_diagonal, bool written_whole,
                                         std::span<const MatrixBase* const> operands);

    private:
        MatrixBase* held_;
        bool held_taken_;
    };

private:
    MatrixBase* prev_;
    bool prev_taken_;
};

// `dest` takes the state of `result`, a matrix or vector of its class, dtype and shape (the
// caller checked them): its storage, factor, conjugation and orientation. False when the two
// differ in what a state cannot carry over (a window, a bit view, a grid, another layout):
// the caller writes the values instead. A storage the result shares with `dest` (a family wrote
// into it) is `dest`'s own already: its version moves (the derived values of the old ones go).
bool assign(MatrixBase& dest, const MatrixBase& result, bool taken);  // taken: Destination::taken()
bool assign(VectorBase& dest, const VectorBase& result);

}  // namespace pycauset::core
