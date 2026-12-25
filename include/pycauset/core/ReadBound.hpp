#pragma once
// The bound of a read class (documentation/dev/design/LAYER_ENFORCEMENT.md §4.1-4.2): what a call
// of an operation in that class ought to read and write past the memory, in device bytes, as a
// formula of its storages' sizes and the room. The third link of
//
//     measured  <=  predicted  <=  bound
//
// The ledger holds the first link (the routine does what its cost said); the plan's preview over a
// grid of real sizes holds the second (the plan's choice is as good as the class allows:
// tests/engine/test_read_bound.py). A row of the operator table (core/Operators.hpp) lists the
// classes its cost may contain; a call's bound is the largest of theirs, and the default (Once)
// is the strictest.
//
// The formulas are the draft of §4.2. Each one's argument is beside it in ReadBound.cpp; their
// constants are the maintainer's to approve. A change that loosens one is a change of what every
// operation of the class may cost.

#include <cstdint>
#include <span>

namespace pycauset::ops {

// The sizes a bound is a formula of, in bytes.
struct Sizes {
    std::span<const uint64_t> operands;  // each storage the call reads (a product: A, then B; one: A @ A)
    uint64_t result = 0;                 // the storage it returns
    uint64_t result_rows = 0;            // rows of the result's row-major storage (a write in column groups)
    uint64_t factor = 0;                 // class Factor: the factor's bytes (a temporary, or the result: lu)
    uint64_t applied = 0;                // class Factor: what the factor is applied to (right-hand sides;
                                         // an inverse's result); 0: none (a determinant, a factorization)
    uint64_t blocks = 1;                 // class Iterative: the applications of the operator, in blocks
    uint64_t work = 0;                   // the working memory the call holds beside its storages (its
                                         // panels and buffers): what is held is held beside it
};

// Device bytes, read and written.
struct Bound {
    double read = 0, write = 0;
};

// The bound of a call whose cost may contain the classes `reads` (Reads bits; 0: Once), at `room`
// bytes of memory, of which the call's working memory (sizes.work) is not free to hold storages in. The page a write in column groups dirties at each
// group's edge in every row is allowed for (kPage per row per group); nothing else is slack here:
// the measured side's alignment slack is the ledger's (§4.1).
Bound bound(uint8_t reads, const Sizes& sizes, uint64_t room);

inline constexpr uint64_t kPage = 4096;

}  // namespace pycauset::ops
