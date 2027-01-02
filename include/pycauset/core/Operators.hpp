#pragma once
// The table of public operations (documentation/dev/design/LAYER_ENFORCEMENT.md §3): one row per
// name the call boundary reports (core/LongRun.hpp's OperationName: the progress label of a public
// function, method or operator; python/pycauset/_internal/operation_names.py), with what the
// operation may cost past the memory. The rows are core/Operators.inc.
//
// The default is the strictest: an operation of class Once reads each operand once (through the
// cheapest exact form its value has), writes its result once, reads nothing back and makes no
// temporary file. A row lists the steps the operation is made of; a step in a style that reads more
// has that style's class, and each class has one bound (LAYER_ENFORCEMENT.md §4.2). A row with such
// a step, one worked by a loop of its own (`Unrouted`), or that could be (`Fill`, `Copy`, `Import`,
// `Export`), or an exemption is counted by
// tools/check_layers.py, and the counts go up only with the maintainer's label; the rows of the
// core tier are counted too, and that count goes down only with it.
//
// A column has no default: ROW takes every one, so a new column fails the build until each row has
// answered (documentation/project/protocols/Adding Shared Layers.md §3).

#include <cstdint>
#include <span>
#include <string_view>

#include "pycauset/core/WorkCount.hpp"

namespace pycauset::ops {

// What a call may read and write past the memory, beyond once (bits: a row may allow several).
enum Reads : uint8_t {
    Once = 0,       // every operand once, the result once
    Product = 1,    // a product of two stored operands: sweeps of the two that do not fit
    Factor = 2,     // a factorization, or a solve or inverse by one: sweeps of the factor past the room
    Iterative = 4,  // applications of an operator: one sweep per block of them when it is not resident
};

// Who works a step's values (bits). A shared loop, one per work::Route (core/WorkCount.hpp counts the values each is
// handed), or, where no value is computed, what is done with the data. A row names every one its measured case runs
// through, and only those (tests/engine/test_operation_routes.py says how each word is measured).
constexpr uint16_t bit(work::Route r) { return static_cast<uint16_t>(1u << static_cast<int>(r)); }
constexpr uint16_t moved(int k) { return static_cast<uint16_t>(1u << (work::kRoutes + k)); }
inline constexpr std::string_view kMovedNames[] = {"no read", "fill", "copy", "import", "export"};

// The steps an operation may be made of: who works them, and the read classes among them. One step is a word below,
// which reads each operand once, or a word inside the style that reads more (`Slabs(Library)`); `|` joins them.
struct Steps {
    uint16_t by = 0;       // who works them (none: a loop of the operation's own)
    uint8_t reads = Once;  // the Reads classes: what the call's bound is worked out from (core/ReadBound.hpp)
};
constexpr Steps operator|(Steps a, Steps b) {
    return {static_cast<uint16_t>(a.by | b.by), static_cast<uint8_t>(a.reads | b.reads)};
}

// The styles that read an operand more than once past the memory. Each is a class with a formula of its own.
constexpr Steps Tiles(Steps s) { return {s.by, Product}; }     // blocks of two operands make a block of the result
constexpr Steps Slabs(Steps s) { return {s.by, Factor}; }      // thick chunks that read back what was written
constexpr Steps Sweeps(Steps s) { return {s.by, Iterative}; }  // the whole operand, again and again

inline constexpr Steps Unrouted{};  // its values are worked by a loop of its own: to be moved onto a route (counted)
inline constexpr Steps Library{bit(work::Route::library)};  // BLAS / LAPACK, through the typed routines
inline constexpr Steps Map{bit(work::Route::map)};
inline constexpr Steps Zip{bit(work::Route::zip)};
inline constexpr Steps Reduce{bit(work::Route::reduce)};
inline constexpr Steps Scan{bit(work::Route::scan)};
inline constexpr Steps Gather{bit(work::Route::gather)};
inline constexpr Steps Products{bit(work::Route::product)};  // the product kernels that reach no library
inline constexpr Steps Order{bit(work::Route::order)};       // the order layer's families
inline constexpr Steps NoRead{moved(0)};  // answered from the class, a view or what is kept: no stored value is read
inline constexpr Steps Fill{moved(1)};    // a new object made from the arguments alone: there is no operand
inline constexpr Steps Copy{moved(2)};    // stored values, all or chosen ones, into a new object, unchanged
inline constexpr Steps Import{moved(3)};  // values from outside (NumPy, a file) become a stored object, unchanged
inline constexpr Steps Export{moved(4)};  // stored values leave (NumPy, a list, a file), unchanged

// How closely an operation's cost is held (LAYER_ENFORCEMENT.md §4.9).
enum class Tier : uint8_t {
    Rest,  // the default contract of its read class
    Core,  // the operations everything hinges on (products, solves and inverses, eigenvalues, the causal
           // set's own): a declared cost in device bytes, memory and work, held against the measurement
           // at real size on the reference machine, and the progress line's time left taken from it
};

struct Row {
    std::string_view label;   // the name the call boundary reports
    Tier tier;
    Steps steps;              // what it is made of
    std::string_view exempt;  // why no measured case is required of it ("": one is)
};

// Every row, sorted by label.
std::span<const Row> table();
// The row of `label`; nullptr: an operation with no row (a breach under the I/O check).
const Row* find(std::string_view label);
// The names of the classes in `reads` ("once" alone, or those beyond it), for the export to Python.
inline constexpr std::string_view kReadsNames[] = {"product", "factor", "iterative"};

}  // namespace pycauset::ops
