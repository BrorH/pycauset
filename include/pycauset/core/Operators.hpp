#pragma once
// The table of public operations (documentation/dev/design/LAYER_ENFORCEMENT.md §3): one row per
// name the call boundary reports (core/LongRun.hpp's OperationName: the progress label of a public
// function, method or operator; python/pycauset/_internal/operation_names.py), with what the
// operation may cost past the memory. The rows are core/Operators.inc.
//
// The default is the strictest: an operation of class Once reads each operand once (through the
// cheapest exact form its value has), writes its result once, reads nothing back and makes no
// temporary file. A row lists the classes its cost may contain beyond that; each class has one
// bound (LAYER_ENFORCEMENT.md §4.2). A row with a class or an exemption is counted by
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

// The shared routes that do the operation's work (bits, one per work::Route: core/WorkCount.hpp counts the
// values each is handed). A row names every one its measured case runs through, and only those
// (tests/engine/test_operation_routes.py): an operation with a loop of its own has nothing to name.
// `Unrouted` and `Moves` rows are counted (tools/layers.json): a new one waits for the sign-off.
constexpr uint16_t bit(work::Route r) { return static_cast<uint16_t>(1u << static_cast<int>(r)); }
enum Routes : uint16_t {
    Unrouted = 0,                          // its values are worked by a loop of its own: to be moved onto a route
    Library = bit(work::Route::library),   // BLAS / LAPACK, through the typed routines
    Map = bit(work::Route::map),
    Zip = bit(work::Route::zip),
    Reduce = bit(work::Route::reduce),
    Scan = bit(work::Route::scan),
    Gather = bit(work::Route::gather),
    Products = bit(work::Route::product),  // the product kernels that reach no library
    Order = bit(work::Route::order),       // the order layer's families
    Moves = 1u << work::kRoutes,           // it computes no value: it makes, copies, stores or names data
};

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
    uint8_t reads;            // the Reads classes its cost may contain
    uint16_t routes;          // the shared Routes that do its work
    std::string_view exempt;  // why no measured case is required of it ("": one is)
};

// Every row, sorted by label.
std::span<const Row> table();
// The row of `label`; nullptr: an operation with no row (a breach under the I/O check).
const Row* find(std::string_view label);
// The names of the classes in `reads` ("once" alone, or those beyond it), for the export to Python.
inline constexpr std::string_view kReadsNames[] = {"product", "factor", "iterative"};

}  // namespace pycauset::ops
