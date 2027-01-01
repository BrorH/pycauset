#pragma once
// The causal matrix of a relation without stored bits (documentation/internals/Order Layer.md,
// "The causal matrix of a representation"; M4, #11). A TriangularMatrix<bool> whose storage is
// pending (MemoryMapper::pending): its recipe is the relation, its producer writes the relation
// out as stored bits (order::materialise) the first time anything reads the storage. So the
// matrix is the causal matrix everywhere, with no second class: views (C.T), closures (C - C.T)
// and cast views (0.5 * C) share the same pending storage, as they share stored bits.
//
// The order layer's entries (products, the closures' products of the eigensolvers, sums, links,
// ranks) ask `relation_of` for the relation behind a matrix: the relation itself while the bits
// are not built, stored bits after. Every other reader touches the storage and builds the bits
// once: that is announced (build notice) unless the build is planned (PlannedBuild: a family
// that makes many passes over a relation without a faster route builds the bits on purpose).
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pycauset/core/LazyRecipe.hpp"
#include "pycauset/order/Relation.hpp"

namespace pycauset {
class MatrixBase;
template <typename T>
class TriangularMatrix;
}  // namespace pycauset

namespace pycauset::order {

// The recipe of a relation's causal matrix: the relation (shared by every view of the matrix).
struct RelationRecipe final : LazyRecipe {
    explicit RelationRecipe(std::shared_ptr<const Relation> r) : relation(std::move(r)) {}
    std::shared_ptr<const Relation> relation;
    void before_realize() const override;  // the build notice, once (unless it throws)
    // Once built, the relation is kept in the storage's derived-value cache (key kKeptKey, dropped
    // with every write like any derived value): relation_of still takes its shortcuts.
    void realized(MemoryMapper& storage) const override;
    static constexpr const char* kKeptKey = "order.relation";

private:
    mutable std::atomic<bool> noticed_{false};
};

// A strict upper triangular bool matrix of r's rows x rows (r a strict upper triangle in natural
// labelling) with pending storage over r.
std::unique_ptr<TriangularMatrix<bool>> relation_matrix(std::shared_ptr<const Relation> r);

// The relation whose bits m's storage will hold, while they are not built; null otherwise (any
// other storage, or built). m's view (transposition) is the caller's, as with stored bits.
std::shared_ptr<const Relation> pending_relation(const MatrixBase& m);

// The relation that answers for m's storage: pending_relation(m), or the stored bits of a
// DenseMatrix<bool> / TriangularMatrix<bool> (StoredBits::of); null for any other class.
// Never builds bits, unless route() is Bits (then a pending relation's bits are built, as
// planned, and read); route() PointsRows answers without the dominance chart.
// Bits built from a relation with shortcuts (a dominance chart, lists) keep them: the stored bits
// serve the rows, the relation its pair test, chart and lists (one relation, two forms; every
// route gives the same values, invariant 3). Without this, a set whose bits were built once (by
// save(C), any reader of the storage) read its 62.5 GB of bits in every product of an eigensolver
// where the chart's sweep reads none (n = 10^6: 4 h 13 min and 7.8 TB read, catalog 854).
std::shared_ptr<const Relation> relation_of(const MatrixBase& m);

// The route for a relation without stored bits (Order Layer.md, principle 6: decisions are
// visible and can be overridden). Auto: the planner's rules (build_for_passes and the readers
// that need bits). Points: never build the bits by choice (build_for_passes declines; a reader
// with no route over points still builds them, announced). PointsRows: as Points, without the
// space's dominance chart (rows made from the points). Bits: build the bits (planned, no notice)
// the first time the order layer reads the relation, and read them. Process-wide (a test and
// benchmark switch, as the IO trace). Each decision is written to the kernel log
// (debug_trace::log_only): "order.route: ..." where relation_of answers for pending bits,
// "order.plan: ..." where build_for_passes builds, "order.build: ..." where bits are built.
enum class Route { Auto, Bits, Points, PointsRows };
void set_route(Route r);
Route route();

// The build notice: called on the thread that first touches a relation matrix's storage, before
// the bits are built (bits_bytes: their size), unless a PlannedBuild is open on that thread.
// Throwing stops the build (the storage stays pending: the next read tries again). Set by the
// bindings (a PyCausetPerformanceWarning, which a warnings filter can make an error).
// `from` names what the bits are built from ("the causal matrix's points", "the links' lists").
using BuildNotice = void (*)(uint64_t n, uint64_t bits_bytes, const char* from);
void set_build_notice(BuildNotice notice);

// Builds on this thread while alive are planned (no notice).
class PlannedBuild {
public:
    PlannedBuild();
    ~PlannedBuild();
    PlannedBuild(const PlannedBuild&) = delete;
    PlannedBuild& operator=(const PlannedBuild&) = delete;
};

// Whether the bits behind m's storage (a causal matrix of a relation, or a view or closure sharing it) are not built yet.
bool unbuilt(const MatrixBase& m);
// Builds the bits behind m's storage now, on this thread, as planned (no notice), when m (a causal
// matrix of a relation, or a view or closure sharing its storage) has them pending; true if it did.
// A planned build must happen here, not inside a parallel loop: PlannedBuild is per thread.
bool build_planned(const MatrixBase& m);

// The planner's rule for a family that makes `passes` passes over m's relation (an eigensolver's
// block products): when the relation is pending and makes its rows on demand with no dominance
// chart (points in 3D, 4D: each pass costs 2-5 passes over stored bits, and building the bits
// costs about one), build the bits now, as a planned build, when they fit the plan's rule for derived
// storage (core::Plan::derived_fits). True when it built them.
bool build_for_passes(const MatrixBase& m, uint64_t passes);

// The planner's rule for a family that asks for rows on demand (reduction, intervals: each row
// many times, the rows of the links or the related pairs): a row made from points costs n pair
// tests each time it is asked for (the dominance chart does not help a single row), so the bits
// are built first, as planned, when the relation is pending, makes its rows from points and the
// bits fit the plan's rule for derived storage (core::Plan::derived_fits). Edges expand a row from
// their lists: never built for.
bool build_for_rows_on_demand(const MatrixBase& m);

// Whether writing `related` at (i, j) keeps the causal matrix c (a strict upper bool triangle in
// natural labelling, a strict partial order) a strict partial order in natural labelling: empty
// when it does, else why not, naming a pair to change first. Relating i < j needs every element
// of i's past (and i) related to every element of j's future (and j): |past(i)| (n - j) / 64 word
// operations. Unrelating needs no element between them: O(n). Reads the relation (no bits built).
std::string edit_violation(const MatrixBase& c, uint64_t i, uint64_t j, bool related);

// The causal matrix of `moved`, a relation that differs from the one behind `before` (a causal
// matrix: strict upper bool triangle, no view) only in the rows and columns of the elements
// `changed` (a set's points after some of them moved, labels kept). While before's bits are not
// built: relation_matrix(moved) (nothing is built). Otherwise a copy of before's bits with those
// rows (moved's cursor) and columns (its pair test) made again: one copy of the bits and
// O(|changed| n) tests, not a build. Read-only, as relation_matrix's.
std::unique_ptr<TriangularMatrix<bool>> moved_matrix(const MatrixBase& before, std::shared_ptr<const Relation> moved,
                                                     const std::vector<uint64_t>& changed);

// The bytes r's bits take as stored bits.
uint64_t bits_bytes(const Relation& r);

}  // namespace pycauset::order
