#pragma once
// The reduce family's kernels, compiled apart from the entries: an entry (Reductions.cpp, ReductionsAxis.cpp)
// picks the compute type C and calls the kernels of C, which are the family's walk around one accumulator
// (ReduceAccumulators.hpp). Defined in ReduceWhole.hpp and ReduceLines.hpp and compiled once for each C, a unit
// a type (ReduceInt8.cpp ... ReduceComplex128.cpp): every accumulator for every C in two units was the engine's
// longest compile (documentation/internals/Build System.md).
#include "ReduceAccumulators.hpp"

namespace pycauset {

// One value from every element of a (rows and columns not zero), as the entry of the same name says.
template <typename C>
struct WholeReductions {
    static void sum(const MatrixBase& a, ReductionValue& out);
    static void nansum(const MatrixBase& a, ReductionValue& out);
    static void nansum_count(const MatrixBase& a, NanSumCount& out);
    static void prod(const MatrixBase& a, ReductionValue& out);
    static uint64_t count(const MatrixBase& a, bool not_nan);
    static bool contains(const MatrixBase& a, bool zero);
    static void extremes(const MatrixBase& a, bool bits, ReductionValue& lo, ReductionValue& hi);
    static void nanextremes(const MatrixBase& a, ReductionValue& lo, ReductionValue& hi);
    static uint64_t arg_extreme(const MatrixBase& a, bool max);
    static double squares(const MatrixBase& a);  // the sum of |x|^2
    static double sq_deviations(const MatrixBase& a);
    static StoredMagnitudes magnitudes(const MatrixBase& a);
};

// One value a line of a: its rows (by_rows) or its columns, put in the vector the entry declared (`to`: the
// reduction too); dt the dtype the sums are rounded to.
template <typename C>
struct LineReductions {
    // Null for the sums of bits that the caller's product route reads better.
    static std::unique_ptr<VectorBase> lines(const MatrixBase& a, bool by_rows, DataType dt, const LinesOut& to);
    static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<VectorBase>> nansum_count(
        const MatrixBase& a, bool by_rows, DataType dt, const LinesOut& sums, const LinesOut& counts);
    // out[q] += k * the sum of line q, unrounded; false (nothing added) for bits read with explicit reads.
    // (No type of an anonymous namespace in these signatures: a member that names one is local to its unit.)
    static bool add_sums(const MatrixBase& a, bool by_rows, std::complex<double> k, typename rules::Rules<C>::Wide* out);
    // The p-norm of each line, and of every element at once.
    static std::unique_ptr<VectorBase> norms(const MatrixBase& a, double p, bool by_rows, const LinesOut& to);
    static double norm(const MatrixBase& a, double p);
    // The least and the largest of the lines' 1-norms.
    static std::pair<double, double> norm_range(const MatrixBase& a, bool by_rows);
};

}  // namespace pycauset
