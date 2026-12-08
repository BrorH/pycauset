#pragma once

#include <limits>
#include <optional>
// Reductions with NumPy's result kinds.
//
//   integer / bit input -> exact integer (128-bit accumulation; view factors applied with
//                          NumPy's element wrap; std::overflow_error beyond 127 bits)
//   real float input    -> double
//   complex input       -> complex<double>
//
// Floating-point sums are deterministic: each row is summed in order, then the row sums are
// added in row order, independent of the thread count.

#include <complex>
#include <cstdint>
#include "pycauset/core/Int128.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;

struct ReductionValue {
    enum class Kind { Int, Real, Complex };
    Kind kind = Kind::Real;
    int128 i = 0;
    double r = 0.0;
    std::complex<double> c{0.0, 0.0};
};

ReductionValue sum(const MatrixBase& m);
// NumPy's a.sum(axis) of a float or complex matrix (axis 0: column sums, 1: row sums), in its
// dtype: additions only, in double / complex128, in an order fixed by the shape (any thread
// count, the same bits). nullptr for a real class the row reader does not read (a closure over
// bits: its product route counts bits).
std::unique_ptr<VectorBase> sum_axis_float(const MatrixBase& m, int axis);
// The column sums (axis 0) of a plain dense matrix of 8- to 32-bit integers: int64 (signed) or
// uint64 (unsigned) as NumPy's, exact (no sum of fewer than 2^31 rows passes 64 bits). nullptr
// for any other matrix (the product route reads it).
std::unique_ptr<VectorBase> sum_axis0_small_int(const MatrixBase& m);
// The Frobenius norm of an unmaterialized closure C +- C^T from its value counts (nullopt otherwise).
std::optional<double> closure_frobenius_norm(const MatrixBase& m);
ReductionValue trace(const MatrixBase& m);  // sum of the main diagonal, same result kinds
ReductionValue sum(const VectorBase& v);

// The smallest and largest logical value (NumPy's min / max; the value bounds).
// Int: exact (uint64 included); Real: nan if any element is nan, as NumPy; Complex: NumPy's
// lexicographic order (real part, then imaginary part), nan if any part is nan; bool: Int 0 / 1.
// Raises std::invalid_argument for an empty operand (NumPy's ValueError). Cached.
struct Extremes {
    ReductionValue lo, hi;
};
Extremes extremes(const MatrixBase& m);
Extremes extremes(const VectorBase& v);
// Keep known extremes with m (a writer that knows them: a conversion keeps its source's values).
void record_extremes(const MatrixBase& m, const Extremes& e);
// m's extremes if they are kept (no scan).
std::optional<Extremes> kept_extremes(const MatrixBase& m);

// The magnitudes of m's stored values, without its view (VERIFY 186: whether a factor takes them
// past the double range): the smallest non-zero and the largest |real| or |imaginary| part, and
// whether any is not finite. For float64 and complex128 storage (a bit view: its cells' values);
// nullopt for the rest and for windows. Kept with the storage (one scan a version); with `scan`
// false only a kept answer is returned.
struct StoredMagnitudes {
    double lo = std::numeric_limits<double>::infinity();  // smallest non-zero part (inf: none)
    double hi = 0.0;
    bool nonfinite = false;
};
std::optional<StoredMagnitudes> stored_magnitudes(const MatrixBase& m, bool scan);

// Whether m's view factor (not 1 or -1) takes a stored value out of double's normal range
// (past DBL_MAX / 2, below DBL_MIN, or a factor 0 or with a zero part against a stored inf /
// nan): then a kernel applying the factor once to a sum or product (a BLAS alpha) is not
// NumPy's value from the view's values (1e10 * [[-1e300], [1e300]] summed by column: 0 where the
// values -inf + inf give nan; (0 * M) @ (0 * M) nan for M of 1e300: VERIFY 195). Such an operand
// is written out first. From stored_magnitudes (a scan a version); false where it has no answer.
bool view_leaves_range(const MatrixBase& m);

}  // namespace pycauset
