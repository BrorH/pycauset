#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Determinant.hpp"

#include <cmath>
#include <vector>

#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

// det / slogdet (NumPy's det, slogdet): the pivots of an LU factorisation. Structure rules:
//   identity:            s^n (one pivot value repeated), O(1) work
//   diagonal, triangular: the diagonal is the pivots (no factorisation), O(n) typed reads; a
//                        strict triangle (no stored diagonal) is singular
//   otherwise:           LU (LuFactor.hpp) in NumPy's LAPACK dtype (float16/float32 in single precision),
//                        after convert (the shared typed reader) for any other dtype, view or
//                        structure; the factor is lu_factor's (a derived value: det after solve,
//                        or solve after det, factors once).
// U's diagonal (the LU pivots) and the interchanges' parity: det and slogdet both come from
// these. Exactly singular: an exact 0 pivot.
struct LuPivots {
    std::vector<std::complex<double>> pivots;
    bool odd_permutation = false;
};

static LuPivots pivots_of(const MatrixBase& a) {
    const uint64_t n = a.rows();
    if (n != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    const Structure st = a.get_structure();
    LuPivots out;
    if (st == Structure::IDENTITY) {
        out.pivots.assign(n, view_value(1.0, a.get_scalar(), a.is_conjugated()));
        return out;
    }
    if (st == Structure::TRIANGULAR && !cls::stored_diagonal(a)) {
        out.pivots.assign(n, std::complex<double>(0.0, 0.0));
        return out;
    }
    if ((st == Structure::DIAGONAL || st == Structure::TRIANGULAR) && !a.is_subview()) {  // (a window need not be)
        out.pivots.resize(n);
        read_diagonal(a, out.pivots.data());
        return out;
    }
    const auto [f, piv] = lu_factor(a);  // (planned there, before anything is written)
    out.pivots.resize(n);
    read_diagonal(*f, out.pivots.data());
    const int32_t* ip = cls::expect<DenseVector<int32_t>>(*piv).data();
    for (uint64_t i = 0; i < n; ++i)
        if (ip[i] != static_cast<int32_t>(i)) out.odd_permutation = !out.odd_permutation;
    return out;
}

static std::complex<double> determinant_compute(const MatrixBase& matrix) {
    if (const auto d = block::determinant(matrix)) return *d;  // a block triangle: its diagonal blocks'
    const LuPivots lu = pivots_of(matrix);
    std::complex<double> det = lu.odd_permutation ? -1.0 : 1.0;
    for (const auto& p : lu.pivots) det *= p;
    if (std::isfinite(det.real()) && std::isfinite(det.imag()) && det != std::complex<double>(0.0, 0.0)) return det;
    // The running product left double range on the way (1e200 * 1e200 * 1e-200 * 1e-200 is
    // inf, then nan; a complex product with an infinite part is nan at once), or reached 0.
    // The answer may still be finite: sign * exp(sum of logs), as NumPy computes every
    // determinant. Where it is not, this gives +-inf or 0, never nan from the overflow.
    // An exact zero pivot makes the determinant 0 wherever it sits (inf * 0 is nan in the product,
    // but NumPy gives 0), unless some pivot is nan, which keeps the product's nan.
    bool has_zero = false;
    for (const auto& p : lu.pivots) {
        if (std::isnan(p.real()) || std::isnan(p.imag())) return det;
        if (p.real() == 0.0 && p.imag() == 0.0) has_zero = true;
    }
    if (has_zero) return {0.0, 0.0};
    std::complex<double> sign = lu.odd_permutation ? -1.0 : 1.0;
    double logabs = 0.0;
    for (const auto& p : lu.pivots) {
        const double a = std::abs(p);
        if (!std::isfinite(a)) return det;  // an inf pivot: the product stands
        sign *= p / a;
        logabs += std::log(a);
    }
    const double magnitude = std::exp(logabs);
    return {sign.real() == 0.0 ? 0.0 : sign.real() * magnitude, sign.imag() == 0.0 ? 0.0 : sign.imag() * magnitude};
}

// The determinant in its LAPACK dtype's range: a single-precision one (float16 / float32,
// complex_float16 / complex64) is rounded to single precision, as NumPy's float32 det is inf past
// 3.4e38 and 0 below its smallest.
static std::complex<double> in_lapack_precision(const MatrixBase& matrix, std::complex<double> det) {
    const DataType dt = lapack_dtype(matrix.get_data_type(), matrix.get_data_type());
    if (dt != DataType::FLOAT32 && dt != DataType::COMPLEX_FLOAT32) return det;
    return {static_cast<double>(static_cast<float>(det.real())), static_cast<double>(static_cast<float>(det.imag()))};
}

std::complex<double> determinant(const MatrixBase& matrix) {
    // Rounded outside the cache: a determinant derived from another view's (r^n d0) is rounded too.
    return in_lapack_precision(matrix, derived_algebra::scalar<std::complex<double>>(matrix, derived_algebra::Rule::Det, "det", "",
                                                                                    [&] { return determinant_compute(matrix); }));
}

static std::pair<std::complex<double>, double> slogdet_compute(const MatrixBase& matrix) {
    if (const auto d = block::slogdet(matrix)) return *d;
    // Sum of logs: no overflow where the determinant itself is beyond double range.
    const LuPivots lu = pivots_of(matrix);
    std::complex<double> sign = lu.odd_permutation ? -1.0 : 1.0;
    double logabs = 0.0;
    for (const auto& p : lu.pivots) {
        const double a = std::abs(p);
        if (a == 0.0) return {0.0, -INFINITY};
        // NumPy's rule: a real pivot flips the sign when negative (a NaN pivot does not: the
        // sign stays +-1 and the log is NaN); a complex one multiplies it by p / |p|.
        if (p.imag() == 0.0) {
            if (p.real() < 0.0) sign = -sign;
        } else {
            sign *= p / a;
        }
        logabs += std::log(a);
    }
    return {sign, logabs};
}

std::pair<std::complex<double>, double> slogdet(const MatrixBase& matrix) {
    return derived_algebra::scalar<std::pair<std::complex<double>, double>>(matrix, derived_algebra::Rule::Slogdet, "slogdet", "",
                                                                          [&] { return slogdet_compute(matrix); });
}

} // namespace pycauset
