#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Determinant.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/PromotionResolver.hpp"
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
    const auto [f, piv] = lu_factor_u(a);  // (planned there, before anything is written; U alone is read)
    out.pivots.resize(n);
    read_diagonal(*f, out.pivots.data());
    const int32_t* ip = cls::expect<DenseVector<int32_t>>(*piv).data(PYCAUSET_READ);
    for (uint64_t i = 0; i < n; ++i)
        if (ip[i] != static_cast<int32_t>(i)) out.odd_permutation = !out.odd_permutation;
    return out;
}

static std::complex<double> determinant_compute(const MatrixBase& matrix) {
    const LuPivots lu = pivots_of(matrix);
    // At the edges: an exact zero pivot gives 0 (even beside an inf, as NumPy), a nan pivot nan
    // (also beside a zero, where NumPy's sign * exp(log 0 + nan) gives 0: a nan input stays nan
    // here), an inf pivot the plain product (+-inf, or nan for inf * 0 parts).
    bool has_nan = false, has_zero = false, has_inf = false;
    for (const auto& p : lu.pivots) {
        has_nan = has_nan || std::isnan(p.real()) || std::isnan(p.imag());
        has_zero = has_zero || (p.real() == 0.0 && p.imag() == 0.0);
        has_inf = has_inf || std::isinf(p.real()) || std::isinf(p.imag());
    }
    if (has_zero && !has_nan) return {0.0, 0.0};
    std::complex<double> m = lu.odd_permutation ? -1.0 : 1.0;
    if (has_nan || has_inf) {
        for (const auto& p : lu.pivots) m *= p;
        return m;
    }
    // The product as m 2^e, m and each pivot scaled to [1/2, 1) in their larger part, so no
    // partial product overflows, underflows or passes through subnormals (1e-200 * 1e-120 is
    // 1e-320, a subnormal of 5 digits, and a product that ended finite kept them: det of
    // diag(1e-200, 1e-120, 1e200, 1e120) gave 0.99998887). One rounding at the end (ldexp).
    int64_t e = 0;
    auto exponent = [](const std::complex<double>& z) {
        int x = 0;
        std::frexp(std::max(std::abs(z.real()), std::abs(z.imag())), &x);
        return x;
    };
    for (const auto& p : lu.pivots) {
        const int ep = exponent(p);
        m *= std::complex<double>(std::ldexp(p.real(), -ep), std::ldexp(p.imag(), -ep));
        const int em = exponent(m);
        m = {std::ldexp(m.real(), -em), std::ldexp(m.imag(), -em)};
        e += static_cast<int64_t>(ep) + em;
    }
    const int ex = static_cast<int>(std::clamp<int64_t>(e, -4000, 4000));  // past either end: 0 or inf
    return {std::ldexp(m.real(), ex), std::ldexp(m.imag(), ex)};
}

// The determinant in its LAPACK dtype's range: a single-precision one (float16 / float32,
// complex64) is rounded to single precision, as NumPy's float32 det is inf past
// 3.4e38 and 0 below its smallest.
static std::complex<double> in_lapack_precision(const MatrixBase& matrix, std::complex<double> det) {
    const DataType dt = promotion::resolve_linalg(matrix.get_data_type());
    if (dt != DataType::FLOAT32 && dt != DataType::COMPLEX64) return det;
    return {static_cast<double>(static_cast<float>(det.real())), static_cast<double>(static_cast<float>(det.imag()))};
}

std::complex<double> determinant(const MatrixBase& matrix) {
    // Rounded outside the cache: a determinant derived from another view's (r^n d0) is rounded too.
    return in_lapack_precision(matrix, derived_algebra::scalar<std::complex<double>>(matrix, derived_algebra::Rule::Det, "det", "",
                                                                                    [&] { return determinant_compute(matrix); }));
}

static std::pair<std::complex<double>, double> slogdet_compute(const MatrixBase& matrix) {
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
