// Comparisons for every dtype, structure and view (review F-128; protocol: Adding Operations):
// the entry. The kernels are in CompareKernels.hpp (its header comment has the design), compiled
// once per operator (for build time); each call goes to its operator's unit.
#include "pycauset/math/Compare.hpp"

#include <cmath>
#include <optional>

#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"

namespace pycauset {
namespace detail {
std::unique_ptr<MatrixBase> compare_eq(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_ne(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_lt(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_le(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_gt(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_ge(const MatrixBase& a, const MatrixBase& b, CompareOp op);
}  // namespace detail

static CompareOp mirrored(CompareOp op) {
    switch (op) {
        case CompareOp::Lt: return CompareOp::Gt;
        case CompareOp::Le: return CompareOp::Ge;
        case CompareOp::Gt: return CompareOp::Lt;
        case CompareOp::Ge: return CompareOp::Le;
        default: return op;
    }
}

// A cast view over causal bits (k * C, C + cI): its three logical values (a set bit's, a clear
// bit's, the diagonal's: the view rule applied) and its bits. Null otherwise.
struct CastCells { double one, zero, diag; const TriangularMatrix<bool>* bits; };
static std::optional<CastCells> cast_cells(const MatrixBase& m) {
    const std::complex<double> f = m.get_scalar();
    if (m.is_subview() || f.imag() != 0.0) return std::nullopt;
    auto from = [&](const auto* c) -> std::optional<CastCells> {
        if (!c || c->is_materialized()) return std::nullopt;
        auto value = [&](auto raw) { return view_value(raw, f, false).real(); };
        const double one = value(c->one()), zero = value(c->zero());
        const double diag = c->diag() ? value(*c->diag()) : 0.0;  // (strict triangles only: compared alike)
        return CastCells{one, zero, diag, &c->bits()};
    };
    if (auto r = from(dynamic_cast<const BitScaledMatrix<double>*>(&m))) return r;
    return from(dynamic_cast<const BitScaledMatrix<int32_t>*>(&m));
}

std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    // k op x is x mirror(op) k (exact for every kind, NaN and the complex order included): a 1 x 1
    // operand on the left is swapped to the right, so each unit compiles only its own operator.
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa && !sb) return compare(b, a, mirrored(op));
    // Normaliser rule: -x op -y is x mirror(op) y (negation is exact and reverses the order; a
    // NaN compares the same either way). Two negated real operands (an antisymmetric A^T is the
    // view -A, as is -X) compare their stored values, which the bulk kernels read without a
    // view: A.T < B.T int8 at n = 1024 went the general way, 5 ms, NumPy 0.11 (session 11).
    auto negated = [](const MatrixBase& m) {
        const DataType d = m.get_data_type();
        return m.get_scalar() == std::complex<double>(-1.0, 0.0) && !m.is_conjugated() && !is_complex_dtype(d) &&
               d != DataType::BIT;
    };
    // Normaliser rule: two cast views over causal bits with the same three values (finite, a set
    // bit's differing from a clear bit's), in one orientation: their values order as their bits
    // do (the same operator when a set bit's value is the larger, the mirrored one otherwise),
    // so the bit matrices themselves compare (the causal kernels). (2.5 C) < (2.5 D) went through
    // a packed float64 copy of each: 3-3.8 ms at n = 1024, NumPy 0.64 (session 11).
    if (const auto ca = cast_cells(a), cb = cast_cells(b); ca && cb && a.rows() == b.rows() && a.cols() == b.cols() &&
        a.is_transposed() == b.is_transposed() && ca->one == cb->one && ca->zero == cb->zero && ca->diag == cb->diag &&
        std::isfinite(ca->one) && std::isfinite(ca->zero) && std::isfinite(ca->diag) && ca->one != ca->zero &&
        ca->bits->has_diagonal() == cb->bits->has_diagonal() && !ca->bits->has_diagonal()) {
        const CompareOp bop = ca->one > ca->zero ? op : mirrored(op);
        if (a.is_transposed()) return compare(*ca->bits->transpose(), *cb->bits->transpose(), bop);
        return compare(*ca->bits, *cb->bits, bop);
    }
    if (negated(a) && negated(b)) {
        const auto pa = a.multiply_scalar(int64_t{-1});
        const auto pb = b.multiply_scalar(int64_t{-1});
        if (pa->get_scalar() == std::complex<double>(1.0, 0.0) && pb->get_scalar() == std::complex<double>(1.0, 0.0) &&
            pa->get_data_type() == a.get_data_type() && pb->get_data_type() == b.get_data_type())
            return compare(*pa, *pb, mirrored(op));
    }
    switch (op) {
        case CompareOp::Eq: return detail::compare_eq(a, b, op);
        case CompareOp::Ne: return detail::compare_ne(a, b, op);
        case CompareOp::Lt: return detail::compare_lt(a, b, op);
        case CompareOp::Le: return detail::compare_le(a, b, op);
        case CompareOp::Gt: return detail::compare_gt(a, b, op);
        default: return detail::compare_ge(a, b, op);
    }
}

}  // namespace pycauset
