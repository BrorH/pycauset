// Comparisons for every dtype, structure and view (protocol: Adding Operations):
// the entry. The kernels are in CompareKernels.hpp (its header comment has the design), compiled
// once per kind of right-hand side (ComparePair.cpp, CompareScalar.cpp, CompareScalarInt.cpp).
#include "pycauset/math/Compare.hpp"

#include <cmath>
#include <limits>
#include <optional>

#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/ObjectFactory.hpp"

namespace pycauset {
namespace detail {
std::unique_ptr<MatrixBase> compare_pair(const MatrixBase& a, const MatrixBase& b, CompareOp op);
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
    return with_int_cells<BitScaledMatrix>(m, from);
}

std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    // k op x is x mirror(op) k (exact for every kind, NaN and the complex order included): a 1 x 1
    // operand on the left is swapped to the right, so the scalar kernels have it on one side only.
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa && !sb) return compare(b, a, mirrored(op));
    // Normaliser rule (before the storage tier's conversion, which would write the transposed
    // operand out in its read order: uint8 M.T != 0 13.7 ms at n = 2000, M != 0 1.1):
    // a transposed dense matrix against a broadcast row or column (any layout):
    // A^T op c = (A op c^T)^T, A read in its own order (A.T < col of int8 at n = 1500 read A down
    // its columns: 3.5 ms, NumPy 0.21). As the element-wise rule (LinearAlgebra.cpp transposed_pair).
    {
        auto line = [](const MatrixBase& m) {
            return m.get_structure() == Structure::DENSE && !m.is_subview() && (m.rows() == 1 || m.cols() == 1);
        };
        auto big_t = [](const MatrixBase& m) {
            return m.get_structure() == Structure::DENSE && m.is_transposed() && !m.is_subview() && m.rows() > 1 &&
                   m.cols() > 1 && m.get_data_type() != DataType::BIT;
        };
        if ((big_t(a) && line(b)) || (line(a) && big_t(b))) return compare(*a.transpose(), *b.transpose(), op)->transpose();
    }
    // A lower triangle (a transposed one) against a scalar: (U op k)^T, so the scalar rules keep
    // the triangle where 0 op k is False, as for U (U.T > 0 and C.T != 0 were dense; Matrix Guide,
    // Comparisons).
    if (a.get_structure() == Structure::TRIANGULAR && a.is_transposed() && !a.is_subview() && sb)
        return compare(*a.transpose(), b, op)->transpose();
    // The storage tier (review/features/TIERS.md): an operand of a storage-tier dtype compares in its
    // compute dtype (exact, structure kept), so the rules and kernels below see fast-tier operands.
    // uint64 from 2^63 (no compute dtype holds it) stays: the general kernel reads it as uint64.
    {
        auto widens = [](const MatrixBase& m) {
            const DataType d = m.get_data_type();
            if (!is_storage_tier(d)) return false;
            if (d != DataType::UINT64) return true;
            const auto r = int_range(m);
            return r && r->hi <= std::numeric_limits<int64_t>::max();
        };
        const bool wa = widens(a), wb = widens(b);
        if (wa || wb) {
            const auto xa = wa ? convert(a, compute_dtype(a.get_data_type()), Keep::Structure) : nullptr;
            const auto xb = wb ? convert(b, compute_dtype(b.get_data_type()), Keep::Structure) : nullptr;
            return compare(xa ? *xa : a, xb ? *xb : b, op);
        }
    }
    // Normaliser rule: -x op -y is x mirror(op) y (negation is exact and reverses the order; a
    // NaN compares the same either way). Two negated real operands (an antisymmetric A^T is the
    // view -A, as is -X) compare their stored values, which the bulk kernels read without a
    // view: A.T < B.T int8 at n = 1024 went the general way, 5 ms, NumPy 0.11.
    auto negated = [](const MatrixBase& m) {
        const DataType d = m.get_data_type();
        return m.get_scalar() == std::complex<double>(-1.0, 0.0) && !m.is_conjugated() && !is_complex_dtype(d) &&
               d != DataType::BIT;
    };
    // Normaliser rule: two cast views over causal bits with the same three values (finite, a set
    // bit's differing from a clear bit's), in one orientation: their values order as their bits
    // do (the same operator when a set bit's value is the larger, the mirrored one otherwise),
    // so the bit matrices themselves compare (the causal kernels). (2.5 C) < (2.5 D) went through
    // a packed float64 copy of each: 3-3.8 ms at n = 1024, NumPy 0.64.
    if (const auto ca = cast_cells(a), cb = cast_cells(b); ca && cb && a.rows() == b.rows() && a.cols() == b.cols() &&
        a.is_transposed() == b.is_transposed() && ca->one == cb->one && ca->zero == cb->zero && ca->diag == cb->diag &&
        std::isfinite(ca->one) && std::isfinite(ca->zero) && std::isfinite(ca->diag) && ca->one != ca->zero &&
        ca->bits->has_diagonal() == cb->bits->has_diagonal() && !ca->bits->has_diagonal()) {
        const CompareOp bop = ca->one > ca->zero ? op : mirrored(op);
        if (a.is_transposed()) return compare(*ca->bits->transpose(), *cb->bits->transpose(), bop);
        return compare(*ca->bits, *cb->bits, bop);
    }
    // A cast view over causal bits against a scalar (1 x 1, real): each cell is a set bit's value,
    // a clear bit's, the diagonal's or a structural 0 below it; when the last three compare alike
    // (strict triangles: no diagonal shift), the result is the bits, their complement, or one value:
    // the bits compared with 0 (C != 0, C == 0, C >= 0, C < 0) through the causal kernels. It was
    // a packed float64 copy first ((2.5 C) >= 1 at n = 1024 1.15 ms, NumPy 0.34).
    if (b.rows() == 1 && b.cols() == 1 && !(a.rows() == 1 && a.cols() == 1) && !is_complex_dtype(b.get_data_type())) {
        if (const auto ca = cast_cells(a); ca && !ca->bits->has_diagonal() && ca->diag == 0.0 &&
                                           std::isfinite(ca->one) && std::isfinite(ca->zero)) {
            const double k = b.get_element_as_double(0, 0);
            const bool exact = !is_integer_or_bit(b.get_data_type()) || std::abs(k) < 9007199254740992.0;  // 2^53
            auto test = [&](double x) {
                switch (op) {
                    case CompareOp::Eq: return x == k;
                    case CompareOp::Ne: return x != k;
                    case CompareOp::Lt: return x < k;
                    case CompareOp::Le: return x <= k;
                    case CompareOp::Gt: return x > k;
                    default: return x >= k;
                }
            };
            const bool t1 = test(ca->one), t0 = test(ca->zero), tz = test(0.0);
            if (exact && t0 == tz) {
                // The bits against 0: true where set (Ne), where clear (Eq), everywhere (Ge), nowhere (Lt).
                const CompareOp bop = t1 == t0 ? (t1 ? CompareOp::Ge : CompareOp::Lt) : (t1 ? CompareOp::Ne : CompareOp::Eq);
                const auto zero = ObjectFactory::create_matrix(1, 1, DataType::INT32, Structure::DENSE, std::string());
                if (a.is_transposed()) return compare(*ca->bits->transpose(), *zero, bop);
                return compare(*ca->bits, *zero, bop);
            }
        }
    }
    if (negated(a) && negated(b)) {
        const auto pa = a.multiply_scalar(int64_t{-1});
        const auto pb = b.multiply_scalar(int64_t{-1});
        if (pa->get_scalar() == std::complex<double>(1.0, 0.0) && pb->get_scalar() == std::complex<double>(1.0, 0.0) &&
            pa->get_data_type() == a.get_data_type() && pb->get_data_type() == b.get_data_type())
            return compare(*pa, *pb, mirrored(op));
    }
    return detail::compare_pair(a, b, op);
}

}  // namespace pycauset
