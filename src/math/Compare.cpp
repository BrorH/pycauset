// Comparisons for every dtype, structure and view (protocol: Adding Operations): the entry.
//   result:     a bool matrix of the broadcast shape: dense bits, or an upper bit triangle or a
//               bool diagonal where the comparison is False on the operands' structural zeros
//   compute:    promotion::resolve_compare (the narrowest dtype holding both exactly; a 1 x 1
//               operand by its value)
//   kernel:     the zip family (ZipFamily.hpp, ZipCompare.cpp): causal bits and the views over
//               them compared a word at a time, everything else a span at a time into bits
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/Compare.hpp"

#include "ZipArithmetic.hpp"
#include "ZipEntry.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/core/MemoryMapper.hpp"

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
    std::optional<CastCells> r;  // through the typed cells: the view rule wraps integer cells
    cls::with_view<BitScaledMatrix>(m, [&](const auto& view) {
        const auto* c = &view;
        if (c->is_materialized()) return;
        auto value = [&](auto raw) { return view_value(raw, f, false).real(); };
        const double one = value(c->one()), zero = value(c->zero());
        const double diag = c->diag() ? value(*c->diag()) : 0.0;  // (strict triangles only: compared alike)
        r = CastCells{one, zero, diag, &c->bits()};
    });
    return r;
}

// The smallest dtype holding a 1 x 1 operand's value exactly (so int8 A >= 2 compares in int8,
// float32 X < 0.5 in float32, and float32 X < 0.1 in float64).
static DataType value_dtype(const MatrixBase& k) {
    const DataType d = k.get_data_type();
    const std::complex<double> z = k.get_element_as_complex(0, 0);
    auto single = [](double v) { return static_cast<double>(static_cast<float>(v)) == v || std::isnan(v); };
    if (is_complex_dtype(d)) return single(z.real()) && single(z.imag()) ? DataType::COMPLEX_FLOAT32 : d;
    if (is_real_float_dtype(d)) return single(z.real()) ? DataType::FLOAT32 : d;
    if (d == DataType::BIT || d == DataType::UINT64) return d;
    if (const auto r = int_range(k)) {
        if (r->lo >= -128 && r->hi <= 127) return DataType::INT8;
        if (r->lo >= -32768 && r->hi <= 32767) return DataType::INT16;
        if (r->lo >= std::numeric_limits<int32_t>::min() && r->hi <= std::numeric_limits<int32_t>::max()) return DataType::INT32;
    }
    return d;
}

// Two matrices (or a matrix and a 1 x 1 operand on the right), broadcast: the result's class,
// the compute dtype, the zip family.
static std::unique_ptr<MatrixBase> compare_pair(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    // False on two zeros (!=, <, >): the operands' zero patterns stay; == and != commute.
    const structure::BinaryAlgebra f{.zero = op == CompareOp::Ne || op == CompareOp::Lt || op == CompareOp::Gt,
                                     .swap = op == CompareOp::Eq || op == CompareOp::Ne ? 1 : 0};
    const auto rs = zip::result_class(f, a, b, DataType::BIT,
                                      [op](const MatrixBase& x, const MatrixBase& y) { return compare(x, y, op); });
    const bool sb = b.rows() == 1 && b.cols() == 1 && !(a.rows() == 1 && a.cols() == 1);

    // The compute dtype. A signed integer with uint64 values from 2^63 and negative ones of its
    // own: no compute dtype holds both, so the uint64 comparison (right where s >= 0) is
    // corrected where s < 0 (there s < u, s != u).
    const DataType da = a.get_data_type(), db = sb ? value_dtype(b) : b.get_data_type();
    DataType compute = promotion::resolve_compare(da, db);
    if (compute == DataType::UNKNOWN) {
        const bool a_unsigned = da == DataType::UINT64;
        const MatrixBase& s = a_unsigned ? b : a;
        const auto ru = int_range(a_unsigned ? a : b), rg = int_range(s);
        if (!ru || !rg) throw std::logic_error("compare: an integer operand without a value range");
        if (ru->hi <= std::numeric_limits<int64_t>::max()) {
            compute = DataType::INT64;
        } else if (rg->lo >= 0) {
            compute = DataType::UINT64;
        } else {
            const auto zero = ObjectFactory::create_matrix(1, 1, DataType::INT64, Structure::DENSE, std::string());
            // With s on the left: s < u, s <= u and s != u hold where s < 0; s > u, s >= u, s == u fail.
            const CompareOp sop = a_unsigned ? mirrored(op) : op;
            const bool holds = sop == CompareOp::Lt || sop == CompareOp::Le || sop == CompareOp::Ne;
            const auto as_u = zip::run("compare", a, b, DataType::BIT, {},
                                       [op](const MatrixBase& x, const MatrixBase& y, MatrixBase& out) {
                                           detail::zip_compare(op, x, y, out, DataType::UINT64);
                                       });
            const auto sign = compare(s, *zero, holds ? CompareOp::Lt : CompareOp::Ge);
            return bitwise(*as_u, *sign, holds ? BitwiseOp::Or : BitwiseOp::And);
        }
    }
    return zip::run("compare", a, b, DataType::BIT, rs,
                    [op, compute](const MatrixBase& x, const MatrixBase& y, MatrixBase& out) {
                        detail::zip_compare(op, x, y, out, compute);
                    });
}

std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if (auto g = block::tilewise({&a, &b}, [&](const auto& t) { return compare(*t[0], *t[1], op); })) return g;  // a grid: per leaf (BlockOps.hpp)
    // k op x is x mirror(op) k (exact for every kind, NaN and the complex order included): a 1 x 1
    // operand on the left is swapped to the right, so the scalar kernels have it on one side only.
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa && !sb) return compare(b, a, mirrored(op));
    (void)zip::broadcast_shape(a, b, "compare");
    // The orientation rule (ZipEntry.hpp), before the storage tier's conversion, which would
    // write a transposed operand out in its read order (uint8 M.T != 0 13.7 ms at n = 2000, M != 0 1.1).
    if (zip::runs_transposed(a, b, false)) return compare(*a.transpose(), *b.transpose(), op)->transpose();
    // -x op -y is x mirror(op) y (negation is exact and reverses the order; a
    // NaN compares the same either way). Two negated real operands (an antisymmetric A^T is the
    // view -A, as is -X) compare their stored values, which the bulk kernels read without a
    // view: A.T < B.T int8 at n = 1024 went the general way, 5 ms, NumPy 0.11.
    auto negated = [](const MatrixBase& m) {
        const DataType d = m.get_data_type();
        return m.get_scalar() == std::complex<double>(-1.0, 0.0) && !m.is_conjugated() && !is_complex_dtype(d) &&
               d != DataType::BIT;
    };
    // Two cast views over causal bits with the same three values (finite, a set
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
    return compare_pair(a, b, op);
}

}  // namespace pycauset
