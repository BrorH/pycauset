#pragma once
// Helpers shared by the units of LinearAlgebra.hpp's operations (Elementwise.cpp, VectorProducts.cpp,
// MatVec.cpp, LinearAlgebra.cpp): internal linkage in each unit (CLAUDE.md).

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/ExactSum.hpp"
#include <cstdio>
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "ZipArithmetic.hpp"
#include "Pattern.hpp"
#include <utility>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/math/Reductions.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // halves_to_floats
#include <stdexcept>
#include <bit>
#include <vector>
#include <map>
#include <unordered_map>
#include <functional>
#include <iostream>
#include <complex>
#include <limits>
#include <cstring>
#include <atomic>
#include <optional>
#include <cmath>
#include <algorithm>
#include <numeric>
#include "pycauset/core/Int128.hpp"

namespace pycauset {

namespace {
// float32 / float64 / complex64 / complex128: the dtypes whose products the lazy consumers
// reorder (tier A, LAZY.md §3). Integers keep the eager order unless exact (path counts).
inline bool lazy_float(DataType d) {
    return d == DataType::FLOAT32 || d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT32 ||
           d == DataType::COMPLEX_FLOAT64;
}

// ---- Lazy results (LAZY.md L3, "deferred storage"): products (LinearAlgebra.cpp) and sums
// (Elementwise.cpp). An operand is kept as a clone (shared storage, copy-on-write: later writes
// to it do not change the result).
inline std::shared_ptr<const MatrixBase> keep_operand(const MatrixBase& m) {
    auto c = m.clone();
    return std::shared_ptr<const MatrixBase>(static_cast<MatrixBase*>(c.release()));
}

// The nesting depth of m's recipe (0: not pending); deep trees are computed at once (LAZY.md §7).
inline int recipe_depth(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending()) return 0;
    const auto r = mp->recipe();
    return r ? r->depth : 0;
}

// The planned class (st, dt, m x n, a stored diagonal or not) over pending storage whose producer
// computes eager(recipe) once, on the first read of the storage: its logical values (a factor or
// conjugation the eager result carries is written out), checked against the plan, so a change of
// the eager rules cannot diverge silently. `what` names the operation in the errors.
template <typename R, typename Eager>
std::unique_ptr<MatrixBase> pending_result(std::shared_ptr<R> recipe, Structure st, DataType dt, uint64_t m, uint64_t n,
                                           bool has_diagonal, const char* what, Eager eager) {
    std::weak_ptr<const R> weak = recipe;  // the recipe owns the operands
    auto producer = [weak, st, dt, m, n, has_diagonal, what, eager]() -> std::shared_ptr<MemoryMapper> {
        const auto r = weak.lock();
        if (!r) throw std::logic_error(std::string(what) + ": the recipe is gone before the result was computed");
        auto res = eager(*r);
        if (res->get_scalar() != std::complex<double>(1.0, 0.0) || res->is_conjugated())
            res = convert(*res, res->get_data_type(), Keep::Structure);
        if (res->get_structure() != st || res->get_data_type() != dt || res->rows() != m || res->cols() != n ||
            res->is_transposed() || res->is_subview() || res->is_conjugated() ||
            res->get_scalar() != std::complex<double>(1.0, 0.0) ||
            (st == Structure::TRIANGULAR && cls::stored_diagonal(*res) != has_diagonal))
            throw std::logic_error(std::string(what) + ": the eager result is not the planned class (its rules changed?)");
        return res->shared_mapper();
    };
    MatrixOptions opts;
    opts.has_diagonal = has_diagonal;
    return adopt_matrix(st, dt, MemoryMapper::pending(std::move(producer), std::move(recipe)), m, n, opts);
}

inline bool is_identity(const MatrixBase& m) {
    return m.get_structure() == Structure::IDENTITY;
}

using pattern::StructuralRule;  // (Pattern.hpp)

// Whether m's view factor is inf or nan (a kernel that applies the factor after a sum is then
// not the product of the view's values).
inline bool factor_not_finite(const MatrixBase& m) {
    const std::complex<double> f = m.get_scalar();
    return !std::isfinite(f.real()) || !std::isfinite(f.imag());
}

// A product whose result is single precision (float32 with float64 is float32, Differences from
// NumPy) computes from single-precision operands on every route: a double operand rounded first,
// class kept, as the dense route does. The structured kernels read it in double: diag([1e-310, 1])
// @ B32 would be inf where the dense matrix of the same values gives nan, and a float64 1e39 would
// meet the structural zeros as 0 * inf. Null: nothing to round.
inline std::unique_ptr<MatrixBase> single_operand(const MatrixBase& m, DataType result) {
    const DataType d = m.get_data_type();
    if (result == DataType::FLOAT32 && d == DataType::FLOAT64) return convert(m, DataType::FLOAT32, Keep::Structure);
    if (result == DataType::COMPLEX_FLOAT32 && (d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT64))
        return convert(m, d == DataType::FLOAT64 ? DataType::FLOAT32 : DataType::COMPLEX_FLOAT32, Keep::Structure);
    return nullptr;
}

// Two exact integer factors (an integer identity's) whose product double does not hold exactly:
// past 2**53 it would be rounded into the composed factor ((k I) @ (k I) for k = 2**31 + 1 would
// read 4611686022722355200 for ...201, and element reads would raise "non-integer scale factor").
// The callers apply the two factors one after the other instead (scalar_op is exact for an
// integer factor and writes the result out when a factor passes 2**53).
inline bool int_factors_compose_inexact(std::complex<double> s, std::complex<double> t) {
    if (!scalar::is_exact_int_factor(s) || !scalar::is_exact_int_factor(t)) return false;
    const int128 p = static_cast<int128>(static_cast<int64_t>(s.real())) * static_cast<int128>(static_cast<int64_t>(t.real()));
    const int128 lim = int128{1} << 53;
    return p > lim || p < -lim;
}

// The value-bounds dtype of an integer product with inner dimension k: NumPy's r
// when k x the corner products fit it, the smallest wider integer dtype otherwise, past 64 bits
// int64 / uint64 (where the exact accumulation raises on an actual overflow). One rule for
// matmul and dot.
inline DataType product_int_dtype(const IntRange& ra, const IntRange& rb, uint64_t k, DataType r) {
    const IntRange sum = range_scale(range_mul(ra, rb), k);
    if (const auto dt = bounded_int_dtype(sum, r)) return *dt;
    return past64_signed(sum, r) ? DataType::INT64 : DataType::UINT64;
}

// uint64 with a signed integer: no integer dtype holds both ranges, so the dtype rule raises;
// the matrix product picks int64 or uint64 from the operands' value bounds (exact, raising past
// them; NumPy computes in float64). The vector routes take it (matvec and dot do not raise).
inline bool uint64_with_signed(DataType a, DataType b) {
    return (a == DataType::UINT64 && is_signed_int_dtype(b)) || (b == DataType::UINT64 && is_signed_int_dtype(a));
}

// Value bounds for integer outer and cross products: the result interval chooses the
// dtype (NumPy's when it holds it, else the smallest wider one; uint64 with a signed integer:
// int64 / uint64 by the values). `fast` when the operands can be converted to that dtype
// without wrapping and the result cannot overflow it (the fast kernels are then exact);
// otherwise the caller computes each element in 128 bits and raises past the dtype.
struct IntPlan {
    DataType dt;
    bool fast;
};

inline std::optional<IntPlan> int_plan(const VectorBase& a, const VectorBase& b, DataType numpy_r,
                                       IntRange (*interval)(IntRange, IntRange)) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool ia = is_int_dtype(da) || da == DataType::BIT, ib = is_int_dtype(db) || db == DataType::BIT;
    if (!ia || !ib || (da == DataType::BIT && db == DataType::BIT)) return std::nullopt;
    const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
    if (!mixed && !is_int_dtype(numpy_r)) return std::nullopt;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return std::nullopt;
    const IntRange r = interval(*ra, *rb);
    std::optional<DataType> dt;
    if (mixed) dt = bounded_int_dtype(r, DataType::INT64) ? DataType::INT64 : (r.lo >= 0 ? bounded_int_dtype(r, DataType::UINT64) : std::nullopt);
    else dt = bounded_int_dtype(r, numpy_r);
    if (!dt) return IntPlan{past64_signed(r, mixed ? DataType::UINT64 : numpy_r) ? DataType::INT64 : DataType::UINT64, false};
    auto holds = [&](const IntRange& x) { return bounded_int_dtype(x, *dt) == *dt; };
    return IntPlan{*dt, holds(*ra) && holds(*rb)};
}

// The int64 buffer of a vector's values (uint64 values mod 2^64) and whether they are uint64.
inline std::vector<int64_t> int_values(const VectorBase& v) {
    std::vector<int64_t> x(v.size());
    if (!x.empty()) read_rows(*as_row_matrix(v), 0, 1, x.data());
    return x;
}

inline int128 int_at(const std::vector<int64_t>& x, bool u, uint64_t i) {
    return u ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
}

inline void store_checked(MatrixBase& out, uint64_t idx, int128 v) {
    visit_dtype(out.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_int) {
            if (bounded_int_dtype(IntRange{v, v}, out.get_data_type()) != out.get_data_type())
                throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
            static_cast<DenseMatrix<T>&>(out).data()[idx] = static_cast<T>(v);
        }
    });
}

// A non-finite value of an operand outside its structural zeros (logical coordinates, value: W
// double for a real operand, std::complex<double> for a complex one, non-finite where either part
// is).
template <typename W>
struct NonfiniteEntryT {
    uint64_t i, j;
    W v;
};
using NonfiniteEntry = NonfiniteEntryT<double>;

// x's non-finite values outside its structural zeros, appended to `out`; false where the row
// reader cannot read x. A real float x, or a complex one when W is complex (the others hold
// none). float64: the kept stored magnitudes answer "none" without a scan after the first
// (stored_magnitudes); a diagonal or identity by its diagonal.
template <typename W>
bool nonfinite_entries(const MatrixBase& x, const StructuralRule& rule, std::vector<NonfiniteEntryT<W>>& out) {
    const DataType dt = x.get_data_type();
    if (!is_real_float_dtype(dt) && !(rules::Rules<W>::is_complex && is_complex_dtype(dt))) return true;
    // (Not when the factor takes a stored value out of range: 2 * [[1e308]] holds inf.)
    if (const auto mags = stored_magnitudes(x, true); mags && !mags->nonfinite && !view_leaves_range(x)) return true;
    const uint64_t rows = x.rows(), cols = x.cols();
    if (rows == 0 || cols == 0) return true;
    if (rule.kind == StructuralRule::OffDiagonal) {
        std::vector<W> d(std::min(rows, cols));
        read_diagonal(x, d.data());
        for (uint64_t i = 0; i < d.size(); ++i)
            if (!rules::Rules<W>::isfinite(d[i])) out.push_back({i, i, d[i]});
        return true;
    }
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 16) / cols);
    std::vector<W> buf(std::min(block, rows) * cols);
    for (uint64_t i0 = 0; i0 < rows; i0 += block) {
        const uint64_t i1 = std::min(rows, i0 + block);
        read_rows(x, i0, i1, buf.data());
        for (uint64_t i = i0; i < i1; ++i) {
            const W* p = buf.data() + (i - i0) * cols;
            for (uint64_t j = 0; j < cols; ++j)
                if (!rules::Rules<W>::isfinite(p[j]) && !rule.at(i, j)) out.push_back({i, j, p[j]});
        }
    }
    return true;
}

// Entry (i, j) of m set to z through its class's own element write, rounded to its dtype as
// NumPy casts a complex128 (rules::Rules<E>::from_complex: a real dtype takes the real part).
inline void set_value(MatrixBase& m, uint64_t i, uint64_t j, std::complex<double> z) {
    visit_matrix(m, [&](auto& typed) {
        using E = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (requires { typed.set(i, j, E{}); }) typed.set(i, j, rules::Rules<E>::from_complex(z));
        else throw std::logic_error("set_value: a class without element writes");
    });
}

template <typename T>
inline void add_nonfinite_terms(DenseVector<T>& d, const std::vector<double>& extra, const std::vector<char>& hit) {
    for (uint64_t i = 0; i < extra.size(); ++i)
        if (hit[i]) d.set(i, static_cast<T>(static_cast<double>(d.get(i)) + extra[i]));
}

// Two finite factors whose product leaves double's normal range (1e200 * 1e200, 1e-200 *
// 1e-200): carried through a product as one factor, s t (A B) would be inf / nan or 0 where the
// values (s A)(t B) are in range. Such operands are written out first.
inline bool composed_factor_leaves_range(std::complex<double> s, std::complex<double> t) {
    auto finite = [](std::complex<double> z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); };
    if (!finite(s) || !finite(t) || s == std::complex<double>(0.0, 0.0) || t == std::complex<double>(0.0, 0.0)) return false;
    if (s == std::complex<double>(1.0, 0.0) || t == std::complex<double>(1.0, 0.0)) return false;
    const std::complex<double> k = compose_factors(s, t);
    return !finite(k) || std::abs(k) < std::numeric_limits<double>::min();
}

// An identity's factor moved onto the other operand of its product ((s I) @ X = s X), in the
// product's result dtype r. An operand of a narrower float type is widened first: the factor
// applied in its own precision rounds where the product's does not ((3 I) @ x of float16
// 711.5 would give 2134, NumPy 2134.5). The scaled operand ends in r unless r is UNKNOWN (an
// int8 operand times 2.0 is float64, and a float16 identity's product with it is float16).
inline std::unique_ptr<MatrixBase> identity_scaled_operand(const MatrixBase& other, const ScalarArg& arg, DataType r) {
    const DataType d = other.get_data_type();
    std::unique_ptr<MatrixBase> out;
    if (rules::float_part_bits(d) > 0 && rules::float_part_bits(d) < rules::float_part_bits(r)) out = scalar_op(*convert(other, r, Keep::Structure), ScalarOpKind::Mul, arg);
    else out = scalar_op(other, ScalarOpKind::Mul, arg);
    // An integer the factor widened by its value bounds keeps its width: converted back to the
    // pair's dtype it would wrap (int8 [[100, 1]] @ (3 * identity((2, 3), int8)) would give 44).
    // Values that fit the pair's integer dtype go to it (A int32 @ identity uint32 is int64; a
    // bool operand of a uint64 identity is uint64). Whether they fit is the value bounds' answer,
    // not the dtype rule's: that pair can have no integer dtype (uint64 with int8, int64 with
    // uint64), and asking it would raise ValueError for 0/1 values.
    const DataType od = out->get_data_type();
    bool kept_wider = false;
    if (is_int_dtype(r) && is_int_dtype(od) && od != r) {
        const auto rg = int_range(*out);
        kept_wider = !rg || bounded_int_dtype(*rg, r) != r;
    }
    if (r != DataType::UNKNOWN && od != r && !kept_wider) out = convert(*out, r, Keep::Structure);
    return out;
}

// A scaled identity's factor as its elements read (a float16 / float32 / complex64 identity
// rounds it to its dtype): the unrounded factor would give 0.1 for
// (0.1 * identity((3, 2), float16)) @ ones where the export holds 0.0999755859375.
inline std::complex<double> identity_factor(const MatrixBase& id) {
    return id.rows() > 0 && id.cols() > 0 ? id.get_element_as_complex(0, 0)
                                          : view_value(1.0, id.get_scalar(), id.is_conjugated());
}

inline std::unique_ptr<VectorBase> rect_identity_product(const MatrixBase& m, const VectorBase& v, bool left) {
    if (m.get_structure() != Structure::IDENTITY || m.rows() == m.cols() ||
        (m.get_scalar() == std::complex<double>(1.0, 0.0) && !m.is_conjugated()))
        return nullptr;
    const std::complex<double> f = identity_factor(m);
    const DataType md = m.get_data_type(), vd = v.get_data_type();
    const bool int_factor = is_integer_or_bit(md) && scalar::is_exact_int_factor(f);
    const ScalarArg arg = int_factor ? ScalarArg::from_int64(static_cast<int64_t>(f.real()))
                          : f.imag() == 0.0 ? ScalarArg::from_double(f.real()) : ScalarArg::from_complex(f);
    // Integers: the plain identity's product (the value-bounds dtype, as the unscaled identity
    // gives), then the factor, exact and checked; each element is one term k x. Through the
    // dtype rule int16 k I with a uint64 vector would raise "no integer dtype holds both" though
    // the values fit.
    if (int_factor && (is_int_dtype(vd) || vd == DataType::BIT)) {
        auto plain = ObjectFactory::create_matrix(m.rows(), m.cols(), md, Structure::IDENTITY, "");
        const auto y = left ? vector_matrix_multiply(v, *plain) : matrix_vector_multiply(*plain, v);
        return as_vector(scalar_op(*as_row_matrix(*y), ScalarOpKind::Mul, arg), y->is_transposed());
    }
    const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    // The plain identity in the pair's result dtype (its values are exact there): in its own
    // dtype the product with the scaled vector would take that, float32 for int32 x and a float32
    // k I where NumPy gives float64.
    const DataType pd = (is_real_float_dtype(r) || is_complex_dtype(r)) ? r : md;
    auto plain = ObjectFactory::create_matrix(m.rows(), m.cols(), pd, Structure::IDENTITY, "");
    const auto sv = as_vector(identity_scaled_operand(*as_row_matrix(v), arg, r), v.is_transposed());
    return left ? vector_matrix_multiply(*sv, *plain) : matrix_vector_multiply(*plain, *sv);
}
}  // namespace

}  // namespace pycauset
