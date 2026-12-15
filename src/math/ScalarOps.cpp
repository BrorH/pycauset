// Matrix ⊕ scalar operations with NumPy result-dtype semantics. See ScalarOps.hpp.
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "ScalarOpsDetail.hpp"
#include "MapFamily.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/Reductions.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // halves_to_floats / floats_to_halves

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include <cstring>
#include <utility>
#include "pycauset/core/Int128.hpp"

namespace pycauset {

// ----------------------------------------------------------------- ScalarArg
ScalarArg ScalarArg::from_int64(int64_t v) {
    ScalarArg s;
    s.kind = Kind::Int;
    s.i = v;
    s.negative = v < 0;
    s.u = v < 0 ? 0 : static_cast<uint64_t>(v);
    return s;
}
ScalarArg ScalarArg::from_uint64(uint64_t v) {
    ScalarArg s;
    s.kind = Kind::Int;
    s.u = v;
    s.negative = false;
    s.i = v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ? static_cast<int64_t>(v) : 0;
    return s;
}
ScalarArg ScalarArg::from_double(double v) {
    ScalarArg s;
    s.kind = Kind::Float;
    s.f = v;
    return s;
}
ScalarArg ScalarArg::from_complex(std::complex<double> v) {
    ScalarArg s;
    s.kind = Kind::Complex;
    s.c = v;
    return s;
}
std::complex<double> ScalarArg::as_complex() const {
    switch (kind) {
        case Kind::Int:
            return {negative ? static_cast<double>(i) : static_cast<double>(u), 0.0};
        case Kind::Float:
            return {f, 0.0};
        case Kind::Complex:
            return c;
    }
    return {0.0, 0.0};
}

// ----------------------------------------------------------------- the kernel
namespace detail {

namespace {

// a op s in the compute type K, the operator fixed at compile time: the map family's functor
// (MapFamily.hpp). It runs for K only (the compute type run_exact picks).
template <ScalarOpKind O, typename K>
struct ScalarFn {
    K s;
    template <typename C>
    static constexpr bool accepts =
        std::is_same_v<C, K> && !(std::is_integral_v<K> && (O == ScalarOpKind::TrueDiv || O == ScalarOpKind::RTrueDiv));
    PYCAUSET_SCALAR_INLINE K operator()(K x) const { return apply<K>(O, x, s); }
};

// A real value times a complex scalar: NumPy's product of (x + 0j) and s with its two zero
// products hoisted (the same bits as scalar::multiply, nan and signed zeros included), read and
// computed in the real type K: no complex multiply per element, no complex operand buffer.
template <typename K>
struct RealTimesComplex {
    std::complex<K> s;
    K c0 = K(0) * s.imag(), c1 = K(0) * s.real();
    template <typename C>
    static constexpr bool accepts = std::is_same_v<C, K>;
    PYCAUSET_SCALAR_INLINE std::complex<K> operator()(K x) const {
        return std::complex<K>(x * s.real() - c0, x * s.imag() + c1);
    }
};

}  // namespace

std::unique_ptr<MatrixBase> run_exact(const MatrixBase& a, DataType out, ScalarOpKind op, const ScalarArg& s,
                                      bool keep_structure) {
    if (out == DataType::BIT) throw std::invalid_argument("scalar operation: unsupported result dtype bool");
    // The algebra of x -> x op s (Pattern.hpp): a product keeps structural zeros (a structural
    // zero times anything is 0); x * s, x / s and s / x are odd; a finite real s commutes with
    // conjugation.
    const std::complex<double> c = s.as_complex();
    pattern::Algebra alg;
    alg.zero = keeps_structural_zeros(op, s);
    alg.parity = op == ScalarOpKind::Mul || op == ScalarOpKind::TrueDiv || op == ScalarOpKind::RTrueDiv || preserves_zero(op, s)
                     ? 1 : 0;
    alg.conj = c.imag() == 0.0 && std::isfinite(c.real());
    // A conversion (multiply by the integer 1) of a transposed dense operand is stored in its
    // logical orientation (its callers hand it to LAPACK as stored), as every dense result is.
    const bool conversion = op == ScalarOpKind::Mul && s.kind == ScalarArg::Kind::Int && !s.negative && s.u == 1;
    // A real half result with a scalar that is a half value: every operand is one (the operand's
    // dtype promotes to float16, so its values are), the Arithmetic case.
    const bool half_scalar = out == DataType::FLOAT16 && c.imag() == 0.0 &&
                             (std::isnan(c.real()) || static_cast<double>(static_cast<float>(float16_t(c.real()))) == c.real());
    const DataType compute = promotion::compute_dtype_for(
        out, a.get_data_type(),
        conversion ? promotion::Compute::Convert : half_scalar ? promotion::Compute::Arithmetic : promotion::Compute::Mixed);
    const bool dense = !keep_structure || (conversion && a.get_structure() == Structure::DENSE);
    std::unique_ptr<MatrixBase> r;
    if (op == ScalarOpKind::Mul && !is_complex_dtype(a.get_data_type()) && is_complex_dtype(out) &&
        c != std::complex<double>(1.0, 0.0)) {
        auto go = [&](DataType k, const auto& f) {
            return dense ? map::dense(a, k, out, f, "scalar.map") : map::unary(a, alg, k, out, f, "scalar.map");
        };
        if (compute == DataType::COMPLEX_FLOAT32) return go(DataType::FLOAT32, RealTimesComplex<float>{scalar_as<std::complex<float>>(s)});
        return go(DataType::FLOAT64, RealTimesComplex<double>{scalar_as<std::complex<double>>(s)});
    }
    if (conversion) {
        // Read straight into the result's type where the reader has it (the narrow unsigned ones
        // too): one cast a value. Half precision: computed in single / double, then narrowed.
        const map::Identity f;
        const DataType k = out == DataType::FLOAT16 || out == DataType::COMPLEX_FLOAT16 ? compute : out;
        return dense ? map::dense(a, k, out, f, "convert.map") : map::unary(a, alg, k, out, f, "convert.map");
    }
    visit_dtype(compute, [&](auto kt) {
        using K = typename decltype(kt)::type;
        if constexpr (values::is_compute_v<K>) {
            auto with = [&](auto oc) {
                const ScalarFn<decltype(oc)::value, K> f{scalar_as<K>(s)};
                r = dense ? map::dense(a, compute, out, f, "scalar.map") : map::unary(a, alg, compute, out, f, "scalar.map");
            };
            switch (op) {
                case ScalarOpKind::Add: with(std::integral_constant<ScalarOpKind, ScalarOpKind::Add>{}); break;
                case ScalarOpKind::Sub: with(std::integral_constant<ScalarOpKind, ScalarOpKind::Sub>{}); break;
                case ScalarOpKind::RSub: with(std::integral_constant<ScalarOpKind, ScalarOpKind::RSub>{}); break;
                case ScalarOpKind::Mul: with(std::integral_constant<ScalarOpKind, ScalarOpKind::Mul>{}); break;
                case ScalarOpKind::TrueDiv: with(std::integral_constant<ScalarOpKind, ScalarOpKind::TrueDiv>{}); break;
                case ScalarOpKind::RTrueDiv: with(std::integral_constant<ScalarOpKind, ScalarOpKind::RTrueDiv>{}); break;
            }
        }
    });
    if (!r) throw std::invalid_argument("scalar operation: unsupported result dtype " + std::string(dtype_name(out)));
    return r;
}

}  // namespace detail
using detail::run_exact;
using detail::apply;
using detail::convert_in;
using detail::keeps_structural_zeros;
using detail::preserves_zero;
using detail::scalar_as;

bool view_rounds_values(const MatrixBase& a) {
    const DataType d = a.get_data_type();
    if (d != DataType::FLOAT16 && d != DataType::FLOAT32 && d != DataType::COMPLEX_FLOAT16 && d != DataType::COMPLEX_FLOAT32)
        return false;
    const std::complex<double> s = a.get_scalar();
    return s != std::complex<double>(1.0, 0.0) && s != std::complex<double>(-1.0, 0.0) && std::isfinite(s.real()) &&
           std::isfinite(s.imag());
}

// Shared-storage view of an integer matrix scaled by k (nullptr when not representable).
std::unique_ptr<MatrixBase> int_scale_view(const MatrixBase& a, int64_t k) {
    const Structure st = a.get_structure();
    // An identity has no storage: k * I is its factor view with lazy evaluation on or off, as for
    // the float identities (multiply_scalar); an integer identity came out dense.
    if (!lazy_enabled().load() && st != Structure::IDENTITY) return nullptr;
    // (Integer storage only: a conjugation flag on it changes no value.)
    if (st != Structure::DENSE && st != Structure::TRIANGULAR && st != Structure::SYMMETRIC &&
        st != Structure::ANTISYMMETRIC && st != Structure::DIAGONAL && st != Structure::IDENTITY) return nullptr;
    int64_t f = 0;
    if (!scalar::fold_int_factors(a.get_scalar(), k, f)) return nullptr;
    auto c = a.clone();
    std::unique_ptr<MatrixBase> view(static_cast<MatrixBase*>(c.release()));
    view->set_scalar(static_cast<double>(f));
    view->set_view_origin(PersistentObject::next_view_origin());  // a new result when eager
    return view;
}

// A real scalar times or divided by a lazy closure C +- C^T, float64 result: a float64 closure
// over the same bits. The eager result is the packed closure
// (stored values: one where C's bit is set, zero elsewhere) under the same operation, so the
// new closure's two cell values are that operation applied to the two eager values, through
// the one scalar-arithmetic function (`apply`): signed zeros, inf and nan are the eager ones.
// A float64 closure under * keeps its cells and composes the view factor, as the float
// classes do (scalar_op's float path, multiply_scalar), and under a / that is not a view the
// cells are divided. nullptr: compute the eager way.
static std::unique_ptr<MatrixBase> closure_scalar_view_complex(const BitClosureMatrix& cl, ScalarOpKind op,
                                                               const ScalarArg& s);

static std::unique_ptr<MatrixBase> closure_scalar_view(const BitClosureMatrix& cl, ScalarOpKind op, const ScalarArg& s,
                                                       DataType out) {
    if (lazy_enabled().load() && out == DataType::COMPLEX_FLOAT64) return closure_scalar_view_complex(cl, op, s);
    if (!lazy_enabled().load() || out != DataType::FLOAT64 || s.kind == ScalarArg::Kind::Complex) return nullptr;
    if (op != ScalarOpKind::Mul && op != ScalarOpKind::TrueDiv) return nullptr;
    // C - C^T times inf or / 0 has nan on the diagonal (0 * inf): not antisymmetric, the eager
    // result is dense (run's structure rule).
    if (cl.sign() < 0 && !preserves_zero(op, s)) return nullptr;
    const double k = s.as_complex().real();
    double one = 0.0, zero = 0.0;
    // The eager cell values: an integer closure's logical values (in its cell type), converted,
    // then the op. (The type from the parameter, not an enclosing alias: CLAUDE.md's MSVC rule.)
    const auto int_cells = with_int_cells<BitClosure>(cl, [&](const auto* c) -> std::optional<std::pair<double, double>> {
        if (!c || c->get_scalar().imag() != 0.0) return std::nullopt;
        auto w = [&](auto x) { return static_cast<decltype(x)>(view_value(x, c->get_scalar(), false).real()); };
        return std::pair<double, double>{apply<double>(op, convert_in<double>(w(c->one())), k),
                                         apply<double>(op, convert_in<double>(w(c->zero())), k)};
    });
    if (int_cells) {
        one = int_cells->first;
        zero = int_cells->second;
    } else if (cl.get_data_type() == DataType::INT8 || cl.get_data_type() == DataType::INT16 ||
               cl.get_data_type() == DataType::INT32) {
        return nullptr;  // an integer closure with a complex factor
    } else if (const auto* d = dynamic_cast<const BitClosure<double>*>(&cl)) {
        if (op == ScalarOpKind::Mul) return nullptr;  // the float path: an O(1) factor view
        // A / k as the factor 1/k only when exact (scalar_op's float path); otherwise per element.
        int e = 0;
        if ((std::frexp(k, &e) == 0.5 || std::frexp(k, &e) == -0.5) && std::isfinite(1.0 / k)) return nullptr;
        const double f = d->get_scalar().real();
        if (d->get_scalar().imag() != 0.0) return nullptr;
        auto logical = [&](double v) { return f == 1.0 ? v : v * f; };  // TypedReader's float read
        one = apply<double>(op, logical(d->one()), k);
        zero = apply<double>(op, logical(d->zero()), k);
    } else {
        return nullptr;
    }
    return std::make_unique<BitClosure<double>>(cl.rows(), cl.shared_mapper(), cl.sign(), one, zero);
}

// A complex128 result of k * (C +- C^T) or (C +- C^T) / k, from an int32 or float64 closure (a
// complex k: the Pauli-Jordan operator i a (C - C^T)), or a complex128 closure divided (its * is
// the O(1) factor view, multiply_scalar): a complex128 closure over the same bits.
// Its two cell values are the eager packed result's: the closure's logical
// values converted, then the operation through the one scalar `apply`, as run_for_result does it.
// The eager result was 16 bytes per stored element (n = 2,000: 32 MB, the bits 0.26 MB).
static std::unique_ptr<MatrixBase> closure_scalar_view_complex(const BitClosureMatrix& cl, ScalarOpKind op,
                                                               const ScalarArg& s) {
    using Z = std::complex<double>;
    if (op != ScalarOpKind::Mul && op != ScalarOpKind::TrueDiv) return nullptr;
    if (cl.sign() < 0 && !preserves_zero(op, s)) return nullptr;  // nan on the diagonal: dense
    const Z k = scalar_as<Z>(s);
    Z one, zero;
    const auto int_cells = with_int_cells<BitClosure>(cl, [&](const auto* c) -> std::optional<std::pair<Z, Z>> {
        if (!c || c->get_scalar().imag() != 0.0) return std::nullopt;
        auto w = [&](auto x) { return static_cast<decltype(x)>(view_value(x, c->get_scalar(), false).real()); };
        return std::pair<Z, Z>{apply<Z>(op, convert_in<Z>(w(c->one())), k), apply<Z>(op, convert_in<Z>(w(c->zero())), k)};
    });
    const bool int_closure = cl.get_data_type() == DataType::INT8 || cl.get_data_type() == DataType::INT16 ||
                             cl.get_data_type() == DataType::INT32;
    if (int_cells) {
        one = int_cells->first;
        zero = int_cells->second;
    } else if (int_closure) {
        return nullptr;  // an integer closure with a complex factor
    } else if (const auto* d = dynamic_cast<const BitClosure<double>*>(&cl)) {
        if (d->get_scalar().imag() != 0.0) return nullptr;
        const double f = d->get_scalar().real();
        auto logical = [&](double v) { return f == 1.0 ? v : v * f; };  // TypedReader's float read
        one = apply<Z>(op, convert_in<Z>(logical(d->one())), k);
        zero = apply<Z>(op, convert_in<Z>(logical(d->zero())), k);
    } else if (const auto* z = dynamic_cast<const BitClosure<Z>*>(&cl)) {
        if (op == ScalarOpKind::Mul) return nullptr;  // the O(1) factor view
        auto logical = [&](Z v) { return view_value(v, z->get_scalar(), z->is_conjugated()); };
        one = apply<Z>(op, logical(z->one()), k);
        zero = apply<Z>(op, logical(z->zero()), k);
    } else {
        return nullptr;
    }
    return std::make_unique<BitClosure<Z>>(cl.rows(), cl.shared_mapper(), cl.sign(), one, zero);
}

// k * C and C / k for a bit triangular C (a causal matrix), int32 or float64 result: a cast view
// over C's bits, and a real scalar times or divided by such a
// view. As closure_scalar_view: the two cell values are the eager packed result's, the
// operation applied with `apply` to the eager stored values (C * inf: inf and False * inf = nan,
// the empty part the structural 0). Only operations that keep the structural zeros (the eager
// result is triangular only then). nullptr: compute the eager way.
static std::unique_ptr<MatrixBase> bit_scale_view(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, DataType out) {
    const bool int_out = out == DataType::INT8 || out == DataType::INT16 || out == DataType::INT32;
    if (!lazy_enabled().load() || (!int_out && out != DataType::FLOAT64)) return nullptr;
    if ((op != ScalarOpKind::Mul && op != ScalarOpKind::TrueDiv) || !keeps_structural_zeros(op, s) || a.is_subview()) return nullptr;
    const uint64_t n = a.rows();
    auto make = [&](auto one, auto zero, const std::shared_ptr<MemoryMapper>& mapper, bool bits_diag,
                    std::optional<decltype(one)> shift = std::nullopt) -> std::unique_ptr<MatrixBase> {
        using T = decltype(one);
        auto v = std::make_unique<BitScaledMatrix<T>>(n, mapper, bits_diag, one, zero, shift);
        v->set_transposed(a.is_transposed());
        return v;
    };
    if (const auto* c = dynamic_cast<const TriangularMatrix<bool>*>(&a)) {
        if (a.get_scalar() != std::complex<double>(1.0, 0.0) || a.rows() != a.cols()) return nullptr;
        // Integer cells of the value-bounds dtype (int8 for 2 * C, int16 for 300 * C).
        auto int_view = [&](auto tag) {
            using T = decltype(tag);
            const T sv = scalar_as<T>(s);
            return make(apply<T>(op, convert_in<T>(true), sv), apply<T>(op, convert_in<T>(false), sv), c->shared_mapper(),
                        c->has_diagonal());
        };
        if (out == DataType::INT8) return int_view(int8_t{});
        if (out == DataType::INT16) return int_view(int16_t{});
        if (out == DataType::INT32) return int_view(int32_t{});
        const double sv = scalar_as<double>(s);
        return make(apply<double>(op, convert_in<double>(true), sv), apply<double>(op, convert_in<double>(false), sv),
                    c->shared_mapper(), c->has_diagonal());
    }
    if (out != DataType::FLOAT64 || s.kind == ScalarArg::Kind::Complex || a.get_scalar().imag() != 0.0) return nullptr;
    const double k = scalar_as<double>(s);
    // The eager stored values: an integer view's logical ones (an exact integer factor, wrapped in
    // its cell type as the view rule wraps).
    if (auto r = with_int_cells<BitScaledMatrix>(a, [&](const auto* v) -> std::unique_ptr<MatrixBase> {
            if (!v) return nullptr;
            const int64_t f = scalar::is_exact_int_factor(a.get_scalar()) ? static_cast<int64_t>(a.get_scalar().real()) : 1;
            auto logical = [&](auto x) { return convert_in<double>(f == 1 ? x : scalar::wrap_scale(x, f)); };
            std::optional<double> shift;
            if (v->diag()) shift = apply<double>(op, logical(*v->diag()), k);
            return make(apply<double>(op, logical(v->one()), k), apply<double>(op, logical(v->zero()), k),
                        a.shared_mapper(), v->bits().has_diagonal(), shift);
        }))
        return r;
    if (const auto* v = dynamic_cast<const BitScaledMatrix<double>*>(&a)) {
        if (op == ScalarOpKind::Mul) return nullptr;  // the float path: an O(1) factor view
        int e = 0;
        if ((std::frexp(k, &e) == 0.5 || std::frexp(k, &e) == -0.5) && std::isfinite(1.0 / k)) return nullptr;
        const double f = a.get_scalar().real();
        auto logical = [&](double x) { return f == 1.0 ? x : x * f; };  // TypedReader's float read
        std::optional<double> shift;
        if (v->diag()) shift = apply<double>(op, logical(*v->diag()), k);
        return make(apply<double>(op, logical(v->one()), k), apply<double>(op, logical(v->zero()), k),
                    a.shared_mapper(), v->bits().has_diagonal(), shift);
    }
    return nullptr;
}

// ------------------------------------------------------------- value bounds
namespace {

// k as a scalar argument (|k| < 2^64).
ScalarArg int_arg(int128 k) {
    return k < 0 ? ScalarArg::from_int64(static_cast<int64_t>(k)) : ScalarArg::from_uint64(static_cast<uint64_t>(k));
}

// k * A (and -A) of a structured square A whose result fits the 64-bit type t (k or A past int64): A's
// class of dtype t, not a dense n x n result (identity(n, int8) * 2**63 wrote n^2 uint64 values:
// 550 MB and 325 ms at n = 6000, where * 2**62 is a DiagonalMatrix). An identity becomes a
// diagonal (its factor is a float64, which does not hold such values); a bit, storage-tier or
// scaled operand is converted to t first (its values fit t). Null: not this case.
std::unique_ptr<MatrixBase> structured_mul64(const MatrixBase& a, ScalarOpKind op, int128 k, DataType t,
                                             const IntRange& ra) {
    const Structure st = a.get_structure();
    if (st == Structure::DENSE || a.is_subview() || a.rows() != a.cols() || a.rows() == 0 || a.is_conjugated())
        return nullptr;
    const uint64_t n = a.rows();
    if (st == Structure::IDENTITY) {
        const int128 v = n == 1 || ra.lo != 0 ? ra.lo : ra.hi;  // the diagonal value (range [min(0, v), max(0, v)])
        const uint64_t vv = static_cast<uint64_t>(v);
        const uint64_t prod = op == ScalarOpKind::Mul ? vv * static_cast<uint64_t>(k) : 0 - vv;  // exact mod 2^64: it fits t
        std::unique_ptr<MatrixBase> out;
        if (t == DataType::INT64) {
            auto d = std::make_unique<DiagonalMatrix<int64_t>>(n, std::string());
            std::fill(d->data(), d->data() + n, static_cast<int64_t>(prod));
            out = std::move(d);
        } else {
            auto d = std::make_unique<DiagonalMatrix<uint64_t>>(n, std::string());
            std::fill(d->data(), d->data() + n, prod);
            out = std::move(d);
        }
        debug_trace::set_last("scalar.structured_mul64");
        return out;
    }
    if (st != Structure::TRIANGULAR && st != Structure::SYMMETRIC && st != Structure::ANTISYMMETRIC &&
        st != Structure::DIAGONAL)
        return nullptr;
    // (Exact modulo 2^64: the result fits t.)
    return run_exact(a, t, op, int_arg(k));
}

std::unique_ptr<MatrixBase> checked_int64_scalar(const MatrixBase& a, ScalarOpKind op, int128 k, bool to_signed,
                                                 const IntRange& range) {
    if (op == ScalarOpKind::Mul || (op == ScalarOpKind::RSub && k == 0)) {  // the ops that keep zeros
        const int128 lo64 = to_signed ? std::numeric_limits<int64_t>::min() : 0;
        const int128 hi64 = to_signed ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                      : static_cast<int128>(std::numeric_limits<uint64_t>::max());
        const auto ra = int_range(a);
        if (ra && range.lo >= lo64 && range.hi <= hi64)
            if (auto r = structured_mul64(a, op, k, to_signed ? DataType::INT64 : DataType::UINT64, *ra)) return r;
    }
    const uint64_t rows = a.rows(), cols = a.cols();
    {
        // `range` comes from the operand's exact range and one scalar, so its ends are results:
        // past the target's range an element overflows. Raised before the dense copies below
        // (16 bytes an element: a uint64 diagonal times 2 at n = 8000 took 600 MB, then raised).
        const int128 lo = to_signed ? std::numeric_limits<int64_t>::min() : 0;
        const int128 hi = to_signed ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                    : static_cast<int128>(std::numeric_limits<uint64_t>::max());
        if (rows * cols > 0 && (range.lo < lo || range.hi > hi))
            throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    }
    const bool ua = a.get_data_type() == DataType::UINT64;
    std::vector<int64_t> x(rows * cols);
    std::unique_ptr<MatrixBase> h;
    if (!x.empty() && !read_rows(a, 0, rows, x.data())) { h = write_out(a); read_rows(*h, 0, rows, x.data()); }
    auto out = ObjectFactory::create_matrix(rows, cols, to_signed ? DataType::INT64 : DataType::UINT64, Structure::DENSE, "");
    const int128 lo = to_signed ? std::numeric_limits<int64_t>::min() : 0;
    const int128 hi = to_signed ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                  : static_cast<int128>(std::numeric_limits<uint64_t>::max());
    debug_trace::set_last("scalar.checked_int64");
    std::atomic<bool> overflow{false};
    if (range.lo >= lo && range.hi <= hi) {
        // int64 and uint64 storage take the same 64-bit pattern (signed / unsigned variants alias).
        uint64_t* dst = to_signed ? reinterpret_cast<uint64_t*>(static_cast<DenseMatrix<int64_t>&>(*out).data())
                                  : static_cast<DenseMatrix<uint64_t>&>(*out).data();
        const uint64_t kk = static_cast<uint64_t>(k);  // k mod 2^64
        ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
            const int64_t* __restrict xp = x.data();
            uint64_t* __restrict o = dst;
            auto loop = [&](auto f) { for (size_t q = k0; q < k1; ++q) o[q] = f(static_cast<uint64_t>(xp[q])); };
            switch (op) {
                case ScalarOpKind::Add: loop([kk](uint64_t v) { return v + kk; }); break;
                case ScalarOpKind::Sub: loop([kk](uint64_t v) { return v - kk; }); break;
                case ScalarOpKind::RSub: loop([kk](uint64_t v) { return kk - v; }); break;
                default: loop([kk](uint64_t v) { return v * kk; }); break;
            }
        });
        return out;
    }
    ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
        for (size_t q = k0; q < k1; ++q) {
            const int128 v = ua ? static_cast<int128>(static_cast<uint64_t>(x[q])) : static_cast<int128>(x[q]);
            int128 r = 0;
            switch (op) {
                case ScalarOpKind::Add: r = v + k; break;
                case ScalarOpKind::Sub: r = v - k; break;
                case ScalarOpKind::RSub: r = k - v; break;
                default: r = v * k; break;  // |v|, |k| < 2^64: exact
            }
            if (r < lo || r > hi) { overflow = true; return; }
            if (to_signed) static_cast<DenseMatrix<int64_t>&>(*out).data()[q] = static_cast<int64_t>(r);
            else static_cast<DenseMatrix<uint64_t>&>(*out).data()[q] = static_cast<uint64_t>(r);
        }
    });
    if (overflow) throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    return out;
}

// nullptr: NumPy's dtype holds every possible result (the paths below); otherwise the widened
// computation, or the checked 64-bit one.
std::unique_ptr<MatrixBase> bounded_scalar(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, DataType out) {
    if (op != ScalarOpKind::Add && op != ScalarOpKind::Sub && op != ScalarOpKind::RSub && op != ScalarOpKind::Mul)
        return nullptr;
    const auto rk = int_range(s);
    if (!rk) return nullptr;
    auto range_of = [&](const IntRange& x) {
        switch (op) {
            case ScalarOpKind::Add: return range_add(x, *rk);
            case ScalarOpKind::Sub: return range_sub(x, *rk);
            case ScalarOpKind::RSub: return range_sub(*rk, x);
            default: return range_mul(x, *rk);
        }
    };
    // A pending product whose bound already gives `out` is not read (its exact range would).
    if (const auto pb = pending_int_bound(a); pb && bounded_int_dtype(range_of(*pb), out) == out) return nullptr;
    const auto ra = int_range(a);
    if (!ra) return nullptr;
    const IntRange r = range_of(*ra);
    const auto dt = bounded_int_dtype(r, out);
    if (dt && *dt == out) return nullptr;
    // k * C of a causal C into a wider dtype (300 * C is int16): still a cast view over its bits.
    if (dt && a.get_data_type() == DataType::BIT)
        if (auto v = bit_scale_view(a, op, s, *dt)) return v;
    // An identity or a view over causal bits stays one in the wider dtype (widen).
    if (dt && (a.get_structure() == Structure::IDENTITY || dynamic_cast<const BitView*>(&a)))
        return scalar_op(*widen(a, *dt), op, s);
    // The result in the wider dtype, from the operand as it is (exact modulo 2^bits: it fits).
    if (dt) return run_exact(a, *dt, op, s);
    return checked_int64_scalar(a, op, rk->lo, past64_signed(r, out), r);
}

}  // namespace

// ------------------------------------------------------------- entry points
static std::unique_ptr<MatrixBase> scalar_op_compute(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s);

// Value bounds, recorded: A + k, A - k, k - A and A * k map every element by the
// same monotone function, so the result's extremes are that function of A's (exact; the values
// never wrap). Recorded when A's are kept, so the next integer operation needs no scan.
// A weak (Python) scalar against a float32 / float16 / complex64 / complex_float16 operand whose
// precision the result keeps: NumPy 2 first rounds it to that precision (NEP 50). The engine
// applies it in double (Lazy Evaluation: the last digit), except where the rounding leaves the
// range: a finite value past the dtype's largest is inf, a nonzero one below half its smallest
// is 0 (float32 [0, inf] * 1e-50 is NumPy's [0, nan]). Those
// scalars are NumPy's rounded value. Null: the scalar as it is.
static std::optional<ScalarArg> weak_scalar_rounded(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    if (s.strong) return std::nullopt;
    const DataType in = a.get_data_type();
    if (!is_real_float_dtype(in) && !is_complex_dtype(in)) return std::nullopt;
    const DataType out = promotion::resolve_scalar(op, in, s);
    const bool half = out == DataType::FLOAT16 || out == DataType::COMPLEX_FLOAT16;
    const bool single = out == DataType::FLOAT32 || out == DataType::COMPLEX_FLOAT32;
    if (!half && !single) return std::nullopt;
    // Half precision under any operation but `*` (a factor, applied in double): the scalar is
    // NumPy's float16 value. Applied in float32 it would not be
    // (float16 [0.1] - 0.1 would give -2.4e-05 for NumPy's 0).
    const bool to_half = half && op != ScalarOpKind::Mul;
    auto round_part = [&](double x) {
        if (!std::isfinite(x) || x == 0.0) return x;
        if (to_half) return static_cast<double>(static_cast<float>(float16_t(x)));
        const double big = half ? 65520.0 : static_cast<double>(std::numeric_limits<float>::max());
        if (half ? std::abs(x) >= big : !std::isfinite(static_cast<double>(static_cast<float>(x))))
            return std::copysign(std::numeric_limits<double>::infinity(), x);
        if (half ? std::abs(x) <= std::ldexp(1.0, -25) : static_cast<float>(x) == 0.0f) return std::copysign(0.0, x);
        // Below the normal range NumPy's rounded scalar keeps few digits (float32 1e-45 is
        // 1.4e-45): its value, not the double's (a vector times 1e-45 would be 30% off with the double's).
        if (half && std::abs(x) < std::ldexp(1.0, -14)) return static_cast<double>(static_cast<float>(float16_t(x)));
        if (!half && std::abs(x) < static_cast<double>(std::numeric_limits<float>::min()))
            return static_cast<double>(static_cast<float>(x));
        return x;
    };
    const std::complex<double> v = s.as_complex();
    const std::complex<double> r(round_part(v.real()), round_part(v.imag()));
    if (std::isnan(v.real()) || std::isnan(v.imag()) || r == v) return std::nullopt;
    return s.kind == ScalarArg::Kind::Complex ? ScalarArg::from_complex(r) : ScalarArg::from_double(r.real());
}

std::unique_ptr<MatrixBase> scalar_op(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    if (const auto w = weak_scalar_rounded(a, op, s)) return scalar_op(a, op, *w);
    // A bool diagonal or identity times a scalar (a product keeps the diagonal): its n values as a
    // 1 x n row, the product there, a diagonal again. The generic route wrote n x n bits and
    // packed them (D * True at n = 10^5: 12.5 s and 3.7 GB).
    if (a.get_data_type() == DataType::BIT && op == ScalarOpKind::Mul)
        if (const auto row = diagonal_row(a)) {
            auto r = scalar_op(*row, op, s);
            if (r && r->rows() == 1 && r->cols() == a.cols()) return diagonal_from_vector(*as_vector(std::move(r), false));
        }
    // A real rectangular identity with a non-finite factor: its values first (convert writes the
    // factor on the diagonal and 0 elsewhere), then the op. Through the factor its empty part would read
    // 0 * inf = nan (X + 0 of identity((2, 3)) * inf). A square one keeps its class here.
    if (a.get_structure() == Structure::IDENTITY && a.rows() != a.cols() && !a.is_subview() &&
        !is_complex_dtype(a.get_data_type())) {
        const std::complex<double> f = a.get_scalar();
        if (f.imag() == 0.0 && !std::isfinite(f.real())) return scalar_op(*convert(a, a.get_data_type(), Keep::Structure), op, s);
    }
    auto out = scalar_op_compute(a, op, s);
    if (out && is_int_dtype(out->get_data_type()) && s.kind == ScalarArg::Kind::Int && !s.beyond_64_bits &&
        (op == ScalarOpKind::Add || op == ScalarOpKind::Sub || op == ScalarOpKind::RSub || op == ScalarOpKind::Mul) &&
        out->rows() == a.rows() && out->cols() == a.cols()) {
        const auto e = kept_extremes(a);
        const auto k = int_range(s);
        if (e && k && e->lo.kind == ReductionValue::Kind::Int && e->hi.kind == ReductionValue::Kind::Int) {
            const IntRange x{e->lo.i, e->hi.i};
            IntRange r;
            switch (op) {
                case ScalarOpKind::Add: r = range_add(x, *k); break;
                case ScalarOpKind::Sub: r = range_sub(x, *k); break;
                case ScalarOpKind::RSub: r = range_sub(*k, x); break;
                default: r = range_mul(x, *k); break;
            }
            Extremes re;
            re.lo.kind = re.hi.kind = ReductionValue::Kind::Int;
            re.lo.i = r.lo;
            re.hi.i = r.hi;
            if (bounded_int_dtype(r, out->get_data_type()) == out->get_data_type()) record_extremes(*out, re);
        }
    }
    return out;
}

// A structural zero times anything is 0 (maintainer decision; ViewValue.hpp's
// structural_zero): A * s with s infinite or nan, A triangular / diagonal / an identity and the
// result dense, has 0 where A has a structural zero (an antisymmetric A: its diagonal), not NumPy's 0 * inf = nan. The kernels
// apply the op to the empty part's zero (one value, or a tile of zeros); this rare case is
// patched after them, in the logical orientation (DenseMatrix::set maps a transposed result).
// Stored zeros still give nan. T * (inf + 1j) and int32 T * inf were nan there.
template <typename T>
static bool zero_structural_as(MatrixBase& out, const MatrixBase& a) {
    auto* d = dynamic_cast<DenseMatrix<T>*>(&out);
    if (!d) return false;
    const uint64_t n = a.rows(), m = a.cols();
    if (a.get_structure() == Structure::TRIANGULAR) {
        const auto* t = dynamic_cast<const TriangularMatrixBase*>(&a);
        if (!t) return true;
        const bool diag = t->has_diagonal(), tr = a.is_transposed();
        for (uint64_t i = 0; i < n; ++i) {
            for (uint64_t j = 0; j < m; ++j) {
                const uint64_t r = tr ? j : i, c = tr ? i : j;
                if (diag ? r > c : r >= c) d->set(i, j, T(0));
            }
        }
    } else if (a.get_structure() == Structure::ANTISYMMETRIC) {
        // The diagonal is structurally 0 (an integer antisymmetric times inf or nan,
        // `C - C.T` included, keeps it 0, as the float class does).
        for (uint64_t i = 0; i < std::min(n, m); ++i) d->set(i, i, T(0));
    } else {
        for (uint64_t i = 0; i < n; ++i)
            for (uint64_t j = 0; j < m; ++j)
                if (i != j) d->set(i, j, T(0));
    }
    return true;
}

static void zero_structural(MatrixBase& out, const MatrixBase& a) {
    zero_structural_as<double>(out, a) || zero_structural_as<float>(out, a) ||
        zero_structural_as<std::complex<double>>(out, a) || zero_structural_as<std::complex<float>>(out, a) ||
        zero_structural_as<float16_t>(out, a) || zero_structural_as<complex_half>(out, a);
}

static std::unique_ptr<MatrixBase> scalar_op_compute_raw(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s);

// ------------------------------------------------------------- the storage tier
// Unsigned integers are storage-tier dtypes (review/features/TIERS.md): an operation widens the
// operand to its compute dtype (uint8 -> int16, uint16 -> int32, uint32 / uint64 -> int64, structure
// kept), computes in the fast tier and narrows the result to the dtype the rules give for the
// original dtypes. Exact: the compute dtype holds every operand value and the result's range.
// uint64 values (or results) from 2^63 have no exact compute dtype: OverflowError (maintainer,
// 2026-12-03).
static const int128 kInt64Top = std::numeric_limits<int64_t>::max();

[[noreturn]] static void storage_tier_overflow(const char* what) {
    throw std::overflow_error(std::string(what) + ": uint64 values from 2^63 are stored, not computed with; cast to float64 first");
}

// `r` in dtype `t`, structure kept (convert reaches a storage-tier `t` from its compute dtype).
static std::unique_ptr<MatrixBase> to_dtype_kept(std::unique_ptr<MatrixBase> r, DataType t) {
    if (r->get_data_type() == t) return r;
    auto out = convert(*r, t, Keep::Structure);
    if (const auto e = kept_extremes(*r)) record_extremes(*out, *e);  // the same values
    return out;
}

// `a` in its compute dtype, structure kept (uint64 only below 2^63).
static std::unique_ptr<MatrixBase> widened_operand(const MatrixBase& a, const char* what) {
    if (a.get_data_type() == DataType::UINT64) {
        const auto ra = int_range(a);
        if (!ra || ra->hi > kInt64Top) storage_tier_overflow(what);
    }
    // A structured float16 view under a negative factor keeps its sign as a view: its empty part
    // reads -0.0, so a quotient by it is -inf there, as NumPy's (np.uint16(2) / (-D) is
    // +inf); convert would fold the factor into a +0.0 empty part. -a is converted (its values
    // -f x rounded on the view, the negation of f x's: rounding is symmetric), then the factor -1.
    const std::complex<double> f = a.get_scalar();
    if (a.get_data_type() == DataType::FLOAT16 && f.imag() == 0.0 && std::signbit(f.real()) && std::isfinite(f.real()) &&
        a.get_structure() != Structure::DENSE && a.get_structure() != Structure::IDENTITY && !a.is_subview()) {
        auto w = convert(*a.multiply_scalar(-1.0), DataType::FLOAT32, Keep::Structure);
        w->set_scalar(-1.0);
        return w;
    }
    return convert(a, compute_dtype(a.get_data_type()), Keep::Structure);
}

static std::unique_ptr<MatrixBase> storage_tier_scalar(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    const DataType in = a.get_data_type();
    const bool int_arith = s.kind == ScalarArg::Kind::Int && op != ScalarOpKind::TrueDiv && op != ScalarOpKind::RTrueDiv;
    // uint64 with a signed NumPy integer (or a signed matrix with np.uint64): NumPy has no integer
    // dtype for both; PyCauset computes exactly in int64.
    const bool mixed64 = int_arith && s.strong && is_int_dtype(in) && is_int_dtype(s.strong_dtype) &&
                         ((in == DataType::UINT64 && is_signed_int_dtype(s.strong_dtype)) ||
                          (s.strong_dtype == DataType::UINT64 && is_signed_int_dtype(in)));
    DataType target = mixed64 ? DataType::INT64 : promotion::resolve_scalar(op, in, s);
    bool bounded = false;  // target holds every value of the exact result
    if (int_arith && is_int_dtype(target)) {
        const auto ra = int_range(a);
        const auto rk = int_range(s);
        if (ra && rk) {
            IntRange r;
            switch (op) {
                case ScalarOpKind::Add: r = range_add(*ra, *rk); break;
                case ScalarOpKind::Sub: r = range_sub(*ra, *rk); break;
                case ScalarOpKind::RSub: r = range_sub(*rk, *ra); break;
                default: r = range_mul(*ra, *rk); break;
            }
            // Operands or results past int64 (uint64 from 2^63): no compute dtype holds them; the
            // exact 64-bit loop does (a plain loop, not a kernel family; dense result).
            if (ra->hi > kInt64Top || rk->hi > kInt64Top || r.hi > kInt64Top || r.lo < std::numeric_limits<int64_t>::min()) {
                const bool to_signed = mixed64 ? (bounded_int_dtype(r, DataType::INT64).has_value() || r.lo < 0)
                                               : past64_signed(r, target);
                return checked_int64_scalar(a, op, rk->lo, to_signed, r);
            }
            if (!mixed64) {
                // No dtype from `target` up holds r (a negative range from uint64): int64 does.
                const auto dt = bounded_int_dtype(r, target);
                target = dt ? *dt : DataType::INT64;
            }
            bounded = true;
        }
    }
    // A * k keeping the dtype: the O(1) integer-factor view, as for the fast-tier integers.
    if (op == ScalarOpKind::Mul && s.kind == ScalarArg::Kind::Int && target == in && is_int_dtype(in)) {
        const int64_t k = s.negative ? s.i : static_cast<int64_t>(s.u);  // mod 2^64 is exact here
        if (auto view = int_scale_view(a, k)) return view;
    }
    // An unsigned operand whose result fits `target`: one pass from the operand as it is (exact
    // modulo 2^bits), as bounded_scalar does for the signed ones. An identity stays one through
    // the widened path below.
    if (bounded && is_unsigned_int_dtype(in) && in != DataType::UINT64 && target != DataType::UINT64 &&
        a.get_structure() != Structure::IDENTITY)
        return run_exact(a, target, op, s);
    std::unique_ptr<MatrixBase> held;
    if (is_storage_tier(in)) {
        // uint64 from 2^63 into a float or complex result: read as NumPy converts it (generic path).
        if (in == DataType::UINT64)
            if (const auto ra = int_range(a); !ra || ra->hi > kInt64Top) {
                // A structured operand: its values in float64 (NumPy converts uint64 so for a float
                // or complex scalar), class kept, then the float rules (a product keeps the class).
                // The generic path wrote it dense: a diagonal times 0.5 was n x n.
                if (a.get_structure() != Structure::DENSE && !a.is_subview() &&
                    (target == DataType::FLOAT64 || target == DataType::COMPLEX_FLOAT64)) {
                    auto w = convert(a, DataType::FLOAT64, Keep::Structure);
                    ScalarArg weak = s;
                    weak.strong = false;  // a float32 / float16 scalar is exact in float64: the result stays 64-bit
                    return to_dtype_kept(scalar_op(*w, op, weak), target);
                }
                return run_exact(a, target, op, s);
            }
        held = widened_operand(a, "scalar operation");
    }
    ScalarArg s2 = s;
    if (s.strong && is_storage_tier(s.strong_dtype)) s2.strong_dtype = compute_dtype(s.strong_dtype);
    return to_dtype_kept(scalar_op(held ? *held : a, op, s2), target);
}

static std::unique_ptr<MatrixBase> scalar_op_compute(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    auto out = scalar_op_compute_raw(a, op, s);
    const Structure st = a.get_structure();
    if (out && op == ScalarOpKind::Mul && !a.is_subview() &&
        (st == Structure::TRIANGULAR || st == Structure::DIAGONAL || st == Structure::IDENTITY ||
         st == Structure::ANTISYMMETRIC) &&
        out->get_structure() == Structure::DENSE && out->rows() == a.rows() && out->cols() == a.cols()) {
        const std::complex<double> c = s.as_complex();
        if (!std::isfinite(c.real()) || !std::isfinite(c.imag())) zero_structural(*out, a);
    }
    return out;
}

static std::unique_ptr<MatrixBase> scalar_op_compute_raw(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    const DataType in = a.get_data_type();
    if (s.beyond_64_bits && is_integer_or_bit(in)) {
        // True division converts the integers to float64 first (NumPy: int8 / 2**64 is 1.6e-19;
        // it raised). The other operations would need a type past 64 bits: OverflowError, naming
        // the 64-bit types (it named the matrix dtype, int8, which a result may widen from).
        if (op == ScalarOpKind::TrueDiv || op == ScalarOpKind::RTrueDiv) {
            ScalarArg f = s;
            f.beyond_64_bits = false;
            return scalar_op_compute_raw(a, op, f);
        }
        throw std::overflow_error("Python integer out of bounds for int64 and uint64 (PyCauset does not wrap)");
    }
    // Unsigned operands and unsigned NumPy scalars: through the fast tier (storage_tier_scalar).
    if (is_unsigned_int_dtype(in) || (s.strong && is_unsigned_int_dtype(s.strong_dtype)))
        return storage_tier_scalar(a, op, s);
    const DataType out = promotion::resolve_scalar(op, in, s);

    // Value bounds: the exact range of A op k chooses the dtype (no wrapping). A
    // scalar outside the matrix dtype is no longer an error: the result widens (int8 A + 300 is
    // int16). Where the result fits, the wrapping kernels and views below are exact (two's
    // complement arithmetic is exact modulo 2^bits, and the result is within the dtype).
    if (is_integer_or_bit(in) && s.kind == ScalarArg::Kind::Int && is_int_dtype(out)) {
        if (auto r = bounded_scalar(a, op, s, out)) return r;
    }

    // bool * bool scalar (the only bool result): a copy of the bits or all False.
    if (out == DataType::BIT) {
        if (s.as_complex() != std::complex<double>(0.0, 0.0)) return bitwise(a, a, BitwiseOp::And);
        return ObjectFactory::create_matrix(a.rows(), a.cols(), DataType::BIT, Structure::DENSE, "");
    }

    // A rectangular identity times (or over a finite non-zero) scalar of another dtype: the
    // identity of the result dtype with the value as its factor (the kernels' identity rule is
    // the square diagonal's; a rectangular one would come out dense, its zeros stored).
    if (a.get_structure() == Structure::IDENTITY && a.rows() != a.cols() && !a.is_subview() && out != in &&
        !is_integer_or_bit(out) && (op == ScalarOpKind::Mul || op == ScalarOpKind::TrueDiv)) {
        const std::complex<double> k = s.as_complex();
        const bool finite_nonzero = std::isfinite(k.real()) && std::isfinite(k.imag()) && k != std::complex<double>(0.0, 0.0);
        if (op == ScalarOpKind::Mul || finite_nonzero) {
            const std::complex<double> v = view_value(1.0, a.get_scalar(), a.is_conjugated());
            // (Real values in real arithmetic: (1 + 0j) * (inf + 0j) has a nan imaginary part.)
            const bool real = v.imag() == 0.0 && k.imag() == 0.0;
            const std::complex<double> r = real ? std::complex<double>(op == ScalarOpKind::Mul ? v.real() * k.real()
                                                                                                : v.real() / k.real(), 0.0)
                                           : op == ScalarOpKind::Mul ? v * k : v / k;
            if (is_complex_dtype(out) || r.imag() == 0.0) {
                auto res = ObjectFactory::create_matrix(a.rows(), a.cols(), out, Structure::IDENTITY, "");
                res->set_scalar(r);
                return res;
            }
        }
    }

    // Integer input, integer factor, dtype kept: an O(1) view sharing storage.
    // Dense and triangular only (their readers apply integer factors); the folded
    // factor must stay exact, otherwise compute eagerly.
    if (op == ScalarOpKind::Mul && is_int_dtype(in) && out == in && s.kind == ScalarArg::Kind::Int) {
        const int64_t k = s.negative ? s.i : static_cast<int64_t>(s.u);  // mod 2^64 is exact here
        if (auto view = int_scale_view(a, k)) return view;
    }

    // k * C, C / k of a causal matrix: a cast view over its bits.
    if (in == DataType::BIT) {
        if (auto view = bit_scale_view(a, op, s, out)) return view;
    }
    // A closure or cast view after a write (its values materialized): the materialized class's
    // paths. The kernels have no reader of the view classes: S - 1, 2.5 * S and A / -1.0 of a
    // written-into C + C^T / C - C^T would be dense, where the eager (packed) operand's results are
    // symmetric / antisymmetric.
    if (const auto* bv = dynamic_cast<const BitView*>(&a); bv && bv->is_materialized())
        return scalar_op(*bv->materialized_copy(), op, s);
    if (const auto* bv = dynamic_cast<const BitView*>(&a); bv && !bv->is_materialized()) {
        const auto* cl = dynamic_cast<const BitClosureMatrix*>(&a);
        if (auto view = cl ? closure_scalar_view(*cl, op, s, out) : bit_scale_view(a, op, s, out)) return view;
        // A float64 view under * or an exact / (1/k a power of two) goes on to the float path
        // below: the O(1) factor view.
        // (Complex: / is Smith's division, not the view; below.)
        const bool float_view = (dynamic_cast<const BitClosure<double>*>(&a) || dynamic_cast<const BitScaledMatrix<double>*>(&a) ||
                                 dynamic_cast<const BitClosure<std::complex<double>>*>(&a)) &&
                                out == in &&
                                (op == ScalarOpKind::Mul || (op == ScalarOpKind::TrueDiv && !is_complex_dtype(in)));
        // A cast view k * C under + / - (any op not kept as a view): the typed kernel reads it as
        // the triangular class it is (the value reader reads its bits), straight from the
        // bits; materializing the int32 triangle first made (C * 2) + 1 three times C + 1 (24 vs
        // 8 ms at n = 4000). Closures are materialized (no typed reader of the kind).
        const bool cast_view = dynamic_cast<const BitView*>(&a) != nullptr && a.get_structure() == Structure::TRIANGULAR;
        if (!float_view && !cast_view) return scalar_op(*bv->materialized_copy(), op, s);
    }

    // A structured complex operand into a narrower complex result (complex128 I * np.float32(2) is
    // complex64): the operand rounded to the result dtype first (O(n) for a diagonal, the
    // identity's factor), then the dtype-kept rules below (an identity stays one: a factor view).
    if (is_complex_dtype(in) && is_complex_dtype(out) && out != in && a.get_structure() != Structure::DENSE &&
        !a.is_subview())
        return scalar_op(*convert(a, out, Keep::Structure), op, s);

    // Float/complex input whose dtype is kept: the classes' O(1) scalar-view paths.
    // Structure rule: a (skew-)Hermitian matrix times a non-real factor is neither, so its
    // class cannot be kept (H * 1j is skew-Hermitian, H * (1+1j) has no structure); those
    // compute eagerly into a dense result. The class's view factor stays real.
    const Structure st = a.get_structure();
    const bool hermitian_kind = st == Structure::HERMITIAN || st == Structure::SKEW_HERMITIAN;
    if (!is_integer_or_bit(in) && out == in && op != ScalarOpKind::RTrueDiv &&
        !(hermitian_kind && s.as_complex().imag() != 0.0)) {
        const std::complex<double> c = s.as_complex();
        // Chains fold into one factor (Lazy Evaluation), unless the folded factor overflows or
        // underflows where both factors are finite and nonzero: 1e300 * M then * 1e10 was the
        // factor inf (0 reads nan, 1e-300 inf; NumPy's steps give 0 and 1e10). Then the
        // view's values are written out first, and the new factor is a view of those.
        auto finite_nonzero = [](std::complex<double> z) {
            return std::isfinite(z.real()) && std::isfinite(z.imag()) && z != std::complex<double>(0.0, 0.0);
        };
        auto fold_leaves_range = [&](std::complex<double> k) {
            const std::complex<double> f0 = a.get_scalar();
            if (f0 == std::complex<double>(1.0, 0.0) || !finite_nonzero(f0) || !finite_nonzero(k)) return false;
            const std::complex<double> f = compose_factors(f0, k);
            return !finite_nonzero(f) || std::abs(f) < std::numeric_limits<double>::min();
        };
        // And when the view itself shows values out of the normal range (its factor takes a stored
        // value past DBL_MAX / 2 or below DBL_MIN): folding would skip the inf or the 0 the view
        // reads. M * 1e200 of 1e200 reads inf, and (M * 1e200) * 1e-200 would give 1e200 (NumPy inf);
        // (v * 1e-200) * 1e-200 reads 0, and then * 1e300 would give 1e-100.
        if ((op == ScalarOpKind::Mul && fold_leaves_range(s.kind == ScalarArg::Kind::Complex ? c : c.real())) ||
            (op == ScalarOpKind::TrueDiv && c.imag() == 0.0 && !is_complex_dtype(in) && c.real() != 0.0 &&
             fold_leaves_range(1.0 / c.real())) ||
            ((op == ScalarOpKind::Mul || op == ScalarOpKind::TrueDiv) && a.get_scalar() != std::complex<double>(1.0, 0.0) &&
             view_leaves_range(a)))
            return scalar_op(*convert(a, in, Keep::Structure), op, s);
        switch (op) {
            case ScalarOpKind::Mul:
                return s.kind == ScalarArg::Kind::Complex ? a.multiply_scalar(c) : a.multiply_scalar(c.real());
            case ScalarOpKind::TrueDiv: {
                // A / s is the view A * (1/s) only when 1/s is finite: a subnormal s overflows
                // the reciprocal ([1e-10, 0] / 1e-310 gave [inf, nan], NumPy [1e300, 0]).
                // Otherwise divide element by element below.
                // And only when 1/s is exact, i.e. s a (real) power of two: x * (1/s) is otherwise
                // not the rounded quotient (49 / 49 gave 0.9999999999999999; a third of the
                // elements of A / 3 were an ulp off NumPy). Real dtypes only: complex x / 2 is
                // Smith's division, whose zero signs differ from x * (0.5 + 0j)'s ((-0 + 0j) / 2
                // is +0 + 0j, the product -0 + 0j).
                if (c.imag() != 0.0 || is_complex_dtype(in)) break;
                int e = 0;
                if (std::frexp(c.real(), &e) != 0.5 && std::frexp(c.real(), &e) != -0.5) break;
                const double r = 1.0 / c.real();
                if (!std::isfinite(r)) break;
                return a.multiply_scalar(r);
            }
            default:
                break;  // + and - compute below, through the one typed path
        }
    }
    return run_exact(a, out, op, s);
}

static std::unique_ptr<MatrixBase> negate_compute(const MatrixBase& a);

// -A's extremes are [-max, -min] of A's (exact), recorded when A's are kept.
std::unique_ptr<MatrixBase> negate(const MatrixBase& a) {
    auto out = negate_compute(a);
    if (out && is_int_dtype(out->get_data_type())) {
        if (const auto e = kept_extremes(a); e && e->lo.kind == ReductionValue::Kind::Int) {
            const IntRange r = range_neg(IntRange{e->lo.i, e->hi.i});
            Extremes re;
            re.lo.kind = re.hi.kind = ReductionValue::Kind::Int;
            re.lo.i = r.lo;
            re.hi.i = r.hi;
            if (bounded_int_dtype(r, out->get_data_type()) == out->get_data_type()) record_extremes(*out, re);
        }
    }
    return out;
}

static std::unique_ptr<MatrixBase> negate_compute(const MatrixBase& a) {
    if (a.get_data_type() == DataType::BIT) {
        // NumPy's TypeError (it was ValueError; `+B` is a TypeError too).
        throw dtype_error("negation of a bit/bool matrix is not supported (as in NumPy); use bitwise_not");
    }
    if (is_unsigned_int_dtype(a.get_data_type())) {
        // The storage tier: -A in the compute dtype, narrowed to the value-bounds dtype (an all-zero
        // matrix keeps its unsigned dtype; any other needs a signed one; NumPy wraps).
        DataType target = a.get_data_type();
        if (const auto ra = int_range(a)) {
            if (ra->hi > kInt64Top) return checked_int64_scalar(a, ScalarOpKind::RSub, 0, true, range_neg(*ra));
            const auto dt = bounded_int_dtype(range_neg(*ra), target);
            target = dt ? *dt : DataType::INT64;  // (-x of uint64 values below 2^63)
        }
        return to_dtype_kept(negate(*widened_operand(a, "negative")), target);
    }
    if (is_int_dtype(a.get_data_type())) {
        // Value bounds: -A of int8 -128 needs a wider dtype; NumPy wraps. (A pending product whose
        // bound already fits is not read.)
        const auto pb = pending_int_bound(a);
        const bool fits = pb && bounded_int_dtype(range_neg(*pb), a.get_data_type()) == a.get_data_type();
        if (const auto ra = fits ? std::optional<IntRange>() : int_range(a)) {
            const auto dt = bounded_int_dtype(range_neg(*ra), a.get_data_type());
            // -A of int64 -2^63 with every result non-negative: uint64, as A * -1 (it raised).
            if (!dt || *dt == DataType::UINT64)
                return checked_int64_scalar(a, ScalarOpKind::RSub, 0, range_neg(*ra).lo < 0, range_neg(*ra));
            if (*dt != a.get_data_type()) return run_exact(a, *dt, ScalarOpKind::Mul, ScalarArg::from_int64(-1));
        }
        // -A is the view factor -1.
        if (auto view = int_scale_view(a, -1)) return view;
        return run_exact(a, a.get_data_type(), ScalarOpKind::Mul, ScalarArg::from_int64(-1));
    }
    return a.multiply_scalar(-1.0);
}

}  // namespace pycauset
