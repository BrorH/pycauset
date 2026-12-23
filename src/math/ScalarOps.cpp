// Matrix ⊕ scalar operations with NumPy result-dtype semantics. See ScalarOps.hpp.
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "ScalarOpsDetail.hpp"
#include "MapFamily.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/Reductions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/vector/VectorBase.hpp"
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

// A conversion is read straight into the result's type where the reader has it (the narrow
// unsigned ones too): one cast a value. Half precision: computed in single / double (`compute`),
// then narrowed.
static DataType conversion_compute(DataType out, DataType compute) {
    return out == DataType::FLOAT16 ? compute : out;
}

std::unique_ptr<MatrixBase> convert_into(const MatrixBase& a, Structure st, bool has_diagonal, DataType out) {
    const DataType compute = promotion::compute_dtype_for(out, a.get_data_type(), promotion::Compute::Convert);
    return map::into(a, st, has_diagonal, conversion_compute(out, compute), out, map::Identity{}, "convert.map");
}

// The algebra of x -> x op s (Pattern.hpp): a product keeps structural zeros (a structural zero
// times anything is 0); x * s, x / s and s / x are odd; a finite real s commutes with conjugation,
// and so does a product with any real s: a Hermitian diagonal's other part is a structural zero
// under a real factor, inf and nan included (24b). An imaginary s anticommutes with it.
// A division by 0 (x / 0, or s / x at a 0 of a Hermitian kind's diagonal: O(n)) is inf + nan j,
// which leaves the Hermitian kinds (their diagonal's other part is not stored).
static pattern::Algebra algebra_of(ScalarOpKind op, const ScalarArg& s, const MatrixBase& a) {
    const std::complex<double> c = s.as_complex();
    pattern::Algebra alg;
    alg.zero = keeps_structural_zeros(op, s);
    alg.parity = op == ScalarOpKind::Mul || op == ScalarOpKind::TrueDiv || op == ScalarOpKind::RTrueDiv || preserves_zero(op, s)
                     ? 1 : 0;
    alg.conj = c.imag() == 0.0 && (op == ScalarOpKind::Mul || std::isfinite(c.real())) ? 1 : 0;
    if (op == ScalarOpKind::TrueDiv && c == 0.0) alg.conj = 0;
    if (op == ScalarOpKind::RTrueDiv && is_complex_dtype(a.get_data_type()) &&
        (a.get_structure() == Structure::HERMITIAN || a.get_structure() == Structure::SKEW_HERMITIAN)) {
        std::vector<std::complex<double>> d(std::min(a.rows(), a.cols()));
        read_diagonal(a, d.data());
        if (std::any_of(d.begin(), d.end(), [](const std::complex<double>& z) { return z == 0.0; })) alg.conj = 0;
    }
    // x * bj and x / bj (b finite, not 0): f(conj z) = -conj f(z), so 1j * H is skew-Hermitian.
    if (c.real() == 0.0 && c.imag() != 0.0 && std::isfinite(c.imag()) &&
        (op == ScalarOpKind::Mul || op == ScalarOpKind::TrueDiv))
        alg.conj = -1;
    return alg;
}

std::unique_ptr<MatrixBase> run_exact(const MatrixBase& a, DataType out, ScalarOpKind op, const ScalarArg& s,
                                      bool keep_structure, bool view_only) {
    if (out == DataType::BIT) throw std::invalid_argument("scalar operation: unsupported result dtype bool");
    const std::complex<double> c = s.as_complex();
    const pattern::Algebra alg = algebra_of(op, s, a);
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
            if (view_only) return map::two_valued(a, alg, k, out, f, "scalar.view");
            return dense ? map::dense(a, k, out, f, "scalar.map") : map::unary(a, alg, k, out, f, "scalar.map");
        };
        if (compute == DataType::COMPLEX64) return go(DataType::FLOAT32, RealTimesComplex<float>{scalar_as<std::complex<float>>(s)});
        return go(DataType::FLOAT64, RealTimesComplex<double>{scalar_as<std::complex<double>>(s)});
    }
    if (conversion && view_only) return nullptr;  // (a cast is written out)
    if (conversion) {
        if (dense) return convert_into(a, Structure::DENSE, false, out);
        return map::unary(a, alg, conversion_compute(out, compute), out, map::Identity{}, "convert.map");
    }
    visit_dtype(compute, [&](auto kt) {
        using K = typename decltype(kt)::type;
        if constexpr (values::is_compute_v<K>) {
            auto with = [&](auto oc) {
                const ScalarFn<decltype(oc)::value, K> f{scalar_as<K>(s)};
                if (view_only) r = map::two_valued(a, alg, compute, out, f, "scalar.view");
                else r = dense ? map::dense(a, compute, out, f, "scalar.map") : map::unary(a, alg, compute, out, f, "scalar.map");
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
    if (!r && !view_only) throw std::invalid_argument("scalar operation: unsupported result dtype " + std::string(dtype_name(out)));
    return r;
}

}  // namespace detail
using detail::run_exact;
using detail::apply;
using detail::keeps_structural_zeros;
using detail::preserves_zero;
using detail::scalar_as;

bool view_rounds_values(const MatrixBase& a) {
    const DataType d = a.get_data_type();
    if (d != DataType::FLOAT16 && d != DataType::FLOAT32 && d != DataType::COMPLEX64)
        return false;
    const std::complex<double> s = a.get_scalar();
    return s != std::complex<double>(1.0, 0.0) && s != std::complex<double>(-1.0, 0.0) && std::isfinite(s.real()) &&
           std::isfinite(s.imag());
}

// Shared-storage view of an integer matrix scaled by k, in its class (every class reads an integer
// factor through the view rule, ViewValue.hpp; a product keeps every class: integers have no
// Hermitian ones). Null where the folded factor is not an exact integer.
std::unique_ptr<MatrixBase> int_scale_view(const MatrixBase& a, int64_t k) {
    // An identity has no storage: k * I is its factor view with lazy evaluation on or off, as for
    // the float identities (multiply_scalar); an integer identity came out dense.
    if (!lazy_enabled().load() && a.get_structure() != Structure::IDENTITY) return nullptr;
    int64_t f = 0;
    if (!scalar::fold_int_factors(a.get_scalar(), k, f)) return nullptr;
    auto c = a.clone();
    std::unique_ptr<MatrixBase> view(static_cast<MatrixBase*>(c.release()));
    view->set_scalar(static_cast<double>(f));
    view->set_view_origin(PersistentObject::next_view_origin());  // a new result when eager
    return view;
}

// ------------------------------------------------------------- value bounds
namespace {

// k as a scalar argument (|k| < 2^64).
ScalarArg int_arg(int128 k) {
    return k < 0 ? ScalarArg::from_int64(static_cast<int64_t>(k)) : ScalarArg::from_uint64(static_cast<uint64_t>(k));
}

// The exact range of x op k for the ops value bounds cover (+, -, k - x, *).
IntRange range_of(ScalarOpKind op, const IntRange& x, const IntRange& k) {
    switch (op) {
        case ScalarOpKind::Add: return range_add(x, k);
        case ScalarOpKind::Sub: return range_sub(x, k);
        case ScalarOpKind::RSub: return range_sub(k, x);
        default: return range_mul(x, k);
    }
}

// A op k into int64 (to_signed) or uint64, `range` the exact range of the result: past the target
// an element overflows (raised before any work: `range` comes from the operand's exact range and
// one scalar, so its ends are results). Otherwise every result fits, and the map in the target's
// type is exact modulo 2^64, in the class the op keeps (identity(n, int8) * 2**63 is a diagonal,
// not n^2 uint64 values).
std::unique_ptr<MatrixBase> checked_int64_scalar(const MatrixBase& a, ScalarOpKind op, int128 k, bool to_signed,
                                                 const IntRange& range) {
    const int128 lo = to_signed ? std::numeric_limits<int64_t>::min() : 0;
    const int128 hi = to_signed ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                : static_cast<int128>(std::numeric_limits<uint64_t>::max());
    if (a.rows() * a.cols() > 0 && (range.lo < lo || range.hi > hi))
        throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    return run_exact(a, to_signed ? DataType::INT64 : DataType::UINT64, op, int_arg(k));
}

// nullptr: NumPy's dtype holds every possible result (the paths below); otherwise the widened
// computation, or the checked 64-bit one.
std::unique_ptr<MatrixBase> bounded_scalar(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, DataType out) {
    if (op != ScalarOpKind::Add && op != ScalarOpKind::Sub && op != ScalarOpKind::RSub && op != ScalarOpKind::Mul)
        return nullptr;
    const auto rk = int_range(s);
    if (!rk) return nullptr;
    // A pending product whose bound already gives `out` is not read (its exact range would).
    if (const auto pb = pending_int_bound(a); pb && bounded_int_dtype(range_of(op, *pb, *rk), out) == out) return nullptr;
    // A + k in NumPy's dtype first where a's range would take a scan (`measured`, math/Reductions.hpp;
    // A * k stays the O(1) factor view the rule's scan allows).
    std::unique_ptr<MatrixBase> kept;
    if (op != ScalarOpKind::Mul) kept = measured({&a}, [&] { return run_exact(a, out, op, s); });
    const auto ra = int_range(a);
    if (!ra) return kept;
    const IntRange r = range_of(op, *ra, *rk);
    const auto dt = bounded_int_dtype(r, out);
    if (dt && *dt == out) return kept;
    // A two-valued operand into a wider dtype (300 * C is int16, 300 * (C - C^T) too): still a view
    // over its bits (map::two_valued).
    if (dt && lazy_enabled().load() && op == ScalarOpKind::Mul)
        if (auto v = run_exact(a, *dt, op, s, true, /*view_only=*/true)) return v;
    // An identity stays one in the wider dtype (widen).
    if (dt && a.get_structure() == Structure::IDENTITY) return scalar_op(*widen(a, *dt), op, s);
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
// A weak (Python) scalar against a float32 / float16 / complex64 operand whose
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
    const bool half = out == DataType::FLOAT16;
    const bool single = out == DataType::FLOAT32 || out == DataType::COMPLEX64;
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
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return scalar_op(x, op, s); })) return g;  // a grid: per leaf (BlockOps.hpp)
    if (const auto w = weak_scalar_rounded(a, op, s)) return scalar_op(a, op, *w);
    // A zero identity (a zero block) times inf or nan: 0 (the structural-zero rule), in the dtype
    // the scalar gives: the product with a zero of the scalar's kind.
    if (op == ScalarOpKind::Mul && s.kind != ScalarArg::Kind::Int && cls::zero_identity(a)) {
        const std::complex<double> c = s.as_complex();
        if (!std::isfinite(c.real()) || !std::isfinite(c.imag())) {
            ScalarArg zero = s;
            zero.f = 0.0;
            zero.c = 0.0;
            return scalar_op(a, op, zero);
        }
    }
    // A bool diagonal or identity times a scalar (a product keeps the diagonal): its n values as a
    // 1 x n row, the product there, a diagonal again. The generic route wrote n x n bits and
    // packed them (D * True at n = 10^5: 12.5 s and 3.7 GB).
    if (a.get_data_type() == DataType::BIT && op == ScalarOpKind::Mul)
        if (const auto row = diagonal_row(a)) {
            auto r = scalar_op(*row, op, s);
            if (r && r->rows() == 1 && r->cols() == a.cols()) return diagonal_from_vector(*as_vector(std::move(r)));
        }
    // A real rectangular identity with a non-finite factor: its values first (convert writes the
    // factor on the diagonal and 0 elsewhere), then the op. Through the factor its empty part would read
    // 0 * inf = nan (X + 0 of identity((2, 3)) * inf). A square one keeps its class here.
    if (a.get_structure() == Structure::IDENTITY && a.rows() != a.cols() && !a.is_subview() &&
        !is_complex_dtype(a.get_data_type())) {
        const std::complex<double> f = a.get_scalar();
        if (f.imag() == 0.0 && !std::isfinite(f.real())) return scalar_op(*convert_operand(a, a.get_data_type(), Keep::Structure), op, s);
    }
    auto out = scalar_op_compute(a, op, s);
    if (out && is_int_dtype(out->get_data_type()) && s.kind == ScalarArg::Kind::Int && !s.beyond_64_bits &&
        (op == ScalarOpKind::Add || op == ScalarOpKind::Sub || op == ScalarOpKind::RSub || op == ScalarOpKind::Mul) &&
        out->rows() == a.rows() && out->cols() == a.cols()) {
        const auto e = kept_extremes(a);
        const auto k = int_range(s);
        if (e && k && e->lo.kind == ReductionValue::Kind::Int && e->hi.kind == ReductionValue::Kind::Int) {
            const IntRange r = range_of(op, IntRange{e->lo.i, e->hi.i}, *k);
            Extremes re;
            re.lo.kind = re.hi.kind = ReductionValue::Kind::Int;
            re.lo.i = r.lo;
            re.hi.i = r.hi;
            if (bounded_int_dtype(r, out->get_data_type()) == out->get_data_type()) record_extremes(*out, re);
        }
    }
    return out;
}

static std::unique_ptr<MatrixBase> scalar_op_compute_raw(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s);

// ------------------------------------------------------------- the storage tier
// Unsigned integers are storage-tier dtypes (documentation/dev/design/TIERS.md): an operation widens the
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
        auto w = convert_operand(*a.multiply_scalar(-1.0), DataType::FLOAT32, Keep::Structure);
        w->set_scalar(-1.0);
        return w;
    }
    return convert_operand(a, rules::compute_dtype(a.get_data_type()), Keep::Structure);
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
    std::unique_ptr<MatrixBase> kept;  // (NumPy's dtype first, measured: bounded_scalar's rule)
    if (int_arith && is_int_dtype(target)) {
        if (op != ScalarOpKind::Mul && !mixed64) kept = measured({&a}, [&] { return run_exact(a, target, op, s); });
        const auto ra = int_range(a);
        const auto rk = int_range(s);
        if (ra && rk) {
            const IntRange r = range_of(op, *ra, *rk);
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
            if (kept && kept->get_data_type() == target) return kept;
        }
    }
    // A * k keeping the dtype: the O(1) integer-factor view, as for the fast-tier integers.
    if (op == ScalarOpKind::Mul && s.kind == ScalarArg::Kind::Int && target == in && is_int_dtype(in)) {
        const int64_t k = s.negative ? s.i : static_cast<int64_t>(s.u);  // mod 2^64 is exact here
        if (auto view = int_scale_view(a, k)) return view;
    }
    // An unsigned operand: one pass from the operand as it is, read in the compute type of the
    // result (the map family reads every storage dtype), never widened whole first. Exact: an
    // integer result fits `target` (bounded; uint64 below 2^63 above), a float / complex one is
    // the op on the values read. An identity stays one through the widened path below.
    if (is_unsigned_int_dtype(in) && (bounded || !is_int_dtype(target)) && a.get_structure() != Structure::IDENTITY)
        return run_exact(a, target, op, s);
    std::unique_ptr<MatrixBase> held;
    if (is_storage_tier(in)) {
        held = widened_operand(a, "scalar operation");
    }
    ScalarArg s2 = s;
    if (s.strong && is_storage_tier(s.strong_dtype)) s2.strong_dtype = rules::compute_dtype(s.strong_dtype);
    return to_dtype_kept(scalar_op(held ? *held : a, op, s2), target);
}

// Whether a view's factor f0 takes a new factor k as the one factor f0 * k: where every value the
// view can hold gives (x f0) k = x (f0 k) (to the last digit), as NumPy's two steps do. Not where
//   - the view's own values leave the normal range or are a complex inf / nan under a factor
//     (view_leaves_range: M * 1e200 of 1e200 reads inf, and (M * 1e200) * 1e-200 would give 1e200;
//     (inf + 1j) * 2 is inf + nan j, so ((inf + 1j) * 2) * 0.5 is nan + nan j, not inf + 1j);
//   - both factors are finite and nonzero and f0 * k is not, or is below the normal range
//     (1e300 * M then * 1e10 was the factor inf: 0 read nan, 1e-300 inf; NumPy's steps give 0, 1e10);
//   - complex values with a factor that is not finite: the product's 0 * inf parts are not
//     associative ((x * 1j) * inf has none where x has none; the fold 1j * inf is nan + inf j).
static bool factor_folds(const MatrixBase& a, std::complex<double> k) {
    const std::complex<double> f0 = a.get_scalar();
    if (f0 == std::complex<double>(1.0, 0.0)) return true;
    auto finite = [](std::complex<double> z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); };
    if (is_complex_dtype(a.get_data_type()) && (!finite(f0) || !finite(k))) return false;
    if (view_leaves_range(a)) return false;
    const std::complex<double> zero(0.0, 0.0);
    if (!finite(f0) || !finite(k) || f0 == zero || k == zero) return true;
    const std::complex<double> f = compose_factors(f0, k);
    return finite(f) && f != zero && std::abs(f) >= std::numeric_limits<double>::min();
}

// A structural zero times anything is 0 (maintainer decision; ViewValue.hpp's structural-zero rule):
// A * s with s infinite or nan, A triangular / diagonal / an identity / antisymmetric and the
// result dense, has 0 where A has a structural zero (pattern::StructuralRule, the element-wise
// product's rule too), not NumPy's 0 * inf = nan. The kernels apply the op to the empty part's
// zero; this rare case is patched after them, in the logical orientation. Stored zeros still give
// nan. T * (inf + 1j) and int32 T * inf were nan there.
static std::unique_ptr<MatrixBase> scalar_op_compute(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    auto out = scalar_op_compute_raw(a, op, s);
    if (out && op == ScalarOpKind::Mul && !a.is_subview() && out->get_structure() == Structure::DENSE &&
        out->rows() == a.rows() && out->cols() == a.cols() && !is_integer_or_bit(out->get_data_type())) {
        const std::complex<double> c = s.as_complex();
        const pattern::StructuralRule zeros(a);
        if (zeros.kind != pattern::StructuralRule::None && (!std::isfinite(c.real()) || !std::isfinite(c.imag())))
            for (uint64_t i = 0; i < out->rows(); ++i)
                for (uint64_t j = 0; j < out->cols(); ++j)
                    if (zeros.at(i, j)) out->set_element_as_double(i, j, 0.0);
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
            // The identity made reads its value as (1 + 0j) * factor, NumPy's product of a real 1
            // with it: a real v scales k's parts (its product in NumPy's terms read back, inf + 1j
            // giving inf + nan j). A complex v times a factor that is not finite would not read
            // back (v * k is multiplied by 1 again: nan + nan j); it goes the kernels' way below
            // (catalog 635).
            // A complex quotient in the result's precision, as NumPy divides (complex64 1 / (2 - 3j)
            // rounded from double was an ulp off).
            const auto quotient = [&] {
                std::complex<double> q = scalar::true_divide(v, k);
                visit_dtype(out, [&](auto tag) {
                    using T = typename decltype(tag)::type;
                    using R = rules::Rules<T>;
                    if constexpr (R::is_complex) {  // (complex64's quotient in single precision; half's too)
                        using C = std::complex<std::conditional_t<R::is_half, float, typename R::Real>>;
                        q = std::complex<double>(scalar::true_divide(C(v), C(k)));
                    }
                });
                return q;
            };
            const bool real = v.imag() == 0.0;
            const std::complex<double> r =
                real ? (op == ScalarOpKind::Mul ? std::complex<double>(v.real() * k.real(), k.imag() == 0.0 ? 0.0 : v.real() * k.imag())
                                                : (k.imag() == 0.0 ? std::complex<double>(v.real() / k.real(), 0.0) : quotient()))
                     : op == ScalarOpKind::Mul ? scalar::multiply(v, k) : quotient();
            if ((is_complex_dtype(out) || r.imag() == 0.0) && (real || (std::isfinite(r.real()) && std::isfinite(r.imag())))) {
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

    // Float / complex input whose dtype is kept, x * k: the O(1) factor view, where a's class holds
    // the result (pattern::keeps_class: H * 1j is neither Hermitian nor skew-Hermitian, so it is
    // computed). x / s is the view x * (1 / s) only where that is the rounded quotient: s a real
    // power of two with a finite reciprocal ([1e-10, 0] / 1e-310 gave [inf, nan], NumPy [1e300, 0];
    // a third of the elements of A / 3 were an ulp off), real dtypes only (complex x / 2 is Smith's
    // division, whose zero signs differ from x * (0.5 + 0j)'s). + and - compute below.
    std::optional<std::complex<double>> factor;
    if (!is_integer_or_bit(in) && out == in && pattern::keeps_class(a, detail::algebra_of(op, s, a))) {
        const std::complex<double> c = s.as_complex();
        int e = 0;
        if (op == ScalarOpKind::Mul) factor = s.kind == ScalarArg::Kind::Complex ? c : c.real();
        else if (op == ScalarOpKind::TrueDiv && c.imag() == 0.0 && !is_complex_dtype(in) &&
                 std::abs(std::frexp(c.real(), &e)) == 0.5 && std::isfinite(1.0 / c.real()))
            factor = 1.0 / c.real();
    }

    // A two-valued operand (causal bits, a cast view k * C, a closure C +- C^T) under * or /: the
    // same bits with the two values mapped (map::two_valued), O(1). One with a factor view takes
    // that instead, so chains fold into one factor.
    if (!factor && lazy_enabled().load() && (op == ScalarOpKind::Mul || op == ScalarOpKind::TrueDiv))
        if (auto view = run_exact(a, out, op, s, true, /*view_only=*/true)) return view;

    // A structured complex operand into a narrower complex result (complex128 I * np.float32(2) is
    // complex64): the operand rounded to the result dtype first (O(n) for a diagonal, the
    // identity's factor), then the dtype-kept rules below (an identity stays one: a factor view).
    if (is_complex_dtype(in) && is_complex_dtype(out) && out != in && a.get_structure() != Structure::DENSE &&
        !a.is_subview())
        return scalar_op(*convert_operand(a, out, Keep::Structure), op, s);

    if (factor) {
        // Not folded into the view's factor where the fold is not exact: its values are written out
        // first, and the factor is the new view's (NumPy's two steps).
        if (!factor_folds(a, *factor)) return scalar_op(*convert_operand(a, in, Keep::Structure), op, s);
        return s.kind == ScalarArg::Kind::Complex ? a.multiply_scalar(*factor) : a.multiply_scalar(factor->real());
    }
    return run_exact(a, out, op, s);
}

static std::unique_ptr<MatrixBase> negate_compute(const MatrixBase& a);

// -A's extremes are [-max, -min] of A's (exact), recorded when A's are kept.
std::unique_ptr<MatrixBase> negate(const MatrixBase& a) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return negate(x); })) return g;  // a grid: per leaf (BlockOps.hpp)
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
        // The storage tier: -A in the value-bounds dtype (an all-zero matrix keeps its unsigned
        // dtype; any other needs a signed one; NumPy wraps), in one pass from the operand as it is,
        // read in the result's compute type (563: widened whole first, then negated and narrowed,
        // `sum(-A)` of a 6.4 GB uint8 file read it six times). An identity stays one.
        DataType target = a.get_data_type();
        if (const auto ra = int_range(a)) {
            if (ra->hi > kInt64Top) return checked_int64_scalar(a, ScalarOpKind::RSub, 0, true, range_neg(*ra));
            const auto dt = bounded_int_dtype(range_neg(*ra), target);
            target = dt ? *dt : DataType::INT64;  // (-x of uint64 values below 2^63)
            if (a.get_structure() != Structure::IDENTITY)
                return run_exact(a, target, ScalarOpKind::Mul, ScalarArg::from_int64(-1));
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
