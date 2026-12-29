#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/ValueBounds.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/Int128.hpp"

namespace pycauset {
namespace {

constexpr int128 kCap = static_cast<int128>(1) << 126;  // saturation (far past 64 bits)

int128 sat(int128 v) { return std::clamp(v, -kCap, kCap); }

std::optional<IntRange> from_extremes(const Extremes& e) {
    if (e.lo.kind != ReductionValue::Kind::Int || e.hi.kind != ReductionValue::Kind::Int) return std::nullopt;
    return IntRange{e.lo.i, e.hi.i};
}

struct IntType {
    DataType dt;
    bool is_signed;
    int bits;
    int128 lo, hi;
};

constexpr int128 smin(int bits) { return -(static_cast<int128>(1) << (bits - 1)); }
constexpr int128 smax(int bits) { return (static_cast<int128>(1) << (bits - 1)) - 1; }
constexpr int128 umax(int bits) { return (static_cast<int128>(1) << bits) - 1; }

const IntType kTypes[] = {
    {DataType::INT8, true, 8, smin(8), smax(8)},       {DataType::UINT8, false, 8, 0, umax(8)},
    {DataType::INT16, true, 16, smin(16), smax(16)},   {DataType::UINT16, false, 16, 0, umax(16)},
    {DataType::INT32, true, 32, smin(32), smax(32)},   {DataType::UINT32, false, 32, 0, umax(32)},
    {DataType::INT64, true, 64, smin(64), smax(64)},   {DataType::UINT64, false, 64, 0, umax(64)},
};

const IntType* type_of(DataType dt) {
    for (const auto& t : kTypes)
        if (t.dt == dt) return &t;
    return nullptr;
}

}  // namespace

std::optional<IntRange> int_range(const MatrixBase& m) {
    const DataType dt = m.get_data_type();
    if (dt != DataType::BIT && !is_int_dtype(dt)) return std::nullopt;
    if (m.rows() == 0 || m.cols() == 0) return IntRange{0, 0};
    return from_extremes(extremes(m));
}

std::optional<IntRange> pending_int_bound(const MatrixBase& m) {
    const DataType dt = m.get_data_type();
    const IntType* t = type_of(dt);
    if (!t || m.get_scalar() != std::complex<double>(1.0, 0.0)) return std::nullopt;
    const auto pv = pending_product_view(m);
    if (!pv || pv->factor != std::complex<double>(1.0, 0.0)) return std::nullopt;
    const auto ra = int_range(*pv->left), rb = int_range(*pv->right);
    if (!ra || !rb) return std::nullopt;
    const IntRange r = range_scale(range_mul(*ra, *rb), pv->left->cols());
    // The values are stored in dt too: within both.
    return IntRange{std::max(r.lo, t->lo), std::min(r.hi, t->hi)};
}

std::optional<IntRange> int_range(const VectorBase& v) {
    const DataType dt = v.get_data_type();
    if (dt != DataType::BIT && !is_int_dtype(dt)) return std::nullopt;
    if (v.size() == 0) return IntRange{0, 0};
    return from_extremes(extremes(v));
}

std::optional<IntRange> int_range(const ScalarArg& s) {
    if (s.kind != ScalarArg::Kind::Int || s.beyond_64_bits) return std::nullopt;
    const int128 v = s.negative ? static_cast<int128>(s.i) : static_cast<int128>(s.u);
    return IntRange{v, v};
}

IntRange range_add(IntRange a, IntRange b) { return {sat(a.lo + b.lo), sat(a.hi + b.hi)}; }
IntRange range_sub(IntRange a, IntRange b) { return {sat(a.lo - b.hi), sat(a.hi - b.lo)}; }
IntRange range_neg(IntRange a) { return {-a.hi, -a.lo}; }

IntRange range_mul(IntRange a, IntRange b) {
    // Operands are within 64 bits (or saturated): a product of two saturated values is clamped
    // by sign instead of computed.
    auto mul = [](int128 x, int128 y) -> int128 {
        int128 out;
        if (mul_overflow(x, y, &out)) return ((x < 0) != (y < 0)) ? -kCap : kCap;
        return sat(out);
    };
    const int128 c[] = {mul(a.lo, b.lo), mul(a.lo, b.hi), mul(a.hi, b.lo), mul(a.hi, b.hi)};
    return {*std::min_element(c, c + 4), *std::max_element(c, c + 4)};
}

IntRange range_scale(IntRange a, uint64_t k) {
    const int128 kk = static_cast<int128>(k);
    return range_mul(a, IntRange{kk, kk});  // k terms each in [lo, hi]: [k lo, k hi]
}

namespace {

int128 ipow_sat(int128 b, uint64_t k) {
    int128 r = 1;
    while (k) {
        if (k & 1) r = range_mul({r, r}, {b, b}).lo;
        k >>= 1;
        if (k) b = range_mul({b, b}, {b, b}).lo;
    }
    return r;
}

// The exact range of x^k for x in r (k >= 0), saturated.
IntRange pow_range(IntRange r, uint64_t k) {
    if (k == 0) return {1, 1};
    if (k & 1) return {ipow_sat(r.lo, k), ipow_sat(r.hi, k)};
    const int128 alo = r.lo < 0 ? -r.lo : r.lo, ahi = r.hi < 0 ? -r.hi : r.hi;
    const int128 small_mag = (r.lo <= 0 && r.hi >= 0) ? int128(0) : std::min(alo, ahi);
    return {ipow_sat(small_mag, k), ipow_sat(std::max(alo, ahi), k)};
}

}  // namespace

IntRange range_power(IntRange base, IntRange exponent) {
    IntRange out{};
    bool first = true;
    const int128 es[4] = {exponent.lo, exponent.lo + 1, exponent.hi - 1, exponent.hi};
    for (const int128 e : es) {
        if (e < exponent.lo || e > exponent.hi) continue;
        const IntRange v = pow_range(base, static_cast<uint64_t>(e));
        out = first ? v : IntRange{std::min(out.lo, v.lo), std::max(out.hi, v.hi)};
        first = false;
    }
    return out;
}

IntRange dtype_range(DataType dt) {
    const IntType* t = type_of(dt);
    return t ? IntRange{t->lo, t->hi} : IntRange{};
}

std::optional<DataType> bounded_int_dtype(IntRange r, DataType floor) {
    const IntType* f = type_of(floor);
    if (!f) return std::nullopt;
    const bool need_sign = r.lo < 0;
    for (const auto& t : kTypes) {
        if (t.bits < f->bits) continue;
        if (need_sign && !t.is_signed) continue;
        if (!need_sign && t.is_signed != f->is_signed) continue;  // keep the floor's family
        if (t.is_signed && !f->is_signed && !(t.lo <= f->lo && f->hi <= t.hi)) continue;  // holds the floor's range
        if (r.lo >= t.lo && r.hi <= t.hi) return t.dt;
    }
    return std::nullopt;
}

DataType promotion::common(std::span<const MatrixBase* const> operands) {
    std::vector<Operand> list;
    list.reserve(operands.size());
    for (const MatrixBase* m : operands) list.emplace_back(m->get_data_type());
    return common(list, [&](size_t k) {
        if (operands[k]->rows() * operands[k]->cols() == 0) return true;
        const auto r = int_range(*operands[k]);
        return r && fits_int64(*r);
    });
}

bool fits_int64(IntRange r) { return bounded_int_dtype(r, DataType::INT64).has_value(); }

DataType exact_int_dtype(IntRange r, DataType floor) {
    return bounded_int_dtype(r, floor).value_or(rules::int_dtype(past64_signed(r, floor), 64));
}

DataType value_dtype(const MatrixBase& k) {
    const DataType d = k.get_data_type();
    const std::complex<double> z = k.get_element_as_complex(0, 0);
    auto single = [](double v) { return static_cast<double>(static_cast<float>(v)) == v || std::isnan(v); };
    if (rules::float_part_bits(d)) return single(z.real()) && single(z.imag()) ? rules::float_dtype(32, is_complex_dtype(d)) : d;
    // (uint64 stays: narrowed to a signed dtype no dtype would hold it with another uint64 operand.)
    if (!is_int_dtype(d) || uint64_with_signed(d, DataType::INT8)) return d;
    const auto r = int_range(k);
    const auto w = r ? bounded_int_dtype(*r, DataType::INT8) : std::nullopt;
    return w && rules::int_bits(*w) < 64 ? *w : d;
}

DataType uint64_with_signed_dtype(IntRange a, IntRange b, IntRange bound) {
    if (fits_int64(a) && fits_int64(b) && fits_int64(bound)) return DataType::INT64;
    return bound.lo >= 0 ? DataType::UINT64 : DataType::UNKNOWN;
}

namespace {
// A bit view's value read as U (the logical value: fits T).
template <typename U, typename T>
U widened_cell(const MatrixBase& v, T x) {
    return static_cast<U>(scalar::wrap_scale<T>(x, static_cast<int64_t>(v.get_scalar().real())));
}
template <typename U, typename T>
std::unique_ptr<MatrixBase> widened_bit_view(const BitClosure<T>& v) {
    return std::make_unique<BitClosure<U>>(v.bits(), v.sign(), widened_cell<U>(v, v.one()), widened_cell<U>(v, v.zero()));
}
template <typename U, typename T>
std::unique_ptr<MatrixBase> widened_bit_view(const BitScaledMatrix<T>& v) {
    std::optional<U> d;
    if (v.diag()) d = widened_cell<U>(v, *v.diag());
    auto out = std::make_unique<BitScaledMatrix<U>>(v.bits(), widened_cell<U>(v, v.one()), widened_cell<U>(v, v.zero()), d);
    out->set_transposed(v.is_transposed());
    return out;
}

template <typename U>
std::unique_ptr<MatrixBase> widen_bit_view_to(const MatrixBase& m) {
    std::unique_ptr<MatrixBase> r;
    auto go = [&](const auto& v) {
        using T = std::decay_t<decltype(v.one())>;
        if constexpr (sizeof(T) < sizeof(U)) {
            if (!v.is_materialized()) r = widened_bit_view<U>(v);
        }
    };
    if (!cls::with_view<BitClosure>(m, go)) cls::with_view<BitScaledMatrix>(m, go);
    return r;
}

std::unique_ptr<MatrixBase> widen_bit_view(const MatrixBase& m, DataType dt) {
    const std::complex<double> f = m.get_scalar();
    if (m.is_subview() || f.imag() != 0.0 || !scalar::is_exact_int_factor(f) || cls::bit_view(m) == nullptr)
        return nullptr;
    if (dt == DataType::INT16) return widen_bit_view_to<int16_t>(m);
    if (dt == DataType::INT32) return widen_bit_view_to<int32_t>(m);
    return nullptr;
}
}  // namespace

std::unique_ptr<MatrixBase> widen(const MatrixBase& m, DataType dt) {
    // An operand's copy, never the call's result: it takes no destination (A -= B with B uint64
    // widened to A's int64 class wrote B's values into A, and the call then raised: prover 6, W3).
    core::Destination::Aside aside;
    if (m.get_data_type() == dt) {
        auto c = m.clone();
        return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
    }
    if (m.get_structure() == Structure::IDENTITY && !m.is_subview() && m.rows() > 0 && m.cols() > 0) {
        // An identity stays one: the same factor on an identity of the wider dtype (exact up to
        // 2^53, the factor is a double).
        const int64_t one = diagonal_values<int64_t>(m)[0];
        if (one >= -(int64_t{1} << 53) && one <= (int64_t{1} << 53))
            return identity_matrix(m.rows(), m.cols(), dt, static_cast<double>(one));
    }
    // A closure C +- C^T or a cast view k * C over causal bits (unmaterialized, an integer factor):
    // the same bits with its cell values (the factor applied, exact: they are values of the
    // narrower dtype) in dt, still a view (int8 closures widen, X * 300).
    // The conversion wrote the packed matrix out.
    if (auto v = widen_bit_view(m, dt)) return v;
    auto w = convert(m, dt, Keep::Structure);
    // No values, no extremes to carry over (extremes() of nothing raises NumPy's "zero-size
    // array" error: an empty int16 vector + 2**31 raised it).
    if (m.rows() == 0 || m.cols() == 0) return w;
    // The same values, when dt holds them (a conversion that wraps an element, uint64 to int64,
    // must not carry the source's extremes over).
    const Extremes e = extremes(m);
    if (e.lo.kind == ReductionValue::Kind::Int && bounded_int_dtype(IntRange{e.lo.i, e.hi.i}, dt) == dt)
        record_extremes(*w, e);
    return w;
}

}  // namespace pycauset
