#include "pycauset/math/ValueBounds.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset {
namespace {

constexpr __int128 kCap = static_cast<__int128>(1) << 126;  // saturation (far past 64 bits)

__int128 sat(__int128 v) { return std::clamp(v, -kCap, kCap); }

std::optional<IntRange> from_extremes(const Extremes& e) {
    if (e.lo.kind != ReductionValue::Kind::Int || e.hi.kind != ReductionValue::Kind::Int) return std::nullopt;
    return IntRange{e.lo.i, e.hi.i};
}

struct IntType {
    DataType dt;
    bool is_signed;
    int bits;
    __int128 lo, hi;
};

constexpr __int128 smin(int bits) { return -(static_cast<__int128>(1) << (bits - 1)); }
constexpr __int128 smax(int bits) { return (static_cast<__int128>(1) << (bits - 1)) - 1; }
constexpr __int128 umax(int bits) { return (static_cast<__int128>(1) << bits) - 1; }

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

std::optional<IntRange> int_range(const VectorBase& v) {
    const DataType dt = v.get_data_type();
    if (dt != DataType::BIT && !is_int_dtype(dt)) return std::nullopt;
    if (v.size() == 0) return IntRange{0, 0};
    return from_extremes(extremes(v));
}

std::optional<IntRange> int_range(const ScalarArg& s) {
    if (s.kind != ScalarArg::Kind::Int || s.beyond_64_bits) return std::nullopt;
    const __int128 v = s.negative ? static_cast<__int128>(s.i) : static_cast<__int128>(s.u);
    return IntRange{v, v};
}

IntRange range_add(IntRange a, IntRange b) { return {sat(a.lo + b.lo), sat(a.hi + b.hi)}; }
IntRange range_sub(IntRange a, IntRange b) { return {sat(a.lo - b.hi), sat(a.hi - b.lo)}; }
IntRange range_neg(IntRange a) { return {-a.hi, -a.lo}; }

IntRange range_mul(IntRange a, IntRange b) {
    // Operands are within 64 bits (or saturated): a product of two saturated values is clamped
    // by sign instead of computed.
    auto mul = [](__int128 x, __int128 y) -> __int128 {
        __int128 out;
        if (__builtin_mul_overflow(x, y, &out)) return ((x < 0) != (y < 0)) ? -kCap : kCap;
        return sat(out);
    };
    const __int128 c[] = {mul(a.lo, b.lo), mul(a.lo, b.hi), mul(a.hi, b.lo), mul(a.hi, b.hi)};
    return {*std::min_element(c, c + 4), *std::max_element(c, c + 4)};
}

IntRange range_scale(IntRange a, uint64_t k) {
    const __int128 kk = static_cast<__int128>(k);
    return range_mul(a, IntRange{kk, kk});  // k terms each in [lo, hi]: [k lo, k hi]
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

std::unique_ptr<MatrixBase> widen(const MatrixBase& m, DataType dt) {
    if (m.get_data_type() == dt) {
        auto c = m.clone();
        return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
    }
    if (m.get_structure() == Structure::IDENTITY && !m.is_subview() && m.rows() > 0 && m.cols() > 0) {
        // An identity stays one: the same factor on an identity of the wider dtype (exact up to
        // 2^53, the factor is a double).
        std::vector<int64_t> row(m.cols());
        if (read_rows(m, 0, 1, row.data()) && row[0] >= -(int64_t{1} << 53) && row[0] <= (int64_t{1} << 53)) {
            auto id = ObjectFactory::create_matrix(m.rows(), m.cols(), dt, Structure::IDENTITY, "");
            id->set_scalar(static_cast<double>(row[0]));
            return id;
        }
    }
    auto w = convert(m, dt, Keep::Structure);
    // The same values, when dt holds them (a conversion that wraps an element, uint64 to int64,
    // must not carry the source's extremes over).
    const Extremes e = extremes(m);
    if (e.lo.kind == ReductionValue::Kind::Int && bounded_int_dtype(IntRange{e.lo.i, e.hi.i}, dt) == dt)
        record_extremes(*w, e);
    return w;
}

}  // namespace pycauset
