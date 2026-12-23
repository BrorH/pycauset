// Element-wise functions of two operands (BinaryFunctions.hpp): one entry for every function of the
// table below (protocol: Adding Operations).
//
//   entry:      binary_function(a, b, f); a scalar operand is scalar_operand(a, s), a 1 x 1 matrix
//   result:     NumPy's promotion (promotion::resolve); an integer result widened by value bounds
//               where its exact values need it (INT_MIN // -1, 1 << 40, 3 ** 50), never wrapping
//   class:      the function's algebra (StructureResolver.hpp), which for the divisions depends on
//               the result's kind (0 // 0 is 0 for integers, nan for floats)
//   kernels:    the zip family (ZipDivision.cpp, ZipShiftPower.cpp, ZipExtremum.cpp,
//               ZipFloatFunctions.cpp); the logical functions as & | ^ of x != 0 (Bitwise.hpp)
#include "pycauset/core/Destination.hpp"
#include "pycauset/math/BinaryFunctions.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "ZipArithmetic.hpp"
#include "ZipEntry.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

namespace pycauset {
namespace {

// How a function's dtype is decided (NumPy's loops, `np.<name>.types`):
//   Division   the promoted dtype, no complex (floor_divide, remainder, fmod)
//   Shift      integers only (left_shift, right_shift)
//   Power      the promoted dtype (bool counts as int8)
//   FloatPower float64, complex128 for a complex operand
//   Extremum   the promoted dtype, bool with bool bool (maximum, minimum, fmax, fmin)
//   Integer    integers only, bool with an integer (gcd, lcm)
//   Logical    bool, any operands (logical_and, logical_or, logical_xor)
//   Float      a real float: an integer as the float holding it, no complex (hypot, arctan2, ...)
//   Ldexp      x's float, y an integer that int64 holds
// An integer result is widened by value bounds where int_result_range gives its exact values.
enum class Rule { Division, Shift, Power, FloatPower, Extremum, Integer, Logical, Float, Ldexp };

using Kernel = void (*)(BinaryFn, const MatrixBase&, const MatrixBase&, MatrixBase&, DataType);

struct FnInfo {
    BinaryFn fn;
    const char* name;
    Rule rule;
    structure::BinaryAlgebra alg;  // its class (StructureResolver.hpp); the divisions' by the result's kind
    Kernel kernel;                 // its unit of the zip family (ZipArithmetic.hpp); none for Logical
};

// zero: f(0, 0) = 0; absorbs: f(0, y) = f(x, 0) = 0; swap = 1: f(y, x) = f(x, y); unit: f(x, 0) = x.
constexpr structure::BinaryAlgebra kNone{}, kZero{.zero = true}, kZeroSym{.zero = true, .swap = 1};
constexpr FnInfo kFns[] = {
    {BinaryFn::FloorDivide, "floor_divide", Rule::Division, kNone, detail::zip_division},
    {BinaryFn::Remainder, "remainder", Rule::Division, kNone, detail::zip_division},
    {BinaryFn::Fmod, "fmod", Rule::Division, kNone, detail::zip_division},
    {BinaryFn::LeftShift, "left_shift", Rule::Shift, {.zero = true, .unit = true}, detail::zip_shift_power},
    {BinaryFn::RightShift, "right_shift", Rule::Shift, {.zero = true, .unit = true}, detail::zip_shift_power},
    {BinaryFn::Power, "power", Rule::Power, kNone, detail::zip_shift_power},  // 0 ** 0 is 1
    {BinaryFn::FloatPower, "float_power", Rule::FloatPower, kNone, detail::zip_shift_power},
    {BinaryFn::Maximum, "maximum", Rule::Extremum, kZeroSym, detail::zip_extremum},
    {BinaryFn::Minimum, "minimum", Rule::Extremum, kZeroSym, detail::zip_extremum},
    {BinaryFn::Fmax, "fmax", Rule::Extremum, kZeroSym, detail::zip_extremum},
    {BinaryFn::Fmin, "fmin", Rule::Extremum, kZeroSym, detail::zip_extremum},
    {BinaryFn::Gcd, "gcd", Rule::Integer, kZeroSym, detail::zip_extremum},
    {BinaryFn::Lcm, "lcm", Rule::Integer, {.zero = true, .absorbs = true, .swap = 1}, detail::zip_extremum},
    {BinaryFn::LogicalAnd, "logical_and", Rule::Logical, kNone, nullptr},
    {BinaryFn::LogicalOr, "logical_or", Rule::Logical, kNone, nullptr},
    {BinaryFn::LogicalXor, "logical_xor", Rule::Logical, kNone, nullptr},
    {BinaryFn::Hypot, "hypot", Rule::Float, kZeroSym, detail::zip_float_function},
    {BinaryFn::Arctan2, "arctan2", Rule::Float, kZero, detail::zip_float_function},
    {BinaryFn::Copysign, "copysign", Rule::Float, kZero, detail::zip_float_function},
    {BinaryFn::Logaddexp, "logaddexp", Rule::Float, {.swap = 1}, detail::zip_float_function},
    {BinaryFn::Logaddexp2, "logaddexp2", Rule::Float, {.swap = 1}, detail::zip_float_function},
    {BinaryFn::Heaviside, "heaviside", Rule::Float, kZero, detail::zip_float_function},
    {BinaryFn::Nextafter, "nextafter", Rule::Float, kZero, detail::zip_float_function},
    {BinaryFn::Ldexp, "ldexp", Rule::Ldexp, kZero, detail::zip_float_function},
};

const FnInfo& info(BinaryFn f) {
    for (const auto& x : kFns)
        if (x.fn == f) return x;
    throw std::logic_error("binary_function: unknown function");
}

[[noreturn]] void no_loop(BinaryFn f, DataType a, DataType b) {
    throw dtype_error(std::string("ufunc '") + binary_fn_name(f) + "' not supported for the input types (" +
                      dtype_name(a) + ", " + dtype_name(b) + ")");
}

IntRange hull(IntRange x, IntRange y) { return {std::min(x.lo, y.lo), std::max(x.hi, y.hi)}; }

// The exact values f(x, y) takes for x in a, y in b (integer operands); none where the promoted
// dtype holds every result (remainders, right shifts).
std::optional<IntRange> int_result_range(BinaryFn f, IntRange a, IntRange b) {
    switch (f) {
        case BinaryFn::FloorDivide: {
            // y >= 1: between min(lo, 0) and max(hi, 0); y <= -1: between -hi and -lo (and 0);
            // y = 0: 0. INT_MIN // -1 is the one value past the operands' dtype.
            IntRange r{0, 0};
            if (b.hi >= 1) r = hull(r, {std::min<int128>(a.lo, 0), std::max<int128>(a.hi, 0)});
            if (b.lo <= -1) r = hull(r, {std::min<int128>(-a.hi, 0), std::max<int128>(-a.lo, 0)});
            return r;
        }
        case BinaryFn::LeftShift: {
            // x * 2^k for the counts 0..63; others give 0 (NumPy's: the bits shift out).
            IntRange r{0, 0};
            const int128 k0 = std::max<int128>(b.lo, 0), k1 = std::min<int128>(b.hi, 63);
            if (k0 <= k1) {
                const int128 p0 = int128(1) << static_cast<int>(k0), p1 = int128(1) << static_cast<int>(k1);
                r = range_mul(a, {p0, p1});
                if (b.lo < 0 || b.hi > 63) r = hull(r, {0, 0});
            }
            return r;
        }
        case BinaryFn::Power:
            if (b.lo < 0) throw std::invalid_argument("Integers to negative integer powers are not allowed.");
            return range_power(a, b);
        case BinaryFn::Gcd:
        case BinaryFn::Lcm: {
            // Both non-negative: gcd up to the larger magnitude (gcd(INT_MIN, 0) is -INT_MIN), lcm
            // up to the product of the magnitudes.
            auto mag = [](IntRange x) { return std::max<int128>(x.hi < 0 ? -x.hi : x.hi, x.lo < 0 ? -x.lo : x.lo); };
            const int128 ma = mag(a), mb = mag(b);
            return f == BinaryFn::Gcd ? IntRange{0, std::max(ma, mb)} : range_mul({0, ma}, {0, mb});
        }
        default: return std::nullopt;
    }
}

// The function's algebra for a result of this kind (StructureResolver.hpp): the table's, but for
// the divisions, where x // 0, x % 0, fmod(x, 0) and 0 // y are 0 for integers and 0 // 0 is nan
// for floats.
structure::BinaryAlgebra algebra_of(const FnInfo& fi, DataType result) {
    if (fi.rule != Rule::Division) return fi.alg;
    const bool exact = is_integer_or_bit(result);
    return {.zero = exact, .absorbs = exact};
}

// NumPy's dtype of f(a, b) before value bounds (the Rule above); no_loop where it has none.
DataType result_dtype(const FnInfo& fi, DataType da, DataType db) {
    const bool exact = is_integer_or_bit(da) && is_integer_or_bit(db);
    const bool complex = is_complex_dtype(da) || is_complex_dtype(db);
    // Signed with uint64: no dtype of NumPy's holds both (its float64 rounds); as for `+`, the
    // values decide: int64 when both operands' values fit it (DType System.md §5.1).
    const bool mixed = exact && ((da == DataType::UINT64 && is_signed_int_dtype(db)) ||
                                 (db == DataType::UINT64 && is_signed_int_dtype(da)));
    auto promoted = [&](promotion::BinaryOp op) {
        return mixed ? DataType::INT64 : promotion::resolve(op, da, db).result_dtype;
    };
    switch (fi.rule) {
        case Rule::Division:
        case Rule::Shift:
        case Rule::Power: {
            if ((fi.rule == Rule::Division && complex) || (fi.rule == Rule::Shift && !exact)) no_loop(fi.fn, da, db);
            // (bool with bool is int8: NumPy has no bool loop for these)
            const DataType r = promoted(fi.rule == Rule::Power ? promotion::BinaryOp::ElementwiseMultiply
                                                               : promotion::BinaryOp::Add);
            return r == DataType::BIT ? DataType::INT8 : r;
        }
        case Rule::FloatPower: return complex ? DataType::COMPLEX_FLOAT64 : DataType::FLOAT64;
        case Rule::Extremum:  // (bool + bool counts in int8; the larger of two bools is a bool)
            return da == DataType::BIT && db == DataType::BIT ? DataType::BIT : promoted(promotion::BinaryOp::Add);
        case Rule::Integer:
            if (!exact || (da == DataType::BIT && db == DataType::BIT)) no_loop(fi.fn, da, db);
            return promoted(promotion::BinaryOp::Add);
        case Rule::Logical: return DataType::BIT;
        case Rule::Float:
            if (complex) no_loop(fi.fn, da, db);
            // Two integers: the wider of the floats holding each (int8 with uint8 is float16);
            // with a float operand, the promoted dtype's float.
            if (exact) return rules::float_dtype(std::max(rules::float_bits_holding(da), rules::float_bits_holding(db)), false);
            return promotion::resolve_float(promotion::resolve(promotion::BinaryOp::Add, da, db).result_dtype);
        case Rule::Ldexp:
            if (complex || !is_integer_or_bit(db) || db == DataType::UINT64) no_loop(fi.fn, da, db);
            return promotion::resolve_float(da);
    }
    throw std::logic_error("binary_function: unknown rule");
}

// logical_and / or / xor: & | ^ of the operands' truth values (x != 0; bool operands as they
// are), the bitwise entry's bits and classes. maximum / minimum of two bools are | and &.
std::unique_ptr<MatrixBase> as_bits(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    auto truth = [](const MatrixBase& m) -> std::unique_ptr<MatrixBase> {
        if (m.get_data_type() == DataType::BIT) return nullptr;
        return compare(m, *ObjectFactory::create_matrix(1, 1, m.get_data_type(), Structure::DENSE, std::string()),
                       CompareOp::Ne);
    };
    std::unique_ptr<MatrixBase> ta, tb;
    {
        const core::Destination::Aside not_the_destination;  // (operands' truth values: not the result)
        ta = truth(a), tb = truth(b);
    }
    return bitwise(ta ? *ta : a, tb ? *tb : b, op);
}

}  // namespace

std::optional<BinaryFn> binary_fn_by_name(std::string_view name) {
    if (name == "mod") return BinaryFn::Remainder;
    for (const auto& x : kFns)
        if (name == x.name) return x.fn;
    return std::nullopt;
}

const char* binary_fn_name(BinaryFn f) { return info(f).name; }

DataType binary_function_dtype(BinaryFn f, DataType a, DataType b) { return result_dtype(info(f), a, b); }

DataType values_dtype(BinaryFn f, std::span<const DataType> dtypes) {
    DataType part[2] = {DataType::UNKNOWN, DataType::UNKNOWN};  // floats, integers and bools
    for (const DataType d : dtypes) {
        DataType& p = part[is_integer_or_bit(d) ? 1 : 0];
        p = p == DataType::UNKNOWN ? d : binary_function_dtype(f, p, d);
    }
    if (part[0] == DataType::UNKNOWN) return part[1];
    if (part[1] == DataType::UNKNOWN) return part[0];
    return binary_function_dtype(f, part[0], part[1]);
}

std::unique_ptr<MatrixBase> binary_function(const MatrixBase& a, const MatrixBase& b, BinaryFn f) {
    if (auto g = block::tilewise({&a, &b}, [&](const auto& t) { return binary_function(*t[0], *t[1], f); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const FnInfo& fi = info(f);
    const DataType da = a.get_data_type(), db = b.get_data_type();
    DataType r = result_dtype(fi, da, db);
    (void)zip::broadcast_shape(a, b, fi.name);
    if (fi.rule == Rule::Logical)
        return as_bits(a, b, f == BinaryFn::LogicalAnd ? BitwiseOp::And : f == BinaryFn::LogicalOr ? BitwiseOp::Or : BitwiseOp::Xor);
    if (r == DataType::BIT)  // (Extremum of two bools)
        return as_bits(a, b, f == BinaryFn::Maximum || f == BinaryFn::Fmax ? BitwiseOp::Or : BitwiseOp::And);

    if (is_integer_or_bit(r) && a.rows() * a.cols() > 0 && b.rows() * b.cols() > 0) {
        const auto ra = int_range(a), rb = int_range(b);
        if (!ra || !rb) throw std::logic_error("binary_function: integer range");
        const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
        if (mixed && (ra->hi > static_cast<int128>(std::numeric_limits<int64_t>::max()) ||
                      rb->hi > static_cast<int128>(std::numeric_limits<int64_t>::max())))
            throw std::overflow_error(std::string(fi.name) + ": a uint64 value past int64 with a signed operand (convert one operand first)");
        if (const auto range = int_result_range(f, *ra, *rb)) {
            const auto dt = bounded_int_dtype(*range, r);
            // (A uint64 result of signed operands: the loop would read them modulo 2^64.)
            if (!dt || (*dt == DataType::UINT64 && (is_signed_int_dtype(da) || is_signed_int_dtype(db))))
                throw std::overflow_error(std::string(fi.name) + ": integer result does not fit int64 (PyCauset does not wrap)");
            r = *dt;
        }
    }
    const structure::BinaryAlgebra alg = algebra_of(fi, r);
    if (zip::runs_transposed(a, b, alg.absorbs)) return binary_function(*a.transpose(), *b.transpose(), f)->transpose();
    const auto rs = zip::result_class(alg, a, b, r, [f](const MatrixBase& x, const MatrixBase& y) { return binary_function(x, y, f); });
    const DataType compute = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    return zip::run(fi.name, a, b, r, rs, [&](const MatrixBase& x, const MatrixBase& y, MatrixBase& out) {
        fi.kernel(f, x, y, out, compute);
    });
}

std::unique_ptr<MatrixBase> scalar_operand(const MatrixBase& a, const ScalarArg& s, std::optional<BinaryFn> f) {
    // (A Python int of ldexp's: an integer whatever the other operand, NumPy's loop for it.)
    const bool integer = f && info(*f).rule == Rule::Ldexp && (s.kind == ScalarArg::Kind::Int || s.beyond_64_bits) &&
                         !is_complex_dtype(a.get_data_type());  // (complex: NumPy's TypeError, no loop, first)
    // A Python int with a bool matrix under a float function: NumPy's default integer (its loop
    // for bool with a weak int is int64's, float64), never int8's float16 (3 digits: np.hypot(B, 2)
    // was float16; the exact functions keep int8, widened by the value as it needs).
    const bool wide = f && info(*f).rule == Rule::Float && a.get_data_type() == DataType::BIT &&
                      s.kind == ScalarArg::Kind::Int && !s.strong;
    const DataType ad = integer || wide ? DataType::INT64 : a.get_data_type();
    if (s.beyond_64_bits && is_integer_or_bit(ad))
        throw std::overflow_error("Python integer out of bounds for " + std::string(dtype_name(ad)));
    DataType d = promotion::scalar_dtype(ad, s);
    if (s.kind == ScalarArg::Kind::Int && !s.strong && is_integer_or_bit(d)) {
        const auto r = int_range(s);
        const auto w = r ? bounded_int_dtype(*r, d) : std::nullopt;
        if (!w) throw std::overflow_error("Python integer out of bounds for int64 / uint64");
        d = *w;
    }
    auto m = ObjectFactory::create_matrix(1, 1, d, Structure::DENSE, std::string());
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        using R = rules::Rules<T>;
        if constexpr (R::is_bool) {
            static_cast<DenseMatrix<bool>&>(*m).set(0, 0, s.as_complex() != std::complex<double>(0.0, 0.0));
        } else if constexpr (R::is_int) {
            T v{};
            if (s.kind == ScalarArg::Kind::Int) v = s.negative ? static_cast<T>(s.i) : static_cast<T>(s.u);
            else v = static_cast<T>(s.as_complex().real());
            static_cast<DenseMatrix<T>&>(*m).data()[0] = v;
        } else {
            static_cast<DenseMatrix<T>&>(*m).data()[0] = R::from_complex(s.as_complex());
        }
    });
    return m;
}

}  // namespace pycauset
