#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/math/DtypeRules.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace pycauset::core {

void refuse_uint64_past_int64() {
    const char* op = operation_name(NameKey());
    throw std::overflow_error((op ? std::string(op) + ": " : std::string()) +
                              "a uint64 value past int64 with a signed operand (convert one operand first)");
}

}  // namespace pycauset::core

namespace pycauset::promotion {

namespace {

// The dtype facts are the rulebook's (DtypeRules.hpp, "by dtype"): widths in bits.
// Under-promotion within floats: of float32 and float64 the smaller wins (float32's range and
// seven digits are enough for the work, at half the memory). Half precision does not win: it
// rounds to three digits and ends at 65,504, so float16 with a wider float is the wider one,
// as in NumPy. (0: no float yet.)
inline int narrower_float(int x, int y) {
    const int lo = std::min(x, y), hi = std::max(x, y);
    return lo <= 16 ? hi : lo;
}

// What a dtype brings to a common one, by dtype, read once from the rulebook.
struct Facts {
    int float_bits, holding, signed_bits, unsigned_bits;
    bool complex;
};
constexpr auto kFacts = [] {
    std::array<Facts, 32> t{};
    for (size_t k = 0; k < t.size(); ++k) {
        const auto d = static_cast<DataType>(k);
        const bool with_sign = is_signed_int_dtype(d);
        t[k] = {rules::float_part_bits(d), rules::float_bits_holding(d), with_sign ? rules::int_bits(d) : 0,
                with_sign ? 0 : rules::int_bits(d), is_complex_dtype(d)};
    }
    return t;
}();

// What common() keeps of the dtypes it has seen: the answer does not depend on their order.
struct Seen {
    int float_bits = 0;     // the floats' common part width (0: none)
    int holding = 0;        // the float width holding every integer and bool, each on its own
    int signed_bits = 0, unsigned_bits = 0;
    bool complex = false;
    DataType only = DataType::UNKNOWN;  // the one dtype seen so far (one dtype alone is itself)
    bool any = false;

    void add(DataType d) {
        if (d == DataType::UNKNOWN) throw std::invalid_argument("promotion: UNKNOWN dtype");
        if (d == only) return;
        only = any ? DataType::UNKNOWN : d;
        any = true;
        const Facts& f = kFacts[static_cast<size_t>(d)];
        float_bits = narrower_float(float_bits, f.float_bits);
        holding = std::max(holding, f.holding);
        signed_bits = std::max(signed_bits, f.signed_bits);
        unsigned_bits = std::max(unsigned_bits, f.unsigned_bits);
        complex = complex || f.complex;
    }
    // The dtype holding them all; UNKNOWN for a signed integer with uint64.
    DataType dtype() const {
        if (only != DataType::UNKNOWN) return only;
        if (float_bits) return rules::float_dtype(std::max(float_bits, holding), complex);
        if (!signed_bits) return unsigned_bits ? rules::int_dtype(false, unsigned_bits) : DataType::BIT;
        return rules::int_dtype(true, std::max(signed_bits, 2 * unsigned_bits));
    }
};

[[noreturn]] void no_common_integer(std::span<const Operand> list) {
    // (Which dtypes, and what to do: the first operand of each kind, in their order.)
    std::string names;
    bool seen[2] = {false, false};
    for (const Operand& x : list)
        if ((x.dtype == DataType::UINT64 || is_signed_int_dtype(x.dtype)) && !seen[is_signed_int_dtype(x.dtype)]) {
            seen[is_signed_int_dtype(x.dtype)] = true;
            names += (names.empty() ? "" : " and ") + std::string(dtype_name(x.dtype));
        }
    throw std::invalid_argument("no integer dtype holds both " + names + " (NumPy would give float64, which rounds above "
                                "2**53); convert one operand first, e.g. to int64 or float64");
}

}  // namespace

DataType common(std::span<const Operand> list, const FitsInt64& fits) {
    Seen seen;
    bool numbers = false;
    for (const Operand& x : list) {
        if (x.number) numbers = true;
        else seen.add(x.dtype);
    }
    const bool typed = seen.any;
    if (!typed && !numbers) throw std::invalid_argument("promotion::common: no operands");
    DataType d = seen.dtype();
    if (numbers) {  // each against what the others are together (numbers alone, and signed with uint64: int64)
        const DataType others = typed && d != DataType::UNKNOWN ? d : kInt;
        for (const Operand& x : list)
            if (x.number) seen.add(scalar_dtype(others, *x.number));
        d = seen.dtype();
    }
    if (d != DataType::UNKNOWN) return d;
    if (!fits) no_common_integer(list);
    for (size_t k = 0; k < list.size(); ++k)
        if (list[k].dtype == DataType::UINT64 && !fits(k)) core::refuse_uint64_past_int64();
    return kInt;
}

bool joins_as(DataType d, DataType into) {
    const int from = rules::float_part_bits(d);
    if (from && rules::float_part_bits(into) >= from && (is_complex_dtype(into) || !is_complex_dtype(d))) return true;
    const Operand pair[] = {d, into};
    return common(pair) == into;
}

Decision resolve(BinaryOp op, DataType a, DataType b) {
    const bool exact = is_integer_or_bit(a) && is_integer_or_bit(b);
    // Division of integers/bits yields a float that must hold both operand types:
    // float32 at least (int8/int16/bit), float64 for 32/64-bit integers.
    // (int32 / int32 must not lose precision to float32.)
    if (op == BinaryOp::Divide && exact)
        return {rules::float_dtype(std::max({32, rules::float_bits_holding(a), rules::float_bits_holding(b)}), false)};
    // bool +- bool counts in int8: every value is in [-1, 2]. Products count up to the inner
    // dimension: int32 here, the value bounds narrowing where they prove less (C @ C by n).
    if (a == DataType::BIT && b == DataType::BIT && op != BinaryOp::ElementwiseMultiply)
        return {op == BinaryOp::Add || op == BinaryOp::Subtract ? kCounted : DataType::INT32};
    if (a == b) return {a};
    Seen seen;  // (common() of the two: every arithmetic call resolves its pair)
    seen.add(a);
    seen.add(b);
    Decision d{seen.dtype()};
    if (d.result_dtype == DataType::UNKNOWN) no_common_integer(std::array<Operand, 2>{a, b});
    if (is_real_float_dtype(a) && is_real_float_dtype(b) &&
        rules::float_part_bits(d.result_dtype) < std::max(rules::float_part_bits(a), rules::float_part_bits(b))) {
        d.float_underpromotion = true;
        d.chosen_float_dtype = d.result_dtype;
    }
    return d;
}

DataType resolve_exact(BinaryOp op, DataType a, DataType b) {
    return op != BinaryOp::Divide && uint64_with_signed(a, b) ? kInt : resolve(op, a, b).result_dtype;
}

DataType python_int_dtype(const ScalarArg& s) {
    return s.negative || s.u <= static_cast<uint64_t>(INT64_MAX) ? kInt : DataType::UINT64;
}

// The dtype a scalar takes part as (one promotion rule for matrix (+) matrix
// and matrix (+) scalar). A NumPy scalar is an operand of its own dtype (NumPy 2, NEP 50:
// "strong"). A Python scalar is weak: it takes the matrix's dtype within its kind; a Python
// float with an integer matrix is float64 and a Python complex with a real matrix is the
// complex of its precision (complex128 for integers; complex64 for float16, as NumPy has no
// half-precision complex: catalog 305), as in NumPy. A Python int with a bool
// matrix is int8 (int32 before): the value bounds widen the
// result as far as the scalar needs (C * 2 is int8, C * 300 int16), never wrapping. Where no value
// bounds follow (`bounded` false: a float function, np.hypot(B, 2)) it is NumPy's int64, whose
// float is float64 (int8's is float16).
DataType scalar_dtype(DataType a, const ScalarArg& s, bool bounded) {
    if (s.strong) return s.strong_dtype;
    switch (s.kind) {
        case ScalarArg::Kind::Int:
            return a == DataType::BIT ? (bounded ? kCounted : kInt) : a;
        case ScalarArg::Kind::Float:
            return is_integer_or_bit(a) ? DataType::FLOAT64 : is_complex_dtype(a) ? rules::float_dtype(rules::float_part_bits(a), false) : a;
        case ScalarArg::Kind::Complex:
            return is_complex_dtype(a)        ? a
                   : is_real_float_dtype(a) ? rules::float_dtype(std::max(32, rules::float_part_bits(a)), true)
                                            : DataType::COMPLEX128;
    }
    return a;
}


DataType resolve_scalar(ScalarOpKind op, DataType a, const ScalarArg& s) {
    // The matrix rules (promotion::resolve) with the scalar as an operand: within-float
    // under-promotion applies to NumPy scalars too (a scalar never widens a matrix:
    // float16 M + np.float32(1) is float16), signed (+) uint64 is exact in int64 or uint64 (value
    // bounds; an element that fits neither raises), and integer
    // division gives float32 for 8/16-bit operands (int8 M / 1 was float64).
    const DataType b = scalar_dtype(a, s);
    BinaryOp bop = BinaryOp::Add;
    switch (op) {
        case ScalarOpKind::Add: bop = BinaryOp::Add; break;
        case ScalarOpKind::Sub: case ScalarOpKind::RSub: bop = BinaryOp::Subtract; break;
        case ScalarOpKind::Mul: bop = BinaryOp::ElementwiseMultiply; break;
        case ScalarOpKind::TrueDiv: case ScalarOpKind::RTrueDiv: bop = BinaryOp::Divide; break;
    }
    if (a == DataType::BIT && b == DataType::BIT && bop == BinaryOp::ElementwiseMultiply) return DataType::BIT;
    // An integer or bool matrix divided by (or dividing) a Python int is float64, as in NumPy (the maintainer's choice):
    // bool counting results are int8, and
    // the 8 / 16-bit rule (float32, below) made (C - C.T) / 2 and C / 3 float32, losing the
    // precision and the lazy float64 views they had as int32. Two integer arrays (or a NumPy
    // scalar) of 8 / 16 bits keep that rule.
    if (bop == BinaryOp::Divide && !s.strong && s.kind == ScalarArg::Kind::Int && is_integer_or_bit(a))
        return DataType::FLOAT64;
    return resolve(bop, a, b).result_dtype;
}

DataType resolve_power(DataType a, const ScalarArg& s) {
    if (a == DataType::BIT && s.kind == ScalarArg::Kind::Int && (!s.strong || s.strong_dtype == DataType::BIT))
        return DataType::INT8;
    return resolve_int_loop(resolve_scalar(ScalarOpKind::Mul, a, s));
}

DataType resolve_binary_fn(FnRule rule, DataType da, DataType db) {
    const bool exact = is_integer_or_bit(da) && is_integer_or_bit(db);
    const bool complex = is_complex_dtype(da) || is_complex_dtype(db);
    // Signed with uint64: no dtype of NumPy's holds both (its float64 rounds); as for `+`, the
    // values decide: int64 when both operands' values fit it (DType System.md §5.1).
    auto promoted = [&](BinaryOp op) { return resolve_exact(op, da, db); };
    switch (rule) {
        case FnRule::Division:
        case FnRule::Shift:
        case FnRule::Power: {
            if ((rule == FnRule::Division && complex) || (rule == FnRule::Shift && !exact)) return DataType::UNKNOWN;
            return resolve_int_loop(promoted(rule == FnRule::Power ? BinaryOp::ElementwiseMultiply : BinaryOp::Add));
        }
        case FnRule::FloatPower: return complex ? DataType::COMPLEX128 : DataType::FLOAT64;
        case FnRule::Extremum:  // (one of the two values: their common dtype)
            return common(std::array<Operand, 2>{da, db}, [](size_t) { return true; });
        case FnRule::Integer:
            if (!exact || (da == DataType::BIT && db == DataType::BIT)) return DataType::UNKNOWN;
            return promoted(BinaryOp::Add);
        case FnRule::Logical: return kTruth;
        case FnRule::Float:
            if (complex) return DataType::UNKNOWN;
            // Two integers: the wider of the floats holding each (int8 with uint8 is float16);
            // with a float operand, the promoted dtype's float.
            if (exact) return rules::float_dtype(std::max(rules::float_bits_holding(da), rules::float_bits_holding(db)), false);
            return resolve_float(resolve(BinaryOp::Add, da, db).result_dtype);
        case FnRule::Ldexp:
            if (complex || !is_integer_or_bit(db) || db == DataType::UINT64) return DataType::UNKNOWN;
            return resolve_float(da);
    }
    throw std::logic_error("resolve_binary_fn: unknown rule");
}

DataType resolve_number(FnRule rule, DataType a, const ScalarArg& s) {
    switch (rule) {
        case FnRule::Logical: return kTruth;
        case FnRule::FloatPower: return resolve_binary_fn(rule, a, scalar_dtype(a, s));
        case FnRule::Float:
            if (!s.strong && s.kind == ScalarArg::Kind::Int) return resolve_float(scalar_dtype(a, s, false));
            break;
        default: break;
    }
    return scalar_dtype(a, s);
}

DataType resolve_linalg(DataType a, DataType b) {
    auto single = [](DataType d) { return rules::float_part_bits(d) == 16 || rules::float_part_bits(d) == 32; };
    return rules::float_dtype(single(a) && single(b) ? 32 : 64, is_complex_dtype(a) || is_complex_dtype(b));
}

DataType resolve_linalg_double(DataType d) { return rules::float_dtype(64, is_complex_dtype(d)); }

DataType resolve_product_with_double(DataType d) {
    return resolve(BinaryOp::MatrixVectorMultiply, d, DataType::FLOAT64).result_dtype;
}

DataType resolve_reduction(DataType d, bool complex) {
    return (complex ? is_complex_dtype(d) : is_real_float_dtype(d)) ? d : rules::float_dtype(64, complex);
}

DataType resolve_real(DataType d) {
    return rules::float_part_bits(d) ? rules::float_dtype(rules::float_part_bits(d), false) : DataType::FLOAT64;
}

DataType resolve_complex(DataType d) {
    return rules::float_part_bits(d) ? rules::float_dtype(rules::float_part_bits(d), true) : DataType::COMPLEX128;
}

DataType resolve_int_loop(DataType d) { return d == DataType::BIT ? kCounted : d; }

DataType resolve_float(DataType d) {
    return is_integer_or_bit(d) ? rules::float_dtype(rules::float_bits_holding(d), false) : d;
}

DataType resolve_accumulate(DataType d) {
    if (is_unsigned_int_dtype(d)) return DataType::UINT64;
    return is_integer_or_bit(d) ? DataType::INT64 : d;
}

DataType resolve_compare(DataType a, DataType b) {
    using D = DataType;
    auto in_single = [](D d) {  // every value exactly a float32 (complex64)
        return d == D::BIT || d == D::INT8 || d == D::INT16 || d == D::UINT8 || d == D::UINT16 || d == D::FLOAT16 ||
               d == D::FLOAT32 || d == D::COMPLEX64;
    };
    if (is_complex_dtype(a) || is_complex_dtype(b))
        return in_single(a) && in_single(b) ? D::COMPLEX64 : D::COMPLEX128;
    if (is_real_float_dtype(a) || is_real_float_dtype(b)) return in_single(a) && in_single(b) ? D::FLOAT32 : D::FLOAT64;
    auto unsigned_like = [](D d) { return d == D::BIT || d == D::UINT8 || d == D::UINT16 || d == D::UINT32 || d == D::UINT64; };
    if (a == D::UINT64 || b == D::UINT64) return unsigned_like(a) && unsigned_like(b) ? D::UINT64 : D::UNKNOWN;
    auto bits = [](D d) {  // the signed width holding d (bool: 8; an unsigned width w: 2w)
        if (d == D::BIT) return 8;
        const int w = rules::int_bits(d);
        return is_unsigned_int_dtype(d) ? std::min(2 * w, 64) : w;
    };
    const int w = std::max(bits(a), bits(b));
    return w == 8 ? D::INT8 : w == 16 ? D::INT16 : w == 32 ? D::INT32 : D::INT64;
}

} // namespace pycauset::promotion
