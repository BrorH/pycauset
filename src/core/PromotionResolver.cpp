#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/DtypeRules.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pycauset::promotion {

namespace {

// The dtype facts are the rulebook's (DtypeRules.hpp, "by dtype"): widths in bits.
inline uint8_t int_rank_bits(DataType dt) { return static_cast<uint8_t>(rules::int_bits(dt)); }
inline uint8_t float_rank(DataType dt) { return static_cast<uint8_t>(rules::float_part_bits(dt)); }
// Cross-kind (int with float) results must hold the integer operand's values, otherwise
// e.g. int32(100000) + float16 silently overflows to inf. Under-promotion still applies
// *within* floats (float32 with float64 -> float32).
inline uint8_t float_rank_for_int(DataType dt) { return static_cast<uint8_t>(rules::float_bits_holding(dt)); }

inline uint8_t round_up_int_bits(uint8_t bits) {
    if (bits <= 8) return 8;
    if (bits <= 16) return 16;
    if (bits <= 32) return 32;
    if (bits <= 64) return 64;
    return 0;
}

inline DataType smallest_float(DataType a, DataType b) {
    // Caller guarantees at least one is float. Half precision is the exception to "the smaller
    // one": with a wider float the result is the wider one (choose_rank).
    if (a == DataType::FLOAT16 && b == DataType::FLOAT16) return DataType::FLOAT16;
    if (a == DataType::FLOAT16) return b;
    if (b == DataType::FLOAT16) return a;
    if (a == DataType::FLOAT32 || b == DataType::FLOAT32) return DataType::FLOAT32;
    return DataType::FLOAT64;
}

inline DataType largest_float(DataType a, DataType b) {
    // Caller guarantees both are float.
    if (a == DataType::FLOAT64 || b == DataType::FLOAT64) return DataType::FLOAT64;
    if (a == DataType::FLOAT32 || b == DataType::FLOAT32) return DataType::FLOAT32;
    return DataType::FLOAT16;
}

// Under-promotion within floats: of float32 and float64 the smaller wins (float32's range and
// seven digits are enough for the work, at half the memory). Half precision does not win: it
// rounds to three digits and ends at 65,504, so float16 with a wider float is the wider one,
// as in NumPy.
inline uint8_t choose_rank(uint8_t ra, uint8_t rb) {
    const uint8_t lo = std::min(ra, rb), hi = std::max(ra, rb);
    return lo == 16 ? hi : lo;
}
}

Decision resolve(BinaryOp op, DataType a, DataType b) {
    if (a == DataType::UNKNOWN || b == DataType::UNKNOWN) {
        throw std::invalid_argument("promotion::resolve: UNKNOWN dtype");
    }

    // Complex dominates real float/int/bit for every op. Precision rule: the narrowest
    // participating float precision; an int/bit operand raises the floor to the float that
    // holds it (DType System 4.3).
    if (is_complex_dtype(a) || is_complex_dtype(b)) {
        const uint8_t ra = float_rank(a);
        const uint8_t rb = float_rank(b);
        const uint8_t r = (ra && rb) ? choose_rank(ra, rb)
                                     : static_cast<uint8_t>(std::max({ra, rb, float_rank_for_int(a), float_rank_for_int(b)}));
        return Decision{rules::float_dtype(r, true), false, DataType::UNKNOWN};
    }

    // Fundamental kind rule: float dominates.
    if (is_real_float_dtype(a) || is_real_float_dtype(b)) {
        Decision d;
        if (is_real_float_dtype(a) && is_real_float_dtype(b)) {
            d.result_dtype = smallest_float(a, b);

            // Underpromotion is only meaningful for mixed-float ops.
            if (a != b) {
                const DataType max_dt = largest_float(a, b);
                d.float_underpromotion = (d.result_dtype != max_dt);
                if (d.float_underpromotion) {
                    d.chosen_float_dtype = d.result_dtype;
                }
            }
            return d;
        }

        // Only one side is a real float: the result float must also be able to hold the
        // integer operand's values, otherwise e.g. int32 + float16 -> inf.
        const DataType f = is_real_float_dtype(a) ? a : b;
        const DataType other = is_real_float_dtype(a) ? b : a;
        const uint8_t r = std::max(float_rank(f), float_rank_for_int(other));
        d.result_dtype = rules::float_dtype(r, false);
        return d;
    }

    // Division of integers/bits yields a float that must hold both operand types:
    // float32 at least (int8/int16/bit), float64 for 32/64-bit integers.
    // (int32 / int32 must not lose precision to float32.)
    if (op == BinaryOp::Divide) {
        const uint8_t need = std::max<uint8_t>(32, std::max(float_rank_for_int(a), float_rank_for_int(b)));
        return Decision{rules::float_dtype(need, false), false, DataType::UNKNOWN};
    }

    // Fundamental kind rule: integer dominates bit for numeric ops.
    if (is_int_dtype(a) || is_int_dtype(b)) {
        // NOTE: bit×bit reduction/count ops are handled in the bit×bit section below
        // and intentionally produce int32 for practical count semantics.
        if ((a == DataType::BIT)) {
            return Decision{b, false, DataType::UNKNOWN};
        }
        if ((b == DataType::BIT)) {
            return Decision{a, false, DataType::UNKNOWN};
        }

        const bool a_signed = is_signed_int_dtype(a);
        const bool b_signed = is_signed_int_dtype(b);
        const uint8_t a_bits = int_rank_bits(a);
        const uint8_t b_bits = int_rank_bits(b);

        if (a_bits == 0 || b_bits == 0) {
            throw std::invalid_argument("promotion::resolve: invalid integer dtype");
        }

        // Same signedness: widen within that family.
        if (a_signed == b_signed) {
            const uint8_t bits = static_cast<uint8_t>(std::max(a_bits, b_bits));
            return Decision{rules::int_dtype(a_signed, bits), false, DataType::UNKNOWN};
        }

        // Mixed signed/unsigned: choose a signed type that can represent:
        // - all values of the unsigned operand (needs signed_bits - 1 >= unsigned_bits)
        // - and all values of the signed operand.
        const uint8_t signed_bits = a_signed ? a_bits : b_bits;
        const uint8_t unsigned_bits = a_signed ? b_bits : a_bits;
        const uint8_t required_signed_bits = static_cast<uint8_t>(std::max<uint8_t>(signed_bits, unsigned_bits + 1));

        const uint8_t rounded_signed_bits = round_up_int_bits(required_signed_bits);
        if (rounded_signed_bits == 0) {
            // There is no integer dtype that can represent both int64 and uint64 ranges.
            // Which dtypes, and what to do (it named an internal function).
            throw std::invalid_argument(std::string("no integer dtype holds both ") + dtype_name(a) + " and " +
                                        dtype_name(b) + " (NumPy would give float64, which rounds above 2**53); "
                                        "convert one operand first, e.g. to int64 or float64");
        }

        return Decision{rules::int_dtype(true, rounded_signed_bits), false, DataType::UNKNOWN};
    }

    // Both are bit.
    if ((a == DataType::BIT) && (b == DataType::BIT)) {
        switch (op) {
            // bool +- bool counts in int8: every value is in [-1, 2]. Products count up to the inner dimension: int32 here, the value bounds
            // narrowing where they prove less (C @ C by n).
            case BinaryOp::Add:
            case BinaryOp::Subtract:
                return Decision{kCounted, false, DataType::UNKNOWN};
            case BinaryOp::Matmul:
            case BinaryOp::MatrixVectorMultiply:
            case BinaryOp::VectorMatrixMultiply:
                return Decision{DataType::INT32, false, DataType::UNKNOWN};
            case BinaryOp::ElementwiseMultiply:
                return Decision{DataType::BIT, false, DataType::UNKNOWN};
            case BinaryOp::Divide:
                break;  // unreachable: integer / bit division is decided above (float32 / float64)
        }
    }

    throw std::invalid_argument("promotion::resolve: unsupported dtype combination");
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
        case FnRule::Extremum:  // (bool + bool counts in int8; the larger of two bools is a bool)
            return da == DataType::BIT && db == DataType::BIT ? DataType::BIT : promoted(BinaryOp::Add);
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

DataType compute_dtype_for(DataType result, DataType operand, Compute kind) {
    if ((result == DataType::UINT8 || result == DataType::UINT16) && (is_real_float_dtype(operand) || is_complex_dtype(operand)))
        return DataType::INT32;
    // An unsigned result from integers: computed in it (the result fits; + - * and the casts are
    // exact modulo 2^bits).
    if (is_unsigned_int_dtype(result) && kind != Compute::Math && is_integer_or_bit(operand))
        return result;
    if (result == DataType::UINT64) return result;
    const bool narrow_operand = operand == DataType::FLOAT16 || operand == DataType::FLOAT32 || operand == DataType::COMPLEX64;
    const bool wide = kind == Compute::Mixed || (kind == Compute::Convert && !narrow_operand);
    if (wide && result == DataType::FLOAT16) return DataType::FLOAT64;
    return rules::compute_dtype(result);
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
