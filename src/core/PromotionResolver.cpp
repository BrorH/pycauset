#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pycauset::promotion {

namespace {

inline uint8_t int_rank_bits(DataType dt) {
    switch (dt) {
        case DataType::INT8:
        case DataType::UINT8:
            return 8;
        case DataType::INT16:
        case DataType::UINT16:
            return 16;
        case DataType::INT32:
        case DataType::UINT32:
            return 32;
        case DataType::INT64:
        case DataType::UINT64:
            return 64;
        default:
            return 0;
    }
}

inline DataType signed_from_bits(uint8_t bits) {
    switch (bits) {
        case 8:
            return DataType::INT8;
        case 16:
            return DataType::INT16;
        case 32:
            return DataType::INT32;
        case 64:
            return DataType::INT64;
        default:
            throw std::invalid_argument("promotion::resolve: invalid signed int width");
    }
}

inline DataType unsigned_from_bits(uint8_t bits) {
    switch (bits) {
        case 8:
            return DataType::UINT8;
        case 16:
            return DataType::UINT16;
        case 32:
            return DataType::UINT32;
        case 64:
            return DataType::UINT64;
        default:
            throw std::invalid_argument("promotion::resolve: invalid unsigned int width");
    }
}

inline uint8_t round_up_int_bits(uint8_t bits) {
    if (bits <= 8) return 8;
    if (bits <= 16) return 16;
    if (bits <= 32) return 32;
    if (bits <= 64) return 64;
    return 0;
}

inline uint8_t float_rank(DataType dt) {
    switch (dt) {
        case DataType::FLOAT16:
        case DataType::COMPLEX_FLOAT16:
            return 16;
        case DataType::FLOAT32:
        case DataType::COMPLEX_FLOAT32:
            return 32;
        case DataType::FLOAT64:
        case DataType::COMPLEX_FLOAT64:
            return 64;
        default:
            return 0;
    }
}

// Smallest float rank (16/32/64) that can represent every value of an integer/bit
// dtype. Cross-kind (int with float) results must be at least this wide, otherwise
// e.g. int32(100000) + float16 silently overflows to inf. Under-promotion
// still applies *within* floats (float32 with float64 -> float32).
inline uint8_t float_rank_for_int(DataType dt) {
    switch (dt) {
        case DataType::BIT:
        case DataType::INT8:
        case DataType::UINT8:
            return 16;
        case DataType::INT16:
        case DataType::UINT16:
            return 32;
        case DataType::INT32:
        case DataType::UINT32:
        case DataType::INT64:
        case DataType::UINT64:
            return 64;
        default:
            return 0;
    }
}

inline DataType real_float_from_rank(uint8_t r) {
    return r <= 16 ? DataType::FLOAT16 : (r <= 32 ? DataType::FLOAT32 : DataType::FLOAT64);
}

inline DataType complex_from_rank(uint8_t r) {
    switch (r) {
        case 16:
            return DataType::COMPLEX_FLOAT16;
        case 32:
            return DataType::COMPLEX_FLOAT32;
        case 64:
            return DataType::COMPLEX_FLOAT64;
        default:
            throw std::invalid_argument("promotion::resolve: invalid float rank for complex");
    }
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
        return Decision{complex_from_rank(r), false, DataType::UNKNOWN};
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
        d.result_dtype = real_float_from_rank(r);
        return d;
    }

    // Division of integers/bits yields a float that must hold both operand types:
    // float32 at least (int8/int16/bit), float64 for 32/64-bit integers.
    // (int32 / int32 must not lose precision to float32.)
    if (op == BinaryOp::Divide) {
        const uint8_t need = std::max<uint8_t>(32, std::max(float_rank_for_int(a), float_rank_for_int(b)));
        return Decision{real_float_from_rank(need), false, DataType::UNKNOWN};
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
            return Decision{a_signed ? signed_from_bits(bits) : unsigned_from_bits(bits), false, DataType::UNKNOWN};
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

        return Decision{signed_from_bits(rounded_signed_bits), false, DataType::UNKNOWN};
    }

    // Both are bit.
    if ((a == DataType::BIT) && (b == DataType::BIT)) {
        switch (op) {
            // bool +- bool counts in int8: every value is in [-1, 2]. Products count up to the inner dimension: int32 here, the value bounds
            // narrowing where they prove less (C @ C by n).
            case BinaryOp::Add:
            case BinaryOp::Subtract:
                return Decision{DataType::INT8, false, DataType::UNKNOWN};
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

namespace {

DataType complex_of(DataType real_float) {
    switch (real_float) {
        case DataType::FLOAT16: return DataType::COMPLEX_FLOAT16;
        case DataType::FLOAT32: return DataType::COMPLEX_FLOAT32;
        default: return DataType::COMPLEX_FLOAT64;
    }
}

DataType real_of(DataType c) {
    return c == DataType::COMPLEX_FLOAT16 ? DataType::FLOAT16
         : c == DataType::COMPLEX_FLOAT32 ? DataType::FLOAT32 : DataType::FLOAT64;
}

// The dtype a scalar takes part as (one promotion rule for matrix (+) matrix
// and matrix (+) scalar). A NumPy scalar is an operand of its own dtype (NumPy 2, NEP 50:
// "strong"). A Python scalar is weak: it takes the matrix's dtype within its kind; a Python
// float with an integer matrix is float64 and a Python complex with a real matrix is the
// complex of its precision (complex128 for integers), as in NumPy. A Python int with a bool
// matrix is int8 (int32 before): the value bounds widen the
// result as far as the scalar needs (C * 2 is int8, C * 300 int16), never wrapping.
DataType scalar_operand_dtype(DataType a, const ScalarArg& s) {
    if (s.strong) return s.strong_dtype;
    switch (s.kind) {
        case ScalarArg::Kind::Int:
            return a == DataType::BIT ? DataType::INT8 : a;
        case ScalarArg::Kind::Float:
            return is_integer_or_bit(a) ? DataType::FLOAT64 : is_complex_dtype(a) ? real_of(a) : a;
        case ScalarArg::Kind::Complex:
            return is_complex_dtype(a) ? a : is_real_float_dtype(a) ? complex_of(a) : DataType::COMPLEX_FLOAT64;
    }
    return a;
}

}  // namespace

DataType resolve_scalar(ScalarOpKind op, DataType a, const ScalarArg& s) {
    // The matrix rules (promotion::resolve) with the scalar as an operand: within-float
    // under-promotion applies to NumPy scalars too (a scalar never widens a matrix:
    // float16 M + np.float32(1) is float16), signed (+) uint64 is exact in int64 or uint64 (value
    // bounds; an element that fits neither raises), and integer
    // division gives float32 for 8/16-bit operands (int8 M / 1 was float64).
    const DataType b = scalar_operand_dtype(a, s);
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
    const DataType r = resolve_scalar(ScalarOpKind::Mul, a, s);
    return r == DataType::BIT ? DataType::INT8 : r;
}

DataType resolve_float(DataType d) {
    switch (d) {
        case DataType::BIT: case DataType::INT8: case DataType::UINT8: return DataType::FLOAT16;
        case DataType::INT16: case DataType::UINT16: return DataType::FLOAT32;
        case DataType::INT32: case DataType::INT64: case DataType::UINT32: case DataType::UINT64: return DataType::FLOAT64;
        default: return d;
    }
}

DataType compute_dtype_for(DataType result, DataType operand, Compute kind) {
    if ((result == DataType::UINT8 || result == DataType::UINT16) && (is_real_float_dtype(operand) || is_complex_dtype(operand)))
        return DataType::INT32;
    // An unsigned result from integers: computed in it (the result fits; + - * and the casts are
    // exact modulo 2^bits).
    if (is_unsigned_int_dtype(result) && kind != Compute::Math && is_integer_or_bit(operand))
        return result;
    if (result == DataType::UINT64) return result;
    const bool narrow_operand = operand == DataType::FLOAT16 || operand == DataType::FLOAT32 ||
                                operand == DataType::COMPLEX_FLOAT16 || operand == DataType::COMPLEX_FLOAT32;
    const bool wide = kind == Compute::Mixed || (kind == Compute::Convert && !narrow_operand);
    if (wide && result == DataType::FLOAT16) return DataType::FLOAT64;
    if (wide && result == DataType::COMPLEX_FLOAT16) return DataType::COMPLEX_FLOAT64;
    return compute_dtype(result);
}

DataType resolve_compare(DataType a, DataType b) {
    using D = DataType;
    auto in_single = [](D d) {  // every value exactly a float32 (complex64)
        return d == D::BIT || d == D::INT8 || d == D::INT16 || d == D::UINT8 || d == D::UINT16 || d == D::FLOAT16 ||
               d == D::FLOAT32 || d == D::COMPLEX_FLOAT16 || d == D::COMPLEX_FLOAT32;
    };
    if (is_complex_dtype(a) || is_complex_dtype(b))
        return in_single(a) && in_single(b) ? D::COMPLEX_FLOAT32 : D::COMPLEX_FLOAT64;
    if (is_real_float_dtype(a) || is_real_float_dtype(b)) return in_single(a) && in_single(b) ? D::FLOAT32 : D::FLOAT64;
    auto unsigned_like = [](D d) { return d == D::BIT || d == D::UINT8 || d == D::UINT16 || d == D::UINT32 || d == D::UINT64; };
    if (a == D::UINT64 || b == D::UINT64) return unsigned_like(a) && unsigned_like(b) ? D::UINT64 : D::UNKNOWN;
    auto bits = [](D d) {  // the signed width holding d
        switch (d) {
            case D::BIT:
            case D::INT8: return 8;
            case D::UINT8:
            case D::INT16: return 16;
            case D::UINT16:
            case D::INT32: return 32;
            default: return 64;
        }
    };
    const int w = std::max(bits(a), bits(b));
    return w == 8 ? D::INT8 : w == 16 ? D::INT16 : w == 32 ? D::INT32 : D::INT64;
}

} // namespace pycauset::promotion
