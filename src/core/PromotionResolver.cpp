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
            throw std::invalid_argument("resolve_promotion: invalid signed int width");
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
            throw std::invalid_argument("resolve_promotion: invalid unsigned int width");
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
            throw std::invalid_argument("resolve_promotion: invalid float rank for complex");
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
// as in NumPy (maintainer, 2026-12-05).
inline uint8_t choose_rank(uint8_t ra, uint8_t rb) {
    const uint8_t lo = std::min(ra, rb), hi = std::max(ra, rb);
    return lo == 16 ? hi : lo;
}
}

Decision resolve(BinaryOp op, DataType a, DataType b) {
    if (a == DataType::UNKNOWN || b == DataType::UNKNOWN) {
        throw std::invalid_argument("resolve_promotion: UNKNOWN dtype");
    }

    // Complex dominates real float/int/bit for every op. Precision rule: the narrowest
    // participating float precision; an int/bit operand raises the floor to the float that
    // holds it (DType System 4.3). (One branch: it was written twice, once per op group,
    // with an unreachable fallback.)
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
    // float32 at least (int8/int16/bit), float64 for 32/64-bit integers. (Previously
    // always float32, contradicting the comment here, so int32 / int32 lost precision.)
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
            throw std::invalid_argument("resolve_promotion: invalid integer dtype");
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
            // bool +- bool counts in int8: every value is in [-1, 2] (int32
            // before). Products count up to the inner dimension: int32 here, the value bounds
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

    throw std::invalid_argument("resolve_promotion: unsupported dtype combination");
}

} // namespace pycauset::promotion
