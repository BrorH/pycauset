#pragma once

#include <cstdint>

namespace pycauset {

// How a matrix or vector stores its elements. Independent of the element type (DataType):
// a causal matrix is TRIANGULAR with DataType::BIT.
enum class Structure : uint32_t {
    UNKNOWN = 0,
    DENSE = 1,
    TRIANGULAR = 2,      // packed upper triangle, with or without the diagonal (has_diagonal); transposed views read as lower
    DIAGONAL = 3,
    IDENTITY = 4,
    SYMMETRIC = 5,       // packed upper triangle, A == A^T
    ANTISYMMETRIC = 6,   // packed strict upper triangle, A == -A^T
    VECTOR = 7,
    HERMITIAN = 9,       // packed upper triangle, A == A^H (complex dtypes)
    SKEW_HERMITIAN = 10, // packed upper triangle, A == -A^H (complex dtypes)
    BLOCK = 11           // a grid of other matrices (matrix/BlockMatrix.hpp)
};

enum class DataType : uint32_t {
    UNKNOWN = 0,
    BIT = 1,
    INT32 = 2,
    FLOAT64 = 3,
    FLOAT16 = 4,
    FLOAT32 = 5,
    INT16 = 6,
    // (7: complex_float16, removed)
    COMPLEX64 = 8,
    COMPLEX128 = 9,
    // (Files store dtype names, not these numbers.)
    INT8 = 10,
    INT64 = 11,
    UINT8 = 12,
    UINT16 = 13,
    UINT32 = 14,
    UINT64 = 15
};

// Canonical dtype names (match python/pycauset/_internal/dtypes.py), indexed by DataType's value:
// the one name table (file prefixes, messages, parse_dtype_name).
constexpr const char* dtype_name(DataType dt) {
    constexpr const char* names[] = {"unknown",         "bool",            "int32",           "float64",
                                     "float16",         "float32",         "int16",           "unknown",
                                     "complex64", "complex128", "int8",            "int64",
                                     "uint8",           "uint16",          "uint32",          "uint64"};
    const auto i = static_cast<uint32_t>(dt);
    return i < sizeof(names) / sizeof(names[0]) ? names[i] : "unknown";
}

// Kind predicates: the one definition (six files had their own copies).
constexpr bool is_complex_dtype(DataType d) {
    return d == DataType::COMPLEX64 || d == DataType::COMPLEX128;
}
constexpr bool is_real_float_dtype(DataType d) {
    return d == DataType::FLOAT16 || d == DataType::FLOAT32 || d == DataType::FLOAT64;
}
constexpr bool is_signed_int_dtype(DataType d) {
    return d == DataType::INT8 || d == DataType::INT16 || d == DataType::INT32 || d == DataType::INT64;
}
constexpr bool is_unsigned_int_dtype(DataType d) {
    return d == DataType::UINT8 || d == DataType::UINT16 || d == DataType::UINT32 || d == DataType::UINT64;
}
// The dtypes BLAS computes in (?gemm and friends): single and double precision, real and complex.
constexpr bool is_blas_dtype(DataType d) {
    return d == DataType::FLOAT32 || d == DataType::FLOAT64 || d == DataType::COMPLEX64 ||
           d == DataType::COMPLEX128;
}
constexpr bool is_int_dtype(DataType d) { return is_signed_int_dtype(d) || is_unsigned_int_dtype(d); }  // not bool
constexpr bool is_integer_or_bit(DataType d) { return d == DataType::BIT || is_int_dtype(d); }
// uint64 with a signed integer: no integer dtype holds both ranges (NumPy's float64 rounds), so the
// promotion table has no entry; the operands' value bounds pick int64 or uint64
// (uint64_with_signed_dtype, ValueBounds.hpp), exact and raising past them.
constexpr bool uint64_with_signed(DataType a, DataType b) {
    return (a == DataType::UINT64 && is_signed_int_dtype(b)) || (b == DataType::UINT64 && is_signed_int_dtype(a));
}

// The two dtype tiers (documentation/dev/design/TIERS.md). Fast-tier dtypes have kernels. A storage-tier
// dtype is stored, read, converted, exported and saved like any other, but an operation converts
// it to its compute dtype first (exact: the compute dtype holds every value, uint64 only below
// 2^63; rules::compute_dtype, DtypeRules.hpp) and narrows a storage-tier result at the end.
constexpr bool is_storage_tier(DataType d) {
    return is_unsigned_int_dtype(d) || d == DataType::FLOAT16;
}

}
