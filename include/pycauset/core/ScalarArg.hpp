#pragma once
// A scalar operand (a Python or NumPy scalar) and the matrix (op) scalar operators.

#include <complex>
#include <cstdint>

#include "pycauset/core/Types.hpp"

namespace pycauset {

enum class ScalarOpKind { Add, Sub, RSub, Mul, TrueDiv, RTrueDiv };

struct ScalarArg {
    enum class Kind { Int, Float, Complex };
    Kind kind = Kind::Int;
    // Int: value in [INT64_MIN, UINT64_MAX]. `negative` selects which field holds it.
    int64_t i = 0;
    uint64_t u = 0;
    bool negative = false;
    double f = 0.0;
    std::complex<double> c{0.0, 0.0};
    // NumPy scalars are "strong": their dtype takes part in promotion.
    bool strong = false;
    DataType strong_dtype = DataType::UNKNOWN;
    // A Python int beyond 64 bits, held as a Float: NumPy 2 computes it with a float or complex
    // matrix and raises OverflowError for an integer or bool one.
    bool beyond_64_bits = false;

    static ScalarArg from_int64(int64_t v);
    static ScalarArg from_uint64(uint64_t v);
    static ScalarArg from_double(double v);
    static ScalarArg from_complex(std::complex<double> v);

    std::complex<double> as_complex() const;
};

}  // namespace pycauset
