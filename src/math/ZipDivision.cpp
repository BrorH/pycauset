// floor_divide, remainder and fmod on the zip family (ZipFamily.hpp): NumPy's values. Floats by
// npy_divmod (fmod, then the quotient snapped to an integer, the remainder taking the divisor's
// sign); integers by C's division corrected toward -inf, 0 for a zero divisor (NumPy's, with its
// warning). The entry (BinaryFunctions.cpp) widens an integer result where INT_MIN // -1 needs it.
#include <cmath>

#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

// NumPy's npy_divmod: the floor of a / b, *mod its Python-style remainder (b != 0).
template <typename T>
PYCAUSET_SCALAR_INLINE T float_divmod(T a, T b, T& mod) {
    mod = std::fmod(a, b);
    T div = (a - mod) / b;
    if (mod) {
        if ((b < T(0)) != (mod < T(0))) {
            mod += b;
            div -= T(1);
        }
    } else {
        mod = std::copysign(T(0), b);
    }
    if (div) {
        T floordiv = std::floor(div);
        if (div - floordiv > T(0.5)) floordiv += T(1);
        return floordiv;
    }
    return std::copysign(T(0), a / b);
}

template <BinaryFn F>
struct DivFn {
    template <typename C>
    static constexpr bool accepts = !rules::Rules<C>::is_complex;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        if constexpr (rules::Rules<C>::is_real) {
            if constexpr (F == BinaryFn::Fmod) {
                return std::fmod(x, y);
            } else {
                if (!y) return F == BinaryFn::FloorDivide ? x / y : std::fmod(x, y);
                C mod;
                const C div = float_divmod(x, y, mod);
                return F == BinaryFn::FloorDivide ? div : mod;
            }
        } else {
            if (y == C(0)) return C(0);
            // A signed minimum by -1 traps in the hardware's division (SIGFPE): its remainder is 0
            // (NumPy's), its quotient -x (the value bounds chose a dtype that holds it).
            if (rules::Rules<C>::kind == rules::Kind::Signed && y == C(-1))
                return F == BinaryFn::FloorDivide ? static_cast<C>(C(0) - x) : C(0);
            const C q = static_cast<C>(x / y), r = static_cast<C>(x % y);
            if constexpr (F == BinaryFn::Fmod) return r;
            const bool adjust = r != C(0) && ((r < C(0)) != (y < C(0)));
            if constexpr (F == BinaryFn::FloorDivide) return adjust ? static_cast<C>(q - 1) : q;
            else return adjust ? static_cast<C>(r + y) : r;
        }
    }
};

}  // namespace

void zip_division(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (f) {
        case BinaryFn::FloorDivide: return zip::binary(a, b, out, compute, DivFn<BinaryFn::FloorDivide>{}, "zip.floor_divide");
        case BinaryFn::Remainder: return zip::binary(a, b, out, compute, DivFn<BinaryFn::Remainder>{}, "zip.remainder");
        case BinaryFn::Fmod: return zip::binary(a, b, out, compute, DivFn<BinaryFn::Fmod>{}, "zip.fmod");
        default: throw std::logic_error("zip_division: not a division");
    }
}

}  // namespace pycauset::detail
