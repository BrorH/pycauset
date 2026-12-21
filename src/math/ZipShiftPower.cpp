// left_shift, right_shift, power and float_power on the zip family (ZipFamily.hpp). Shifts: NumPy's (a count
// past the compute type's width or negative gives 0, or -1 for a negative value shifted right);
// the entry (BinaryFunctions.cpp) widens a left shift's result as far as its exact values need, so
// no bit is lost. Power: floats and complex numbers by NumPy's pow / cpow (PowerValues.hpp),
// integers exact in 64-bit modular arithmetic under the entry's value bounds. float_power is the
// power in float64 / complex128 (the entry's dtype).
#include <cstdint>
#include <type_traits>
#include <utility>

#include "PowerValues.hpp"
#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

template <BinaryFn F>
struct ShiftFn {
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_int;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C k) const {
        using U = std::make_unsigned_t<C>;
        constexpr int kBits = 8 * sizeof(C);
        const bool in = !std::cmp_less(k, 0) && std::cmp_less(k, kBits);
        if constexpr (F == BinaryFn::LeftShift) return in ? static_cast<C>(static_cast<U>(x) << k) : C(0);
        else return in ? static_cast<C>(x >> k) : (x < C(0) ? C(-1) : C(0));
    }
};

struct PowFn {
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C e) const {
        if constexpr (rules::Rules<C>::is_int) return static_cast<C>(ipow_u64(bits64(x), bits64(e)));
        else return pow_value(x, e);
    }
};

}  // namespace

void zip_shift_power(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (f) {
        case BinaryFn::LeftShift: return zip::binary(a, b, out, compute, ShiftFn<BinaryFn::LeftShift>{}, "zip.left_shift");
        case BinaryFn::RightShift: return zip::binary(a, b, out, compute, ShiftFn<BinaryFn::RightShift>{}, "zip.right_shift");
        case BinaryFn::Power: return zip::binary(a, b, out, compute, PowFn{}, "zip.power");
        case BinaryFn::FloatPower: return zip::binary(a, b, out, compute, PowFn{}, "zip.float_power");
        default: throw std::logic_error("zip_shift_power: not a shift or a power");
    }
}

}  // namespace pycauset::detail
