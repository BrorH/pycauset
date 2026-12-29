// + - * / between two matrices: the operators as functors of the zip family (ZipFamily.hpp).
#include "ZipArithmetic.hpp"

#include <atomic>
#include <tuple>
#include <type_traits>

#include "ZipFamily.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

// x op y in C, by the rulebook: integers wrap (NumPy), complex products and quotients are NumPy's.
template <Arith O>
struct ArithFn {
    template <typename C>
    static constexpr bool accepts = O != Arith::Div || rules::Rules<C>::is_float;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        using R = rules::Rules<C>;
        if constexpr (O == Arith::Add) return R::add(x, y);
        else if constexpr (O == Arith::Sub) return R::sub(x, y);
        else if constexpr (O == Arith::Mul) return R::mul(x, y);
        else return R::div(x, y);
    }
};

// The same into 64 bits that hold every result: modulo 2^64, no check.
template <Arith O>
struct WrappedFn : ArithFn<O> {
    static constexpr bool kNoBounds = true;
    using Stored = std::tuple<int64_t, uint64_t>;
    template <typename C>
    static constexpr bool accepts = std::is_same_v<C, int64_t>;
};
// The same checked: each operand's 64 bits as a signed or unsigned value, the result in 128 bits; one outside
// [lo, hi] is reported in `past`.
template <Arith O>
struct ExactFn {
    static constexpr bool kNoBounds = true, kOnlyRead = true;
    using Stored = std::tuple<int64_t, uint64_t>;
    template <typename C>
    static constexpr bool accepts = std::is_same_v<C, int64_t>;
    bool unsigned_x, unsigned_y;
    int128 lo, hi;
    std::atomic<bool>* past;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        const int128 p = unsigned_x ? static_cast<int128>(static_cast<uint64_t>(x)) : static_cast<int128>(x);
        const int128 q = unsigned_y ? static_cast<int128>(static_cast<uint64_t>(y)) : static_cast<int128>(y);
        // |p|, |q| < 2^64: a sum or difference is exact in 128 bits, a product may not be
        // (two values near 2^64: past 2^127, signed overflow; UBSan).
        int128 r = 0;
        bool ok = true;
        if constexpr (O == Arith::Add) r = p + q;
        else if constexpr (O == Arith::Sub) r = p - q;
        else ok = !mul_overflow(p, q, &r);
        if (!ok || r < lo || r > hi) {
            past->store(true, std::memory_order_relaxed);
            return C(0);
        }
        return static_cast<C>(static_cast<uint64_t>(r));
    }
};
template <Arith O>
bool exact64(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, const IntRange& held, bool fits) {
    constexpr const char* trace = "zip.exact64";
    if (fits) return zip::binary(a, b, out, rules::int_dtype(true, 64), WrappedFn<O>{}, trace), true;
    std::atomic<bool> past{false};
    const ExactFn<O> f{is_unsigned_int_dtype(a.get_data_type()), is_unsigned_int_dtype(b.get_data_type()), held.lo, held.hi, &past};
    return zip::binary(a, b, out, rules::int_dtype(true, 64), f, trace), !past.load();
}

}  // namespace

bool zip_exact64(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, const IntRange& held, bool fits) {
    switch (op) {
        case Arith::Add: return exact64<Arith::Add>(a, b, out, held, fits);
        case Arith::Sub: return exact64<Arith::Sub>(a, b, out, held, fits);
        case Arith::Mul: return exact64<Arith::Mul>(a, b, out, held, fits);
        case Arith::Div: break;
    }
    throw std::logic_error("zip_exact64: a division is not an integer's");
}

void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (op) {
        case Arith::Add: return zip::binary(a, b, out, compute, ArithFn<Arith::Add>{}, "zip.add");
        case Arith::Sub: return zip::binary(a, b, out, compute, ArithFn<Arith::Sub>{}, "zip.subtract");
        case Arith::Mul: return zip::binary(a, b, out, compute, ArithFn<Arith::Mul>{}, "zip.multiply");
        case Arith::Div: return zip::binary(a, b, out, compute, ArithFn<Arith::Div>{}, "zip.divide");
    }
}

}  // namespace pycauset::detail
