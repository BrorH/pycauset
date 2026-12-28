// & | ^ on the zip family (ZipFamily.hpp): integers in their compute dtype, stored as the result's
// dtype; bool results as a predicate, written as words.
#include <type_traits>

#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"

namespace pycauset::detail {
namespace {

template <BitwiseOp O, typename C>
PYCAUSET_SCALAR_INLINE C apply(C x, C y) {
    if constexpr (O == BitwiseOp::And) return static_cast<C>(x & y);
    else if constexpr (O == BitwiseOp::Or) return static_cast<C>(x | y);
    else return static_cast<C>(x ^ y);
}

template <BitwiseOp O>
struct BitFn {
    static constexpr bool kNoBounds = true;  // (no min / max pass: & | ^ results are rarely bounded again)
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_int;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        return apply<O>(x, y);
    }
};

// Two bool operands (read as 0 / 1): the result's bit.
template <BitwiseOp O>
struct BitPred {
    static constexpr bool kPredicate = true;
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_int;
    template <typename C>
    PYCAUSET_SCALAR_INLINE bool operator()(C x, C y) const {
        return apply<O>(x, y) != 0;
    }
};

template <BitwiseOp O>
void run(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const char* trace) {
    if (out.get_data_type() == DataType::BIT) zip::binary(a, b, out, compute, BitPred<O>{}, trace);
    else zip::binary(a, b, out, compute, BitFn<O>{}, trace);
}

}  // namespace

void zip_bitwise(BitwiseOp op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (op) {
        case BitwiseOp::And: return run<BitwiseOp::And>(a, b, out, compute, "zip.and");
        case BitwiseOp::Or: return run<BitwiseOp::Or>(a, b, out, compute, "zip.or");
        case BitwiseOp::Xor: return run<BitwiseOp::Xor>(a, b, out, compute, "zip.xor");
    }
}

}  // namespace pycauset::detail
