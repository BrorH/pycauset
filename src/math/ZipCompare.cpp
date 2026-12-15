// Comparisons of two matrices: the operators as predicates of the zip family (ZipFamily.hpp), a
// bool result written as bits.
#include <cmath>
#include <complex>
#include <type_traits>

#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"

namespace pycauset::detail {
namespace {

// x op y in C, exactly. Complex: NumPy 2's lexicographic order (real part, then imaginary part);
// the real parts decide only when neither imaginary part is nan ((1 + nan j) < 2 is False).
template <CompareOp O>
struct CmpFn {
    static constexpr bool kPredicate = true;
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE bool operator()(C x, C y) const {
        if constexpr (values::is_complex_v<C>) {
            if constexpr (O == CompareOp::Eq) {
                return x == y;
            } else if constexpr (O == CompareOp::Ne) {
                return x != y;
            } else {
                const bool ordered = !std::isnan(x.imag()) && !std::isnan(y.imag());
                if constexpr (O == CompareOp::Lt) return (ordered && x.real() < y.real()) || (x.real() == y.real() && x.imag() < y.imag());
                else if constexpr (O == CompareOp::Le) return (ordered && x.real() < y.real()) || (x.real() == y.real() && x.imag() <= y.imag());
                else if constexpr (O == CompareOp::Gt) return (ordered && x.real() > y.real()) || (x.real() == y.real() && x.imag() > y.imag());
                else return (ordered && x.real() > y.real()) || (x.real() == y.real() && x.imag() >= y.imag());
            }
        } else {
            if constexpr (O == CompareOp::Eq) return x == y;
            else if constexpr (O == CompareOp::Ne) return x != y;
            else if constexpr (O == CompareOp::Lt) return x < y;
            else if constexpr (O == CompareOp::Le) return x <= y;
            else if constexpr (O == CompareOp::Gt) return x > y;
            else return x >= y;
        }
    }
};

}  // namespace

void zip_compare(CompareOp op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (op) {
        case CompareOp::Eq: return zip::binary(a, b, out, compute, CmpFn<CompareOp::Eq>{}, "zip.eq");
        case CompareOp::Ne: return zip::binary(a, b, out, compute, CmpFn<CompareOp::Ne>{}, "zip.ne");
        case CompareOp::Lt: return zip::binary(a, b, out, compute, CmpFn<CompareOp::Lt>{}, "zip.lt");
        case CompareOp::Le: return zip::binary(a, b, out, compute, CmpFn<CompareOp::Le>{}, "zip.le");
        case CompareOp::Gt: return zip::binary(a, b, out, compute, CmpFn<CompareOp::Gt>{}, "zip.gt");
        case CompareOp::Ge: return zip::binary(a, b, out, compute, CmpFn<CompareOp::Ge>{}, "zip.ge");
    }
}

}  // namespace pycauset::detail
