// Comparisons of two matrices: the operators as predicates of the zip family (ZipFamily.hpp), a
// bool result written as bits.
#include <cmath>
#include <complex>
#include <type_traits>

#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

// x op y in C, exactly, in the rulebook's order (complex: NumPy 2's lexicographic one).
template <CompareOp O>
struct CmpFn {
    static constexpr bool kPredicate = true;
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE bool operator()(C x, C y) const {
        using R = rules::Rules<C>;
        if constexpr (O == CompareOp::Eq) return x == y;
        else if constexpr (O == CompareOp::Ne) return x != y;
        else if constexpr (O == CompareOp::Lt) return R::less(x, y);
        else if constexpr (O == CompareOp::Le) return R::less_equal(x, y);
        else if constexpr (O == CompareOp::Gt) return R::less(y, x);
        else return R::less_equal(y, x);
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
