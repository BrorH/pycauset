// Running sums and products on the scan family (SCAN_FAMILY.md; protocol: Adding Operations).
#include "pycauset/math/Scans.hpp"

#include <stdexcept>

#include "ScanFamily.hpp"
#include "StreamFamily.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset {

namespace {

// r + x (kNan: a nan is 0, so a line of nans gives 0), exact for integers.
template <bool kNan>
struct Plus {
    template <typename R>
    static constexpr bool accepts = true;
    template <typename R>
    PYCAUSET_SCALAR_INLINE R first(R x) const {
        return kNan && rules::Rules<R>::isnan(x) ? R(0) : x;
    }
    template <typename R>
    PYCAUSET_SCALAR_INLINE bool operator()(R& r, R x) const {
        if (kNan && rules::Rules<R>::isnan(x)) return true;
        return rules::Rules<R>::add_checked(r, x, r);
    }
};

// r * x (kNan: a nan is 1), exact for integers.
template <bool kNan>
struct Times {
    template <typename R>
    static constexpr bool accepts = true;
    template <typename R>
    PYCAUSET_SCALAR_INLINE R first(R x) const {
        return kNan && rules::Rules<R>::isnan(x) ? R(1) : x;
    }
    template <typename R>
    PYCAUSET_SCALAR_INLINE bool operator()(R& r, R x) const {
        if (kNan && rules::Rules<R>::isnan(x)) return true;
        return rules::Rules<R>::mul_checked(r, x, r);
    }
};

const char* name_of(ScanOp op) {
    switch (op) {
        case ScanOp::Sum: return "cumsum";
        case ScanOp::Prod: return "cumprod";
        case ScanOp::NanSum: return "nancumsum";
        case ScanOp::NanProd: return "nancumprod";
    }
    return "scan";
}

}  // namespace

// Entry: a running sum or product (protocol: Adding Operations; no family fit: SCAN_FAMILY.md).
//   result:  NumPy's dtype (resolve_accumulate: int64 / uint64 for integers and bool) or `dtype`;
//            the operand's shape (axis -1: 1 x rows*cols); dense, or a triangle (ScanFamily.hpp)
//   compute: an integer result in itself (exact, checked), a float one in compute_dtype_for
//   kernel:  scan::run with the step Plus / Times
std::unique_ptr<MatrixBase> accumulate(const MatrixBase& m, ScanOp op, int axis, DataType dtype) {
    const char* name = name_of(op);
    if (axis < -1 || axis > 1) throw std::invalid_argument(std::string(name) + ": axis must be 0, 1 or None");
    const DataType result = dtype == DataType::UNKNOWN ? promotion::resolve_accumulate(m.get_data_type()) : dtype;
    if (result == DataType::BIT) throw std::invalid_argument(std::string(name) + ": a bool result is not supported");
    const DataType compute =
        is_integer_or_bit(result) ? result : promotion::compute_dtype_for(result, m.get_data_type(), promotion::Compute::Math);
    const scan::Lines lines = axis == -1 ? scan::Lines::Flat : axis == 1 ? scan::Lines::Rows : scan::Lines::Columns;
    switch (op) {
        case ScanOp::Sum: return stream::scan_run(m, lines, compute, result, Plus<false>{}, name);
        case ScanOp::Prod: return scan::run(m, lines, compute, result, Times<false>{}, name);
        case ScanOp::NanSum: return scan::run(m, lines, compute, result, Plus<true>{}, name);
        case ScanOp::NanProd: return scan::run(m, lines, compute, result, Times<true>{}, name);
    }
    throw std::invalid_argument("scan: unknown operation");
}

std::unique_ptr<VectorBase> accumulate(const VectorBase& v, ScanOp op, DataType dtype) {
    const auto row = as_row_matrix(v);
    return as_vector(accumulate(*row, op, 1, dtype));
}

}  // namespace pycauset
