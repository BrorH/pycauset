// TRIAL (part B, step 1; not for merge): the combinations no family has, on the general loop
// (StreamFamily.hpp): two operands into one number, two results of one read.
#include <cmath>
#include <utility>

#include "StreamFamily.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

namespace pycauset {
namespace {

// NumPy's divmod (ZipDivision.cpp's float_divmod and integer rule, both results kept).
struct DivMod {
    template <typename T>
    PYCAUSET_SCALAR_INLINE T operator()(T a, T b, T& mod) const {
        if constexpr (std::is_floating_point_v<T>) {
            if (!b) return mod = std::fmod(a, b), a / b;
            mod = std::fmod(a, b);
            T div = (a - mod) / b;
            if (mod) {
                if ((b < T(0)) != (mod < T(0))) mod += b, div -= T(1);
            } else {
                mod = std::copysign(T(0), b);
            }
            if (div) {
                T floordiv = std::floor(div);
                if (div - floordiv > T(0.5)) floordiv += T(1);
                return floordiv;
            }
            return std::copysign(T(0), a / b);
        } else {
            if (b == T(0)) return mod = T(0), T(0);
            if (b == T(-1)) return mod = T(0), static_cast<T>(T(0) - a);
            const T q = static_cast<T>(a / b), r = static_cast<T>(a % b);
            const bool adjust = r != T(0) && ((r < T(0)) != (b < T(0)));
            return mod = adjust ? static_cast<T>(r + b) : r, adjust ? static_cast<T>(q - 1) : q;
        }
    }
};

template <typename C>
stream::Sides<C, 2> sides(const MatrixBase& a, const MatrixBase& b, uint64_t rows, uint64_t n) {
    return {zip::Side<C>(a, rows, n), zip::Side<C>(b, rows, n)};
}

}  // namespace

double trial_dot(const MatrixBase& a, const MatrixBase& b) {
    const uint64_t rows = a.rows(), n = a.cols();
    double out = 0;
    const MatrixBase* const in[] = {&a, &b};
    const core::Plan plan = entry_plan("trial_dot", in, 0);
    const auto go = [&]<typename C>(C) {
        const auto S = sides<C>(a, b, rows, n);
        out = static_cast<double>(stream::run<stream::DotStep<C>, C, 2, 0>({}, S, {&a, &b}, rows, n, {}, false).s);
    };
    if (a.get_data_type() == DataType::FLOAT64 || b.get_data_type() == DataType::FLOAT64) go(double{});
    else go(int32_t{});
    return out;
}

std::pair<std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> trial_divmod(const MatrixBase& a, const MatrixBase& b) {
    const uint64_t rows = a.rows(), n = a.cols();
    const DataType dt = a.get_data_type();
    const MatrixBase* const in[] = {&a, &b};
    const core::Plan plan = entry_plan("trial_divmod", in, 2 * result_bytes_of(rows, n, dt, Structure::DENSE));
    UninitializedStorage u;
    auto q = ObjectFactory::create_matrix(rows, n, dt, Structure::DENSE);
    auto r = ObjectFactory::create_matrix(rows, n, dt, Structure::DENSE);
    const auto go = [&]<typename C>(C) {
        const auto S = sides<C>(a, b, rows, n);
        stream::run<stream::PairStep<C, C, DivMod>, C, 2, 2>({}, S, {&a, &b}, rows, n, {q.get(), r.get()}, true);
    };
    if (dt == DataType::FLOAT64) go(double{});
    else go(int32_t{});
    return {std::move(q), std::move(r)};
}

}  // namespace pycauset
