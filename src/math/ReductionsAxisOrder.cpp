// Reductions along an axis (R2 B7), the extremes, ptp, any / all and positions of each line
// (ReductionsAxis.cpp has the entry and the sums).
#include "pycauset/math/Reductions.hpp"

#include <complex>
#include <memory>
#include <string>
#include <vector>

#include "pycauset/core/DebugTrace.hpp"
#include "ReduceAccumulators.hpp"

namespace pycauset {

using Op = AxisReduction;

namespace {

template <typename C, bool kNan>
std::unique_ptr<VectorBase> extreme_lines(const MatrixBase& m, bool by_rows, bool high) {
    const auto acc = lines_of<C, ExtremesOf<C, kNan>>(m, by_rows);
    return vector_of<C>(acc.size(), [&](uint64_t q) { return acc[q].line(high); });
}

template <typename C>
std::unique_ptr<VectorBase> ptp_lines(const MatrixBase& m, bool by_rows) {
    using R = rules::Rules<C>;
    const auto acc = lines_of<C, ExtremesOf<C>>(m, by_rows);
    return vector_of<C>(acc.size(), [&](uint64_t q) -> C {
        if constexpr (R::is_float) {
            return acc[q].line(true) - acc[q].line(false);
        } else {  // exact, within the dtype
            const int128 d = static_cast<int128>(acc[q].line(true)) - static_cast<int128>(acc[q].line(false));
            if (d > static_cast<int128>(std::numeric_limits<C>::max()))
                throw std::overflow_error(std::string("ptp: a difference does not fit ") + dtype_name(m.get_data_type()) +
                                          " (PyCauset does not wrap; NumPy would)");
            return static_cast<C>(d);
        }
    });
}

template <typename C, bool kMax>
std::unique_ptr<VectorBase> arg_lines(const MatrixBase& m, bool by_rows) {
    const auto acc = lines_of<C, ArgOf<C, kMax>>(m, by_rows);
    return vector_of<int64_t>(acc.size(), [&](uint64_t q) { return static_cast<int64_t>(acc[q].pos); });
}

template <typename C>
std::unique_ptr<VectorBase> order_lines(const MatrixBase& m, AxisReduction op, bool by_rows) {
    if (op == Op::Max || op == Op::Min) return extreme_lines<C, false>(m, by_rows, op == Op::Max);
    if (op == Op::NanMax || op == Op::NanMin) return extreme_lines<C, true>(m, by_rows, op == Op::NanMax);
    if (op == Op::Ptp) return ptp_lines<C>(m, by_rows);
    if (op == Op::Any || op == Op::All) {
        Seen<C> init;
        init.zero = op == Op::All;
        const auto acc = lines_of<C, Seen<C>>(m, by_rows, Fixed<Seen<C>>{init});
        return vector_of<bool>(acc.size(), [&](uint64_t q) { return acc[q].hit != init.zero; });
    }
    if (op == Op::ArgMax) return arg_lines<C, true>(m, by_rows);
    if (op == Op::ArgMin) return arg_lines<C, false>(m, by_rows);
    throw std::logic_error(std::string("reduce_axis: not an order reduction: ") + axis_reduction_name(op));
}

}  // namespace

std::unique_ptr<VectorBase> reduce_axis_order(const MatrixBase& m, AxisReduction op, bool by_rows) {
    std::unique_ptr<VectorBase> out;
    with_reduce_compute(m, value_kind(m), [&](auto c) { out = order_lines<decltype(c)>(m, op, by_rows); });
    return out;
}

}  // namespace pycauset
