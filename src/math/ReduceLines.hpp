#pragma once
// The kernels of the reductions along an axis (ReduceKernels.hpp), for the units that compile them.
#include <limits>
#include <mutex>
#include "ReduceKernels.hpp"

namespace pycauset {

using Op = AxisReduction;

namespace {

// The lines' totals in Acc, in the sum's dtype.
template <typename C, typename Acc>
std::unique_ptr<VectorBase> line_results(const MatrixBase& m, bool by_rows, DataType dt, const LinesOut& to) {
    return Acc::lines(to, line_count(m, by_rows), lines_of<C, Acc>(m, by_rows, [](const Acc& a) { return a.line(); }), dt);
}

// The lines' value(accumulator) in T.
template <typename T, typename C, typename Acc, typename Value>
std::unique_ptr<VectorBase> line_values(const MatrixBase& m, bool by_rows, const LinesOut& to, Value value, Acc init = Acc{}) {
    return vector_from<T>(to, line_count(m, by_rows), lines_of<C, Acc>(m, by_rows, value, Fixed<Acc>{init}));
}

template <typename C>
std::unique_ptr<VectorBase> ptp_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    using R = rules::Rules<C>;
    return line_values<C, C, ExtremesOf<C>>(m, by_rows, to, [&m](const ExtremesOf<C>& a) -> C {
        if constexpr (R::is_float) {
            return a.line(true) - a.line(false);
        } else {  // exact, within the dtype
            const int128 d = static_cast<int128>(a.line(true)) - static_cast<int128>(a.line(false));
            if (d > static_cast<int128>(std::numeric_limits<C>::max()))
                throw std::overflow_error(std::string("ptp: a difference does not fit ") + dtype_name(m.get_data_type()) +
                                          " (PyCauset does not wrap; NumPy would)");
            return static_cast<C>(d);
        }
    });
}

// The lines' nansums, each line's count of values that are not nan put beside its sum: one walk. (A function of its
// own: VS 2022 does not find put_count from a generic lambda inside the one it is a parameter of.)
template <typename C, typename PutCount>
std::unique_ptr<VectorBase> nansums_beside(const MatrixBase& a, bool by_rows, DataType dt, const LinesOut& sums, const PutCount& put_count) {
    using Sum = SumOf<C, true>;
    using Two = Both<Sum, Count<C, true>>;
    return Sum::lines(sums, line_count(a, by_rows), [&](const auto& put_sum) {
        reduce::each_line<C, Two>(a, by_rows, Fixed<Two>{Two{}}, [&](uint64_t q0, uint64_t q1, const auto* acc) {
            put_sum(q0, q1, [&](uint64_t q) { return acc[q - q0].a.line(); });
            put_count(q0, q1, [&](uint64_t q) { return acc[q - q0].b.c; });
        });
    }, dt);
}

template <typename C>
std::unique_ptr<VectorBase> order_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    const Op op = to.op;
    const auto extreme = [high = op == Op::Max || op == Op::NanMax](const auto& a) { return a.line(high); };
    const auto place = [](const auto& a) { return static_cast<int64_t>(a.pos); };
    if (op == Op::Max || op == Op::Min) return line_values<C, C, ExtremesOf<C, false>>(m, by_rows, to, extreme);
    if (op == Op::NanMax || op == Op::NanMin) return line_values<C, C, ExtremesOf<C, true>>(m, by_rows, to, extreme);
    if (op == Op::Ptp) return ptp_lines<C>(m, by_rows, to);
    if (op == Op::Any || op == Op::All) {
        Seen<C> init;
        init.zero = op == Op::All;
        return line_values<bool, C>(m, by_rows, to, [zero = init.zero](const Seen<C>& a) { return a.hit != zero; }, init);
    }
    if (op == Op::ArgMax) return line_values<int64_t, C, ArgOf<C, true>>(m, by_rows, to, place);
    if (op == Op::ArgMin) return line_values<int64_t, C, ArgOf<C, false>>(m, by_rows, to, place);
    throw std::logic_error(std::string("reduce_axis: not an order reduction: ") + axis_reduction_name(op));
}

}  // namespace

template <typename C>
std::unique_ptr<VectorBase> LineReductions<C>::lines(const MatrixBase& m, bool by_rows, DataType dt, const LinesOut& to) {
    const Op op = to.op;
    // The caller's product route (ones @ A: the bit kernels) for the column sums of bits
    // (causal n = 4096: 0.5 ms, the loop's bit blocks 1.4) and for the sums of bits read
    // with explicit reads (the other reductions read their lines through the mapping).
    if (op == Op::Sum && ((!by_rows && reduce::two_valued<C>(m)) || !reduce::reads_lines<C>(m))) return nullptr;
    const auto count = [](const auto& a) { return static_cast<int64_t>(a.c); };
    if (op == Op::Sum) return line_results<C, SumOf<C>>(m, by_rows, dt, to);
    if (op == Op::NanSum) return line_results<C, SumOf<C, true>>(m, by_rows, dt, to);
    if (op == Op::Prod) return line_results<C, ProdOf<C>>(m, by_rows, dt, to);
    if (op == Op::CountNonzero) return line_values<int64_t, C, Count<C>>(m, by_rows, to, count);
    if (op == Op::CountNotNan) return line_values<int64_t, C, Count<C, true>>(m, by_rows, to, count);
    if (op == Op::SqDev) return line_values<double, C, SqDev<C>>(m, by_rows, to, [](const SqDev<C>& a) { return a.s; });
    return order_lines<C>(m, by_rows, to);
}

template <typename C>
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<VectorBase>> LineReductions<C>::nansum_count(
    const MatrixBase& a, bool by_rows, DataType dt, const LinesOut& sums, const LinesOut& counts) {
    std::unique_ptr<VectorBase> total;
    auto counted = vector_from<int64_t>(counts, line_count(a, by_rows),
                                        [&](const auto& put_count) { total = nansums_beside<C>(a, by_rows, dt, sums, put_count); });
    return {std::move(total), std::move(counted)};
}

template <typename C>
bool LineReductions<C>::add_sums(const MatrixBase& a, bool by_rows, std::complex<double> k, typename rules::Rules<C>::Wide* out) {
    if constexpr (rules::Rules<C>::is_int) {
        return false;  // (a pending sum of integers takes the product route: reduce_axis)
    } else {
        if (!reduce::reads_lines<C>(a)) return false;
        using Line = typename SumOf<C>::Line;
        const Line f = [&] {
            if constexpr (rules::Rules<C>::is_complex) return Line(k);
            else return k.real();
        }();
        reduce::each_line<C, SumOf<C>>(a, by_rows, Fixed<SumOf<C>>{SumOf<C>{}}, [&](uint64_t q0, uint64_t q1, const auto* acc) {
            for (uint64_t q = q0; q < q1; ++q) out[q] += f * acc[q - q0].line();
        });
        return true;
    }
}

// The p-norms, one walk for each p: take(accumulator, root), root(accumulator) the norm.
template <typename C, typename Take>
auto with_norm(double p, const Take& take) {
    if (p == 2) return take(SquareSum<C>{}, [](const auto& a) { return std::sqrt(a.s); });
    if (p == 0) return take(Count<C>{}, [](const auto& a) { return static_cast<double>(a.c); });
    if (p == 1) return take(AbsPower<C, 1>{p}, [](const auto& a) -> double { return a.s; });
    if (std::isinf(p) && p > 0) return take(AbsPower<C, kInfOrd>{p}, [](const auto& a) -> double { return a.s; });
    if (std::isinf(p)) return take(AbsPower<C, -kInfOrd>{p}, [](const auto& a) -> double { return a.s; });
    // The root as NumPy's power takes it: a square for p = 1/2, sqrt for 2, 1 / x for -1
    // (MSVC's pow(1.34e154, 2) was inf where the square is 1.7976931348623155e308).
    return take(AbsPower<C>{p}, [r = 1.0 / p](const auto& a) {
        const double x = a.s;
        return r == 2 ? x * x : r == 0.5 ? std::sqrt(x) : r == -1 ? 1.0 / x : std::pow(x, r);
    });
}

template <typename C>
std::unique_ptr<VectorBase> LineReductions<C>::norms(const MatrixBase& a, double p, bool by_rows, const LinesOut& to) {
    return with_norm<C>(p, [&](auto acc, auto root) { return line_values<double, C>(a, by_rows, to, root, acc); });
}

template <typename C>
double LineReductions<C>::norm(const MatrixBase& a, double p) {
    return with_norm<C>(p, [&](auto acc, auto root) -> double { return root(reduce::run<C>(a, acc)); });
}

template <typename C>
std::pair<double, double> LineReductions<C>::norm_range(const MatrixBase& a, bool by_rows) {
    // (Folded as the lines come, no vector of them; a nan line makes both nan, as NumPy's max / min.)
    using Acc = AbsPower<C, 1>;
    std::mutex m;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    bool nan = false;
    lines_of<C, Acc>(a, by_rows, [](const Acc& x) -> double { return x.s; }, Fixed<Acc>{Acc{1.0}})(
        [&](uint64_t q0, uint64_t q1, const auto& line) {
            double l = std::numeric_limits<double>::infinity(), h = -l;
            bool bad = false;
            for (uint64_t q = q0; q < q1; ++q) {
                const double x = line(q);
                l = std::min(l, x), h = std::max(h, x), bad |= std::isnan(x);
            }
            const std::lock_guard<std::mutex> lock(m);
            lo = std::min(lo, l), hi = std::max(hi, h), nan |= bad;
        });
    if (nan) lo = hi = std::numeric_limits<double>::quiet_NaN();
    return {lo, hi};
}

}  // namespace pycauset
