#pragma once
// The kernels of the reductions along an axis (ReduceKernels.hpp), for the units that compile them.
#include "ReduceKernels.hpp"

namespace pycauset {

using Op = AxisReduction;

namespace {

template <typename Acc>
std::unique_ptr<VectorBase> line_results(const std::vector<Acc>& acc, DataType dt, const LinesOut& to) {
    std::vector<typename Acc::Line> v;
    v.reserve(acc.size());
    for (const auto& a : acc) v.push_back(a.line());
    return Acc::lines(v, dt, to);
}

template <typename C>
std::unique_ptr<VectorBase> sqdev_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    const auto acc = lines_of<C, SqDev<C>>(m, by_rows);
    return vector_in<double>(to, acc.size(), [&](uint64_t q) { return acc[q].s; });
}

template <typename C, bool kNan>
std::unique_ptr<VectorBase> extreme_lines(const MatrixBase& m, bool by_rows, bool high, const LinesOut& to) {
    const auto acc = lines_of<C, ExtremesOf<C, kNan>>(m, by_rows);
    return vector_in<C>(to, acc.size(), [&](uint64_t q) { return acc[q].line(high); });
}

template <typename C>
std::unique_ptr<VectorBase> ptp_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    using R = rules::Rules<C>;
    const auto acc = lines_of<C, ExtremesOf<C>>(m, by_rows);
    return vector_in<C>(to, acc.size(), [&](uint64_t q) -> C {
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
std::unique_ptr<VectorBase> arg_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    const auto acc = lines_of<C, ArgOf<C, kMax>>(m, by_rows);
    return vector_in<int64_t>(to, acc.size(), [&](uint64_t q) { return static_cast<int64_t>(acc[q].pos); });
}

template <typename C>
std::unique_ptr<VectorBase> order_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    const Op op = to.op;
    if (op == Op::Max || op == Op::Min) return extreme_lines<C, false>(m, by_rows, op == Op::Max, to);
    if (op == Op::NanMax || op == Op::NanMin) return extreme_lines<C, true>(m, by_rows, op == Op::NanMax, to);
    if (op == Op::Ptp) return ptp_lines<C>(m, by_rows, to);
    if (op == Op::Any || op == Op::All) {
        Seen<C> init;
        init.zero = op == Op::All;
        const auto acc = lines_of<C, Seen<C>>(m, by_rows, Fixed<Seen<C>>{init});
        return vector_in<bool>(to, acc.size(), [&](uint64_t q) { return acc[q].hit != init.zero; });
    }
    if (op == Op::ArgMax) return arg_lines<C, true>(m, by_rows, to);
    if (op == Op::ArgMin) return arg_lines<C, false>(m, by_rows, to);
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
    if (op == Op::Sum) return line_results(lines_of<C, SumOf<C>>(m, by_rows), dt, to);
    if (op == Op::NanSum) return line_results(lines_of<C, SumOf<C, true>>(m, by_rows), dt, to);
    if (op == Op::Prod) return line_results(lines_of<C, ProdOf<C>>(m, by_rows), dt, to);
    if (op == Op::CountNonzero || op == Op::CountNotNan) {
        const auto acc = op == Op::CountNonzero ? lines_of<C, Count<C>>(m, by_rows) : std::vector<Count<C>>{};
        const auto nn = op == Op::CountNotNan ? lines_of<C, Count<C, true>>(m, by_rows) : std::vector<Count<C, true>>{};
        const uint64_t lines = by_rows ? m.rows() : m.cols();
        return vector_in<int64_t>(to, lines, [&](uint64_t q) { return static_cast<int64_t>(acc.empty() ? nn[q].c : acc[q].c); });
    }
    if (op == Op::SqDev) return sqdev_lines<C>(m, by_rows, to);
    return order_lines<C>(m, by_rows, to);
}

template <typename C>
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<VectorBase>> LineReductions<C>::nansum_count(
    const MatrixBase& a, bool by_rows, DataType dt, const LinesOut& sums, const LinesOut& counts) {
    using S = SumOf<C, true>;
    const auto acc = lines_of<C, Both<S, Count<C, true>>>(a, by_rows);
    std::vector<typename S::Line> v;
    v.reserve(acc.size());
    for (const auto& q : acc) v.push_back(q.a.line());
    return {S::lines(v, dt, sums),
            vector_in<int64_t>(counts, acc.size(), [&](uint64_t q) { return static_cast<int64_t>(acc[q].b.c); })};
}

template <typename C>
bool LineReductions<C>::add_sums(const MatrixBase& a, bool by_rows, std::complex<double> k,
                                 std::vector<typename rules::Rules<C>::Wide>& out) {
    if constexpr (rules::Rules<C>::is_int) {
        return false;  // (a pending sum of integers takes the product route: reduce_axis)
    } else {
        if (!reduce::reads_lines<C>(a)) return false;
        const auto acc = lines_of<C, SumOf<C>>(a, by_rows);
        using Line = typename SumOf<C>::Line;
        const Line f = [&] {
            if constexpr (rules::Rules<C>::is_complex) return Line(k);
            else return k.real();
        }();
        for (size_t q = 0; q < acc.size(); ++q) out[q] += f * acc[q].line();
        return true;
    }
}

template <typename C>
void LineReductions<C>::norms(const MatrixBase& a, double p, int axis, bool by_rows, std::vector<double>& out) {
    auto each = [&](auto acc) {
        using Acc = decltype(acc);
        if (axis == -1) return std::vector<Acc>{reduce::run<C>(a, acc)};
        return lines_of<C, Acc>(a, by_rows, Fixed<Acc>{acc});
    };
    if (p == 2) {
        const auto v = each(SquareSum<C>{});
        for (size_t q = 0; q < v.size(); ++q) out[q] = std::sqrt(v[q].s);
    } else if (p == 0) {
        const auto v = each(Count<C>{});
        for (size_t q = 0; q < v.size(); ++q) out[q] = static_cast<double>(v[q].c);
    } else {
        auto power = [&](auto acc) {
            const auto v = each(acc);
            std::vector<double> r(v.size());
            for (size_t q = 0; q < v.size(); ++q) r[q] = v[q].s;
            return r;
        };
        const std::vector<double> v = p == 1 ? power(AbsPower<C, 1>{p})
                                      : std::isinf(p) ? (p > 0 ? power(AbsPower<C, kInfOrd>{p}) : power(AbsPower<C, -kInfOrd>{p}))
                                                      : power(AbsPower<C>{p});
        // The root as NumPy's power takes it: a square for p = 1/2, sqrt for 2, 1 / x for -1
        // (MSVC's pow(1.34e154, 2) was inf where the square is 1.7976931348623155e308).
        const double r = 1.0 / p;
        for (size_t q = 0; q < v.size(); ++q) {
            const double x = v[q];
            out[q] = std::isinf(p) ? x : p == 1 ? x : r == 2 ? x * x : r == 0.5 ? std::sqrt(x) : r == -1 ? 1.0 / x : std::pow(x, r);
        }
    }
}

}  // namespace pycauset
