// Reductions along an axis (R2 B7): reduce::each_row / each_column with the accumulators of
// ReduceAccumulators.hpp; the sums, products, counts, squared deviations and vector norms here, the extremes and
// positions in ReductionsAxisOrder.cpp (one unit took 2.7 GB to compile).
#include "pycauset/math/Reductions.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"  // view_rounds_values, write_out
#include "pycauset/order/RelationMatrix.hpp"
#include "ReduceAccumulators.hpp"

namespace pycauset {

using Op = AxisReduction;

namespace {
constexpr std::pair<AxisReduction, const char*> kAxisReductions[] = {
    {Op::Sum, "sum"}, {Op::WideSum, "wide_sum"}, {Op::NanSum, "nansum"},
    {Op::Prod, "prod"}, {Op::Max, "max"}, {Op::Min, "min"},
    {Op::NanMax, "nanmax"}, {Op::NanMin, "nanmin"}, {Op::Ptp, "ptp"},
    {Op::Any, "any"}, {Op::All, "all"}, {Op::ArgMax, "argmax"},
    {Op::ArgMin, "argmin"}, {Op::CountNonzero, "count_nonzero"},
    {Op::CountNotNan, "count_notnan"}, {Op::SqDev, "sqdev"}};
}  // namespace

std::optional<AxisReduction> axis_reduction_by_name(std::string_view name) {
    for (const auto& [op, n] : kAxisReductions)
        if (name == n) return op;
    return std::nullopt;
}
const char* axis_reduction_name(AxisReduction op) {
    for (const auto& [o, n] : kAxisReductions)
        if (o == op) return n;
    return "reduction";
}

// Entry: a reduction along an axis (B7; protocol: Adding Operations).
//   result:  a vector, one value a line (axis 1: each row, axis 0: each column), NumPy's dtype:
//            sum / nansum / prod as Acc::lines (exact integers in int64 / uint64, else
//            OverflowError); max / min / nan* / ptp in the compute type (the caller casts to
//            the view's dtype; ptp of integers exact, OverflowError past the dtype); any / all
//            bool; argmax / argmin / count_nonzero / count_notnan int64; sqdev (var's sum of
//            squared deviations from each line's mean, one pass) float64
//   kernel:  reduce::each_row / each_column with the whole-matrix accumulators; a
//            symmetric matrix's columns are its rows
namespace {

// Whether the lines of `axis` are read as the stored rows: a transpose's columns, and a symmetric
// matrix's columns (they are its rows).
bool lines_are_rows(const MatrixBase& m, int axis) {
    return (m.is_transposed() ? axis == 0 : axis == 1) ||
           (m.get_structure() == Structure::SYMMETRIC && !m.is_subview() && m.rows() == m.cols());
}

template <typename Acc>
std::unique_ptr<VectorBase> line_results(const std::vector<Acc>& acc, DataType dt, const LinesOut& to) {
    std::vector<typename Acc::Line> v;
    v.reserve(acc.size());
    for (const auto& a : acc) v.push_back(a.line());
    return Acc::lines(v, dt, to);
}

// The dtype of op's line results (`dt`: the sums', reduce_axis's). An exact integer sum may be made uint64 instead
// (LinesOut::vector), of the same size.
DataType line_dtype(const MatrixBase& m, AxisReduction op, DataType dt) {
    const ReductionValue::Kind kind = value_kind(m);
    switch (op) {
        case Op::Sum: case Op::WideSum: case Op::NanSum: case Op::Prod:
            return kind == ReductionValue::Kind::Int ? promotion::kInt
                                                     : promotion::resolve_reduction(dt, kind == ReductionValue::Kind::Complex);
        case Op::CountNonzero: case Op::CountNotNan: case Op::ArgMax: case Op::ArgMin: return promotion::kInt;
        case Op::Any: case Op::All: return promotion::kTruth;
        case Op::SqDev: return rules::float_dtype(64, false);
        case Op::Max: case Op::Min: case Op::NanMax: case Op::NanMin: case Op::Ptp: break;
    }
    return reduce_compute(m, kind);
}
core::Shape line_shape(const MatrixBase& m, AxisReduction op, int axis, DataType dt) {
    return core::Shape::vector(axis == 1 ? m.rows() : m.cols(), line_dtype(m, op, dt));
}

template <typename C>
std::unique_ptr<VectorBase> sqdev_lines(const MatrixBase& m, bool by_rows, const LinesOut& to) {
    const auto acc = lines_of<C, SqDev<C>>(m, by_rows);
    return vector_in<double>(to, acc.size(), [&](uint64_t q) { return acc[q].s; });
}

template <typename C>
std::unique_ptr<VectorBase> axis_lines(const MatrixBase& m, bool by_rows, DataType dt, const LinesOut& to) {
    const Op op = to.op;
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
    return reduce_axis_order(m, to, by_rows);
}

// The line sums of a pending sum over stored terms, each term's lines read on its own (one pass,
// a transpose as stored) and added in the accumulator's double precision, rounded once: the
// product route (ones @ A +- ones @ B) rounds each term's sums to the dtype first, so a float32
// difference cancelled to its terms' rounding (catalog 575: sum(A - A.T, axis=1) 4.6e-3 off,
// NumPy 1e-5). Terms of the sum's dtype only (another pending sum recursively); false for
// anything else (a pending product, a relation, a mixed dtype): the product route then.
template <typename C>
bool distributed_sums(const MatrixBase& m, int axis, std::complex<double> k, std::vector<typename SumOf<C>::Line>& out) {
    if (const auto s = pending_sum_view(m)) {
        const std::complex<double> f = k * s->factor;
        return s->left->get_data_type() == m.get_data_type() && s->right->get_data_type() == m.get_data_type() &&
               distributed_sums<C>(*s->left, axis, f, out) && distributed_sums<C>(*s->right, axis, s->subtract ? -f : f, out);
    }
    if (pending_product_view(m) || order::pending_relation(m)) return false;
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    if (!reduce::reads_lines<C>(a)) return false;
    const bool by_rows = lines_are_rows(m, axis);
    const auto acc = lines_of<C, SumOf<C>>(a, by_rows);
    using Line = typename SumOf<C>::Line;
    const Line f = [&] {
        if constexpr (rules::Rules<C>::is_complex) return Line(k);
        else return k.real();
    }();
    for (size_t q = 0; q < acc.size(); ++q) out[q] += f * acc[q].line();
    return true;
}

// Whether a float dtype's sums are kept wider than it (float16 / float32 and their complex kinds).
constexpr bool narrow_float(DataType d) {
    return (is_real_float_dtype(d) || is_complex_dtype(d)) && d != DataType::FLOAT64 && d != DataType::COMPLEX128;
}

// The norms of vector_norms in compute type C: a's lines (by_rows: its rows), or with axis -1
// every element at once.
template <typename C>
void norms_in(const MatrixBase& a, double p, int axis, bool by_rows, std::vector<double>& out) {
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

}  // namespace

// Entry: NumPy's vector norms of each line or of every element (Reductions.hpp).
//   result:  float64 values (the caller casts to NumPy's dtype)
//   kernel:  the reduce family: SquareSum (p = 2), Count (0), AbsPower (the others); a transpose
//            read as stored, a symmetric matrix's columns as its rows (reduce_axis's rules)
std::vector<double> vector_norms(const MatrixBase& m, double p, int axis) {
    if (axis < -1 || axis > 1) throw std::invalid_argument("vector_norms: axis must be -1, 0 or 1");
    if (std::isnan(p)) throw std::invalid_argument("norm: invalid norm order nan");
    if (view_rounds_values(m)) return vector_norms(*write_out(m), p, axis);
    const uint64_t lines = axis == -1 ? 1 : axis == 1 ? m.rows() : m.cols();
    const uint64_t len = axis == -1 ? m.rows() * m.cols() : axis == 1 ? m.cols() : m.rows();
    if (len == 0 && lines && std::isinf(p) && p < 0)
        throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    std::vector<double> out(lines, 0.0);
    if (lines == 0) return out;
    if (len == 0) {  // the sums of nothing, to their root (p < 0: 0 ** (1 / p) is inf, as NumPy's)
        if (p < 0 && !std::isinf(p)) std::fill(out.begin(), out.end(), std::numeric_limits<double>::infinity());
        return out;
    }
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    const bool by_rows = lines_are_rows(m, axis);
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan(EntryCost(in, stream::walk_bytes(a), Work::wanted));  // (as reduce_axis's)
    with_reduce_compute(m, value_kind(m), [&](auto c) { norms_in<decltype(c)>(a, p, axis, by_rows, out); });
    debug_trace::set_last(axis == -1 ? "reduce.vector_norm" : by_rows ? "reduce.norm_rows" : "reduce.norm_columns");
    return out;
}

std::unique_ptr<VectorBase> reduce_axis(const MatrixBase& m, AxisReduction given, int axis) {
    if (axis != 0 && axis != 1) throw std::invalid_argument("reduce_axis: axis must be 0 or 1");
    // wide_sum: the sums rounded to the compute dtype (a float16 mean adds in float32, as NumPy's:
    // 60000 + 60000 is inf in float16), not a cast of the operand written out first (a float16
    // file past the memory made a float32 copy twice its size: catalog 692).
    const AxisReduction op = given == Op::WideSum ? Op::Sum : given;
    const DataType dt = given == Op::WideSum && rules::float_part_bits(m.get_data_type()) == 16 ? rules::compute_dtype(m.get_data_type())
                                                                                     : m.get_data_type();
    // The sums of what has no storage yet, on the caller's product route (ones @ M): a pending
    // product's as (ones @ A) @ B, a pending float sum's as ones @ A + ones @ B, a causal matrix's
    // relation from the order layer (its row and column counts; its bits are not built, 523).
    if (op == Op::Sum && narrow_float(m.get_data_type()) && pending_sum_view(m)) {
        std::unique_ptr<VectorBase> out;
        const MatrixBase* const terms[] = {&m};  // (a pending sum: the storages of its terms)
        EntryCost cost(terms);
        const core::StoreId id = cost.result(line_shape(m, op, axis, dt), core::How::Placed, {});
        core::Plan plan = entry_plan(cost);
        with_reduce_compute(m, value_kind(m), [&](auto c) {
            using C = decltype(c);
            if constexpr (!rules::Rules<C>::is_int) {
                std::vector<typename SumOf<C>::Line> v(axis == 1 ? m.rows() : m.cols());
                if (distributed_sums<C>(m, axis, 1.0, v)) out = SumOf<C>::lines(v, dt, LinesOut{plan, id, op, axis});
            }
        });
        if (out) {
            debug_trace::set_last("lazy.sum.lines");
            return out;
        }
    }
    if (op == Op::Sum && (pending_product_view(m) || order::pending_relation(m) ||
                        (pending_sum_view(m) && !is_integer_or_bit(m.get_data_type()))))
        return nullptr;
    const uint64_t len = axis == 1 ? m.cols() : m.rows();
    const bool identity = op == Op::Sum || op == Op::NanSum || op == Op::Prod || op == Op::Any ||
                          op == Op::All || op == Op::CountNonzero || op == Op::CountNotNan || op == Op::SqDev;
    if (len == 0 && !identity) {  // (NumPy: whatever the number of lines)
        if (op == Op::ArgMax || op == Op::ArgMin)
            throw std::invalid_argument(std::string("attempt to get ") + axis_reduction_name(op) + " of an empty sequence");
        throw std::invalid_argument(std::string("zero-size array to reduction operation ") + axis_reduction_name(op) + " which has no identity");
    }
    // A transpose is read as stored, its axis flipped: the lines of A.T along axis 0 are A's rows,
    // each in the same order, so one front-to-back pass (through the view, column by column, a
    // file past the memory was read once per readahead window: bug catalog 527, 300 s for 1 s).
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    const bool by_rows = lines_are_rows(m, axis);
    // The call's plan: the operand and the vector of results declared, and the line kernels' scratch charged to it and held
    // within the claims of their loops (core::Plan::loop; LAYER_ENFORCEMENT.md §2.3).
    const MatrixBase* const in[] = {&a};
    EntryCost cost(in, stream::walk_bytes(a), Work::wanted);
    const core::StoreId id = cost.result(line_shape(m, op, axis, dt), core::How::Placed, {});
    core::Plan plan = entry_plan(cost);
    std::unique_ptr<VectorBase> out;
    with_reduce_compute(m, value_kind(m), [&](auto c) {
        using C = decltype(c);
        // The caller's product route (ones @ A: the bit kernels) for the column sums of bits
        // (causal n = 4096: 0.5 ms, the loop's bit blocks 1.4) and for the sums of bits read
        // with explicit reads (the other reductions read their lines through the mapping).
        if (op == Op::Sum && ((!by_rows && reduce::two_valued<C>(a)) || !reduce::reads_lines<C>(a))) return;
        out = axis_lines<C>(a, by_rows, dt, LinesOut{plan, id, op, axis});
    });
    if (out) debug_trace::set_last(by_rows ? "reduce.rows" : "reduce.columns");
    return out;
}

// nanmean's lines: nansum and count_notnan of each line in one pass (Both), each vector as
// reduce_axis gives it (an integer or bit matrix has no nan: its sums and the line length).
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<VectorBase>> nansum_count_axis(const MatrixBase& m, int axis) {
    if (axis != 0 && axis != 1) throw std::invalid_argument("nansum_count_axis: axis must be 0 or 1");
    const uint64_t lines = axis == 1 ? m.rows() : m.cols(), len = axis == 1 ? m.cols() : m.rows();
    const core::Shape counts = line_shape(m, Op::CountNotNan, axis, DataType::UNKNOWN);
    if (value_kind(m) == ReductionValue::Kind::Int) {
        auto sums = reduce_axis(m, Op::Sum, axis);
        EntryCost cost({});
        const core::StoreId id = cost.result(counts, core::How::Placed, {});
        core::Plan plan = entry_plan(cost);
        return {std::move(sums), vector_in<int64_t>(LinesOut{plan, id, Op::CountNotNan, axis}, lines, [&](uint64_t) { return static_cast<int64_t>(len); })};
    }
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    const bool by_rows = lines_are_rows(m, axis);
    const MatrixBase* const in[] = {&a};
    EntryCost cost(in, stream::walk_bytes(a), Work::wanted);
    const core::StoreId sums = cost.result(line_shape(m, Op::NanSum, axis, m.get_data_type()), core::How::Placed, {}),
                        counted = cost.result(counts, core::How::Placed, {});
    core::Plan plan = entry_plan(cost);
    std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<VectorBase>> out;
    with_reduce_compute(m, value_kind(m), [&](auto c) {
        using C = decltype(c);
        using S = SumOf<C, true>;
        const auto acc = lines_of<C, Both<S, Count<C, true>>>(a, by_rows);
        std::vector<typename S::Line> v;
        v.reserve(acc.size());
        for (const auto& q : acc) v.push_back(q.a.line());
        out.first = S::lines(v, m.get_data_type(), LinesOut{plan, sums, Op::NanSum, axis});
        out.second = vector_in<int64_t>(LinesOut{plan, counted, Op::CountNotNan, axis}, acc.size(), [&](uint64_t q) { return static_cast<int64_t>(acc[q].b.c); });
    });
    debug_trace::set_last(by_rows ? "reduce.rows" : "reduce.columns");
    return out;
}

}  // namespace pycauset
