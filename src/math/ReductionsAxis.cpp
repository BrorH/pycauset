// Reductions along an axis (R2 B7): the entries. Their kernels, reduce::each_row / each_column with the
// accumulators of ReduceAccumulators.hpp, are in ReduceLines.hpp, compiled a unit per compute type.
#include "pycauset/math/Reductions.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"  // view_rounds_values, write_out
#include "pycauset/order/RelationMatrix.hpp"
#include "ReduceKernels.hpp"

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

// The dtype of op's line results (`dt`: the sums', reduce_axis's). An exact integer sum may be made uint64 instead
// (vector_in), of the same size.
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

// The line sums of a pending sum over stored terms, each term's lines read on its own (one pass,
// a transpose as stored) and added in the accumulator's double precision, rounded once: the
// product route (ones @ A +- ones @ B) rounds each term's sums to the dtype first, so a float32
// difference cancelled to its terms' rounding (catalog 575: sum(A - A.T, axis=1) 4.6e-3 off,
// NumPy 1e-5). Terms of the sum's dtype only (another pending sum recursively); false for
// anything else (a pending product, a relation, a mixed dtype): the product route then.
template <typename C>
bool distributed_sums(const MatrixBase& m, int axis, std::complex<double> k, typename SumOf<C>::Line* out) {
    if (const auto s = pending_sum_view(m)) {
        const std::complex<double> f = k * s->factor;
        return s->left->get_data_type() == m.get_data_type() && s->right->get_data_type() == m.get_data_type() &&
               distributed_sums<C>(*s->left, axis, f, out) && distributed_sums<C>(*s->right, axis, s->subtract ? -f : f, out);
    }
    if (pending_product_view(m) || order::pending_relation(m)) return false;
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    return LineReductions<C>::add_sums(a, lines_are_rows(m, axis), k, out);
}

// Whether a float dtype's sums are kept wider than it (float16 / float32 and their complex kinds).
constexpr bool narrow_float(DataType d) {
    return (is_real_float_dtype(d) || is_complex_dtype(d)) && d != DataType::FLOAT64 && d != DataType::COMPLEX128;
}

}  // namespace

namespace {
// The p-norm of nothing (`len` 0), else none: 0, or for p < 0 inf (0 ** (1 / p), as NumPy's).
std::optional<double> empty_norm(uint64_t len, double p) {
    if (std::isnan(p)) throw std::invalid_argument("norm: invalid norm order nan");
    if (len) return std::nullopt;
    if (std::isinf(p) && p < 0) throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    return p < 0 ? std::numeric_limits<double>::infinity() : 0.0;
}
}  // namespace

// Entries: NumPy's vector norms of each line, and of every element (Reductions.hpp).
//   result:  float64 values (the caller casts to NumPy's dtype)
//   kernel:  the reduce family: SquareSum (p = 2), Count (0), AbsPower (the others); a transpose
//            read as stored, a symmetric matrix's columns as its rows (reduce_axis's rules)
std::unique_ptr<VectorBase> vector_norms(const MatrixBase& m, double p, int axis) {
    if (axis != 0 && axis != 1) throw std::invalid_argument("vector_norms: axis must be 0 or 1");
    if (view_rounds_values(m)) return vector_norms(*write_out(m), p, axis);
    const uint64_t lines = axis == 1 ? m.rows() : m.cols();
    const std::optional<double> none = lines ? empty_norm(axis == 1 ? m.cols() : m.rows(), p) : std::optional<double>();
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    const bool by_rows = lines_are_rows(m, axis);
    const MatrixBase* const in[] = {&a};
    EntryCost cost(in, stream::walk_bytes(a), Work::wanted);  // (as reduce_axis's)
    const core::StoreId id = cost.result(core::Shape::vector(lines, rules::float_dtype(64, false)), core::How::Placed, {});
    core::Plan plan = entry_plan(cost);
    const LinesOut to{plan, id, Op::Sum, axis};
    if (lines == 0 || none)
        return vector_from<double>(to, lines, [&](const auto& put) { put(0, lines, [&](uint64_t) { return *none; }); });
    std::unique_ptr<VectorBase> out;
    with_reduce_compute(m, value_kind(m), [&](auto c) { out = LineReductions<decltype(c)>::norms(a, p, by_rows, to); });
    debug_trace::set_last(by_rows ? "reduce.norm_rows" : "reduce.norm_columns");
    return out;
}
std::pair<double, double> line_norm_range(const MatrixBase& m, int axis) {
    if (view_rounds_values(m)) return line_norm_range(*write_out(m), axis);
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    const bool by_rows = lines_are_rows(m, axis);
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan(EntryCost(in, stream::walk_bytes(a), Work::wanted));
    std::pair<double, double> out;
    with_reduce_compute(m, value_kind(m), [&](auto c) { out = LineReductions<decltype(c)>::norm_range(a, by_rows); });
    debug_trace::set_last(by_rows ? "reduce.norm_rows" : "reduce.norm_columns");
    return out;
}
double vector_norm(const MatrixBase& m, double p) {
    if (view_rounds_values(m)) return vector_norm(*write_out(m), p);
    if (const auto none = empty_norm(m.rows() * m.cols(), p)) return *none;
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan(EntryCost(in, stream::walk_bytes(a), Work::wanted));
    double out = 0.0;
    with_reduce_compute(m, value_kind(m), [&](auto c) { out = LineReductions<decltype(c)>::norm(a, p); });
    debug_trace::set_last("reduce.vector_norm");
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
                using Line = typename SumOf<C>::Line;
                const uint64_t lines = axis == 1 ? m.rows() : m.cols();
                const core::Plan held = scratch_plan<Line>(lines);  // (the terms are added in the wide type, all lines of each)
                const core::PoolScratch<Line> v(lines, /*zeroed=*/true);
                if (distributed_sums<C>(m, axis, 1.0, v.get()))
                    out = SumOf<C>::lines(LinesOut{plan, id, op, axis}, lines, [&](const auto& put) {
                        put(0, lines, [&](uint64_t q) { return v[q]; });
                    }, dt);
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
        out = LineReductions<decltype(c)>::lines(a, by_rows, dt, LinesOut{plan, id, op, axis});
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
        return {std::move(sums), vector_from<int64_t>(LinesOut{plan, id, Op::CountNotNan, axis}, lines, [&](const auto& put) {
                    put(0, lines, [&](uint64_t) { return len; });
                })};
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
        out = LineReductions<decltype(c)>::nansum_count(a, by_rows, m.get_data_type(), LinesOut{plan, sums, Op::NanSum, axis},
                                                         LinesOut{plan, counted, Op::CountNotNan, axis});
    });
    debug_trace::set_last(by_rows ? "reduce.rows" : "reduce.columns");
    return out;
}

}  // namespace pycauset
