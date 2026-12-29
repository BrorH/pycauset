// Running sums and products (NumPy's cumsum, cumprod, nancumsum, nancumprod) on the once-through loop
// (STREAM_FAMILY.md; protocol: Adding Operations).
#include "pycauset/math/Scans.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include "MapFamily.hpp"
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
    PYCAUSET_SCALAR_INLINE R first(R x) const {
        return kNan && rules::Rules<R>::isnan(x) ? R(1) : x;
    }
    template <typename R>
    PYCAUSET_SCALAR_INLINE bool operator()(R& r, R x) const {
        if (kNan && rules::Rules<R>::isnan(x)) return true;
        return rules::Rules<R>::mul_checked(r, x, r);
    }
};

// r + x or r * x along a line, every prefix kept: a step of the once-through loop. F is Plus / Times:
//     R first(R x) const;                // the running value after a line's first element
//     bool operator()(R& r, R x) const;  // r <- r op x; false where an integer result does not fit R
// R is the result's integer type, or the compute type of a float result; a half precision result
// is rounded after every step (NumPy stores every prefix in the result's dtype).
template <typename R, typename Out, typename F>
struct Prefixes {
    using Value = R;
    using Result = Out;
    struct State {
        R r{};
        bool started = false;
    };
    F f;
    const char* name;  // (for the error)
    DataType dt;

    [[noreturn]] void overflow() const {
        throw std::overflow_error(std::string(name) + ": a running value does not fit " + dtype_name(dt) +
                                  " (PyCauset does not wrap; NumPy would)");
    }
    static PYCAUSET_SCALAR_INLINE bool same_bits(const R& a, const R& b) { return std::memcmp(&a, &b, sizeof(R)) == 0; }
    // The prefix r as the result holds it; r goes on from that value.
    static PYCAUSET_SCALAR_INLINE Out kept(R& r) {
        const Out v = static_cast<Out>(r);
        r = static_cast<R>(v);
        return v;
    }

    State begin() const { return {}; }
    // (The line's first element is out of the loop: the flattening of 2^20 complex values ran at 0.3x
    // NumPy with it inside.)
    void span(State& s, const R* __restrict x, uint64_t len, Out* __restrict o) const {
        uint64_t k = 0;
        R r = s.r;
        if (!s.started && len) {
            r = f.template first<R>(x[0]), s.started = true;
            o[k++] = kept(r);
        }
        for (; k < len; ++k) {
            if (!f(r, x[k])) overflow();
            o[k] = kept(r);
        }
        s.r = r;
    }
    // Once a step leaves r as it was, the rest of the run is r (a sum over zeros, a product past a
    // zero, a triangle's empty part in O(1)).
    void repeat(State& s, R v, uint64_t count, Out* o) const {
        for (uint64_t k = 0; k < count; ++k) {
            const R before = s.r;
            const bool was = s.started;
            if (!was) s.r = f.template first<R>(v), s.started = true;
            else if (!f(s.r, v)) overflow();
            const Out p = kept(s.r);
            if (was && same_bits(before, s.r)) {
                if (o) std::fill(o + k, o + count, p);
                return;
            }
            if (o) o[k] = p;
        }
    }
    // (A function of its own: inlined into the loop over the bands, GCC kept a spilled register in it, an
    // instruction a value.)
    PYCAUSET_NOINLINE void across(R* __restrict z, const R* __restrict x, uint64_t len, Out* __restrict o, bool first) const {
        if (first) {
            for (uint64_t j = 0; j < len; ++j) z[j] = f.template first<R>(x[j]), o[j] = kept(z[j]);
            return;
        }
        for (uint64_t j = 0; j < len; ++j) {
            R r = z[j];
            if (!f(r, x[j])) overflow();
            o[j] = kept(r);
            z[j] = r;
        }
    }
    // Whether a line's leading structural zeros scan to 0.
    bool zeros_stay(R zero) const {
        R r = f.template first<R>(zero);
        return same_bits(r, R(0)) && f(r, zero) && same_bits(r, R(0));
    }
};

template <typename Step>
std::unique_ptr<MatrixBase> prefixes(const MatrixBase& a, stream::Lines lines, const Step& step) {
    // The plan once the result's class is known: a triangle's rows, not a dense result's (twice
    // its size: with PR 632 that estimate also decides a disk refusal).
    const stream::ResultClass c = stream::result_class(step, a, lines);
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan(step.name, in, result_bytes_of(a.rows(), a.cols(), step.dt, c.structure), false,
                                       stream::walk_bytes(a), Work::wanted);
    auto out = stream::run(step, a, lines, step.dt, c);
    pattern::count_loop(*out, work::Route::scan);
    debug_trace::set_last(lines == stream::Lines::One ? "scan.flat" : lines == stream::Lines::Rows ? "scan.rows" : "scan.columns");
    return out;
}

// The types a running value R is stored as: R itself, or half precision for a single precision R.
template <typename R> struct stored_as { using types = std::tuple<R>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };

// (A function, not a lambda in scan's: MSVC takes an outer generic lambda's type alias from another instantiation.)
template <typename R, typename F, typename... Outs>
std::unique_ptr<MatrixBase> stored_in(const MatrixBase& a, stream::Lines lines, DataType result, const F& f, const char* name,
                                      std::tuple<Outs...>*) {
    std::unique_ptr<MatrixBase> out;
    visit_dtype_in<Outs...>(result, [&](auto tag) {
        out = prefixes(a, lines, Prefixes<R, typename decltype(tag)::type, F>{f, name, result});
    });
    return out;
}

// f along a's lines, running in `compute`, stored as `result`. A transposed dense or triangular
// operand is scanned as stored along the other axis (its rows are the logical columns), the result
// transposed; an operand equal to its transpose (the symmetric class, a diagonal) scans its columns
// as its rows, the result transposed.
template <typename F>
std::unique_ptr<MatrixBase> scan(const MatrixBase& a, stream::Lines lines, DataType compute, DataType result, const F& f,
                                 const char* name) {
    using stream::Lines;
    if (lines != Lines::One) {
        const Structure s = a.get_structure();
        if (a.is_transposed() && (s == Structure::DENSE || s == Structure::TRIANGULAR))
            return scan(*a.transpose(), lines == Lines::Rows ? Lines::Columns : Lines::Rows, compute, result, f, name)->transpose();
        const bool own_transpose = !a.is_subview() && a.rows() == a.cols() &&
                                   (s == Structure::SYMMETRIC || is_diagonal_family(s));
        if (lines == Lines::Columns && own_transpose) return scan(a, Lines::Rows, compute, result, f, name)->transpose();
    }
    std::unique_ptr<MatrixBase> out;
    visit_dtype(compute, [&](auto ct) {
        using R = typename decltype(ct)::type;
        if constexpr (values::is_compute_v<R>)
            out = stored_in<R>(a, lines, result, f, name, static_cast<typename stored_as<R>::types*>(nullptr));
    });
    if (!out) throw std::logic_error(std::string(name) + ": no loop runs in " + dtype_name(compute) + " into " + dtype_name(result));
    return out;
}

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

// Entry: a running sum or product (protocol: Adding Operations; the once-through loop: STREAM_FAMILY.md).
//   result:  NumPy's dtype (resolve_accumulate: int64 / uint64 for integers and bool) or `dtype`;
//            the operand's shape (axis -1: 1 x rows*cols); dense, or a triangle (prefixes above)
//   compute: an integer result in itself (exact, checked), a float one in compute_dtype_for
//   kernel:  stream::run with the step Prefixes over Plus / Times
std::unique_ptr<MatrixBase> accumulate(const MatrixBase& m, ScanOp op, int axis, DataType dtype) {
    const char* name = name_of(op);
    if (axis < -1 || axis > 1) throw std::invalid_argument(std::string(name) + ": axis must be 0, 1 or None");
    const DataType result = dtype == DataType::UNKNOWN ? promotion::resolve_accumulate(m.get_data_type()) : dtype;
    if (result == DataType::BIT) throw std::invalid_argument(std::string(name) + ": a bool result is not supported");
    const DataType compute =
        is_integer_or_bit(result) ? result : promotion::compute_dtype_for(result, m.get_data_type(), promotion::Compute::Math);
    const stream::Lines lines = axis == -1 ? stream::Lines::One : axis == 1 ? stream::Lines::Rows : stream::Lines::Columns;
    switch (op) {
        case ScanOp::Sum: return scan(m, lines, compute, result, Plus<false>{}, name);
        case ScanOp::Prod: return scan(m, lines, compute, result, Times<false>{}, name);
        case ScanOp::NanSum: return scan(m, lines, compute, result, Plus<true>{}, name);
        case ScanOp::NanProd: return scan(m, lines, compute, result, Times<true>{}, name);
    }
    throw std::invalid_argument("scan: unknown operation");
}

std::unique_ptr<VectorBase> accumulate(const VectorBase& v, ScanOp op, DataType dtype) {
    const auto row = as_row_matrix(v);
    return as_vector(accumulate(*row, op, 1, dtype));
}

}  // namespace pycauset
