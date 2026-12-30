#pragma once
// The map family (documentation/dev/design/OPERATOR_LAYER.md §3.4): out = f(a) element by element. The operation is the
// functor `f`, a step of the once-through loop (StreamFamily.hpp: Each), whose walk (elements) reads the operand and
// writes the result. An operation declares its algebra (Pattern.hpp), its result dtype and the compute dtype it runs in;
// the family picks the result's class, creates it, and runs f over the part of it that is stored (a triangle's
// n(n+1)/2 values, a diagonal's n).

#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>

#include "StreamFamily.hpp"
#include "Pattern.hpp"
#include "Values.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"

namespace pycauset::map {

// The identity: a conversion is the map of x -> x into the result dtype.
struct Identity {
    static constexpr bool kSame = true;
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x) const { return x; }
};

// f over the stored part of a new result of class st (a triangle with its diagonal or without) and dtype out_dt, or of
// the destination's storage where there is one (A += x, out=), a's class whatever it is.
template <typename Step>
std::unique_ptr<MatrixBase> made(const MatrixBase& a, Structure st, bool has_diagonal, DataType out_dt, const Step& step) {
    const uint64_t rows = a.rows(), n = a.cols();
    const std::array<const MatrixBase*, 1> in{&a};
    const core::Plan plan = entry_plan("map", in, result_bytes_of(rows, n, out_dt, st), true, band_walk_bytes(a), Work::wanted);
    MatrixOptions opts;
    opts.has_diagonal = st == Structure::TRIANGULAR && has_diagonal;
    const bool zeroed = stream::zeros_beside_diagonal(step, a, st);
    auto out = core::Destination::take(rows, n, out_dt, st, opts.has_diagonal, !zeroed, in);
    if (!out) {
        std::optional<UninitializedStorage> u;  // every stored element is written
        if (!zeroed) u.emplace();
        out = ObjectFactory::create_matrix(rows, n, out_dt, st, "", opts);
    }
    pattern::count_loop(*out, work::Route::map);
    stream::elements(step, in, *out, zeroed);
    return out;
}

// f(a) as a new matrix of class st (a triangle with its diagonal or without), whatever a's class:
// only the elements st stores are read (pack_as: its caller vouches for the others). A dense
// result is stored in its logical orientation (a conversion's result, which a LAPACK call reads
// as stored).
template <typename F>
std::unique_ptr<MatrixBase> into(const MatrixBase& a, Structure st, bool has_diagonal, DataType compute, DataType result,
                                 const F& f, const char* trace) {
    std::unique_ptr<MatrixBase> out;
    const auto go = [&]<typename K, typename Out>() { out = made(a, st, has_diagonal, result, stream::Each<K, Out, 1, F>{f}); };
    stream::in_types<1, F>(compute, result, go);
    debug_trace::set_last(trace);
    return out;
}

template <typename F>
std::unique_ptr<MatrixBase> dense(const MatrixBase& a, DataType compute, DataType result, const F& f, const char* trace) {
    return into(a, Structure::DENSE, false, compute, result, f, trace);
}

// f(a) in the class the algebra keeps, a read in its own orientation.
template <typename F>
std::unique_ptr<MatrixBase> unary_as_read(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result,
                                          const F& f, const char* trace) {
    const Structure st = pattern::unary_result(a, alg, result);  // (a triangle only from a triangle)
    return into(a, st, pattern::has_diagonal(a), compute, result, f, trace);
}

// The family's one entry: f(a) computed in `compute`, stored as `result`, in the class the
// algebra keeps. f(A^T) = f(A)^T: a transposed dense or triangular operand (a lower triangle) is
// mapped as stored (rows of its storage, not strided columns), the result a transposed view.
template <typename F>
std::unique_ptr<MatrixBase> unary(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result,
                                  const F& f, const char* trace) {
    if (alg.zero)  // the zero matrix (a zero block) stays one: pattern::zero_result
        if (auto r = pattern::zero_result(a, result)) {
            debug_trace::set_last(trace);
            return r;
        }
    if (a.is_transposed() && (a.get_structure() == Structure::DENSE || a.get_structure() == Structure::TRIANGULAR))
        return unary_as_read(*a.transpose(), alg, compute, result, f, trace)->transpose();
    return unary_as_read(a, alg, compute, result, f, trace);
}

// The two-valued rule (OPERATOR_LAYER.md 3.2): an operand whose every value is one of two picked by
// a causal bit (the bits themselves, a cast view k * C, a closure C +- C^T) maps to two values, so
// f(a) is a view over the same bits with f's values, O(1), where the result's cell type has a view
// class and the view is the eager result's class:
//   a triangle of bits: where f keeps structural zeros (alg.zero); a shifted diagonal maps too;
//   a closure C + C^T: always (its lower half holds the same two values);
//   a closure C - C^T: where f takes each mirrored value to the mirror and the diagonal's 0 to 0
//   (x * inf has nan there: no antisymmetry, the eager result is dense).
// Null: not this case (the caller maps the values the usual way).
template <typename C, typename Out, typename F>
std::unique_ptr<MatrixBase> two_valued_as(const MatrixBase& a, const pattern::Algebra& alg, const F& f) {
    if constexpr (!is_bit_closure_cell_v<Out> || !requires(C x) { static_cast<Out>(f(x)); }) {
        return nullptr;
    } else {
        const auto tv = values::two_values_of<C>(a);
        if (!tv) return nullptr;
        const auto g = [&](C x) { return static_cast<Out>(f(x)); };
        const Out one = g(tv->v1), zero = g(tv->v0);
        if (tv->closure_sign != 0) {
            if (tv->closure_sign < 0) {
                const auto mirror = [](Out v) { return SymmetricMatrix<Out>::template mirror_as<Structure::ANTISYMMETRIC>(v); };
                if (!(g(tv->l1) == mirror(one)) || !(g(tv->l0) == mirror(zero)) || !(g(C(0)) == Out(0))) return nullptr;
            }
            return std::make_unique<BitClosure<Out>>(*tv->bits, tv->closure_sign, one, zero);
        }
        if constexpr (!is_bit_scaled_cell_v<Out>) {
            return nullptr;
        } else {
            if (!alg.zero) return nullptr;
            std::optional<Out> shift;
            if (tv->diag) shift = g(*tv->diag);
            auto view = std::make_unique<BitScaledMatrix<Out>>(*tv->bits, one, zero, shift);
            view->set_transposed(a.is_transposed());  // f(A^T) = f(A)^T
            return view;
        }
    }
}
template <typename C, typename F, typename... Outs>
std::unique_ptr<MatrixBase> two_valued_outs(const MatrixBase& a, const pattern::Algebra& alg, DataType result, const F& f,
                                            std::tuple<Outs...>*) {
    std::unique_ptr<MatrixBase> r;
    visit_dtype_in<Outs...>(result, [&](auto tag) { r = two_valued_as<C, typename decltype(tag)::type>(a, alg, f); });
    return r;
}
template <typename F>
std::unique_ptr<MatrixBase> two_valued(const MatrixBase& a, const pattern::Algebra& alg, DataType compute, DataType result,
                                       const F& f, const char* trace) {
    if (a.is_subview() || a.rows() != a.cols()) return nullptr;
    if (!is_complex_dtype(a.get_data_type()) && a.get_scalar().imag() != 0.0) return nullptr;  // (no real values)
    std::unique_ptr<MatrixBase> out;
    visit_dtype(compute, [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (values::is_compute_v<C>) {
            if constexpr (F::template accepts<C>)
                out = two_valued_outs<C>(a, alg, result, f,
                                         static_cast<std::tuple<int8_t, int16_t, int32_t, double, std::complex<double>>*>(nullptr));
        }
    });
    if (out) debug_trace::set_last(trace);
    return out;
}

}  // namespace pycauset::map
