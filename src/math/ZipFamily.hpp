#pragma once
// The zip family (documentation/dev/design/OPERATOR_LAYER.md §3.4): out = f(a, b, ...) element by element, the
// operands broadcast to the result's shape (NumPy's rule: a dimension of 1 repeats). The operation is the functor
// `f`, a step of the once-through loop (StreamFamily.hpp: Each), whose walk (elements) reads the operands and writes
// the result, for two operands as for three. The caller resolves the result's dtype and class (one promotion table, one
// structure rule) and creates it.

#include <array>

#include "StreamFamily.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"  // convert

namespace pycauset::zip {

// The family's entry: f(in...) computed in `compute`, written into `out` (its dtype the stored type; a predicate's is
// bool).
template <size_t N, typename F>
void nary(const std::array<const MatrixBase*, N>& in, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    pattern::count_loop(out, work::Route::zip);
    const auto go = [&]<typename K, typename Out>() { stream::elements(stream::Each<K, Out, N, F>{f}, in, out); };
    stream::in_types<N, F>(compute, out.get_data_type(), go);
    debug_trace::set_last(trace);
}
template <typename F>
void binary(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    nary(std::array<const MatrixBase*, 2>{&a, &b}, out, compute, f, trace);
}

}  // namespace pycauset::zip
