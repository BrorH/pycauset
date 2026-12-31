#pragma once
// The kernels of the whole-matrix reductions (ReduceKernels.hpp), for the units that compile them.
#include "ReduceKernels.hpp"

namespace pycauset {
namespace {

// An extremes loop's `bounded` flag, where it has one. A function template, not an `if constexpr`
// in the caller's generic lambda: VS 18 (14.51) loses that lambda's captures inside it (C2065).
template <class E>
void set_bounded(E& e, bool bounded) {
    if constexpr (requires { e.bounded; }) e.bounded = bounded;
}

}  // namespace

template <typename C>
void WholeReductions<C>::sum(const MatrixBase& a, ReductionValue& out) {
    reduce::run<C>(a, SumOf<C>{}).store(out);
}

template <typename C>
void WholeReductions<C>::nansum(const MatrixBase& a, ReductionValue& out) {
    reduce::run<C>(a, SumOf<C, true>{}).store(out);
}

template <typename C>
void WholeReductions<C>::nansum_count(const MatrixBase& a, NanSumCount& out) {
    const auto r = reduce::run<C>(a, Both<SumOf<C, true>, Count<C, true>>{});
    r.a.store(out.sum);
    out.count = r.b.c;
}

template <typename C>
void WholeReductions<C>::prod(const MatrixBase& a, ReductionValue& out) {
    reduce::run<C>(a, ProdOf<C>{}).store(out);
}

template <typename C>
uint64_t WholeReductions<C>::count(const MatrixBase& a, bool not_nan) {
    return not_nan ? reduce::run<C>(a, Count<C, true>{}).c : reduce::run<C>(a, Count<C>{}).c;
}

template <typename C>
bool WholeReductions<C>::contains(const MatrixBase& a, bool zero) {
    return reduce::run<C>(a, Seen<C>{.zero = zero}).hit;
}

template <typename C>
void WholeReductions<C>::extremes(const MatrixBase& a, bool bits, ReductionValue& lo, ReductionValue& hi) {
    ExtremesOf<C> init;
    set_bounded(init, bits);
    reduce::run<C>(a, init).store(lo, hi);
}

template <typename C>
void WholeReductions<C>::nanextremes(const MatrixBase& a, ReductionValue& lo, ReductionValue& hi) {
    reduce::run<C>(a, ExtremesOf<C, true>{}).store(lo, hi);
}

template <typename C>
uint64_t WholeReductions<C>::arg_extreme(const MatrixBase& a, bool max) {
    return max ? reduce::run<C>(a, ArgOf<C, true>{}).pos : reduce::run<C>(a, ArgOf<C, false>{}).pos;
}

template <typename C>
double WholeReductions<C>::squares(const MatrixBase& a) {
    return reduce::run<C>(a, SquareSum<C>{}).s;
}

template <typename C>
double WholeReductions<C>::sq_deviations(const MatrixBase& a) {
    return reduce::run<C>(a, SqDev<C>{}).s;
}

template <typename C>
StoredMagnitudes WholeReductions<C>::magnitudes(const MatrixBase& a) {
    return reduce::run<C>(a, Magnitudes<C>{}).m;
}

}  // namespace pycauset
