#pragma once
// The zip family (documentation/dev/design/OPERATOR_LAYER.md §3.4): out = f(a, b, ...) element by element, the
// operands broadcast to the result's shape (NumPy's rule: a dimension of 1 repeats). The operation is the functor
// `f`, a template argument of the span loops below only; the once-through loop (StreamFamily.hpp, elements) walks the
// operands and the result, for two operands as for three. The caller resolves the result's dtype and class (one
// promotion table, one structure rule) and creates it.
//
// A functor is a struct with
//     template <typename C> static constexpr bool accepts;   // the compute types it has a loop for
//     template <typename C> C operator()(C x, C y) const;     // one argument an operand; bool, with kPredicate
// and says what else holds for it:
//     static constexpr bool kPredicate;  // a bool result (a comparison), stored as bits
//     static constexpr bool kNoBounds;   // its results are rarely bounded again (& | ^): no min / max pass
//     static constexpr bool kOnlyRead;   // it reports what it sees (an overflow): never asked of a pair not there
//     using Stored = std::tuple<...>;    // the result types of its loop, where not stored_as<C>
// The result is stored as C, or narrowed (half precision from single, the narrow integer dtypes
// from their compute dtype: the callers' value bounds make every value fit).

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "StreamFamily.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ScalarOps.hpp"  // convert

namespace pycauset::zip {

using stream::Args;

// An operand of a span loop: values (a span), a constant, or a real dense row's storage under its
// factor (Reader::scaled_row: the value C(double(x) * s), applied here instead of through a buffer).
enum class Operand { Span, Const, Scaled };
template <Operand M, typename C>
PYCAUSET_SCALAR_INLINE C operand_at(const C* p, C k, double s, uint64_t q) {
    if constexpr (M == Operand::Const) return k;
    else if constexpr (M == Operand::Scaled) return static_cast<C>(static_cast<double>(p[q]) * s);
    else return p[q];
}

template <typename Out>
inline constexpr bool is_half_v = std::is_same_v<Out, float16_t>;

// One computed value as Out (half precision through the bulk conversion, as every other value).
template <typename Out, typename R>
Out narrow1(const R& v) {
    if constexpr (is_half_v<Out>) {
        constexpr uint64_t per = values::is_complex_v<R> ? 2 : 1;
        float f[per];
        if constexpr (per == 2) f[0] = static_cast<float>(v.real()), f[1] = static_cast<float>(v.imag());
        else f[0] = static_cast<float>(v);
        Out o;
        cpu_detail::floats_to_halves(f, reinterpret_cast<uint16_t*>(&o), per);
        return o;
    } else {
        return static_cast<Out>(v);
    }
}

// The modes of N operands as one number, the template argument of a loop: a digit (Operand) each, the first the lowest.
constexpr unsigned mode_base(bool scaled) { return scaled ? 3u : 2u; }
constexpr Operand mode_at(unsigned modes, unsigned base, size_t q) {
    for (; q > 0; --q) modes /= base;
    return static_cast<Operand>(modes % base);
}
constexpr unsigned all_modes(unsigned base, size_t n) {  // base^n
    unsigned m = 1;
    for (; n > 0; --n) m *= base;
    return m;
}
constexpr bool all_const(unsigned modes, unsigned base, size_t n) {
    for (size_t q = 0; q < n; ++q)
        if (mode_at(modes, base, q) != Operand::Const) return false;
    return true;
}

// o[k] = g(x_0[k], ..., x_{N-1}[k]) for k < len, stored as Out.
template <unsigned M, typename C, typename Out, typename F, size_t N, size_t... Q>
PYCAUSET_SCALAR_INLINE void span_body(const Args<C, N>& a, Out* __restrict o, uint64_t len, const F& f, std::index_sequence<Q...>) {
    // Local copies: an int8 / uint8 store may alias anything, so through the references every store
    // would reload the functor's fields and the loop would not vectorize.
    const F g = f;
    const std::array<const C*, N> x = a.x;
    const std::array<C, N> c = a.k;
    if constexpr (is_half_v<Out>) {
        constexpr uint64_t kChunk = 512, per = values::is_complex_v<C> ? 2 : 1;
        C tmp[kChunk];
        for (uint64_t k0 = 0; k0 < len; k0 += kChunk) {
            const uint64_t m = std::min(kChunk, len - k0);
            for (uint64_t k = 0; k < m; ++k) tmp[k] = g(operand_at<mode_at(M, 2, Q)>(x[Q], c[Q], 1.0, k0 + k)...);
            cpu_detail::floats_to_halves(reinterpret_cast<const float*>(tmp), reinterpret_cast<uint16_t*>(o + k0), per * m);
        }
    } else {
        for (uint64_t k = 0; k < len; ++k) o[k] = static_cast<Out>(g(operand_at<mode_at(M, 2, Q)>(x[Q], c[Q], 1.0, k)...));
    }
}
template <unsigned M, typename C, typename Out, typename F, size_t N>
void span_loop(const Args<C, N>& a, Out* o, uint64_t len, const F& f) {
    span_body<M>(a, o, len, f, std::make_index_sequence<N>{});
}
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
// The loop of float / double spans compiled for AVX2 (no FMA: the same roundings), chosen at
// run time (cpu_has_avx2): four doubles a step where the baseline build does two (v / w of 2^22
// ran 5-10% behind r2's AVX2 element-wise kernels).
template <typename C, typename F, size_t N>
__attribute__((target("avx2"))) void span_loop_avx2(const Args<C, N>& a, C* o, uint64_t len, const F& f) {
    span_body<0>(a, o, len, f, std::make_index_sequence<N>{});
}
#endif
template <unsigned M, typename C, typename Out, typename F, size_t N>
void pick_span(unsigned modes, const Args<C, N>& a, Out* o, uint64_t len, const F& f) {
    if constexpr (M + 2 < all_modes(2, N))  // (the last, every operand a constant, has no loop)
        if (modes != M) return pick_span<M + 1>(modes, a, o, len, f);
    span_loop<M>(a, o, len, f);
}

// The same into bits [b, b + len) of w, a word at a time: 64 results as bytes (a loop the compiler vectorizes)
// packed into the word.
template <unsigned M, unsigned Base, typename C, typename F, size_t N, size_t... Q>
void bits_loop(const Args<C, N>& a, uint64_t* w, uint64_t b, uint64_t len, const F& f, std::index_sequence<Q...>) {
    const F g = f;
    const std::array<const C*, N> x = a.x;
    const std::array<C, N> c = a.k;
    const std::array<double, N> s = a.scale;
    alignas(64) bool t[64];
    const auto part = [&](uint64_t k, uint64_t m) {
        for (uint64_t q = 0; q < m; ++q) t[q] = g(operand_at<mode_at(M, Base, Q)>(x[Q], c[Q], s[Q], k + q)...);
        store_bits(w, b + k, m, pack_bytes(t, m));
    };
    uint64_t k = std::min(len, (64 - b % 64) % 64);
    if (k) part(0, k);
    for (; k + 64 <= len; k += 64) {  // whole words (a fixed trip count: vectorized)
        for (uint64_t q = 0; q < 64; ++q) t[q] = g(operand_at<mode_at(M, Base, Q)>(x[Q], c[Q], s[Q], k + q)...);
        w[(b + k) / 64] = pack_bytes(t, 64);
    }
    if (k < len) part(k, len - k);
}
template <unsigned M, unsigned Base, typename C, typename F, size_t N>
void pick_bits_loop(unsigned modes, const Args<C, N>& a, uint64_t* w, uint64_t b, uint64_t len, const F& f) {
    if constexpr (all_const(M, Base, N)) {
        if constexpr (M + 1 < all_modes(Base, N)) return pick_bits_loop<M + 1, Base>(modes, a, w, b, len, f);
    } else {
        if constexpr (M + 1 < all_modes(Base, N))
            if (modes != M) return pick_bits_loop<M + 1, Base>(modes, a, w, b, len, f);
        bits_loop<M, Base>(a, w, b, len, f, std::make_index_sequence<N>{});
    }
}

// The functor F as a step of the once-through loop: N operands read in C, the result stored as Out.
template <typename C, typename Out, size_t N, typename F>
struct Each {
    using Value = C;
    using Result = Out;
    static constexpr bool kMeasured = !requires { F::kNoBounds; };
    static constexpr bool kOnlyRead = requires { F::kOnlyRead; };
    F f;
    auto value(const std::array<C, N>& v) const {
        return std::apply(f, v);
    }
    Out one(const std::array<C, N>& v) const { return narrow1<Out>(value(v)); }
    void span(const Args<C, N>& a, uint64_t len, Out* o) const {
        unsigned modes = 0;
        for (size_t q = 0; q < N; ++q) modes |= a.x[q] ? 0u : 1u << q;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
        if constexpr (rules::Rules<C>::is_real && std::is_same_v<Out, C>)
            if (modes == 0 && cpu_detail::cpu_has_avx2()) return span_loop_avx2(a, o, len, f);
#endif
        pick_span<0>(modes, a, o, len, f);
    }
    void bits(const Args<C, N>& a, uint64_t len, uint64_t* w, uint64_t b) const {
        constexpr unsigned kBase = mode_base(rules::Rules<C>::scaled_reads);
        unsigned modes = 0;
        for (size_t q = N; q-- > 0;)
            modes = modes * kBase + static_cast<unsigned>(!a.x[q] ? Operand::Const : (a.scaled >> q) & 1u ? Operand::Scaled : Operand::Span);
        pick_bits_loop<0, kBase>(modes, a, w, b, len, f);
    }
};

// The storage types a result computed in C may have: C itself, half precision for single, and
// the unsigned dtypes a float operand's result is narrowed to (promotion::compute_dtype_for).
template <typename C> struct stored_as { using types = std::tuple<C>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };
template <> struct stored_as<int32_t> { using types = std::tuple<int32_t, uint16_t, uint8_t>; };
template <> struct stored_as<int64_t> { using types = std::tuple<int64_t, uint32_t>; };

// go<C, Out>() for the stored type Out of a result of dtype d among Outs.
template <typename C, typename Go, typename... Outs>
void run_stored(DataType d, const Go& go, std::tuple<Outs...>*) {
    const bool done = visit_dtype_in<Outs...>(d, [&](auto tag) { go.template operator()<C, typename decltype(tag)::type>(); });
    if (!done) throw std::logic_error(std::string("zip: no result type ") + dtype_name(d) + " for this compute type");
}

// The family's entry: f(in...) computed in `compute` (the compute type C), written into `out` (its dtype the stored
// type Out; a predicate's is bool).
template <typename C, size_t N, typename F>
void computed(const std::array<const MatrixBase*, N>& in, MatrixBase& out, const F& f) {
    const auto go = [&]<typename K, typename Out>() { stream::elements(Each<K, Out, N, F>{f}, in, out); };
    if constexpr (requires { F::kPredicate; }) run_stored<C>(out.get_data_type(), go, static_cast<std::tuple<bool>*>(nullptr));
    else if constexpr (requires { typename F::Stored; }) run_stored<C>(out.get_data_type(), go, static_cast<typename F::Stored*>(nullptr));
    else run_stored<C>(out.get_data_type(), go, static_cast<typename stored_as<C>::types*>(nullptr));
}
template <size_t N, typename F>
void nary(const std::array<const MatrixBase*, N>& in, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    pattern::count_loop(out, work::Route::zip);
    visit_dtype(compute, [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (!values::is_compute_v<C>) {
            throw std::logic_error(std::string("zip: ") + dtype_name(compute) + " is not a compute type");
        } else if constexpr (!F::template accepts<C>) {
            throw std::logic_error(std::string("zip: the operation has no loop for ") + dtype_name(compute));
        } else {
            computed<C>(in, out, f);
        }
    });
    debug_trace::set_last(trace);
}
template <typename F>
void binary(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    nary(std::array<const MatrixBase*, 2>{&a, &b}, out, compute, f, trace);
}

}  // namespace pycauset::zip
