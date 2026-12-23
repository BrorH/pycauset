#pragma once
// The zip family (documentation/dev/design/OPERATOR_LAYER.md §3.4): out = f(a, b) element by element, the
// operands broadcast to the result's shape (NumPy's rule: a dimension of 1 repeats). One loop for
// every binary element-wise operation; the operation is the functor `f`, a template argument of
// that loop only. The caller resolves the result's dtype and class (one promotion table, one
// structure rule) and creates it; the family reads both operands through the value reader
// (Values.hpp) and writes the stored part of the result only.
//
// A row of the result is cut into pieces where each operand is one of
//   bits      two values picked by a bit (causal bits and the views over them: Reader::two_valued);
//   constant  one value (a pattern's structural zero outside its stored columns, a column broadcast);
//   values    a span of values (Reader::segment, or a tile of rows read in bulk);
// so f runs on values where it must and on two or four values once where it can: bits op bits
// picks one of four results per element, bits op a constant one of two, a constant pair fills.
//
// A functor is a struct with
//     template <typename C> static constexpr bool accepts;   // the compute types it has a loop for
//     template <typename C> C operator()(C x, C y) const;
// The result is stored as C, or narrowed (half precision from single, the narrow integer dtypes
// from their compute dtype: the callers' value bounds make every value fit).

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <type_traits>
#include <vector>

#include "MapFamily.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/ScalarOps.hpp"  // convert

namespace pycauset::zip {

// out[k] = tab[2 x[k] + y[k]] for 0 / 1 bytes: masks on the four values' bit patterns (all ones
// where a bit is set), which vectorize; exact for every type (no arithmetic on the values).
template <typename T>
void pick4(const bool* __restrict x, const bool* __restrict y, uint64_t n, const T* tab, T* __restrict out) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) % 8 == 0);
    using U = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t,
              std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
    constexpr uint64_t P = sizeof(T) / sizeof(U);  // words per value: 2 for complex128
    U t[4][P];
    for (int q = 0; q < 4; ++q) std::memcpy(t[q], tab + q, sizeof(T));
    if constexpr (P == 1) {
        // t0 ^ (a & (t0 ^ t2)) ^ (b & (t0 ^ t1)) ^ (a & b & (t0 ^ t1 ^ t2 ^ t3)), stored through
        // memcpy (no staging buffer: vectorizes as a plain loop).
        const U c0 = t[0][0], c1 = static_cast<U>(t[0][0] ^ t[2][0]), c2 = static_cast<U>(t[0][0] ^ t[1][0]),
                c3 = static_cast<U>(t[0][0] ^ t[1][0] ^ t[2][0] ^ t[3][0]);
        for (uint64_t k = 0; k < n; ++k) {
            const U ma = static_cast<U>(U(0) - static_cast<U>(x[k])), mb = static_cast<U>(U(0) - static_cast<U>(y[k]));
            const U v = static_cast<U>(c0 ^ (ma & c1) ^ (mb & c2) ^ (ma & mb & c3));
            std::memcpy(static_cast<void*>(out + k), &v, sizeof(T));
        }
        return;
    }
    U tmp[256 * P];
    for (uint64_t k0 = 0; k0 < n; k0 += 256) {
        const uint64_t len = std::min<uint64_t>(256, n - k0);
        for (uint64_t k = 0; k < len; ++k) {
            const U ma = static_cast<U>(U(0) - static_cast<U>(x[k0 + k])), mb = static_cast<U>(U(0) - static_cast<U>(y[k0 + k]));
            for (uint64_t p = 0; p < P; ++p)
                tmp[k * P + p] = static_cast<U>((t[0][p] & ~ma & ~mb) | (t[1][p] & ~ma & mb) | (t[2][p] & ma & ~mb) |
                                                (t[3][p] & ma & mb));
        }
        std::memcpy(out + k0, tmp, len * sizeof(T));
    }
}

// pick4 over bits straight from two rows' words (bits a0 / b0 onwards): one-byte values eight at a
// time by masks from a byte of each row (no unpacking: int8 C + D, two closures X + Y), others
// a 256-bit chunk at a time unpacked on the stack.
template <typename T>
void pick4_words(const uint64_t* wa, uint64_t a0, const uint64_t* wb, uint64_t b0, uint64_t len, const T* tab,
                 T* __restrict out) {
    uint64_t k = 0;
    if constexpr (sizeof(T) == 1) {
        if (a0 % 8 == 0 && b0 % 8 == 0) {
            uint64_t t[4];
            for (int q = 0; q < 4; ++q) {
                uint8_t v;
                std::memcpy(&v, tab + q, 1);
                t[q] = 0x0101010101010101ULL * v;
            }
            const auto* ba = reinterpret_cast<const uint8_t*>(wa) + a0 / 8;
            const auto* bb = reinterpret_cast<const uint8_t*>(wb) + b0 / 8;
            for (; k + 8 <= len; k += 8) {
                const uint64_t ma = kSpreadByte[ba[k / 8]] * 0xffu, mb = kSpreadByte[bb[k / 8]] * 0xffu;
                const uint64_t v = (t[0] & ~ma & ~mb) | (t[1] & ~ma & mb) | (t[2] & ma & ~mb) | (t[3] & ma & mb);
                std::memcpy(out + k, &v, 8);
            }
        }
    }
    bool ua[256], ub[256];
    for (uint64_t k0 = k; k0 < len; k0 += 256) {
        const uint64_t m = std::min<uint64_t>(256, len - k0);
        unpack_bits(wa, a0 + k0, m, ua);
        unpack_bits(wb, b0 + k0, m, ub);
        pick4(ua, ub, m, tab, out + k0);
    }
}

// Bit rows of a bool result (packed words): m <= 64 bits from bit b, and stored at bit b (b % 64 + m
// <= 64), the other bits of the word kept.
inline uint64_t load_bits(const uint64_t* w, uint64_t b, uint64_t m) {
    const uint64_t q = b / 64, r = b % 64;
    uint64_t v = w[q] >> r;
    if (r && r + m > 64) v |= w[q + 1] << (64 - r);
    return m == 64 ? v : v & ((uint64_t{1} << m) - 1);
}
inline void store_bits(uint64_t* w, uint64_t b, uint64_t m, uint64_t v) {
    const uint64_t q = b / 64, r = b % 64;
    const uint64_t mask = (m == 64 ? ~uint64_t{0} : (uint64_t{1} << m) - 1) << r;
    w[q] = (w[q] & ~mask) | ((v << r) & mask);
}

// An operand of a span loop: values (a span), a constant, or a real dense row's storage under its
// factor (Reader::scaled_row: the value C(double(x) * s), applied here instead of through a buffer).
enum class Operand { Span, Const, Scaled };
template <Operand M, typename C>
PYCAUSET_SCALAR_INLINE C operand_at(const C* p, C k, double s, uint64_t q) {
    if constexpr (M == Operand::Const) return k;
    else if constexpr (M == Operand::Scaled) return static_cast<C>(static_cast<double>(p[q]) * s);
    else return p[q];
}

// Words of an operand's bits from bit b (a stored run: any offset), the word-aligned case apart.
struct WordsAt {
    const uint64_t* w;
    uint64_t r;
    WordsAt(const uint64_t* words, uint64_t b) : w(words ? words + b / 64 : nullptr), r(b % 64) {}
};
template <int Shift>  // 0: aligned; 1: shifted
PYCAUSET_SCALAR_INLINE uint64_t word_at(const WordsAt& a, uint64_t q) {
    if constexpr (Shift == 0) return a.w[q];
    else return (a.w[q] >> a.r) | (a.w[q + 1] << (64 - a.r));
}
template <bool HasA, bool HasB, int SA, int SB>
void words_loop(uint64_t* __restrict o, uint64_t words, WordsAt a, WordsAt b, uint64_t t00, uint64_t t01, uint64_t t10,
                uint64_t t11) {
    for (uint64_t q = 0; q < words; ++q) {
        const uint64_t x = HasA ? word_at<SA>(a, q) : 0, y = HasB ? word_at<SB>(b, q) : 0;
        o[q] = (t00 & ~x & ~y) | (t01 & ~x & y) | (t10 & x & ~y) | (t11 & x & y);
    }
}
// `words` whole result words from the operands' bits at bits ba / bb (a null operand: a constant,
// bit 0): the four results t00 .. t11 as masks.
inline void whole_words(uint64_t* o, uint64_t words, const uint64_t* wa, uint64_t ba, const uint64_t* wb, uint64_t bb,
                        uint64_t t00, uint64_t t01, uint64_t t10, uint64_t t11) {
    const WordsAt a(wa, ba), b(wb, bb);
    const int sa = a.r ? 1 : 0, sb = b.r ? 1 : 0;
    if (!wa) {
        if (sb) words_loop<false, true, 0, 1>(o, words, a, b, t00, t01, t10, t11);
        else words_loop<false, true, 0, 0>(o, words, a, b, t00, t01, t10, t11);
    } else if (!wb) {
        if (sa) words_loop<true, false, 1, 0>(o, words, a, b, t00, t01, t10, t11);
        else words_loop<true, false, 0, 0>(o, words, a, b, t00, t01, t10, t11);
    } else if (sa) {
        if (sb) words_loop<true, true, 1, 1>(o, words, a, b, t00, t01, t10, t11);
        else words_loop<true, true, 1, 0>(o, words, a, b, t00, t01, t10, t11);
    } else {
        if (sb) words_loop<true, true, 0, 1>(o, words, a, b, t00, t01, t10, t11);
        else words_loop<true, true, 0, 0>(o, words, a, b, t00, t01, t10, t11);
    }
}

// f(x[q], y[q]) for q < len into bits [b, b + len) of w, a word at a time: 64 results as bytes (a
// loop the compiler vectorizes) packed into the word.
template <Operand MX, Operand MY, typename C, typename F>
void zip_bits(const C* __restrict x, C kx, double sx, const C* __restrict y, C ky, double sy, uint64_t* w, uint64_t b,
              uint64_t len, const F& f) {
    const F g = f;
    alignas(64) bool t[64];
    const auto part = [&](uint64_t k, uint64_t m) {
        for (uint64_t q = 0; q < m; ++q) t[q] = g(operand_at<MX>(x, kx, sx, k + q), operand_at<MY>(y, ky, sy, k + q));
        store_bits(w, b + k, m, pack_bytes(t, m));
    };
    uint64_t k = std::min(len, (64 - b % 64) % 64);
    if (k) part(0, k);
    for (; k + 64 <= len; k += 64) {  // whole words (a fixed trip count: vectorized)
        for (uint64_t q = 0; q < 64; ++q) t[q] = g(operand_at<MX>(x, kx, sx, k + q), operand_at<MY>(y, ky, sy, k + q));
        w[(b + k) / 64] = pack_bytes(t, 64);
    }
    if (k < len) part(k, len - k);
}

template <typename Out>
inline constexpr bool is_half_v = std::is_same_v<Out, float16_t> || std::is_same_v<Out, complex_half>;

// Whether a dense integer result keeps its measured extremes (an operation whose results are
// rarely bounded again, & | ^, opts out with `static constexpr bool kNoBounds = true`).
template <typename F>
inline constexpr bool kKeepBounds = !requires { F::kNoBounds; };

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

// o[k] = g(x[k], y[k]) for k < len, stored as Out; an operand of mode Const is kx / ky (no span).
template <Operand MX, Operand MY, typename C, typename Out, typename F>
inline void zip_span_k(const C* __restrict x, C kx, const C* __restrict y, C ky, Out* __restrict o, uint64_t len, const F& f) {
    // A local copy: an int8 / uint8 store may alias anything, so through the reference every store
    // would reload the functor's fields and the loop would not vectorize.
    const F g = f;
    if constexpr (is_half_v<Out>) {
        constexpr uint64_t kChunk = 512, per = values::is_complex_v<C> ? 2 : 1;
        C tmp[kChunk];
        for (uint64_t k0 = 0; k0 < len; k0 += kChunk) {
            const uint64_t m = std::min(kChunk, len - k0);
            for (uint64_t k = 0; k < m; ++k) tmp[k] = g(operand_at<MX>(x, kx, 1.0, k0 + k), operand_at<MY>(y, ky, 1.0, k0 + k));
            cpu_detail::floats_to_halves(reinterpret_cast<const float*>(tmp), reinterpret_cast<uint16_t*>(o + k0), per * m);
        }
    } else {
        for (uint64_t k = 0; k < len; ++k) o[k] = static_cast<Out>(g(operand_at<MX>(x, kx, 1.0, k), operand_at<MY>(y, ky, 1.0, k)));
    }
}
template <typename C, typename Out, typename F>
inline void zip_span(const C* x, const C* y, Out* o, uint64_t len, const F& f) {
    zip_span_k<Operand::Span, Operand::Span>(x, C{}, y, C{}, o, len, f);
}
// x or y a constant when kx / ky is given (null span).
template <typename C, typename Out, typename F>
inline void zip_span_or_k(const C* x, C kx, const C* y, C ky, Out* o, uint64_t len, const F& f) {
    if (!x) zip_span_k<Operand::Const, Operand::Span>(x, kx, y, ky, o, len, f);
    else if (!y) zip_span_k<Operand::Span, Operand::Const>(x, kx, y, ky, o, len, f);
    else zip_span(x, y, o, len, f);
}

#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
// zip_span over float / double spans compiled for AVX2 (no FMA: the same roundings), chosen at
// run time (cpu_has_avx2): four doubles a step where the baseline build does two (v / w of 2^22
// ran 5-10% behind r2's AVX2 element-wise kernels).
template <typename C, typename F>
__attribute__((target("avx2"))) void zip_span_avx2(const C* __restrict x, const C* __restrict y, C* __restrict o, uint64_t len,
                                                   const F& f) {
    const F g = f;
    for (uint64_t k = 0; k < len; ++k) o[k] = g(x[k], y[k]);
}
#endif
template <typename C, typename Out, typename F>
void zip_span_fast(const C* x, const C* y, Out* o, uint64_t len, const F& f) {
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    if constexpr (rules::Rules<C>::is_real && std::is_same_v<Out, C>) {
        if (cpu_detail::cpu_has_avx2()) return zip_span_avx2(x, y, o, len, f);
    }
#endif
    zip_span(x, y, o, len, f);
}

// An integer result's exact extremes, measured while written (one min / max per task while the
// values are in cache) and kept with the result (derived-value cache), so the next integer
// operation needs no scan. Only when value ranges are kept.
template <typename Out>
struct Bounds {
    static constexpr bool kInt = rules::Rules<Out>::is_int;
    bool on = false;
    std::atomic<bool> dropped{false};  // a piece picked from bits: not measured, nothing kept
    std::vector<Out> lo, hi;
    std::vector<char> seen;
    explicit Bounds(size_t tasks) {
        if constexpr (kInt) {
            on = derived_cache::ranges_on() && tasks > 0;
            if (on) lo.resize(tasks), hi.resize(tasks), seen.assign(tasks, 0);
        }
    }
    void add(size_t t, const Out* __restrict p, uint64_t n) {
        if constexpr (kInt) {
            if (!on || n == 0) return;
            Out l = p[0], h = p[0];
            for (uint64_t k = 0; k < n; ++k) {
                l = p[k] < l ? p[k] : l;
                h = h < p[k] ? p[k] : h;
            }
            if (!seen[t]) lo[t] = l, hi[t] = h, seen[t] = 1;
            else lo[t] = std::min(lo[t], l), hi[t] = std::max(hi[t], h);
        }
    }
    // Kept for a dense result only: a structured one also holds values it does not store (an
    // antisymmetric matrix's mirrored negatives, a triangle's zeros).
    void drop() {
        if (on) dropped.store(true, std::memory_order_relaxed);
    }
    void record(const MatrixBase& m) {
        if constexpr (kInt) {
            if (!on || dropped.load() || m.get_structure() != Structure::DENSE) return;
            bool any = false;
            Out l{}, h{};
            for (size_t t = 0; t < seen.size(); ++t)
                if (seen[t]) l = any ? std::min(l, lo[t]) : lo[t], h = any ? std::max(h, hi[t]) : hi[t], any = true;
            if (!any) return;
            Extremes e;
            e.lo.kind = e.hi.kind = ReductionValue::Kind::Int;
            e.lo.i = static_cast<int128>(l);
            e.hi.i = static_cast<int128>(h);
            record_extremes(m, e);
        }
    }
};

// One operand as the loop sees it: its reader and how it broadcasts to the result's shape.
template <typename C>
struct Side {
    const MatrixBase& m;
    values::Reader<C> r;
    bool row_bc, col_bc, bits;
    Side(const MatrixBase& a, uint64_t rows, uint64_t cols) : Side(a, rows, cols, values::Reader<C>(a)) {}
    Side(const MatrixBase& a, uint64_t rows, uint64_t cols, values::Reader<C> reader)
        : m(a), r(std::move(reader)), row_bc(a.rows() == 1 && rows != 1), col_bc(a.cols() == 1 && cols != 1),
          bits(r.two_valued() && !row_bc && !col_bc) {
        if (row_bc && col_bc) {  // a 1 x 1 operand: its value, read once
            C buf[1];
            k = *r.segment(0, 0, 1, buf);
        }
    }
    C k{};
    uint64_t row(uint64_t i) const { return row_bc ? 0 : i; }
};

// The pieces of a flat span of `total` values cut in parts of `part` values (fixed by the size
// alone): whole parts, at most a panel (ooc::kPanelBytes) of `elem`-byte values and a 32nd of
// the span each (the explicit route's two buffers stay a 16th of it), when `split`; else one piece
// (a mapped span: its threads fault their own parts in; by pieces, the 18.4 GB file's sum took
// 13 s, not 11).
inline io::Pieces flat_pieces(uint64_t total, uint64_t part, uint64_t elem, bool split) {
    io::Pieces pieces{{0}};
    const uint64_t step = std::max<uint64_t>(1, std::min(uint64_t{64} << 20, total * elem / 32) / (part * elem)) * part;
    if (split)
        for (uint64_t k = step; k < total; k += step) pieces.starts.push_back(k);
    pieces.starts.push_back(total);
    return pieces;
}

// An element-wise routine's flat span: `total` values in tasks of `block` (fixed by the size
// alone: the bounds' parts), the stored operands (flat[q], m[q]'s storage; null: a constant)
// walked together by the stored-rows source, in flat_pieces: read on the explicit route where it
// is an operand's (a file past the memory: C + 1 of the 18.4 GB file faulted its pages in through
// the mapping), else in the mapping. body(t, k0, k1, x): task t's values [k0, k1), x[q] operand
// q's values from k0 (null for a constant).
template <typename C, size_t N, typename Body>
void flat_walk(uint64_t total, uint64_t block, const std::array<const C*, N>& flat,
               const std::array<const MatrixBase*, N>& m, const Body& body) {
    std::array<std::optional<core::ReadRoute>, N> route;
    std::vector<io::StoredRows> walk;
    std::array<size_t, N> slot{};
    bool split = false;
    for (size_t q = 0; q < N; ++q) split = split || (route[q] = io::explicit_route(m[q], flat[q])).has_value();
    const io::Pieces pieces = flat_pieces(total, block, sizeof(C), split);
    walk.reserve(N);
    for (size_t q = 0; q < N; ++q) {
        if (!flat[q]) continue;
        slot[q] = walk.size();
        walk.emplace_back(io::pitched_rows(flat[q], total, sizeof(C), route[q].has_value()), pieces, io::Passes::once,
                          io::MadeRows{}, route[q] ? &*route[q] : nullptr);
    }
    std::vector<const io::StoredRows*> walks;
    for (const io::StoredRows& w : walk) walks.push_back(&w);
    io::StoredRows::together(pieces.starts.size() - 1, walks, [&](size_t p, const std::vector<const char*>& at) {
        const uint64_t v0 = pieces.starts[p], v1 = pieces.starts[p + 1], t0 = v0 / block;
        ParallelFor(0, (v1 - v0 + block - 1) / block, [&](size_t i) {
            const uint64_t t = t0 + i, k0 = t * block, k1 = std::min(v1, k0 + block);
            std::array<const C*, N> x;
            for (size_t q = 0; q < N; ++q) x[q] = flat[q] ? reinterpret_cast<const C*>(at[slot[q]]) + (k0 - v0) : nullptr;
            body(t, k0, k1, x);
        });
        return true;
    });
}

// A scratch buffer taken from the pool on first use (most pieces need none of them).
template <typename T>
class Lazy {
public:
    Lazy() = default;
    explicit Lazy(uint64_t n) : n_(n) {}
    void resize(uint64_t n) { n_ = n; }  // (before the first get)
    T* get() {
        if (!buf_) buf_ = std::make_unique<core::PoolScratch<T>>(n_);
        return buf_->get();
    }

private:
    uint64_t n_ = 0;
    // (not a std::optional: GCC 15 takes its payload for maybe uninitialized where the reader's
    // stored rows are inlined beside it, ReductionsAxisOrder.cpp, and -Werror stops the build)
    std::unique_ptr<core::PoolScratch<T>> buf_;
};

enum class Mode { Bits, Const, Values };

// What an operand is over row i's columns from j: its mode, where that mode ends, and its value
// (Const) or its bits and their two values (Bits).
template <typename C>
struct Piece {
    Mode mode;
    uint64_t end;
    C value{};
    typename values::Reader<C>::BitRun run{};
};

template <typename C>
Piece<C> piece_of(const Side<C>& s, uint64_t i, uint64_t j, uint64_t j1, Lazy<C>& buf) {
    if (s.col_bc) return {Mode::Const, j1, s.row_bc ? s.k : *s.r.segment(i, 0, 1, buf.get())};
    uint64_t end = j1;
    if (s.bits) {
        Piece<C> p{Mode::Bits, 0};
        if (s.r.bit_run(i, j, p.run)) {
            p.end = std::min(j1, p.run.end);
            return p;
        }
    }
    C d;
    const bool diag_const = !s.row_bc && s.r.diagonal_constant(d);
    if (diag_const && j == i) return {Mode::Const, j + 1, d};
    if (!s.row_bc && s.r.patterned()) {  // a triangle's or a diagonal's empty part: its structural zero
        const auto c = s.r.columns(i);
        if (j < c.j0) return {Mode::Const, std::min(j1, c.j0), s.r.zero()};
        if (j >= c.j1) return {Mode::Const, j1, s.r.zero()};
        end = std::min(end, c.j1);
    }
    // A bit run or the diagonal's constant starts at the diagonal or just past it.
    if (s.bits || diag_const) end = std::min(end, j < i ? i : j == i ? i + 1 : end);
    return {Mode::Values, end};
}

// Per-task scratch: each operand's row buffer (its full width where a read returns the whole row),
// a span of values made from another mode.
template <typename C>
struct Scratch {
    Lazy<C> a, b, sa, sb;
    Scratch(uint64_t width, uint64_t wa, uint64_t wb) : a(wa), b(wb), sa(width), sb(width) {}
};

// Operand values over row i's columns [j0, j1) as C, whatever the piece's mode (a block holds the
// row's columns from bj as the tile read them in bulk).
template <typename C>
const C* values_of(const Side<C>& s, const Piece<C>& p, uint64_t i, uint64_t j0, uint64_t j1, Lazy<C>& buf, Lazy<C>& span,
                   const C* block, uint64_t bj = 0) {
    switch (p.mode) {
        case Mode::Const: std::fill(span.get(), span.get() + (j1 - j0), p.value); return span.get();
        case Mode::Bits: select_words(p.run.words, p.run.bit0, j1 - j0, p.run.v0, p.run.v1, span.get()); return span.get();
        default:
            if (block) return block + (j0 - bj);
            return s.r.segment(s.row(i), j0, j1, buf.get());
    }
}

// Operand values at (i, i) for i in [i0, i1): a diagonal's storage, or element by element.
template <typename C>
const C* diagonal_of(const Side<C>& s, uint64_t i0, uint64_t i1, C* span, Lazy<C>& buf, Lazy<C>& one) {
    if (!s.row_bc && !s.col_bc && s.r.reads_diagonal()) return s.r.diagonal(i0, i1, span);
    for (uint64_t i = i0; i < i1; ++i)
        span[i - i0] = *values_of(s, piece_of(s, i, i, i + 1, buf), i, i, i + 1, buf, one, static_cast<const C*>(nullptr));
    return span;
}

// How the general loop splits a result: tiles of `tile` rows, each row in `spans` column spans of
// `span` columns. Tiles of rows (about 128 KB of values, at most 32 rows, at least 64 tiles where
// there are rows for them) or, for a few long rows (a vector), column spans. A dense result reads
// an operand read row by row anyway (transposed, closures) a tile of rows at a time (`bulk`).
struct Tiling {
    uint64_t tile, spans, span;
};
template <typename C, typename Out>
Tiling tiling(uint64_t rows, uint64_t n, bool bulk, bool one_span) {
    uint64_t tile, spans;
    if (rows < 32 && rows * n >= (uint64_t{1} << 15)) {
        tile = 1;
        spans = std::clamp<uint64_t>(n >> 14, 1, 64);
        if (bulk) spans = 1;
        if constexpr (rules::Rules<Out>::is_bool) spans = std::max<uint64_t>(1, std::min(spans, n / 64));
    } else {
        // (A bool result: tiles of 32 rows where there are rows for them. Its rows are short, and
        // per-task costs dominated a diagonal's D != 1 at 4 rows a task.)
        constexpr uint64_t kWidth = std::is_same_v<Out, bool> ? 1 : std::max(sizeof(C), sizeof(Out));
        tile = std::clamp<uint64_t>((uint64_t{1} << 17) / (kWidth * n), 1, std::clamp<uint64_t>(rows / 64, 1, 32));
        tile = std::max<uint64_t>(tile, (uint64_t{1} << 12) / n);
        // A bulk read gathers columns of a transposed operand: 16 rows read 16 values of each
        // storage row (4 read half a cache line: A.T < B ran at 1.9x r2).
        if (bulk) tile = std::max<uint64_t>(tile, std::min<uint64_t>(16, rows));
        spans = 1;
    }
    if (one_span) spans = 1;
    uint64_t span = (n + spans - 1) / spans;
    if constexpr (rules::Rules<Out>::is_bool) span = (span + 63) / 64 * 64;  // (tasks own whole words)
    return {tile, (n + span - 1) / span, span};
}

// The square route's pieces (an operand read by mirror tiles: a transposed dense one, the symmetric
// family under a dense result; math/Access.hpp): bands of rows whose stored pages are read about
// once a band (h rows: access::bands, whose claim the caller holds while they are read), each band's region (its rows
// x the result's stored columns from its first row's) in the planner's pieces of the first such
// operand's layout L, every band's pieces in one list in stored order. 512-square tiles read runs
// of 512 values of each stored row: the next band's tiles read their pages again (eq(K, K) of an
// antisymmetric int8 operand 8 reads through the read gate, flip(S) float32 5.6).
struct PieceTask {
    access::Region g;  // the piece's band
    access::Piece p;
    size_t band;       // the band's index
};
template <typename Cols>
std::vector<PieceTask> piece_tasks(const access::Layout& L, uint64_t rows, uint64_t n, uint64_t h, const Cols& row_cols) {
    std::vector<PieceTask> out;
    for (uint64_t i0 = 0, b = 0; i0 < rows; i0 += h, ++b) {
        const access::Region g{i0, std::min(rows, i0 + h), row_cols(i0).j0, n};
        for (const access::Piece& p : access::plan(L, g)) out.push_back({g, p, b});
    }
    return out;
}
// The box of logical rows x columns piece k's values lie in (a mirror piece: its band's rows x its
// stored rows, from the first of them where folded; a direct one: its rows x the band's columns
// from its first row's stored ones), and its columns of row i in it (each element of the band in
// one piece).
inline access::Region piece_box(const access::Layout& L, const PieceTask& k) {
    // (A packed mirror piece holds rows below its stored rows' first: the rows above are other
    // pieces' direct runs, read again a run of each stored row a piece.)
    if (k.p.mirror) return {L.folded() ? std::max(k.g.i0, k.p.r0) : k.g.i0, k.g.i1, k.p.r0, k.p.r1};
    return {k.p.r0, k.p.r1, L.folded() ? std::max(k.g.j0, k.p.r0) : k.g.j0, k.g.j1};
}
inline pattern::Columns piece_cols(const access::Layout& L, const PieceTask& k, uint64_t i) {
    if (k.p.mirror) return {k.p.r0, L.folded() ? std::min(k.p.r1, i) : k.p.r1};
    return {L.folded() ? std::max(k.g.j0, i) : k.g.j0, k.g.j1};
}
// The tasks in order, one at a time (an atomic counter: the workers go on into the next band while
// the sink writes the last one's rows; MapFamily.hpp's dense-result route), task(t, k, bytes): a
// bool result stored as bits (`bits`) computed as bytes into its band's rows (`bytes`, n a row:
// pieces share the words at their edges), packed into the result's words once the band is read.
template <typename Cols, typename Task>
void by_pieces(const std::vector<PieceTask>& tasks, MatrixBase& out, uint64_t n, bool bits, const Cols& row_cols, const Task& task) {
    if (!bits) {
        std::atomic<size_t> next{0};
        ParallelFor(0, tasks.size(), [&](size_t) {
            const size_t t = next.fetch_add(1, std::memory_order_relaxed);
            task(t, tasks[t], static_cast<bool*>(nullptr));
        });
        return;
    }
    const core::PoolScratch<bool> band(tasks.empty() ? 0 : (tasks[0].g.i1 - tasks[0].g.i0) * n);
    for (size_t b0 = 0; b0 < tasks.size();) {
        size_t b1 = b0;
        while (b1 < tasks.size() && tasks[b1].band == tasks[b0].band) ++b1;
        const access::Region g = tasks[b0].g;
        ParallelFor(b0, b1, [&](size_t t) { task(t, tasks[t], band.get()); });
        ParallelFor(0, g.i1 - g.i0, [&](size_t r) {
            const uint64_t i = g.i0 + r;
            const auto c = row_cols(i);
            if (c.j0 >= c.j1) return;
            const bool* x = band.get() + r * n + c.j0;
            uint64_t* w = map::out_bits(out, i);
            const uint64_t len = c.j1 - c.j0;
            uint64_t q = 0;
            for (; 64 * q < len; ++q) w[q] = pack_bytes(x + 64 * q, std::min<uint64_t>(64, len - 64 * q));
            if (out.get_structure() == Structure::DENSE)
                std::fill(w + q, w + static_cast<DenseMatrix<bool>&>(out).stride_bytes() / 8, uint64_t{0});
        });
        b0 = b1;
    }
}

// A bool result's row: column j is bit j - c0 of `words`.
struct BitSink {
    uint64_t* words;
    uint64_t c0;
};

// Row i's bits in a bool result stored as bits (dense, or an upper triangle; its stored columns c),
// for a task writing its columns up to je: the row's last word and its padding zeroed first where
// the task owns them (the storage is not zeroed; a triangle's rows are whole words, and it has no
// column spans: it is square).
inline BitSink bit_sink(MatrixBase& out, uint64_t i, pattern::Columns c, uint64_t je) {
    const BitSink sink{map::out_bits(out, i), c.j0};
    const uint64_t n = out.cols();
    if (out.get_structure() == Structure::DENSE) {
        const uint64_t stride = static_cast<DenseMatrix<bool>&>(out).stride_bytes() / 8;
        if (je == n) std::fill(sink.words + (n - 1) / 64, sink.words + stride, uint64_t{0});
    } else {
        sink.words[(c.j1 - c.j0 - 1) / 64] = 0;
    }
    return sink;
}

// f over row i's columns [j0, j1), written to o[j] (o is the result row, indexed by column), or for
// a bool result with a sink to its bits (o then a byte buffer for the computed pieces).
// Returns false when a piece was picked from bits or filled (its values were not measured).
template <typename C, typename Out, typename F>
bool zip_row(const Side<C>& A, const Side<C>& B, uint64_t i, uint64_t j0, uint64_t j1, Out* o, const F& f,
             Scratch<C>& s, const C* block_a, const C* block_b, uint64_t bj, const BitSink* sink = nullptr) {
    bool measured = true;
    for (uint64_t j = j0; j < j1;) {
        const Piece<C> pa = piece_of(A, i, j, j1, s.a), pb = piece_of(B, i, j, j1, s.b);
        const uint64_t e = std::min(pa.end, pb.end), len = e - j;
        Out* out = o ? o + j : nullptr;
        if (pa.mode != Mode::Values && pb.mode != Mode::Values) {
            measured = false;
            const C xa[2] = {pa.mode == Mode::Bits ? pa.run.v0 : pa.value, pa.mode == Mode::Bits ? pa.run.v1 : pa.value};
            const C xb[2] = {pb.mode == Mode::Bits ? pb.run.v0 : pb.value, pb.mode == Mode::Bits ? pb.run.v1 : pb.value};
            if constexpr (rules::Rules<Out>::is_bool) {
                if (sink) {
                    // A word of results from a word of each operand's bits (a constant: no bits):
                    // the four results as masks.
                    const uint64_t t00 = f(xa[0], xb[0]) ? ~uint64_t{0} : 0, t01 = f(xa[0], xb[1]) ? ~uint64_t{0} : 0,
                                   t10 = f(xa[1], xb[0]) ? ~uint64_t{0} : 0, t11 = f(xa[1], xb[1]) ? ~uint64_t{0} : 0;
                    const auto tt = [&](uint64_t x, uint64_t y) {
                        return (t00 & ~x & ~y) | (t01 & ~x & y) | (t10 & x & ~y) | (t11 & x & y);
                    };
                    const uint64_t* wa = pa.mode == Mode::Bits ? pa.run.words : nullptr;
                    const uint64_t* wb = pb.mode == Mode::Bits ? pb.run.words : nullptr;
                    const uint64_t ba = pa.run.bit0 - j, bb = pb.run.bit0 - j;  // (k + ba: k's bit, wrapping)
                    uint64_t k = j;
                    for (; k < e && ((k - sink->c0) % 64 || e - k < 64);) {  // to a word boundary, and the tail
                        const uint64_t ob = k - sink->c0, m = std::min(e - k, 64 - ob % 64);
                        const uint64_t x = wa ? load_bits(wa, k + ba, m) : 0, y = wb ? load_bits(wb, k + bb, m) : 0;
                        store_bits(sink->words, ob, m, tt(x, y));
                        k += m;
                    }
                    // Whole words of the result.
                    uint64_t* o64 = sink->words + (k - sink->c0) / 64;
                    const uint64_t words = (e - k) / 64;
                    if (!wa && !wb) std::fill(o64, o64 + words, tt(0, 0));
                    else whole_words(o64, words, wa, k + ba, wb, k + bb, t00, t01, t10, t11);
                    k += 64 * words;
                    for (; k < e;) {
                        const uint64_t ob = k - sink->c0, m = std::min(e - k, 64 - ob % 64);
                        const uint64_t x = wa ? load_bits(wa, k + ba, m) : 0, y = wb ? load_bits(wb, k + bb, m) : 0;
                        store_bits(sink->words, ob, m, tt(x, y));
                        k += m;
                    }
                    j = e;
                    continue;
                }
            }
            if (pa.mode == Mode::Bits && pb.mode == Mode::Bits) {
                const Out tab[4] = {narrow1<Out>(f(xa[0], xb[0])), narrow1<Out>(f(xa[0], xb[1])),
                                    narrow1<Out>(f(xa[1], xb[0])), narrow1<Out>(f(xa[1], xb[1]))};
                pick4_words(pa.run.words, pa.run.bit0, pb.run.words, pb.run.bit0, len, tab, out);
            } else if (pa.mode == Mode::Bits) {
                select_words(pa.run.words, pa.run.bit0, len, narrow1<Out>(f(xa[0], xb[0])), narrow1<Out>(f(xa[1], xb[0])), out);
            } else if (pb.mode == Mode::Bits) {
                select_words(pb.run.words, pb.run.bit0, len, narrow1<Out>(f(xa[0], xb[0])), narrow1<Out>(f(xa[0], xb[1])), out);
            } else {
                std::fill(out, out + len, narrow1<Out>(f(xa[0], xb[0])));
            }
        } else {
            if constexpr (rules::Rules<Out>::is_bool) {
                if (sink) {
                    // Each operand as a constant, a scaled stored row or values.
                    const auto operand = [&](const Side<C>& S, const Piece<C>& p, Lazy<C>& buf, Lazy<C>& sp, const C* blk,
                                             double& sc) -> std::pair<Operand, const C*> {
                        if (p.mode == Mode::Const) return {Operand::Const, nullptr};
                        if constexpr (rules::Rules<C>::scaled_reads)
                            if (p.mode == Mode::Values && !blk && !S.row_bc)
                                if (const C* r = S.r.scaled_row(i, j)) return sc = S.r.scale(), std::pair{Operand::Scaled, r};
                        return {Operand::Span, values_of(S, p, i, j, e, buf, sp, blk, bj)};
                    };
                    double sx = 1.0, sy = 1.0;
                    const auto [mx, x] = operand(A, pa, s.a, s.sa, block_a, sx);
                    const auto [my, y] = operand(B, pb, s.b, s.sb, block_b, sy);
                    const uint64_t b = j - sink->c0;
                    const auto go = [&]<Operand MX, Operand MY>() { zip_bits<MX, MY>(x, pa.value, sx, y, pb.value, sy, sink->words, b, len, f); };
                    if constexpr (!rules::Rules<C>::scaled_reads) {  // (no scaled rows)
                        if (mx == Operand::Const) go.template operator()<Operand::Const, Operand::Span>();
                        else if (my == Operand::Const) go.template operator()<Operand::Span, Operand::Const>();
                        else go.template operator()<Operand::Span, Operand::Span>();
                    } else if (mx == Operand::Const) my == Operand::Scaled ? go.template operator()<Operand::Const, Operand::Scaled>() : go.template operator()<Operand::Const, Operand::Span>();
                    else if (my == Operand::Const) mx == Operand::Scaled ? go.template operator()<Operand::Scaled, Operand::Const>() : go.template operator()<Operand::Span, Operand::Const>();
                    else if (mx == Operand::Scaled) my == Operand::Scaled ? go.template operator()<Operand::Scaled, Operand::Scaled>() : go.template operator()<Operand::Scaled, Operand::Span>();
                    else my == Operand::Scaled ? go.template operator()<Operand::Span, Operand::Scaled>() : go.template operator()<Operand::Span, Operand::Span>();
                    j = e;
                    continue;
                }
            }
            const C* x = pa.mode == Mode::Const ? nullptr : values_of(A, pa, i, j, e, s.a, s.sa, block_a, bj);
            const C* y = pb.mode == Mode::Const ? nullptr : values_of(B, pb, i, j, e, s.b, s.sb, block_b, bj);
            zip_span_or_k(x, pa.value, y, pb.value, out, len, f);
        }
        j = e;
    }
    return measured;
}

// C^T's bits for a closure operand's lower half (the reader reads them from then on), or none.
template <typename C>
std::unique_ptr<MatrixBase> lower_bits(Side<C>& s) {
    return s.bits ? values::lower_bits(s.r) : nullptr;
}

// f(a, b) into `out`, a result the caller created (dense, an upper triangle, the symmetric family,
// a diagonal or an identity) of element type Out, computed in C.
template <typename C, typename Out, typename F>
void run(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, const F& f) {
    const uint64_t rows = out.rows(), n = out.cols();
    const Structure st = out.get_structure();
    if (rows == 0 || n == 0) return;
    Side<C> A(a, rows, n), B(b, rows, n);
    // A closure under a dense result: its lower half from C^T's bits (one bit transpose; read a
    // bit per element down a column it was 20x slower).
    // Two symmetric operands (or one and a 1 x 1) under a dense bool result: the result is
    // symmetric too, so its upper triangle is computed and mirrored by 64 x 64 bit block transposes
    // (two closures' lower halves were two bit transposes: X < Y at 1.5x r2).
    const auto symmetric = [&](const Side<C>& s) {
        return (s.row_bc && s.col_bc) || (s.m.get_structure() == Structure::SYMMETRIC && !s.m.is_subview());
    };
    const bool mirror = std::is_same_v<Out, bool> && st == Structure::DENSE && rows == n && symmetric(A) && symmetric(B);
    std::unique_ptr<MatrixBase> lower_a, lower_b;
    if (st == Structure::DENSE && !mirror) {
        lower_a = lower_bits(A), lower_b = lower_bits(B);
    }
    if (st == Structure::IDENTITY) {  // no storage: the value is the factor
        core::PoolScratch<C> ba(a.cols()), bb(b.cols());
        const C v = f(*A.r.segment(0, 0, 1, ba.get()), *B.r.segment(0, 0, 1, bb.get()));
        out.set_scalar(rules::Rules<C>::to_complex(v));
        return;
    }
    const bool has_diagonal = st == Structure::TRIANGULAR && cls::stored_diagonal(out);
    // The values through one sink (io::Stored::rows); a bool result's words through the mapping.
    io::Stored result_io(out, !rules::Rules<Out>::is_bool);
    auto dst = result_io.rows<Out>();

    if (st == Structure::DIAGONAL) {
        // n values: each operand's diagonal as a span (a diagonal's storage), or element by element.
        constexpr uint64_t kChunk = uint64_t{1} << 12;
        const uint64_t tasks = (rows + kChunk - 1) / kChunk;
        Bounds<Out> bounds(0);  // (structured: not kept)
        const auto diag = diagonal_of<C>;
        ParallelFor(0, tasks, [&](size_t t) {
            const uint64_t i0 = t * kChunk, i1 = std::min(rows, i0 + kChunk);
            Scratch<C> sc(1, a.cols(), b.cols());
            const core::PoolScratch<C> xa(i1 - i0), xb(i1 - i0);
            // (A 1 x 1 operand: its value as a constant; read as a piece per element, D == 1 at
            // n = 10^6 took 2.6 ms, NumPy's d == 1 0.36.)
            const bool ka = A.row_bc && A.col_bc, kb = B.row_bc && B.col_bc && !ka;
            const C* x = ka ? nullptr : diag(A, i0, i1, xa.get(), sc.a, sc.sa);
            const C* y = kb ? nullptr : diag(B, i0, i1, xb.get(), sc.b, sc.sb);
            Out* o = dst.span(i0, i1 - i0);
            zip_span_or_k(x, A.k, y, B.k, o, i1 - i0, f);
            bounds.add(t, o, i1 - i0);
            dst.put_span(o, i0, i1 - i0);
        });
        result_io.finish();
        bounds.record(out);
        return;
    }

    if constexpr (rules::Rules<Out>::is_bool) {
        // Two-valued operands (or a 1 x 1) stored in the result's own bit layout, f false on the
        // pair of clear bits (so the rows' zero padding stays zero): one span of words, no rows.
        // (Row by row, C & D of a 256 x 256 causal pair spent its time on 256 short rows: 24 us,
        // NumPy 3.)
        const bool ka = A.row_bc && A.col_bc, kb = B.row_bc && B.col_bc;
        const auto sa = A.bits ? A.r.bit_storage() : typename values::Reader<C>::BitStorage{};
        const auto sb = B.bits ? B.r.bit_storage() : typename values::Reader<C>::BitStorage{};
        const bool tri = st == Structure::TRIANGULAR;
        uint64_t stride = 0;
        if (st == Structure::DENSE) stride = static_cast<DenseMatrix<bool>&>(out).stride_bytes() / 8;
        const auto fits = [&](const auto& s) {
            return s.words && s.triangle == tri && (tri ? s.has_diagonal == has_diagonal : s.stride == stride);
        };
        if ((tri || st == Structure::DENSE) && (ka || fits(sa)) && (kb || fits(sb)) && (!ka || !kb)) {
            const C xa[2] = {ka ? A.k : sa.v0, ka ? A.k : sa.v1}, xb[2] = {kb ? B.k : sb.v0, kb ? B.k : sb.v1};
            if (!f(xa[0], xb[0])) {
                const uint64_t t01 = f(xa[0], xb[1]) ? ~uint64_t{0} : 0, t10 = f(xa[1], xb[0]) ? ~uint64_t{0} : 0,
                               t11 = f(xa[1], xb[1]) ? ~uint64_t{0} : 0;
                uint64_t* o = static_cast<uint64_t*>(out.require_mapper()->get_data());
                const uint64_t total = tri ? out.require_mapper()->get_data_size() / 8 : rows * stride;
                constexpr uint64_t kBlock = uint64_t{1} << 13;
                ParallelFor(0, (total + kBlock - 1) / kBlock, [&](size_t t) {
                    const uint64_t k0 = t * kBlock, k1 = std::min(total, k0 + kBlock);
                    whole_words(o + k0, k1 - k0, ka ? nullptr : sa.words + k0, 0, kb ? nullptr : sb.words + k0, 0, 0, t01, t10, t11);
                });
                result_io.finish();
                return;
            }
        }
    }

    const C* fa = A.row_bc || A.col_bc ? nullptr : A.r.contiguous();
    const C* fb = B.row_bc || B.col_bc ? nullptr : B.r.contiguous();
    const bool ka = A.row_bc && A.col_bc, kb = B.row_bc && B.col_bc;  // 1 x 1: a constant
    if (!std::is_same_v<Out, bool> && (st == Structure::DENSE || st == Structure::VECTOR) && (fa || ka) && (fb || kb) && (fa || fb)) {
        // Stored in C as plain dense rows (or a constant): one span of rows * n values.
        constexpr uint64_t kBlock = std::max<uint64_t>(32768 / sizeof(Out), 1024);
        const uint64_t total = rows * n, tasks = (total + kBlock - 1) / kBlock;
        Bounds<Out> bounds(kKeepBounds<F> ? tasks : 0);
        flat_walk<C, 2>(total, kBlock, {fa, fb}, {&a, &b}, [&](size_t t, uint64_t k0, uint64_t k1, const std::array<const C*, 2>& x) {
            Out* o = dst.flat(k0, k1 - k0);
            if (x[0] && x[1]) zip_span_fast(x[0], x[1], o, k1 - k0, f);
            else zip_span_or_k(x[0], A.k, x[1], B.k, o, k1 - k0, f);
            bounds.add(t, o, k1 - k0);
            dst.put_flat(o, k0, k1 - k0);
        });
        result_io.finish();
        bounds.record(out);
        return;
    }

    const auto row_cols = [&](uint64_t i) { return pattern::stored_columns(st, has_diagonal, i, n); };
    const bool dense = st == Structure::DENSE;
    // A mirrored result reads only the upper half (j >= i): a packed operand's stored rows, not its
    // full rows, whose lower half is its stored columns, a page of every stored row each (catalog
    // 586: sum(S > 10) of a 4.2 GB int8 packed file past the memory over 150 s, 134 GB read).
    const Structure reads = mirror ? Structure::SYMMETRIC : Structure::DENSE;
    auto bulk = [&](const Side<C>& s) { return dense && !s.row_bc && !s.col_bc && !s.bits && s.r.reads_rows(reads); };
    const bool bulk_a = bulk(A), bulk_b = bulk(B);
    // A transposed dense operand, or the symmetric family under a dense result, by mirror tiles
    // (where no other operand is read in whole rows).
    const auto tiled = [&](const Side<C>& s) { return !s.row_bc && !s.col_bc && s.r.tiles(st); };
    const bool tiled_a = tiled(A), tiled_b = tiled(B);
    const bool square = !mirror && (tiled_a || tiled_b) && (!bulk_a || tiled_a) && (!bulk_b || tiled_b);
    // Under square tiles every dense operand is read by the same blocks (catalog 567).
    const auto blocked = [&](const Side<C>& s) { return !s.row_bc && !s.col_bc && s.r.blocks(); };
    const bool read_a = square ? blocked(A) : bulk_a, read_b = square ? blocked(B) : bulk_b;
    if (square) {
        const access::Layout& L = (tiled_a ? A : B).r.layout();
        const bool bits = rules::Rules<Out>::is_bool && (dense || st == Structure::TRIANGULAR);
        const access::Bands bands = access::bands(L, bits ? 1 : sizeof(Out));  // (held for the pieces)
        const auto tasks = piece_tasks(L, rows, n, bands.rows, row_cols);
        Bounds<Out> bounds(dense && kKeepBounds<F> ? tasks.size() : 0);
        by_pieces(tasks, out, n, bits, row_cols, [&](size_t t, const PieceTask& k, bool* band) {
            const access::Region x = piece_box(L, k);
            const uint64_t w = x.j1 - x.j0;
            Scratch<C> sc(w, A.r.segments_cheap() ? w : a.cols(), B.r.segments_cheap() ? w : b.cols());
            const core::PoolScratch<C> blk_a(read_a ? (x.i1 - x.i0) * w : 0), blk_b(read_b ? (x.i1 - x.i0) * w : 0);
            if (read_a) A.r.block(x.i0, x.i1, x.j0, x.j1, blk_a.get());
            if (read_b) B.r.block(x.i0, x.i1, x.j0, x.j1, blk_b.get());
            for (uint64_t i = x.i0; i < x.i1; ++i) {
                const auto c = row_cols(i), pc = piece_cols(L, k, i);
                const uint64_t j0 = std::max(c.j0, pc.j0), j1 = std::min(c.j1, pc.j1);
                if (j0 >= j1) continue;
                const C* ba = read_a ? blk_a.get() + (i - x.i0) * w : nullptr;
                const C* bb = read_b ? blk_b.get() + (i - x.i0) * w : nullptr;
                if constexpr (rules::Rules<Out>::is_bool) {
                    if (bits) {
                        zip_row(A, B, i, j0, j1, band + (i - k.g.i0) * n, f, sc, ba, bb, x.j0);
                    } else {  // (a bool symmetric result: bytes)
                        Out* o = dst.get(i, j0, j1, c.j0);
                        zip_row(A, B, i, j0, j1, o, f, sc, ba, bb, x.j0);
                        dst.put(o, i, j0, j1, c.j0);
                    }
                } else {
                    Out* o = dst.get(i, j0, j1, c.j0);
                    if (zip_row(A, B, i, j0, j1, o, f, sc, ba, bb, x.j0)) bounds.add(t, o + j0, j1 - j0);
                    else bounds.drop();
                    dst.put(o, i, j0, j1, c.j0);
                }
            }
        });
        result_io.finish();
        bounds.record(out);
        return;
    }
    const Tiling tl = tiling<C, Out>(rows, n, bulk_a || bulk_b, mirror);
    const uint64_t tile = tl.tile, spans = tl.spans, span = tl.span;
    const uint64_t row_tiles = (rows + tile - 1) / tile;
    Bounds<Out> bounds(dense && kKeepBounds<F> ? row_tiles * spans : 0);
    ParallelFor(0, row_tiles * spans, [&](size_t t) {
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        const uint64_t w = n, bj = 0;  // a block's rows: columns [bj, bj + w)
        Scratch<C> sc(je - jb, A.r.segments_cheap() ? je - jb : a.cols(), B.r.segments_cheap() ? je - jb : b.cols());
        const core::PoolScratch<C> blk_a(read_a ? (i1 - i0) * w : 0), blk_b(read_b ? (i1 - i0) * w : 0);
        if (read_a) A.r.rows(i0, i1, blk_a.get());
        if (read_b) B.r.rows(i0, i1, blk_b.get());
        for (uint64_t i = i0; i < i1; ++i) {
            const auto c = row_cols(i);
            const uint64_t j0 = std::max(mirror ? i : c.j0, jb), j1 = std::min(c.j1, je);
            if (j0 >= j1) continue;
            const C* ba = read_a ? blk_a.get() + (i - i0) * w : nullptr;
            const C* bb = read_b ? blk_b.get() + (i - i0) * w : nullptr;
            if (std::is_same_v<Out, bool> && st != Structure::DENSE && st != Structure::TRIANGULAR) {
                // A bool symmetric result: bytes.
                Out* o = dst.get(i, j0, j1, c.j0);
                zip_row(A, B, i, j0, j1, o, f, sc, ba, bb, bj);
                dst.put(o, i, j0, j1, c.j0);
            } else if constexpr (rules::Rules<Out>::is_bool) {
                const BitSink sink = bit_sink(out, i, c, je);
                if (mirror) std::fill(sink.words, sink.words + i / 64 + 1, uint64_t{0});  // (the lower part: mirrored below)
                zip_row(A, B, i, j0, j1, static_cast<bool*>(nullptr), f, sc, ba, bb, bj, &sink);
            } else {
                Out* o = dst.get(i, j0, j1, c.j0);  // o[j] is (i, j)
                if (zip_row(A, B, i, j0, j1, o, f, sc, ba, bb, bj)) bounds.add(t, o + j0, j1 - j0);
                else bounds.drop();
                dst.put(o, i, j0, j1, c.j0);
            }
        }
    });
    result_io.finish();
    if constexpr (rules::Rules<Out>::is_bool) {
        if (mirror) {
            auto& d = static_cast<DenseMatrix<bool>&>(out);
            mirror_upper_bits(d.data(), d.stride_bytes() / 8, n, [](size_t count, auto&& g) { ParallelFor(0, count, g); });
        }
    }
    bounds.record(out);
}

// The storage types a result computed in C may have: C itself, half precision for single, and
// the unsigned dtypes a float operand's result is narrowed to (promotion::compute_dtype_for).
template <typename C> struct stored_as { using types = std::tuple<C>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };
template <> struct stored_as<std::complex<float>> { using types = std::tuple<std::complex<float>, complex_half>; };
template <> struct stored_as<int32_t> { using types = std::tuple<int32_t, uint16_t, uint8_t>; };
template <> struct stored_as<int64_t> { using types = std::tuple<int64_t, uint32_t>; };

// go<C, Out>() for the stored type Out of a result of dtype d among Outs.
template <typename C, typename Go, typename... Outs>
void run_stored(DataType d, const Go& go, std::tuple<Outs...>*) {
    const bool done = ((d == MatrixTraits<Outs>::data_type ? (go.template operator()<C, Outs>(), true) : false) || ...);
    if (!done) throw std::logic_error(std::string("zip: no result type ") + dtype_name(d) + " for this compute type");
}

// The compute type C (`compute`) and the stored type Out (`out`'s dtype) of functor F's loop:
// go<C, Out>(). A predicate (F::kPredicate: a comparison) gives a bool result; the rest store C.
template <typename F, typename Go>
void dispatch(DataType compute, const MatrixBase& out, const Go& go, const char* trace) {
    visit_dtype(compute, [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (!values::is_compute_v<C>) {
            throw std::logic_error(std::string("zip: ") + dtype_name(compute) + " is not a compute type");
        } else if constexpr (!F::template accepts<C>) {
            throw std::logic_error(std::string("zip: the operation has no loop for ") + dtype_name(compute));
        } else if constexpr (requires { F::kPredicate; }) {
            run_stored<C>(out.get_data_type(), go, static_cast<std::tuple<bool>*>(nullptr));
        } else {
            run_stored<C>(out.get_data_type(), go, static_cast<typename stored_as<C>::types*>(nullptr));
        }
    });
    debug_trace::set_last(trace);
}

// The family's entry for two operands: f(a, b) computed in `compute`, written into `out`.
template <typename F>
void binary(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    dispatch<F>(compute, out, [&]<typename C, typename Out>() { run<C, Out>(a, b, out, f); }, trace);
}

// ---- N operands -----------------------------------------------------------------------------------
//
// f(x_0, ..., x_{N-1}) element by element (pc.where, clip with matrix bounds): the same operands
// (Side), pieces (piece_of) and result classes as two, each row cut where the nearest operand's
// piece ends. A functor of N operands is a struct with `accepts<C>` and
//     template <typename C> C operator()(C x0, ..., C xN) const;   // or bool, with kPredicate
// Where no operand is values and at most one is bits (where(C, 1.0, 0.0): a causal matrix picking
// between two constants), f runs once or twice per piece and its values are picked by the bits;
// else every operand is a span (bits picked into values) or a constant, and f runs on each element.
// The two-operand loop (run) keeps its own word-at-a-time paths for bits against bits.

// go.template operator()<M>() for the constant mask M == mask (M < 2^N).
template <unsigned M, unsigned Last, typename Go>
void with_mask(unsigned mask, const Go& go) {
    if constexpr (M < Last) {
        if (mask != M) return with_mask<M + 1, Last>(mask, go);
    }
    go.template operator()<M>();
}

// o[k] = g(x_0[k], ..., x_{N-1}[k]) for k < len, as Out; operand q is the constant kv[q] where bit q
// of Consts is set, else the span p[q] (a template argument per operand: the loop vectorizes).
template <unsigned Consts, typename C, typename Out, typename F, size_t N, size_t... Q>
void nary_span_k(const std::array<const C*, N>& p, const std::array<C, N>& kv, Out* __restrict o, uint64_t len, const F& f,
                 std::index_sequence<Q...>) {
    const F g = f;  // (a local copy: see zip_span_k)
    const std::array<const C*, N> x = p;
    const std::array<C, N> c = kv;
    if constexpr (is_half_v<Out>) {
        constexpr uint64_t kChunk = 512, per = values::is_complex_v<C> ? 2 : 1;
        C tmp[kChunk];
        for (uint64_t k0 = 0; k0 < len; k0 += kChunk) {
            const uint64_t m = std::min(kChunk, len - k0);
            for (uint64_t k = 0; k < m; ++k)
                tmp[k] = g(operand_at<((Consts >> Q) & 1u) ? Operand::Const : Operand::Span>(x[Q], c[Q], 1.0, k0 + k)...);
            cpu_detail::floats_to_halves(reinterpret_cast<const float*>(tmp), reinterpret_cast<uint16_t*>(o + k0), per * m);
        }
    } else {
        for (uint64_t k = 0; k < len; ++k)
            o[k] = static_cast<Out>(g(operand_at<((Consts >> Q) & 1u) ? Operand::Const : Operand::Span>(x[Q], c[Q], 1.0, k)...));
    }
}
// The same, operand q a constant where p[q] is null.
template <typename C, typename Out, typename F, size_t N>
void nary_span(const std::array<const C*, N>& p, const std::array<C, N>& kv, Out* o, uint64_t len, const F& f) {
    unsigned mask = 0;
    for (size_t q = 0; q < N; ++q) mask |= p[q] ? 0u : 1u << q;
    with_mask<0, (1u << N) - 1>(mask, [&]<unsigned M>() { nary_span_k<M>(p, kv, o, len, f, std::make_index_sequence<N>{}); });
}

template <typename F, typename C, size_t N>
PYCAUSET_SCALAR_INLINE auto apply_n(const F& f, const std::array<C, N>& v) {
    return std::apply([&](auto... x) { return f(x...); }, v);
}

// Per-task scratch of N operands: each one's row buffer and a span made from another mode.
template <typename C, size_t N>
struct ScratchN {
    std::array<Lazy<C>, N> row, span;
    Lazy<bool> bytes;  // a bool result's computed values before they are packed
};

// f over row i's columns [j0, j1), written to o[j] (o the result row, indexed by column), or for a
// bool result with a sink to its bits. Returns false when a piece was picked or filled (its values
// were not measured).
template <typename C, typename Out, size_t N, typename F>
bool nary_row(const std::array<Side<C>, N>& S, uint64_t i, uint64_t j0, uint64_t j1, Out* o, const F& f, ScratchN<C, N>& sc,
              const std::array<const C*, N>& blocks, uint64_t bj, const BitSink* sink) {
    bool measured = true;
    for (uint64_t j = j0; j < j1;) {
        std::array<Piece<C>, N> p;
        uint64_t e = j1;
        size_t bits = 0, values = 0, b = 0;
        for (size_t q = 0; q < N; ++q) {
            p[q] = piece_of(S[q], i, j, j1, sc.row[q]);
            e = std::min(e, p[q].end);
            if (p[q].mode == Mode::Bits) ++bits, b = q;
            else if (p[q].mode == Mode::Values) ++values;
        }
        const uint64_t len = e - j;
        if (values == 0 && bits <= 1) {
            measured = false;
            std::array<C, N> v0, v1;
            for (size_t q = 0; q < N; ++q) {
                const bool bq = p[q].mode == Mode::Bits;
                v0[q] = bq ? p[q].run.v0 : p[q].value;
                v1[q] = bq ? p[q].run.v1 : p[q].value;
            }
            const Out y0 = narrow1<Out>(apply_n(f, v0)), y1 = narrow1<Out>(apply_n(f, v1));
            const uint64_t* w = bits ? p[b].run.words : nullptr;
            const uint64_t w0 = bits ? p[b].run.bit0 : 0;
            if constexpr (rules::Rules<Out>::is_bool) {
                if (sink) {
                    for (uint64_t k = j; k < e;) {
                        const uint64_t ob = k - sink->c0, m = std::min(e - k, 64 - ob % 64);
                        const uint64_t x = w ? load_bits(w, w0 + (k - j), m) : 0;
                        store_bits(sink->words, ob, m, (y0 ? ~x : 0) | (y1 ? x : 0));
                        k += m;
                    }
                    j = e;
                    continue;
                }
            }
            if (w) select_words(w, w0, len, y0, y1, o + j);
            else std::fill(o + j, o + e, y0);
        } else {
            std::array<const C*, N> x;
            std::array<C, N> kv;
            for (size_t q = 0; q < N; ++q) {
                kv[q] = p[q].value;
                x[q] = p[q].mode == Mode::Const ? nullptr : values_of(S[q], p[q], i, j, e, sc.row[q], sc.span[q], blocks[q], bj);
            }
            if constexpr (rules::Rules<Out>::is_bool) {
                if (sink) {
                    bool* by = sc.bytes.get();
                    nary_span(x, kv, by, len, f);
                    for (uint64_t k = j; k < e;) {
                        const uint64_t ob = k - sink->c0, m = std::min(e - k, 64 - ob % 64);
                        store_bits(sink->words, ob, m, pack_bytes(by + (k - j), m));
                        k += m;
                    }
                    j = e;
                    continue;
                }
            }
            nary_span(x, kv, o + j, len, f);
        }
        j = e;
    }
    return measured;
}

// f(in...) into `out`, a result the caller created (any class the two-operand loop writes) of
// element type Out, computed in C.
template <typename C, typename Out, size_t N, typename F>
void run_n(const std::array<const MatrixBase*, N>& in, MatrixBase& out, const F& f) {
    const uint64_t rows = out.rows(), n = out.cols();
    const Structure st = out.get_structure();
    if (rows == 0 || n == 0) return;
    std::array<Side<C>, N> S = [&]<size_t... Q>(std::index_sequence<Q...>) {
        return std::array<Side<C>, N>{Side<C>(*in[Q], rows, n)...};
    }(std::make_index_sequence<N>{});
    std::array<C, N> kv;
    std::array<bool, N> constant;
    for (size_t q = 0; q < N; ++q) kv[q] = S[q].k, constant[q] = S[q].row_bc && S[q].col_bc;
    std::array<std::unique_ptr<MatrixBase>, N> lower;  // (a closure's lower half: see run)
    if (st == Structure::DENSE)
        for (size_t q = 0; q < N; ++q) lower[q] = lower_bits(S[q]);

    if (st == Structure::IDENTITY) {  // no storage: the value is the factor
        if constexpr (rules::Rules<Out>::is_bool) {
            throw std::logic_error("zip: a bool identity result");
        } else {
            std::array<C, N> v;
            for (size_t q = 0; q < N; ++q) {
                core::PoolScratch<C> buf(in[q]->cols());
                v[q] = *S[q].r.segment(0, 0, 1, buf.get());
            }
            out.set_scalar(rules::Rules<C>::to_complex(apply_n(f, v)));
        }
        return;
    }
    io::Stored result_io(out, !rules::Rules<Out>::is_bool);
    auto dst = result_io.rows<Out>();  // (as run's)
    if (st == Structure::DIAGONAL) {  // n values: each operand's diagonal as a span, or its constant
        constexpr uint64_t kChunk = uint64_t{1} << 12;
        ParallelFor(0, (rows + kChunk - 1) / kChunk, [&](size_t t) {
            const uint64_t i0 = t * kChunk, i1 = std::min(rows, i0 + kChunk), m = i1 - i0;
            ScratchN<C, N> sc;
            const core::PoolScratch<C> spans(N * m);
            std::array<const C*, N> x;
            for (size_t q = 0; q < N; ++q) {
                sc.row[q].resize(in[q]->cols()), sc.span[q].resize(1);
                x[q] = constant[q] ? nullptr : diagonal_of(S[q], i0, i1, spans.get() + q * m, sc.row[q], sc.span[q]);
            }
            Out* o = dst.span(i0, m);
            nary_span(x, kv, o, m, f);
            dst.put_span(o, i0, m);
        });
        result_io.finish();
        return;
    }

    const bool dense = st == Structure::DENSE;
    if constexpr (!rules::Rules<Out>::is_bool) {
        // Stored in C as plain dense rows (or constants): one span of rows * n values.
        std::array<const C*, N> flat;
        bool all = true, any = false;
        for (size_t q = 0; q < N; ++q) {
            flat[q] = S[q].row_bc || S[q].col_bc ? nullptr : S[q].r.contiguous();
            all = all && (flat[q] || constant[q]);
            any = any || flat[q];
        }
        if ((dense || st == Structure::VECTOR) && all && any) {
            constexpr uint64_t kBlock = std::max<uint64_t>(32768 / sizeof(Out), 1024);
            const uint64_t total = rows * n, tasks = (total + kBlock - 1) / kBlock;
            Bounds<Out> bounds(kKeepBounds<F> ? tasks : 0);
            flat_walk<C, N>(total, kBlock, flat, in, [&](size_t t, uint64_t k0, uint64_t k1, const std::array<const C*, N>& x) {
                Out* o = dst.flat(k0, k1 - k0);
                nary_span(x, kv, o, k1 - k0, f);
                bounds.add(t, o, k1 - k0);
                dst.put_flat(o, k0, k1 - k0);
            });
            result_io.finish();
            bounds.record(out);
            return;
        }
    }

    const bool has_diagonal = st == Structure::TRIANGULAR && cls::stored_diagonal(out);
    std::array<bool, N> bulk, read;
    bool any_bulk = false, any_tiled = false, square = true;
    for (size_t q = 0; q < N; ++q) {
        bulk[q] = dense && !S[q].row_bc && !S[q].col_bc && !S[q].bits && S[q].r.reads_rows();
        const bool tiled = !S[q].row_bc && !S[q].col_bc && S[q].r.tiles(st);
        any_bulk = any_bulk || bulk[q], any_tiled = any_tiled || tiled;
        square = square && (!bulk[q] || tiled);  // (mirror tiles where no operand is read in whole rows)
        read[q] = !S[q].row_bc && !S[q].col_bc && S[q].r.blocks();  // (square tiles: every dense operand by blocks, 567)
    }
    square = square && any_tiled;
    for (size_t q = 0; q < N; ++q) read[q] = square ? read[q] : bulk[q];
    const auto row_cols = [&](uint64_t i) { return pattern::stored_columns(st, has_diagonal, i, n); };
    if (square) {
        size_t ref = 0;  // the first operand read by mirror tiles: its layout plans the pieces
        while (!(!S[ref].row_bc && !S[ref].col_bc && S[ref].r.tiles(st))) ++ref;
        const access::Layout& L = S[ref].r.layout();
        const bool bits = rules::Rules<Out>::is_bool && (dense || st == Structure::TRIANGULAR);
        const access::Bands bands = access::bands(L, bits ? 1 : sizeof(Out));  // (held for the pieces)
        const auto tasks = piece_tasks(L, rows, n, bands.rows, row_cols);
        Bounds<Out> bounds(dense && kKeepBounds<F> ? tasks.size() : 0);
        by_pieces(tasks, out, n, bits, row_cols, [&](size_t t, const PieceTask& k, bool* band) {
            const access::Region x = piece_box(L, k);
            const uint64_t w = x.j1 - x.j0, h = x.i1 - x.i0;
            ScratchN<C, N> sc;
            uint64_t held = 0;
            for (size_t q = 0; q < N; ++q) {
                sc.row[q].resize(S[q].r.segments_cheap() ? w : in[q]->cols());
                sc.span[q].resize(w);
                held += read[q] ? h * w : 0;
            }
            sc.bytes.resize(w);
            const core::PoolScratch<C> blk(held);
            std::array<const C*, N> box{};
            for (size_t q = 0, at = 0; q < N; ++q) {
                if (!read[q]) continue;
                S[q].r.block(x.i0, x.i1, x.j0, x.j1, blk.get() + at);
                box[q] = blk.get() + at, at += h * w;
            }
            for (uint64_t i = x.i0; i < x.i1; ++i) {
                const auto c = row_cols(i), pc = piece_cols(L, k, i);
                const uint64_t j0 = std::max(c.j0, pc.j0), j1 = std::min(c.j1, pc.j1);
                if (j0 >= j1) continue;
                std::array<const C*, N> blocks;
                for (size_t q = 0; q < N; ++q) blocks[q] = box[q] ? box[q] + (i - x.i0) * w : nullptr;
                if constexpr (rules::Rules<Out>::is_bool) {
                    if (bits) {
                        nary_row(S, i, j0, j1, band + (i - k.g.i0) * n, f, sc, blocks, x.j0, nullptr);
                    } else {  // (a bool symmetric result: bytes)
                        Out* o = dst.get(i, j0, j1, c.j0);
                        nary_row(S, i, j0, j1, o, f, sc, blocks, x.j0, nullptr);
                        dst.put(o, i, j0, j1, c.j0);
                    }
                } else {
                    Out* o = dst.get(i, j0, j1, c.j0);
                    if (nary_row(S, i, j0, j1, o, f, sc, blocks, x.j0, nullptr)) bounds.add(t, o + j0, j1 - j0);
                    else bounds.drop();
                    dst.put(o, i, j0, j1, c.j0);
                }
            }
        });
        result_io.finish();
        bounds.record(out);
        return;
    }
    const Tiling tl = tiling<C, Out>(rows, n, any_bulk, false);
    const uint64_t tile = tl.tile, spans = tl.spans, span = tl.span, row_tiles = (rows + tile - 1) / tile;
    Bounds<Out> bounds(dense && kKeepBounds<F> ? row_tiles * spans : 0);
    ParallelFor(0, row_tiles * spans, [&](size_t t) {
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        const uint64_t w = n, bj = 0;  // a block's rows: columns [bj, bj + w)
        ScratchN<C, N> sc;
        uint64_t held = 0;
        for (size_t q = 0; q < N; ++q) {
            sc.row[q].resize(S[q].r.segments_cheap() ? je - jb : in[q]->cols());
            sc.span[q].resize(je - jb);
            held += read[q] ? (i1 - i0) * w : 0;
        }
        sc.bytes.resize(je - jb);
        const core::PoolScratch<C> blk(held);
        std::array<const C*, N> tile_rows{};
        for (size_t q = 0, at = 0; q < N; ++q) {
            if (!read[q]) continue;
            S[q].r.rows(i0, i1, blk.get() + at);
            tile_rows[q] = blk.get() + at, at += (i1 - i0) * w;
        }
        for (uint64_t i = i0; i < i1; ++i) {
            const auto c = row_cols(i);
            const uint64_t j0 = std::max(c.j0, jb), j1 = std::min(c.j1, je);
            if (j0 >= j1) continue;
            std::array<const C*, N> blocks;
            for (size_t q = 0; q < N; ++q) blocks[q] = tile_rows[q] ? tile_rows[q] + (i - i0) * w : nullptr;
            if (std::is_same_v<Out, bool> && st != Structure::DENSE && st != Structure::TRIANGULAR) {
                Out* o = dst.get(i, j0, j1, c.j0);  // (bool symmetric: bytes)
                nary_row(S, i, j0, j1, o, f, sc, blocks, bj, nullptr);
                dst.put(o, i, j0, j1, c.j0);
            } else if constexpr (rules::Rules<Out>::is_bool) {
                const BitSink sink = bit_sink(out, i, c, je);
                nary_row(S, i, j0, j1, static_cast<bool*>(nullptr), f, sc, blocks, bj, &sink);
            } else {
                Out* o = dst.get(i, j0, j1, c.j0);  // o[j] is (i, j)
                if (nary_row(S, i, j0, j1, o, f, sc, blocks, bj, nullptr)) bounds.add(t, o + j0, j1 - j0);
                else bounds.drop();
                dst.put(o, i, j0, j1, c.j0);
            }
        }
    });
    result_io.finish();
    bounds.record(out);
}

// The family's entry for N operands: f(in...) computed in `compute`, written into `out`.
template <size_t N, typename F>
void nary(const std::array<const MatrixBase*, N>& in, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    dispatch<F>(compute, out, [&]<typename C, typename Out>() { run_n<C, Out>(in, out, f); }, trace);
}

}  // namespace pycauset::zip
