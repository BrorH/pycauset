#pragma once
// The zip family (review/features/OPERATOR_LAYER.md §3.4): out = f(a, b) element by element, the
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
#include <optional>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

#include "MapFamily.hpp"
#include "pycauset/math/DerivedCache.hpp"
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

// out[k] = bit ? v1 : v0 over bits from bit b0 of a row's words (one-byte values by byte masks).
template <typename T>
void select_words(const uint64_t* w, uint64_t b0, uint64_t len, T v0, T v1, T* __restrict out) {
    uint64_t k = 0;
    if constexpr (sizeof(T) == 1) {
        if (b0 % 8 == 0) {
            uint8_t x0, x1;
            std::memcpy(&x0, &v0, 1), std::memcpy(&x1, &v1, 1);
            const uint64_t t0 = 0x0101010101010101ULL * x0, t1 = 0x0101010101010101ULL * x1;
            const auto* bw = reinterpret_cast<const uint8_t*>(w) + b0 / 8;
            for (; k + 8 <= len; k += 8) {
                const uint64_t m = kSpreadByte[bw[k / 8]] * 0xffu, v = (t0 & ~m) | (t1 & m);
                std::memcpy(out + k, &v, 8);
            }
        }
    }
    bool u[256];
    for (uint64_t k0 = k; k0 < len; k0 += 256) {
        const uint64_t m = std::min<uint64_t>(256, len - k0);
        unpack_bits(w, b0 + k0, m, u);
        select_by_bytes(u, m, v0, v1, out + k0);
    }
}

template <typename Out>
inline constexpr bool is_half_v = std::is_same_v<Out, float16_t> || std::is_same_v<Out, complex_half>;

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

// o[k] = g(x[k], y[k]) for k < len, stored as Out.
template <typename C, typename Out, typename F>
inline void zip_span(const C* __restrict x, const C* __restrict y, Out* __restrict o, uint64_t len, const F& f) {
    // A local copy: an int8 / uint8 store may alias anything, so through the reference every store
    // would reload the functor's fields and the loop would not vectorize.
    const F g = f;
    if constexpr (is_half_v<Out>) {
        constexpr uint64_t kChunk = 512, per = values::is_complex_v<C> ? 2 : 1;
        C tmp[kChunk];
        for (uint64_t k0 = 0; k0 < len; k0 += kChunk) {
            const uint64_t m = std::min(kChunk, len - k0);
            for (uint64_t k = 0; k < m; ++k) tmp[k] = g(x[k0 + k], y[k0 + k]);
            cpu_detail::floats_to_halves(reinterpret_cast<const float*>(tmp), reinterpret_cast<uint16_t*>(o + k0), per * m);
        }
    } else {
        for (uint64_t k = 0; k < len; ++k) o[k] = static_cast<Out>(g(x[k], y[k]));
    }
}

// An integer result's exact extremes, measured while written (one min / max per task while the
// values are in cache) and kept with the result (derived-value cache), so the next integer
// operation needs no scan. Only when value ranges are kept.
template <typename Out>
struct Bounds {
    static constexpr bool kInt = std::is_integral_v<Out> && !std::is_same_v<Out, bool>;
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
    Side(const MatrixBase& a, uint64_t rows, uint64_t cols)
        : m(a), r(a), row_bc(a.rows() == 1 && rows != 1), col_bc(a.cols() == 1 && cols != 1),
          bits(r.two_valued() && !row_bc && !col_bc) {}
    uint64_t row(uint64_t i) const { return row_bc ? 0 : i; }
};

// A scratch buffer taken from the pool on first use (most pieces need none of them).
template <typename T>
class Lazy {
public:
    explicit Lazy(uint64_t n) : n_(n) {}
    T* get() {
        if (!buf_) buf_.emplace(n_);
        return buf_->get();
    }

private:
    uint64_t n_;
    std::optional<core::PoolScratch<T>> buf_;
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
    if (s.col_bc) return {Mode::Const, j1, *s.r.segment(s.row(i), 0, 1, buf.get())};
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
// row as the tile read it in bulk).
template <typename C>
const C* values_of(const Side<C>& s, const Piece<C>& p, uint64_t i, uint64_t j0, uint64_t j1, Lazy<C>& buf, Lazy<C>& span,
                   const C* block) {
    switch (p.mode) {
        case Mode::Const: std::fill(span.get(), span.get() + (j1 - j0), p.value); return span.get();
        case Mode::Bits: select_words(p.run.words, p.run.bit0, j1 - j0, p.run.v0, p.run.v1, span.get()); return span.get();
        default:
            if (block) return block + j0;
            return s.r.segment(s.row(i), j0, j1, buf.get());
    }
}

// f over row i's columns [j0, j1), written to o[j] (o is the result row, indexed by column).
// Returns false when a piece was picked from bits or filled (its values were not measured).
template <typename C, typename Out, typename F>
bool zip_row(const Side<C>& A, const Side<C>& B, uint64_t i, uint64_t j0, uint64_t j1, Out* o, const F& f,
             Scratch<C>& s, const C* block_a, const C* block_b) {
    bool measured = true;
    for (uint64_t j = j0; j < j1;) {
        const Piece<C> pa = piece_of(A, i, j, j1, s.a), pb = piece_of(B, i, j, j1, s.b);
        const uint64_t e = std::min(pa.end, pb.end), len = e - j;
        Out* out = o + j;
        if (pa.mode != Mode::Values && pb.mode != Mode::Values) {
            measured = false;
            const C xa[2] = {pa.mode == Mode::Bits ? pa.run.v0 : pa.value, pa.run.v1};
            const C xb[2] = {pb.mode == Mode::Bits ? pb.run.v0 : pb.value, pb.run.v1};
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
            const C* x = values_of(A, pa, i, j, e, s.a, s.sa, block_a);
            const C* y = values_of(B, pb, i, j, e, s.b, s.sb, block_b);
            zip_span(x, y, out, len, f);
        }
        j = e;
    }
    return measured;
}

// C^T's bits for a closure operand's lower half (the reader reads them from then on), or none.
template <typename C>
std::unique_ptr<MatrixBase> lower_bits(Side<C>& s) {
    if (!s.bits || !s.r.closure_bits()) return nullptr;
    auto t = convert(*s.r.closure_upper().transposed_clone(), DataType::BIT, Keep::Dense);
    s.r.with_lower_bits(static_cast<const DenseMatrix<bool>*>(t.get()));
    return t;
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
    std::unique_ptr<MatrixBase> lower_a, lower_b;
    if (st == Structure::DENSE) {
        lower_a = lower_bits(A), lower_b = lower_bits(B);
    }
    if (st == Structure::IDENTITY) {  // no storage: the value is the factor
        core::PoolScratch<C> ba(a.cols()), bb(b.cols());
        const C v = f(*A.r.segment(0, 0, 1, ba.get()), *B.r.segment(0, 0, 1, bb.get()));
        if constexpr (values::is_complex_v<C>) out.set_scalar(std::complex<double>(v));
        else out.set_scalar(static_cast<double>(v));
        return;
    }
    const bool has_diagonal = st == Structure::TRIANGULAR && static_cast<const TriangularMatrixBase&>(out).has_diagonal();

    if (st == Structure::DIAGONAL) {
        // n values: each operand's diagonal as a span (a diagonal's storage), or element by element.
        constexpr uint64_t kChunk = uint64_t{1} << 12;
        const uint64_t tasks = (rows + kChunk - 1) / kChunk;
        Bounds<Out> bounds(0);  // (structured: not kept)
        auto diag = [&](const Side<C>& s, uint64_t i0, uint64_t i1, C* span, Lazy<C>& buf, Lazy<C>& one) -> const C* {
            if (!s.row_bc && !s.col_bc && s.r.reads_diagonal()) return s.r.diagonal(i0, i1, span);
            for (uint64_t i = i0; i < i1; ++i)
                span[i - i0] = *values_of(s, piece_of(s, i, i, i + 1, buf), i, i, i + 1, buf, one, static_cast<const C*>(nullptr));
            return span;
        };
        ParallelFor(0, tasks, [&](size_t t) {
            const uint64_t i0 = t * kChunk, i1 = std::min(rows, i0 + kChunk);
            Scratch<C> sc(1, a.cols(), b.cols());
            const core::PoolScratch<C> xa(i1 - i0), xb(i1 - i0);
            const C* x = diag(A, i0, i1, xa.get(), sc.a, sc.sa);
            const C* y = diag(B, i0, i1, xb.get(), sc.b, sc.sb);
            Out* o = map::out_row<Out>(out, i0);
            zip_span(x, y, o, i1 - i0, f);
            bounds.add(t, o, i1 - i0);
        });
        bounds.record(out);
        return;
    }

    const C* fa = A.row_bc || A.col_bc ? nullptr : A.r.contiguous();
    const C* fb = B.row_bc || B.col_bc ? nullptr : B.r.contiguous();
    if (st == Structure::DENSE && fa && fb) {
        // Both stored in C as plain dense rows: one span of rows * n values.
        constexpr uint64_t kBlock = std::max<uint64_t>(32768 / sizeof(Out), 1024);
        const uint64_t total = rows * n, tasks = (total + kBlock - 1) / kBlock;
        Out* o = map::out_row<Out>(out, 0);
        Bounds<Out> bounds(tasks);
        ParallelFor(0, tasks, [&](size_t t) {
            const uint64_t k0 = t * kBlock, k1 = std::min(total, k0 + kBlock);
            zip_span(fa + k0, fb + k0, o + k0, k1 - k0, f);
            bounds.add(t, o + k0, k1 - k0);
        });
        bounds.record(out);
        return;
    }

    // Tiles of rows (about 128 KB of values, at most 32 rows, at least 64 tiles where there are
    // rows for them) or, for a few long rows (a vector), column spans. A dense result reads an
    // operand read row by row anyway (transposed, closures) a tile of rows at a time.
    const auto row_cols = [&](uint64_t i) { return pattern::stored_columns(st, has_diagonal, i, n); };
    const bool dense = st == Structure::DENSE;
    auto bulk = [&](const Side<C>& s) { return dense && !s.row_bc && !s.col_bc && !s.bits && s.r.reads_rows(); };
    const bool bulk_a = bulk(A), bulk_b = bulk(B);
    uint64_t tile, spans;
    if (rows < 32 && rows * n >= (uint64_t{1} << 15)) {
        tile = 1;
        spans = std::clamp<uint64_t>(n >> 14, 1, 64);
        if (bulk_a || bulk_b) spans = 1;
    } else {
        constexpr uint64_t kWidth = std::max(sizeof(C), sizeof(Out));
        tile = std::clamp<uint64_t>((uint64_t{1} << 17) / (kWidth * n), 1, std::clamp<uint64_t>(rows / 64, 1, 32));
        tile = std::max<uint64_t>(tile, (uint64_t{1} << 12) / n);
        spans = 1;
    }
    const uint64_t row_tiles = (rows + tile - 1) / tile, span = (n + spans - 1) / spans;
    Bounds<Out> bounds(dense ? row_tiles * spans : 0);
    ParallelFor(0, row_tiles * spans, [&](size_t t) {
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        Scratch<C> sc(je - jb, A.r.segments_cheap() ? je - jb : a.cols(), B.r.segments_cheap() ? je - jb : b.cols());
        const core::PoolScratch<C> blk_a(bulk_a ? (i1 - i0) * n : 0), blk_b(bulk_b ? (i1 - i0) * n : 0);
        if (bulk_a) A.r.rows(i0, i1, blk_a.get());
        if (bulk_b) B.r.rows(i0, i1, blk_b.get());
        for (uint64_t i = i0; i < i1; ++i) {
            const auto c = row_cols(i);
            const uint64_t j0 = std::max(c.j0, jb), j1 = std::min(c.j1, je);
            if (j0 >= j1) continue;
            Out* o = map::out_row<Out>(out, i) - c.j0;  // o[j] is (i, j)
            if (zip_row(A, B, i, j0, j1, o, f, sc, bulk_a ? blk_a.get() + (i - i0) * n : nullptr,
                        bulk_b ? blk_b.get() + (i - i0) * n : nullptr))
                bounds.add(t, o + j0, j1 - j0);
            else
                bounds.drop();
        }
    });
    bounds.record(out);
    map::structural_diagonal<Out>(out, st);
}

// The storage types a result computed in C may have: C itself, half precision for single, and
// the narrow integer dtypes whose compute dtype C is (Types.hpp's compute_dtype).
template <typename C> struct stored_as { using types = std::tuple<C>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };
template <> struct stored_as<std::complex<float>> { using types = std::tuple<std::complex<float>, complex_half>; };
template <> struct stored_as<int16_t> { using types = std::tuple<int16_t, uint8_t>; };
template <> struct stored_as<int32_t> { using types = std::tuple<int32_t, uint16_t, uint8_t>; };
template <> struct stored_as<int64_t> { using types = std::tuple<int64_t, uint32_t>; };

template <typename C, typename F, typename... Outs>
void run_stored(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, const F& f, std::tuple<Outs...>*) {
    const DataType d = out.get_data_type();
    const bool done = ((d == MatrixTraits<Outs>::data_type ? (run<C, Outs>(a, b, out, f), true) : false) || ...);
    if (!done) throw std::logic_error(std::string("zip: no result type ") + dtype_name(d) + " for this compute type");
}

// The family's one entry: f(a, b) computed in `compute`, written into `out`.
template <typename F>
void binary(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    visit_dtype(compute, [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (!values::is_compute_v<C>) {
            throw std::logic_error(std::string("zip: ") + dtype_name(compute) + " is not a compute type");
        } else if constexpr (!F::template accepts<C>) {
            throw std::logic_error(std::string("zip: the operation has no loop for ") + dtype_name(compute));
        } else {
            run_stored<C>(a, b, out, f, static_cast<typename stored_as<C>::types*>(nullptr));
        }
    });
    debug_trace::set_last(trace);
}

}  // namespace pycauset::zip
