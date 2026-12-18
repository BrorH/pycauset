#pragma once
// The reduce family (documentation/dev/design/OPERATOR_LAYER.md §3.4): one value from every logical
// element of a matrix. One loop for every reduction; the reduction is the accumulator `Acc`, a
// template argument of that loop only. The family reads the operand through the value reader
// (Values.hpp) in the zip family's pieces (ZipFamily.hpp): a row is cut into
//   bits      two values picked by a bit: `repeat` each value by its popcount;
//   constant  one value (a pattern's structural zero, a diagonal constant): `repeat` it;
//   values    a span: `values`;
// so a causal matrix, a closure C +- C^T or k * C is reduced in O(n^2 / 64) and a triangle's empty
// part in O(1) a row, through the same code as a dense matrix.
//
// A symmetric operand (C + C^T, a symmetric matrix) is read over its upper triangle only, each
// off-diagonal span standing for itself and its mirror (Mirror::Same); an antisymmetric one may be
// too (Mirror::Negated) where the accumulator says it can (`kNegates`).
//
// An accumulator is a struct with
//     static constexpr bool kCounts;   // it needs how often each value occurs (a sum), or only
//                                      // which values occur (extremes: a mirror adds nothing)
//     static constexpr bool kNegates;  // it may read an antisymmetric operand over its upper half
//     void values(const C* x, uint64_t len, Mirror m);   // a span (m: what it also stands for)
//     void scaled(const C* x, uint64_t len, double k, Mirror m);  // C(double(x) * k) (floats)
//     void repeat(C v, uint64_t count, Mirror m);         // count copies of v
//     bool covers(C v) const;                              // (!kCounts) v would change nothing
//     void merge(const Acc& next);                         // the next part's result, in order
//     bool done() const;                                   // nothing more can change it
// Parts (tiles of rows, or column spans of a long row) are fixed by the shape alone and merged in
// order: the result does not depend on the thread count.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "ZipFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/RangeReader.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"

namespace pycauset::reduce {

enum class Mirror { None, Same, Negated };

// The least work of a part (values, or 32-bit words of bits): ParallelFor runs fewer than 32
// items on the calling thread, so an operand of 32 parts' work is cut into 32 to 64 of them.
// (Parts of 256 KiB left a 2048^2 int8 or an 8192^2 bit matrix on one thread.)
inline constexpr uint64_t kPartCost = uint64_t{1} << 12;

// The set bits among len bits of w from bit b.
inline uint64_t count_bits(const uint64_t* w, uint64_t b, uint64_t len) {
    uint64_t c = 0;
    const uint64_t* p = w + b / 64;
    const uint64_t r = b % 64;
    if (r) {
        const uint64_t m = std::min<uint64_t>(len, 64 - r);
        c += std::popcount((p[0] >> r) & (m == 64 ? ~uint64_t{0} : (uint64_t{1} << m) - 1));
        len -= m;
        ++p;
    }
    c += cpu_detail::popcount_words(p, len / 64);
    p += len / 64;
    if (len % 64) c += std::popcount(p[0] & ((uint64_t{1} << (len % 64)) - 1));
    return c;
}

// Whether len bits of w from bit b include a set one / a clear one (a scan that stops once both
// are seen).
inline void bits_seen(const uint64_t* w, uint64_t b, uint64_t len, bool& one, bool& zero) {
    const auto partial = [&](uint64_t q, uint64_t r, uint64_t m) {  // m bits of word q from bit r
        const uint64_t mask = m == 64 ? ~uint64_t{0} : (uint64_t{1} << m) - 1, v = (w[q] >> r) & mask;
        one = one || v != 0;
        zero = zero || v != mask;
    };
    uint64_t k = 0;
    if (b % 64 && len) {
        const uint64_t m = std::min<uint64_t>(len, 64 - b % 64);
        partial(b / 64, b % 64, m);
        k = m;
    }
    // Whole words, 8 at a time (a word at a time with its shift ran at 1.3 bytes a cycle).
    const uint64_t* p = w + (b + k) / 64;
    const uint64_t words = (len - k) / 64;
    for (uint64_t q = 0; q < words && !(one && zero);) {
        const uint64_t e = std::min(words, q + 8);
        uint64_t any = 0, all = ~uint64_t{0};
        for (; q < e; ++q) any |= p[q], all &= p[q];
        one = one || any != 0;
        zero = zero || all != ~uint64_t{0};
    }
    k += words * 64;
    if (k < len && !(one && zero)) partial((b + k) / 64, 0, len - k);
}

// Whether `a` may be read over its upper triangle: the symmetric class (a closure C + C^T
// included), or an antisymmetric one when the accumulator negates exactly.
template <typename Acc>
inline Mirror mirror_of(const MatrixBase& a) {
    if (a.is_subview() || a.is_transposed() || a.rows() != a.cols() || a.rows() < 2) return Mirror::None;
    if (a.get_structure() == Structure::SYMMETRIC) return Mirror::Same;
    if (a.get_structure() == Structure::ANTISYMMETRIC && Acc::kNegates) return Mirror::Negated;
    return Mirror::None;
}

// acc over row i's columns [j0, j1), each piece standing for its mirror too (m).
template <typename C, typename Acc>
void reduce_row(const zip::Side<C>& s, uint64_t i, uint64_t j0, uint64_t j1, Acc& acc, zip::Scratch<C>& sc, const C* block,
                Mirror m) {
    for (uint64_t j = j0; j < j1;) {
        const zip::Piece<C> p = zip::piece_of(s, i, j, j1, sc.a);
        const uint64_t e = std::min(p.end, j1), len = e - j;
        if (p.mode == zip::Mode::Const) {
            acc.repeat(p.value, len, m);
        } else if (p.mode == zip::Mode::Bits) {
            const auto& r = p.run;
            if constexpr (Acc::kCounts) {
                const uint64_t ones = count_bits(r.words, r.bit0, len);
                if (ones) acc.repeat(r.v1, ones, m);
                if (len > ones) acc.repeat(r.v0, len - ones, m);
            } else {
                bool one = acc.covers(r.v1), zero = acc.covers(r.v0);
                const bool need_one = !one, need_zero = !zero;
                if (need_one || need_zero) bits_seen(r.words, r.bit0, len, one, zero);
                if (need_one && one) acc.repeat(r.v1, 1, m);
                if (need_zero && zero) acc.repeat(r.v0, 1, m);
            }
        } else {
            const C* x = nullptr;
            if constexpr (rules::Rules<C>::scaled_reads) {
                x = block ? nullptr : s.r.scaled_row(i, j);
                if (x) acc.scaled(x, len, s.r.scale(), m);
            }
            if (!x) acc.values(zip::values_of(s, p, i, j, e, sc.a, sc.sa, block), len, m);
        }
        j = e;
    }
}

// Parts merged as a balanced tree, in order (pairwise: a long float sum keeps its accuracy).
template <typename Acc>
Acc merge_parts(const std::vector<Acc>& part) {
    const auto tree = [&](auto& self, size_t lo, size_t hi) -> Acc {
        if (hi - lo == 1) return part[lo];
        const size_t mid = lo + (hi - lo) / 2;
        Acc left = self(self, lo, mid);
        left.merge(self(self, mid, hi));
        return left;
    };
    return tree(tree, 0, part.size());
}

// The reduction of every logical element of a (a matrix the value reader reads), from `init`.
template <typename C, typename Acc>
Acc run(const MatrixBase& a, const Acc& init) {
    const uint64_t rows = a.rows(), n = a.cols();
    if (rows == 0 || n == 0) return init;
    zip::Side<C> S(a, rows, n);
    // Read over the upper triangle (m: what each off-diagonal element stands for; only which
    // values occur: a symmetric matrix's upper half holds them all, read as it is).
    Mirror m = mirror_of<Acc>(a);
    const bool upper = m != Mirror::None;
    if (!Acc::kCounts && m == Mirror::Same) m = Mirror::None;
    // A diagonal: its stored diagonal and the zeros off it.
    C dv{};
    const bool identity = a.get_structure() == Structure::IDENTITY && S.r.patterned() && S.r.diagonal_constant(dv);
    if ((identity || S.r.reads_diagonal()) && S.r.patterned() && rows == n) {
        Acc acc = init;
        if (identity) {  // (one value n times: O(1))
            acc.repeat(dv, n, Mirror::None);
        } else {
            zip::Lazy<C> buf(n);
            acc.values(S.r.diagonal(0, n, buf.get()), n, Mirror::None);
        }
        if (n > 1) acc.repeat(S.r.zero(), n * n - n, Mirror::None);
        return acc;
    }
    // Row-major storage of the values (or of the values before a real factor): one span, cut into
    // parts of about 256 KiB, at most 64.
    const C* flat = S.r.contiguous();
    const C* flat_scaled = nullptr;
    if constexpr (rules::Rules<C>::scaled_reads) {
        if (!flat && S.r.scaled_row(0, 0) && (rows == 1 || S.r.scaled_row(1, 0) - S.r.scaled_row(0, 0) == static_cast<std::ptrdiff_t>(n)))
            flat_scaled = S.r.scaled_row(0, 0);
    }
    if (flat || flat_scaled) {
        const uint64_t total = rows * n;
        const uint64_t chunk = std::max<uint64_t>((uint64_t{1} << 16) / sizeof(C), (total + 255) / 256);
        std::vector<Acc> part((total + chunk - 1) / chunk, init);
        std::atomic<bool> stop{false};  // (a part once one is done: nothing more can change it)
        ParallelFor(0, part.size(), [&](size_t c) {
            if (stop.load(std::memory_order_relaxed)) return;
            const uint64_t k0 = c * chunk, len = std::min(total, k0 + chunk) - k0;
            bool scaled = false;
            if constexpr (rules::Rules<C>::scaled_reads) {
                if (flat_scaled) part[c].scaled(flat_scaled + k0, len, S.r.scale(), Mirror::None), scaled = true;
            }
            if (!scaled) part[c].values(flat + k0, len, Mirror::None);
            if (part[c].done()) stop.store(true, std::memory_order_relaxed);
        });
        return merge_parts(part);
    }
    // Counts of a two-valued operand over a whole bit triangle: from the order layer's count of
    // its bits (a relation held as lists answers without them), each value repeated once.
    if constexpr (Acc::kCounts) {
        C v[6];
        uint64_t count[6];
        const int k = S.r.value_set(v);
        if (k && S.r.bit_triangle() &&
            S.r.value_counts(order::relation_count(*order::relation_of(*S.r.bit_triangle())), count)) {
            Acc acc = init;
            for (int q = 0; q < k; ++q)
                if (count[q]) acc.repeat(v[q], count[q], Mirror::None);
            return acc;
        }
    }
    // A closure read in full rows: its lower half from C^T's bits (one bit transpose).
    std::unique_ptr<MatrixBase> lower = upper ? nullptr : zip::lower_bits(S);
    const bool bulk = !S.bits && S.r.reads_rows() && !upper;
    // Parts of at least kPartCost values (bits count a 32nd: a popcount), at most 64 of them; a
    // few long rows (a vector) cut into column spans instead. Fixed by the shape alone.
    const uint64_t row_cost = S.bits ? (n + 31) / 32 : n;
    const uint64_t target = std::max<uint64_t>(kPartCost, rows * row_cost / 64);
    uint64_t tile = std::clamp<uint64_t>(target / std::max<uint64_t>(row_cost, 1), 1, rows), spans = 1;
    if (rows < 32 && rows * row_cost >= 2 * target) spans = std::clamp<uint64_t>(row_cost / target, 1, 64), tile = 1;
    uint64_t span = (n + spans - 1) / spans;
    span = (span + 63) / 64 * 64;
    spans = (n + span - 1) / span;
    const uint64_t tiles = (rows + tile - 1) / tile, parts = tiles * spans;
    std::vector<Acc> part(parts, init);
    // Only which values occur, of a two-valued operand: done once each value it can take is in.
    C vals[6];
    const int nv = Acc::kCounts ? 0 : S.r.value_set(vals);
    const auto finished = [&](const Acc& acc) {
        if (acc.done()) return true;
        if (nv == 0) return false;
        for (int q = 0; q < nv; ++q)
            if (!acc.covers(vals[q])) return false;
        return true;
    };
    std::atomic<bool> stop{false};
    const auto one_part = [&](size_t t) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        zip::Scratch<C> sc(je - jb, S.r.segments_cheap() ? je - jb : n, 1);
        const core::PoolScratch<C> blk(bulk ? (i1 - i0) * n : 0);
        if (bulk) S.r.rows(i0, i1, blk.get());
        Acc acc = init;
        for (uint64_t i = i0; i < i1 && !finished(acc) && !stop.load(std::memory_order_relaxed); ++i) {
            const C* row = bulk ? blk.get() + (i - i0) * n : nullptr;
            if (!upper) {
                reduce_row(S, i, jb, je, acc, sc, row, m);
                continue;
            }
            // The upper triangle: the diagonal stands for itself, the rest for its mirror too.
            if (m == Mirror::None) {
                if (std::max(jb, i) < je) reduce_row(S, i, std::max(jb, i), je, acc, sc, row, m);
                continue;
            }
            if (i >= jb && i < je) reduce_row(S, i, i, i + 1, acc, sc, row, Mirror::None);
            const uint64_t j0 = std::max(jb, i + 1);
            if (j0 < je) reduce_row(S, i, j0, je, acc, sc, row, m);
        }
        if (finished(acc)) stop.store(true, std::memory_order_relaxed);
        part[t] = acc;
    };
    // A two-valued operand usually shows all its values in its first rows: the first part on this
    // thread, the rest (in parallel) only if it did not (waking the pool cost more than the scan).
    size_t first = 0;
    if (nv > 0) one_part(first++);
    if (!stop.load(std::memory_order_relaxed)) ParallelFor(first, parts, one_part);
    return merge_parts(part);
}

// A diagonal or identity read by its n values: f(i, d_i) for each i (d: null, then every value is
// v); false for anything else.
template <typename C, typename F>
bool diagonal_values(const MatrixBase& a, const zip::Side<C>& S, F&& f) {
    const uint64_t n = a.cols();
    if (!S.r.patterned() || a.rows() != n) return false;
    C v{};
    if (a.get_structure() == Structure::IDENTITY && S.r.diagonal_constant(v)) {
        for (uint64_t i = 0; i < n; ++i) f(i, v);
        return true;
    }
    if (!S.r.reads_diagonal()) return false;
    zip::Lazy<C> buf(n);
    const C* d = S.r.diagonal(0, n, buf.get());
    for (uint64_t i = 0; i < n; ++i) f(i, d[i]);
    return true;
}

// acc over each row of a (NumPy's axis 1): one accumulator a row, rows in tiles in parallel.
// Empty for bits whose file is read with explicit reads (core/RangeReader.hpp): the bit row pass
// reads those.
template <typename C, typename Acc>
std::optional<std::vector<Acc>> each_row(const MatrixBase& a, const Acc& init) {
    const uint64_t rows = a.rows(), n = a.cols();
    std::vector<Acc> out(rows, init);
    if (rows == 0 || n == 0) return out;
    zip::Side<C> S(a, rows, n);
    if (diagonal_values(a, S, [&](uint64_t i, C v) {
            out[i].values(&v, 1, Mirror::None);
            if (n > 1) out[i].repeat(S.r.zero(), n - 1, Mirror::None);
        }))
        return out;
    if (S.r.two_valued()) {
        const MemoryMapper* mp = S.r.bit_triangle() ? S.r.bit_triangle()->require_mapper() : a.require_mapper();
        if (core::choose_read_route(*mp).explicit_route()) return std::nullopt;
    }
    std::unique_ptr<MatrixBase> lower = zip::lower_bits(S);  // (a closure: its lower half from C^T's bits)
    const bool bulk = !S.bits && S.r.reads_rows();
    const uint64_t row_cost = S.bits ? (n + 31) / 32 : n;
    const uint64_t target = std::max<uint64_t>(kPartCost, rows * row_cost / 64);
    const uint64_t tile = std::clamp<uint64_t>(target / std::max<uint64_t>(row_cost, 1), 1, rows);
    ParallelFor(0, (rows + tile - 1) / tile, [&](size_t t) {
        const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
        zip::Scratch<C> sc(n, n, 1);
        const core::PoolScratch<C> blk(bulk ? (i1 - i0) * n : 0);
        if (bulk) S.r.rows(i0, i1, blk.get());
        for (uint64_t i = i0; i < i1; ++i)
            reduce_row(S, i, 0, n, out[i], sc, bulk ? blk.get() + (i - i0) * n : nullptr, Mirror::None);
    });
    return out;
}

// z[q] += x[q] for q < len (W from C).
template <typename W, typename C>
inline void add_span(W* __restrict z, const C* __restrict x, uint64_t len) {
    for (uint64_t q = 0; q < len; ++q) z[q] += static_cast<W>(x[q]);
}

// The sum of each column of a (NumPy's axis 0) in W (W(C) exact for integers; float / complex:
// double / complex128, each column's values added in row order within blocks of rows fixed by
// the shape, the blocks added in order). Empty for a two-valued operand (causal bits and the
// views over them): their column sums are the bit kernels' products with ones.
template <typename C, typename W>
std::optional<std::vector<W>> column_sums(const MatrixBase& a) {
    const uint64_t rows = a.rows(), n = a.cols();
    std::vector<W> total(n, W{});
    if (rows == 0 || n == 0) return total;
    zip::Side<C> S(a, rows, n);
    if (diagonal_values(a, S, [&](uint64_t j, C v) {
            total[j] = static_cast<W>(v);
            if (n > 1) total[j] += static_cast<W>(S.r.zero()) * static_cast<W>(n - 1);
        }))
        return total;
    if (S.r.two_valued()) return std::nullopt;
    const bool bulk = S.r.reads_rows();
    const C* flat = S.r.contiguous();
    const uint64_t per = std::max<uint64_t>((rows + 63) / 64, ((uint64_t{1} << 15) + n - 1) / n);
    const uint64_t blocks = (rows + per - 1) / per;
    std::vector<std::vector<W>> part(blocks);
    ParallelFor(0, blocks, [&](size_t b) {
        std::vector<W>& acc = part[b];
        acc.assign(n, W{});
        W* z = acc.data();
        zip::Scratch<C> sc(n, n, 1);
        const uint64_t r0 = b * per, r1 = std::min(rows, r0 + per);
        for (uint64_t i0 = r0; i0 < r1; i0 += 16) {
            const uint64_t i1 = std::min(r1, i0 + 16);
            const core::PoolScratch<C> blk(bulk ? (i1 - i0) * n : 0);
            if (bulk) S.r.rows(i0, i1, blk.get());
            for (uint64_t i = i0; i < i1; ++i) {
                if (flat) {  // (storage as it is: no piece to find)
                    add_span(z, flat + i * n, n);
                    continue;
                }
                const C* row = bulk ? blk.get() + (i - i0) * n : nullptr;
                for (uint64_t j = 0; j < n;) {
                    const zip::Piece<C> p = zip::piece_of(S, i, j, n, sc.a);
                    const uint64_t e = std::min(p.end, n);
                    if (p.mode == zip::Mode::Const) {
                        const W v = static_cast<W>(p.value);
                        for (uint64_t q = j; q < e; ++q) z[q] += v;
                    } else {
                        add_span(z + j, zip::values_of(S, p, i, j, e, sc.a, sc.sa, row), e - j);
                    }
                    j = e;
                }
            }
        }
    });
    for (const auto& acc : part)
        for (uint64_t j = 0; j < n; ++j) total[j] += acc[j];
    return total;
}

}  // namespace pycauset::reduce
