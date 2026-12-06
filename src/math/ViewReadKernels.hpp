// Internal to src/math: the typed readers for every matrix class with the view applied once
//, as templates over the wide type W. Compiled once per W, in
// ViewReadInt64.cpp / ViewReadFloat64.cpp / ViewReadComplex128.cpp (one file for all three took
// 225 s and 5 GB to compile).
#pragma once
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/RawRows.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // halves_to_floats
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

#include <string>
#include <type_traits>
#include <vector>
#include <algorithm>
#include <atomic>
#include <memory>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {
namespace {

// The view rule's value z as W: complex128 as it is, complex64 rounded once (a complex64
// result's own values: the diagonal reader's W for complex64 storage), float64 and int64 its
// real part.
template <typename W>
inline W rule_value_as(std::complex<double> z) {
    if constexpr (std::is_same_v<W, std::complex<double>>) return z;
    else if constexpr (std::is_same_v<W, std::complex<float>>) return static_cast<W>(z);
    else if constexpr (std::is_same_v<W, double>) return z.real();
    else return static_cast<W>(z.real());
}

// A structural zero's logical value as W (ViewValue.hpp's structural_zero).
template <typename W, typename In>
inline W structural_of(std::complex<double> s, bool conj) {
    return rule_value_as<W>(structural_zero<In>(s, conj));
}

// Integer storage under an exact integer factor k into an integer result: exact, no detour
// through double (the element and the span form of the rule below).
template <typename In>
inline int64_t int_factor_value(const In& raw, int64_t k) {
    return static_cast<int64_t>(k == 1 ? raw : scalar::wrap_scale(raw, k));
}

// Logical value of a stored value `raw` (the class's typed `get`: raw storage, transposition
// applied) as W, by the view rule.
template <typename W, typename In>
inline W logical_of(const In& raw, std::complex<double> s, bool conj) {
    if constexpr (std::is_same_v<W, int64_t> && std::is_integral_v<In> && !std::is_same_v<In, bool>) {
        if (scalar::is_exact_int_factor(s)) return int_factor_value(raw, static_cast<int64_t>(s.real()));
        return static_cast<int64_t>(view_value(raw, s, conj).real());
    } else {
        return rule_value_as<W>(view_value(raw, s, conj));
    }
}

// out[q] = logical_of<W>(src[q], s, conj) for q < len. Half-precision storage converts a span
// at a time (F16C where present: halves_to_floats), then the view rule on the same values; one
// element at a time it was most of a complex32 sum (4.5 ms at n = 1024, NumPy's complex64 0.44).
#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_SPAN_FLATTEN __attribute__((flatten))
#else
#define PYCAUSET_SPAN_FLATTEN
#endif
// (Flattened: the rule inlined into the loop, its factor tests hoisted out of it.)
template <typename W, typename In>
PYCAUSET_SPAN_FLATTEN inline void logical_span(const In* __restrict src, W* __restrict out, uint64_t len,
                                               std::complex<double> s, bool conj) {
    if constexpr (std::is_same_v<In, complex_half> || std::is_same_v<In, float16_t>) {
        constexpr bool kC = std::is_same_v<In, complex_half>;
        constexpr uint64_t per = kC ? 2 : 1, kChunk = 256;
        float f[per * kChunk];
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (uint64_t c0 = 0; c0 < len; c0 += kChunk) {
            const uint64_t n = std::min(kChunk, len - c0);
            cpu_detail::halves_to_floats(h + per * c0, f, per * n);
            for (uint64_t q = 0; q < n; ++q) {
                // The rule on the widened values, rounded back to half precision as the rule
                // does for half storage itself (ViewValue.hpp, round_to_storage).
                if constexpr (kC)
                    out[c0 + q] = rule_value_as<W>(detail::round_to_storage<In>(
                        view_value(std::complex<double>(f[2 * q], f[2 * q + 1]), s, conj)));
                else
                    out[c0 + q] = rule_value_as<W>(detail::round_to_storage<In>(view_value(static_cast<double>(f[q]), s, conj)));
            }
        }
    } else if constexpr ((std::is_same_v<In, std::complex<float>> || std::is_same_v<In, std::complex<double>>) &&
                         (std::is_same_v<W, std::complex<double>> || std::is_same_v<W, std::complex<float>>)) {
        // The rule's span form: the factor's case and the conjugation decided once (the same
        // operations per element; not every compiler hoists them out of the loop below).
        view_values(src, 1, len, s, conj, out);
    } else if constexpr (std::is_same_v<W, int64_t> && std::is_integral_v<In> && !std::is_same_v<In, bool>) {
        // The factor's case decided once: tested per element (MSVC does not hoist it) it was
        // 1.5 ns of each (diagonal(A.T, 1) of an int8 antisymmetric matrix at n = 1024 5.6 us,
        // the plain one 4.1).
        if (scalar::is_exact_int_factor(s)) {
            const int64_t k = static_cast<int64_t>(s.real());
            for (uint64_t q = 0; q < len; ++q) out[q] = int_factor_value(src[q], k);
        } else {
            for (uint64_t q = 0; q < len; ++q) out[q] = logical_of<W>(src[q], s, conj);
        }
    } else {
        for (uint64_t q = 0; q < len; ++q) out[q] = logical_of<W>(src[q], s, conj);
    }
}

template <typename W, typename Src>
inline W logical(const Src& m, uint64_t i, uint64_t j, std::complex<double> s, bool conj, bool anti) {
    if (anti && i == j) return W(0);
    return logical_of<W>(m.get(i, j), s, conj);
}

// Rows [i0, i1) into dst (row-major, cols wide): stored values in bulk (math/RawRows.hpp)
// where the class has a bulk reader, then the view rule per element.
template <typename W, typename Src>
void fill_rows(const Src& m, const MatrixBase& a, bool anti, uint64_t i0, uint64_t i1, W* dst) {
    const std::complex<double> s = a.get_scalar();
    const bool conj = a.is_conjugated();
    const uint64_t cols = a.cols();
    using In = std::decay_t<decltype(m.get(0, 0))>;
    if constexpr (has_raw_rows_v<In, Src>) {
        // A few long rows (a vector is one row, Adding Operations §7): the stored values in one
        // read, then the view rule over 16K-element spans in parallel. Tiles of rows ran a 2^20
        // vector on one thread (a scaled float64 vector read 1.8 ms).
        if (i1 - i0 < 32 && (i1 - i0) * cols >= (uint64_t{1} << 19)) {
            if constexpr (std::is_same_v<Src, DenseMatrix<In>> && !std::is_same_v<In, bool>) {
                // Dense storage (windows, transposes): straight from it, no copy of the rows (an
                // operand-sized buffer costs its page faults: 8 MB, ~3 ms).
                const uint64_t bc = m.base_cols();
                const In* base = m.data() + m.row_offset() * bc + m.col_offset();
                const bool tr = m.is_transposed();
                const uint64_t spans = std::clamp<uint64_t>(cols >> 14, 1, 64), span = (cols + spans - 1) / spans;
                ParallelFor(0, (i1 - i0) * spans, [&](size_t t) {
                    const uint64_t i = i0 + t / spans, j0 = (t % spans) * span, j1 = std::min(cols, j0 + span);
                    W* out = dst + (i - i0) * cols;
                    if (!tr) {
                        logical_span<W>(base + i * bc + j0, out + j0, j1 - j0, s, conj);
                    } else {
                        for (uint64_t j = j0; j < j1; ++j) out[j] = logical_of<W>(base[j * bc + i], s, conj);
                    }
                });
                return;
            }
            const uint64_t len = (i1 - i0) * cols;
            const core::PoolScratch<In> raw(len);
            if (raw_rows<In>(m, i0, i1, raw.get())) {
                const In* __restrict rr = raw.get();
                ParallelForRange(0, len, [&](size_t q0, size_t q1) { logical_span<W>(rr + q0, dst + q0, q1 - q0, s, conj); });
                if (anti)
                    for (uint64_t i = i0; i < i1 && i < cols; ++i) dst[(i - i0) * cols + i] = W(0);
                return;
            }
        }
        // At least 32 tiles when there are rows for it: ParallelFor runs fewer items inline.
        const uint64_t TILE = std::clamp<uint64_t>((i1 - i0) / 32, 1, 32);
        const uint64_t tiles = (i1 - i0 + TILE - 1) / TILE;
        std::atomic<bool> ok{true};  // false for the same reason in every tile (a window, ...)
        ParallelFor(0, tiles, [&](size_t t) {
            const uint64_t r0 = i0 + t * TILE, r1 = std::min(i1, r0 + TILE);
            const core::PoolScratch<In> raw((r1 - r0) * cols);  // filled by raw_rows
            if (!raw_rows<In>(m, r0, r1, raw.get())) { ok = false; return; }
            W* out = dst + (r0 - i0) * cols;
            const In* __restrict rr = raw.get();
            const uint64_t len = (r1 - r0) * cols;
            logical_span<W>(rr, out, len, s, conj);
            if (anti)
                for (uint64_t i = r0; i < r1 && i < cols; ++i) out[(i - r0) * cols + i] = W(0);
        });
        if (ok) return;
    }
    ParallelFor(i0, i1, [&](size_t ii) {
        const uint64_t i = static_cast<uint64_t>(ii);
        W* row = dst + (i - i0) * cols;
        for (uint64_t j = 0; j < cols; ++j) row[j] = logical<W>(m, i, j, s, conj, anti);
    });
}

// Can the class's typed `get` read a? Dense `get` honours windows and transposition; the
// other classes' `get` (and the bit specialisation's) honour transposition, not windows:
// their windows read virtually.
inline bool typed_readable(const MatrixBase& a) {
    const Structure st = a.get_structure();
    if (a.is_subview() && (st != Structure::DENSE || a.get_data_type() == DataType::BIT)) return false;
    return true;  // lazy closures read through their own typed get (and in bulk, RawRows.hpp)
}

// Structural zeros under a non-finite factor: the view rule gave the stored zero times inf / nan
// (nan); a structural zero is 0 (ViewValue.hpp's structural_zero). A
// finite factor gives the same value either way, so only a non-finite one is patched.
// The diagonal elements (i, i + c) among n read into dst[q * stride], q < n, of a Hermitian /
// skew-Hermitian matrix: a real (imaginary) number under the view (ViewValue.hpp,
// hermitian_diagonal; under a finite factor too: inf + 0i times 2 is inf + nan i).
template <typename W, typename Src>
void patch_hermitian(const Src& m, const MatrixBase& a, W* dst, uint64_t n, uint64_t stride) {
    using In = std::decay_t<decltype(m.get(0, 0))>;
    constexpr bool kComplexW = std::is_same_v<W, std::complex<double>> || std::is_same_v<W, std::complex<float>>;
    if constexpr (std::is_same_v<Src, SymmetricMatrix<In>> && kComplexW) {
        const Structure k = m.kind();
        if (k != Structure::HERMITIAN && k != Structure::SKEW_HERMITIAN) return;
        const std::complex<double> s = a.get_scalar();
        for (uint64_t q = 0; q < n; ++q)
            dst[q * stride] = hermitian_diagonal(dst[q * stride], s, k == Structure::SKEW_HERMITIAN);
    }
}

template <typename W, typename Src>
void patch_structural(const Src& m, const MatrixBase& a, uint64_t i0, uint64_t i1, W* dst) {
    const uint64_t cols = a.cols();
    if (i0 < std::min(i1, cols))  // the diagonal elements of rows [i0, i1)
        patch_hermitian<W>(m, a, dst + i0, std::min(i1, cols) - i0, cols + 1);
    const std::complex<double> s = a.get_scalar();
    if (std::isfinite(s.real()) && std::isfinite(s.imag())) return;
    using In = std::decay_t<decltype(m.get(0, 0))>;
    constexpr bool kTri = std::is_same_v<Src, TriangularMatrix<In>> || std::is_same_v<Src, BitScaledMatrix<In>>;
    constexpr bool kDiag = std::is_same_v<Src, DiagonalMatrix<In>> || std::is_same_v<Src, IdentityMatrix<In>>;
    if constexpr (kTri || kDiag) {
        const W z = structural_of<W, In>(s, a.is_conjugated());
        const uint64_t cols = a.cols();
        const bool tr = a.is_transposed();
        for (uint64_t i = i0; i < i1; ++i) {
            W* row = dst + (i - i0) * cols;
            for (uint64_t j = 0; j < cols; ++j) {
                bool structural;
                if constexpr (kDiag) {
                    structural = i != j;
                } else {
                    const uint64_t r = tr ? j : i, c = tr ? i : j;
                    structural = m.has_diagonal() ? r > c : r >= c;
                }
                if (structural) row[j] = z;
            }
        }
    }
}

template <typename W>
bool rows_as(const MatrixBase& a, uint64_t i0, uint64_t i1, W* dst) {
    if (!typed_readable(a)) return false;
    visit_matrix(a, [&](const auto& typed) {
        fill_rows<W>(typed, a, a.get_structure() == Structure::ANTISYMMETRIC, i0, i1, dst);
        patch_structural<W>(typed, a, i0, i1, dst);
    });
    return true;
}

// Elements (r0 + i, c0 + i), i < n: dense storage by a strided walk (windows and transposes as
// index arithmetic; the typed get() per element reached the storage through a call each time:
// trace of a 1024 x 1024 float64 matrix 6 us, NumPy 1.4), other classes by get().
template <typename W, typename Src>
void diagonal_values(const Src& typed, const MatrixBase& a, uint64_t r0, uint64_t c0, uint64_t n, W* dst) {
    const std::complex<double> s = a.get_scalar();
    const bool conj = a.is_conjugated(), anti = a.get_structure() == Structure::ANTISYMMETRIC;
    using In = std::decay_t<decltype(typed.get(0, 0))>;
    // A plain view of real or complex storage is the value itself (the view rule's complex
    // product per element was most of a trace's time). Other views gather the stored values and
    // apply the rule over the span (logical_span, the rule inlined there: called per element it
    // cost a complex diagonal under a factor or conjugation 5x the plain one, ~40 instructions
    // an element; half precision converts in bulk there too).
    constexpr bool kComplexIn = std::is_same_v<In, std::complex<float>> || std::is_same_v<In, std::complex<double>>;
    constexpr bool kComplexW = std::is_same_v<W, std::complex<float>> || std::is_same_v<W, std::complex<double>>;
    constexpr bool kDirect = std::is_arithmetic_v<In> || (kComplexIn && kComplexW);
    const bool direct = kDirect && s == std::complex<double>(1.0, 0.0) && !conj;
    // Complex storage read in its own type is gathered into dst itself and the rule applied
    // there in place (no second buffer: a block of this size from the heap and a pass over it
    // were ~1 us of a 6 us complex diagonal under a view).
    constexpr bool kInPlace = kComplexIn && std::is_same_v<In, W>;
    std::unique_ptr<In[]> gathered(direct || kInPlace ? nullptr : new In[n]);
    auto emit = [&](uint64_t i, const In& raw) {
        if constexpr (kInPlace) {
            dst[i] = raw;
        } else {
            if constexpr (kDirect) {
                if (direct) {
                    dst[i] = static_cast<W>(raw);
                    return;
                }
            }
            gathered[i] = raw;
        }
    };
    auto flush = [&] {
        if (direct) return;
        if constexpr (kInPlace) view_values(dst, 1, n, s, conj, dst);
        else logical_span<W>(gathered.get(), dst, n, s, conj);
    };
    if constexpr (std::is_same_v<Src, DenseMatrix<In>> && !std::is_same_v<In, bool>) {
        const uint64_t bc = typed.base_cols();
        const In* base = typed.data() + typed.row_offset() * bc + typed.col_offset();
        const bool tr = typed.is_transposed();  // (i, j) is base[j * bc + i]
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t r = r0 + i, c = c0 + i;
            emit(i, base[tr ? c * bc + r : r * bc + c]);
        }
        flush();
    } else if constexpr ((std::is_same_v<Src, TriangularMatrix<In>> && !std::is_same_v<In, bool>) ||
                         std::is_same_v<Src, SymmetricMatrix<In>>) {
        // (TriangularMatrix<bool> is the bit triangle; a bool symmetric matrix stores bytes.)
        // Packed rows start at their diagonal element (a strict triangle stores none): the main
        // diagonal is each row's first stored value, read by offset (get() bounds-checked and
        // located each one: trace of a 1024 triangle 9.6 us, NumPy 1.4).
        bool none = anti;
        if constexpr (std::is_same_v<Src, TriangularMatrix<In>>) none = !typed.has_diagonal();
        if (n == 0) return;
        const char* base = reinterpret_cast<const char*>(typed.data());
        if (r0 != c0) {
            // Off the main diagonal: each element from its packed row, as get() reads it (get()
            // bounds-checked and located each one: diagonal(S, 1) of a 1024 symmetric matrix
            // 4.8 us, NumPy's copy 1.3). A diagonal keeps c - r, so it lies wholly in the stored
            // part, a triangle's empty part (get()'s 0) or a symmetric class's mirrored half: one
            // test, then a fixed offset into each packed row.
            uint64_t rs = r0, cs = c0;  // element 0 in stored coordinates
            bool stored = true, lower = false;
            if constexpr (std::is_same_v<Src, TriangularMatrix<In>>) {
                if (typed.is_transposed()) std::swap(rs, cs);
                stored = cs >= rs + (typed.has_diagonal() ? 0 : 1);
            } else {
                lower = rs > cs;
                if (lower) std::swap(rs, cs);
            }
            if (!stored) {
                for (uint64_t i = 0; i < n; ++i) emit(i, static_cast<In>(0));
            } else {
                // Row r's packed data starts at its first stored column (r, or r + 1 for a strict triangle).
                uint64_t first = rs;
                if constexpr (std::is_same_v<Src, TriangularMatrix<In>>) first += typed.has_diagonal() ? 0 : 1;
                const uint64_t at = (cs - first) * sizeof(In);
                // (The stored value passed by reference: a complex64 copied to a local first went
                // through the stack, two 4-byte stores read back as one 8-byte load, ~7 ns an element.)
                auto at_row = [&](uint64_t i) -> const In& {
                    return *reinterpret_cast<const In*>(base + typed.get_row_offset(rs + i) + at);
                };
                if (lower) {
                    if constexpr (std::is_same_v<Src, SymmetricMatrix<In>>)
                        for (uint64_t i = 0; i < n; ++i) emit(i, typed.mirror(at_row(i)));
                } else {
                    for (uint64_t i = 0; i < n; ++i) emit(i, at_row(i));
                }
            }
            flush();
        } else if (none) {
            const W z = anti ? W(0) : structural_of<W, In>(s, conj);
            for (uint64_t i = 0; i < n; ++i) dst[i] = z;
        } else {
            for (uint64_t i = 0; i < n; ++i) emit(i, *reinterpret_cast<const In*>(base + typed.get_row_offset(r0 + i)));
            flush();
        }
    } else if constexpr (std::is_same_v<Src, DiagonalMatrix<In>>) {
        // Stored values on the main diagonal, structural zeros (by the view rule) off it (get()
        // is virtual: a float16 diagonal's trace was 11 us at n = 1024, NumPy 4.8).
        if (r0 == c0) {
            const In* d = typed.data() + r0;
            for (uint64_t i = 0; i < n; ++i) emit(i, d[i]);
            flush();
        } else {
            const W z = structural_of<W, In>(s, conj);
            for (uint64_t i = 0; i < n; ++i) dst[i] = z;
        }
    } else if constexpr (std::is_same_v<Src, BitScaledMatrix<In>>) {
        // A cast view of causal bits (k C, C + cI): each cell from its bit's word, as cell() (the
        // bits' get() per cell: diagonal of 2.5 C at n = 1024 15 us, NumPy 1.7).
        if (typed.is_materialized()) {
            for (uint64_t i = 0; i < n; ++i) dst[i] = logical<W>(typed, r0 + i, c0 + i, s, conj, anti);
            return;
        }
        const TriangularMatrix<bool>& b = typed.bits();
        const char* base = reinterpret_cast<const char*>(b.data());
        const bool tr = typed.is_transposed(), hd = typed.has_diagonal();
        const W vz = structural_of<W, In>(s, conj), v1 = logical_of<W>(typed.one(), s, conj),
                v0 = logical_of<W>(typed.zero(), s, conj);
        const auto dg = typed.diag();
        const W vd = dg ? logical_of<W>(*dg, s, conj) : vz;
        // A diagonal keeps c - r: wholly outside the stored region, the shift's diagonal, or one
        // bit position of every stored row. The value by table: a select per element was a
        // branch, mispredicted on random bits (diagonal(2.5 * C, 1) at n = 1024: 7.4 us; 4.1 on
        // equal bits).
        uint64_t rs = r0, cs = c0;  // element 0 in stored coordinates
        if (tr) std::swap(rs, cs);
        if (n == 0) return;
        if (hd ? rs > cs : rs >= cs) {
            for (uint64_t i = 0; i < n; ++i) dst[i] = vz;
        } else if (rs == cs && dg) {
            for (uint64_t i = 0; i < n; ++i) dst[i] = vd;
        } else {
            const uint64_t bit = cs - b.first_col(rs);
            const W pick[2] = {v0, v1};
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t w = reinterpret_cast<const uint64_t*>(base + b.get_row_offset(rs + i))[bit >> 6];
                dst[i] = pick[(w >> (bit & 63)) & 1u];
            }
        }
    } else if constexpr (std::is_same_v<Src, DenseMatrix<bool>> || std::is_same_v<Src, TriangularMatrix<bool>>) {
        // Bit storage: each bit read from its word (get() per bit, out of line and bounds-checked,
        // was ~15 ns each: diagonal of a 1024 bool matrix 30 us, NumPy 2.8). Not subviews
        // (typed_readable); a transpose swaps the stored index.
        const char* base = reinterpret_cast<const char*>(typed.data());
        const bool tr = typed.is_transposed();
        const W one = logical_of<W>(true, s, conj), zero = logical_of<W>(false, s, conj);
        const W pick[2] = {zero, one};  // by the bit (a select per element mispredicts on random bits)
        uint64_t rs = r0, cs = c0;      // element 0 in stored coordinates
        if (tr) std::swap(rs, cs);
        if (n == 0) return;
        if constexpr (std::is_same_v<Src, DenseMatrix<bool>>) {
            const uint64_t stride = typed.stride_bytes();
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t bit = cs + i;
                const uint64_t w = reinterpret_cast<const uint64_t*>(base + (rs + i) * stride)[bit >> 6];
                dst[i] = pick[(w >> (bit & 63)) & 1u];
            }
        } else {
            // A diagonal keeps c - r: below the stored triangle, or one bit position of every row.
            const uint64_t f = typed.first_col(rs);
            if (cs < f) {
                for (uint64_t i = 0; i < n; ++i) dst[i] = zero;
            } else {
                const uint64_t bit = cs - f;
                for (uint64_t i = 0; i < n; ++i) {
                    const uint64_t w = reinterpret_cast<const uint64_t*>(base + typed.get_row_offset(rs + i))[bit >> 6];
                    dst[i] = pick[(w >> (bit & 63)) & 1u];
                }
            }
        }
    } else if constexpr (is_bit_closure_v<Src>) {
        // C +- C^T over C's strict bits: each cell from its bit's word, as base_get (get() per cell:
        // diagonal(C + C.T, 1) at n = 1024 13 us, NumPy 2). Upper (i, j) is `one` / `zero` by
        // C(i, j), lower its mirror (negated for C - C^T); the diagonal `zero`, or 0 for C - C^T.
        const TriangularMatrix<bool>& b = typed.bits();
        if (typed.is_materialized() || b.is_transposed() || b.has_diagonal()) {
            for (uint64_t i = 0; i < n; ++i) dst[i] = logical<W>(typed, r0 + i, c0 + i, s, conj, anti);
            return;
        }
        const char* base = reinterpret_cast<const char*>(b.data());
        const bool neg = typed.sign() < 0;
        auto mirror = [&](In v) { return neg ? static_cast<In>(-v) : v; };
        if (r0 == c0) {
            const W vd = anti ? W(0) : logical_of<W>(neg ? In(0) : typed.zero(), s, conj);
            for (uint64_t i = 0; i < n; ++i) dst[i] = vd;
            return;
        }
        // A diagonal keeps c - r: wholly upper or lower, and each cell is bit c - r - 1 of its row
        // (C stores columns r + 1 ..), the same word and shift in every row.
        const bool lower = r0 > c0;
        const uint64_t r = lower ? c0 : r0, bit = (lower ? r0 - c0 : c0 - r0) - 1;
        const W v1 = logical_of<W>(lower ? mirror(typed.one()) : typed.one(), s, conj);
        const W v0 = logical_of<W>(lower ? mirror(typed.zero()) : typed.zero(), s, conj);
        const W pick[2] = {v0, v1};  // by the bit (a select per element mispredicts on random bits)
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t w = reinterpret_cast<const uint64_t*>(base + b.get_row_offset(r + i))[bit >> 6];
            dst[i] = pick[(w >> (bit & 63)) & 1u];
        }
    } else if constexpr (std::is_same_v<Src, IdentityMatrix<In>>) {
        // One value along a diagonal (its first element's; get() and the view rule per element:
        // the diagonal of a complex64 identity under conj at n = 1024 14 us, NumPy 3.7).
        if (n == 0) return;
        const W v = logical<W>(typed, r0, c0, s, conj, anti);
        for (uint64_t i = 0; i < n; ++i) dst[i] = v;
    } else {
        for (uint64_t i = 0; i < n; ++i) dst[i] = logical<W>(typed, r0 + i, c0 + i, s, conj, anti);
    }
}

// The structural zeros among elements (r0 + i, c0 + i) under a non-finite factor: 0, as
// patch_structural does for rows (ViewValue.hpp's structural_zero).
template <typename W, typename Src>
void patch_structural_diagonal(const Src& m, const MatrixBase& a, uint64_t r0, uint64_t c0, uint64_t n, W* dst) {
    if (r0 == c0) patch_hermitian<W>(m, a, dst, n, 1);  // the main diagonal
    const std::complex<double> s = a.get_scalar();
    if (std::isfinite(s.real()) && std::isfinite(s.imag())) return;
    using In = std::decay_t<decltype(m.get(0, 0))>;
    constexpr bool kTri = std::is_same_v<Src, TriangularMatrix<In>> || std::is_same_v<Src, BitScaledMatrix<In>>;
    constexpr bool kDiag = std::is_same_v<Src, DiagonalMatrix<In>> || std::is_same_v<Src, IdentityMatrix<In>>;
    if constexpr (kTri || kDiag) {
        const W z = structural_of<W, In>(s, a.is_conjugated());
        const bool tr = a.is_transposed();
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t r = tr ? c0 + i : r0 + i, c = tr ? r0 + i : c0 + i;
            bool structural;
            if constexpr (kDiag) structural = r != c;
            else structural = m.has_diagonal() ? r > c : r >= c;
            if (structural) dst[i] = z;
        }
    }
}

template <typename W>
bool diagonal_as(const MatrixBase& a, W* dst) {
    if (!typed_readable(a)) return false;
    const uint64_t n = std::min(a.rows(), a.cols());
    visit_matrix(a, [&](const auto& typed) {
        diagonal_values<W>(typed, a, 0, 0, n, dst);
        patch_structural_diagonal<W>(typed, a, 0, 0, n, dst);
    });
    return true;
}

template <typename W>
bool diagonal_at(const MatrixBase& a, int64_t k, W* dst) {
    if (!typed_readable(a)) return false;
    const uint64_t n = diagonal_length(a.rows(), a.cols(), k);
    const uint64_t r0 = k < 0 ? static_cast<uint64_t>(-k) : 0, c0 = k > 0 ? static_cast<uint64_t>(k) : 0;
    visit_matrix(a, [&](const auto& typed) {
        diagonal_values<W>(typed, a, r0, c0, n, dst);
        patch_structural_diagonal<W>(typed, a, r0, c0, n, dst);
    });
    return true;
}

}  // namespace

}  // namespace pycauset
