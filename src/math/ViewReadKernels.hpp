// Internal to src/math: the typed row and diagonal readers (ViewRead.hpp) for every matrix class
// with the view applied once, as templates over the compute type W. Instantiated with the value
// reader, per compute type, in Values*.cpp (PYCAUSET_VIEW_READ).
#pragma once
#include "pycauset/math/ViewRead.hpp"
#include "Values.hpp"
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
#include "pycauset/core/IOAccelerator.hpp"  // runs_ahead
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/math/EntryPlan.hpp"  // result_bytes_of
#include "pycauset/math/Load.hpp"  // transpose_into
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

// The rule's helpers (logical_of, logical_span, the patches, read_rows_into):
// the value reader's (Values.hpp), one definition.
using values::logical;
using values::logical_of;
using values::logical_span;
using values::patch_hermitian;
using values::patch_structural;
using values::read_rows_into;
using values::typed_readable;

// Rows [i0, i1) x columns [c0, c1) into dst (row-major, c1 - c0 wide): stored values in bulk
// (math/RawRows.hpp) where the class has a bulk reader, then the view rule per element.
template <typename W, typename Src>
void fill_rows(const Src& m, const MatrixBase& a, bool anti, uint64_t i0, uint64_t i1, uint64_t c0, uint64_t c1, W* dst) {
    const std::complex<double> s = a.get_scalar();
    const bool conj = a.is_conjugated();
    const uint64_t w = c1 - c0;
    using In = element_t<Src>;
    if constexpr (has_raw_rows_v<In, Src>) {
        // A few long rows (a vector is one row, Adding Operations §7): the stored values in one
        // read, then the view rule over 16K-element spans in parallel. Tiles of rows ran a 2^20
        // vector on one thread (a scaled float64 vector read 1.8 ms).
        if (i1 - i0 < 32 && (i1 - i0) * w >= (uint64_t{1} << 19)) {
            if constexpr (cls::kind_v<Src> == cls::Kind::Dense) {
                // Dense storage (windows, transposes): straight from it, no copy of the rows (an
                // operand-sized buffer costs its page faults: 8 MB, ~3 ms).
                const uint64_t bc = m.base_cols();
                const bool tr = m.is_transposed();
                const In* base = m.data(PYCAUSET_READ) + m.row_offset() * bc + m.col_offset() + (tr ? c0 * bc : c0);
                const uint64_t spans = std::clamp<uint64_t>(w >> 14, 1, 64), span = (w + spans - 1) / spans;
                ParallelFor(0, (i1 - i0) * spans, [&](size_t t) {
                    const uint64_t i = i0 + t / spans, j0 = (t % spans) * span, j1 = std::min(w, j0 + span);
                    W* out = dst + (i - i0) * w;
                    if (!tr) logical_span<W>(base + i * bc + j0, 1, out + j0, j1 - j0, s, conj);
                    else logical_span<W>(base + j0 * bc + i, static_cast<int64_t>(bc), out + j0, j1 - j0, s, conj);
                });
                return;
            }
            const uint64_t len = (i1 - i0) * w;
            const core::Plan held = scratch_plan<In>(len + raw_rows_scratch(m, i1 - i0, w));
            const core::PoolScratch<In> raw(len);
            if (raw_rows<In>(m, i0, i1, c0, c1, raw.get())) {
                const In* __restrict rr = raw.get();
                ParallelForRange(0, len, [&](size_t q0, size_t q1) { logical_span<W>(rr + q0, 1, dst + q0, q1 - q0, s, conj); });
                if (anti)
                    for (uint64_t i = std::max(i0, c0); i < std::min(i1, c1); ++i) dst[(i - i0) * w + (i - c0)] = W(0);
                return;
            }
        }
    }
    // On the pool by the values read, not by the rows' count (32 rows of 32 values do not pay a hand-off);
    // each thread's rows in tiles of 32, or of 1,024 values.
    const uint64_t tile = std::max<uint64_t>(32, 1024 / std::max<uint64_t>(w, 1)), some = std::min(tile, i1 - i0);
    core::Plan held;  // (each thread's tile: read_rows_into; on a worker its loop's: reading_plan, whose least size this is)
    if ((i1 - i0) * w * sizeof(In) >= core::budget::kSmallBytes / 100 && !ThreadPool::on_worker_thread())
        held = scratch_plan<In>(some * w + raw_rows_scratch(m, some, w), i1 - i0 == 1 ? core::Per::Call : core::Per::Thread);
    ParallelBlocks(i1 - i0, w, [&](size_t t0, size_t t1) {
        for (uint64_t r0 = i0 + t0, r1; r0 < i0 + t1; r0 = r1) {
            r1 = std::min<uint64_t>(i0 + t1, r0 + tile);
            read_rows_into<W>(m, a, s, conj, r0, r1, c0, c1, dst + (r0 - i0) * w);
        }
    });
}

// Windows of structured classes (no typed reader): the virtual accessor, view applied, per element.
template <typename W>
void virtual_values(const MatrixBase& a, uint64_t r0, uint64_t c0, uint64_t rows, uint64_t cols, bool diagonal, W* dst) {
    for (uint64_t i = 0; i < rows; ++i)
        for (uint64_t j = 0; j < cols; ++j) {
            const uint64_t r = r0 + i, c = diagonal ? c0 + i : c0 + j;
            dst[i * cols + j] = values::rule_value_as<W>(a.get_element_as_complex(r, c));
        }
}

// Rows [i0, i1) x columns [c0, c1) just read: given back where the governing plan streams their file
// (io::let_go_streamed_rows; packed rows, and dense rows of any window: rows_as reads a window
// without a layout, of bits or packed rows, through the virtual accessor before this).
template <typename Src>
void let_go_streamed_rows(const Src& m, uint64_t i0, uint64_t i1, uint64_t c0, uint64_t c1) {
    if constexpr (requires { access::layout_of(m); }) {
        if (const auto mp = m.shared_mapper(); mp && !m.is_transposed())
            if (const access::Layout L = access::layout_of(m); L.file) io::let_go_streamed_rows(L, *mp, i0, i1, c0, c1);
    }
}

template <typename W>
void rows_as(const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t c0, uint64_t c1, W* dst) {
    const uint64_t w = c1 - c0;
    if (a.get_structure() == Structure::BLOCK) {  // a grid: the value reader's row segments
        const values::Reader<W> r(a);
        for (uint64_t i = i0; i < i1; ++i) {
            W* row = dst + (i - i0) * w;
            const W* p = r.segment(i, c0, c1, row);
            if (p != row) std::copy(p, p + w, row);
        }
        return;
    }
    if (!typed_readable(a)) return virtual_values<W>(a, i0, c0, i1 - i0, w, false, dst);
    // (The I/O ledger: rows of a file read through its mapping, as the stored bytes of the view's
    // rows: a window's, not its storage's share (a band of a 54k operand's window counted all of
    // its 23.3 GB: 33 TB for one inv); RAM storage is in no file mapping, and counts nothing.)
    if (core::io_ledger::g_on.load(std::memory_order_relaxed))
        core::io_ledger::mapped_read_of(a.shared_mapper().get(),
                                        result_bytes_of(i1 - i0, w, a.get_data_type(), a.get_structure()));
    visit_matrix(a, [&](const auto& typed) {
        fill_rows<W>(typed, a, a.get_structure() == Structure::ANTISYMMETRIC, i0, i1, c0, c1, dst);
        patch_structural<W>(typed, a, i0, i1, c0, c1, dst);
        let_go_streamed_rows(typed, i0, i1, c0, c1);
    });
}

// Elements (r0 + i, c0 + i), i < n: dense storage by a strided walk (windows and transposes as
// index arithmetic; the typed get() per element reached the storage through a call each time:
// trace of a 1024 x 1024 float64 matrix 6 us, NumPy 1.4), other classes by get().
template <typename W, typename Src>
void diagonal_values(const Src& typed, const MatrixBase& a, uint64_t r0, uint64_t c0, uint64_t n, W* dst) {
    const std::complex<double> s = a.get_scalar();
    const bool conj = a.is_conjugated(), anti = a.get_structure() == Structure::ANTISYMMETRIC;
    using In = element_t<Src>;
    // A plain view of real or complex storage is the value itself (the view rule's complex
    // product per element was most of a trace's time). Other views gather the stored values and
    // apply the rule over the span (logical_span, the rule inlined there: called per element it
    // cost a complex diagonal under a factor or conjugation 5x the plain one, ~40 instructions
    // an element; half precision converts in bulk there too).
    constexpr bool kComplexIn = rules::Rules<In>::is_complex;
    constexpr bool kComplexW = rules::Rules<W>::is_complex;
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
        else logical_span<W>(gathered.get(), 1, dst, n, s, conj);
    };
    if constexpr (cls::kind_v<Src> == cls::Kind::Dense) {
        const uint64_t bc = typed.base_cols();
        const In* base = typed.data(PYCAUSET_READ) + typed.row_offset() * bc + typed.col_offset();
        const bool tr = typed.is_transposed();  // (i, j) is base[j * bc + i]
        const In* first = base + (tr ? c0 * bc + r0 : r0 * bc + c0);  // element i at first[i * (bc + 1)]
        core::runs_ahead(&a, first, static_cast<int64_t>((bc + 1) * sizeof(In)), sizeof(In), 0, n,
                         [&](size_t k0, size_t k1) {
                             for (uint64_t i = k0; i < k1; ++i) emit(i, first[i * (bc + 1)]);
                         });
        flush();
    } else if constexpr (cls::kind_v<Src> == cls::Kind::Triangle || cls::kind_v<Src> == cls::Kind::Mirrored) {
        // Packed rows start at their diagonal element (a strict triangle stores none): the main
        // diagonal is each row's first stored value, read by offset (get() bounds-checked and
        // located each one: trace of a 1024 triangle 9.6 us, NumPy 1.4).
        bool none = anti;
        if constexpr (cls::kind_v<Src> == cls::Kind::Triangle) none = !typed.has_diagonal();
        if (n == 0) return;
        const access::Layout L = access::layout_of(typed);  // stored (r, c) at L.at(r, c)
        if (r0 != c0) {
            // Off the main diagonal: each element from its packed row, as get() reads it (get()
            // bounds-checked and located each one: diagonal(S, 1) of a 1024 symmetric matrix
            // 4.8 us, NumPy's copy 1.3). A diagonal keeps c - r, so it lies wholly in the stored
            // part, a triangle's empty part (get()'s 0) or a symmetric class's mirrored half: one
            // test, then a fixed offset into each packed row.
            uint64_t rs = r0, cs = c0;  // element 0 in stored coordinates
            bool stored = true, lower = false;
            if constexpr (cls::kind_v<Src> == cls::Kind::Triangle) {
                if (typed.is_transposed()) std::swap(rs, cs);
                stored = cs >= rs + (typed.has_diagonal() ? 0 : 1);
            } else {
                lower = rs > cs;
                if (lower) std::swap(rs, cs);
            }
            if (!stored) {
                for (uint64_t i = 0; i < n; ++i) emit(i, static_cast<In>(0));
            } else {
                // (The stored value passed by reference: a complex64 copied to a local first went
                // through the stack, two 4-byte stores read back as one 8-byte load, ~7 ns an element.)
                auto at_row = [&](uint64_t i) -> const In& {
                    return *reinterpret_cast<const In*>(L.at(rs + i, cs + i));
                };
                // Each value is on a page of its own (a fault reads around it): the runs' pages first (566).
                core::runs_ahead_at(&a, [&](uint64_t i) { return &at_row(i); }, sizeof(In), 0, n,
                                    [&](size_t k0, size_t k1) {
                                        if (lower) {
                                            if constexpr (cls::kind_v<Src> == cls::Kind::Mirrored)
                                                for (uint64_t i = k0; i < k1; ++i) emit(i, typed.mirror(at_row(i)));
                                        } else {
                                            for (uint64_t i = k0; i < k1; ++i) emit(i, at_row(i));
                                        }
                                    });
            }
            flush();
        } else if (none) {
            const W z = W(0);
            for (uint64_t i = 0; i < n; ++i) dst[i] = z;
        } else {
            auto at_row = [&](uint64_t i) { return reinterpret_cast<const In*>(L.at(r0 + i, r0 + i)); };
            core::runs_ahead_at(&a, at_row, sizeof(In), 0, n, [&](size_t k0, size_t k1) {
                for (uint64_t i = k0; i < k1; ++i) emit(i, *at_row(i));
            });
            flush();
        }
    } else if constexpr (cls::kind_v<Src> == cls::Kind::Diagonal) {
        // Stored values on the main diagonal, structural zeros (by the view rule) off it (get()
        // is virtual: a float16 diagonal's trace was 11 us at n = 1024, NumPy 4.8).
        if (r0 == c0) {
            const In* d = typed.data(PYCAUSET_READ) + r0;
            for (uint64_t i = 0; i < n; ++i) emit(i, d[i]);
            flush();
        } else {
            const W z = W(0);
            for (uint64_t i = 0; i < n; ++i) dst[i] = z;
        }
    } else if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled) {
        // A cast view of causal bits (k C, C + cI): each cell from its bit's word, as cell() (the
        // bits' get() per cell: diagonal of 2.5 C at n = 1024 15 us, NumPy 1.7).
        if (const auto* w = typed.written())
            return typed.is_transposed() ? diagonal_values<W>(*w, a, c0, r0, n, dst) : diagonal_values<W>(*w, a, r0, c0, n, dst);
        const TriangularMatrix<bool>& b = typed.bits();
        const access::Layout L = access::layout_of(b);
        const bool tr = typed.is_transposed(), hd = typed.has_diagonal();
        const W vz = W(0), v1 = logical_of<W>(typed.one(), s, conj),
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
            const uint64_t bit = cs - L.first(rs);
            const W pick[2] = {v0, v1};
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t w = reinterpret_cast<const uint64_t*>(L.stored_row(rs + i).ptr)[bit >> 6];
                dst[i] = pick[(w >> (bit & 63)) & 1u];
            }
        }
    } else if constexpr (cls::kind_v<Src> == cls::Kind::DenseBits || cls::kind_v<Src> == cls::Kind::TriangleBits) {
        // Bit storage: each bit read from its word (get() per bit, out of line and bounds-checked,
        // was ~15 ns each: diagonal of a 1024 bool matrix 30 us, NumPy 2.8). Not subviews
        // (typed_readable); a transpose swaps the stored index.
        const char* base = reinterpret_cast<const char*>(typed.data(PYCAUSET_READ));
        const bool tr = typed.is_transposed();
        const W one = logical_of<W>(true, s, conj), zero = logical_of<W>(false, s, conj);
        const W pick[2] = {zero, one};  // by the bit (a select per element mispredicts on random bits)
        uint64_t rs = r0, cs = c0;      // element 0 in stored coordinates
        if (tr) std::swap(rs, cs);
        if (n == 0) return;
        if constexpr (cls::kind_v<Src> == cls::Kind::DenseBits) {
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
                const access::Layout L = access::layout_of(typed);
                for (uint64_t i = 0; i < n; ++i) {
                    const uint64_t w = reinterpret_cast<const uint64_t*>(L.stored_row(rs + i).ptr)[bit >> 6];
                    dst[i] = pick[(w >> (bit & 63)) & 1u];
                }
            }
        }
    } else if constexpr (cls::kind_v<Src> == cls::Kind::Closure) {
        // C +- C^T over C's strict bits: each cell from its bit's word, as base_get (get() per cell:
        // diagonal(C + C.T, 1) at n = 1024 13 us, NumPy 2). Upper (i, j) is `one` / `zero` by
        // C(i, j), lower its mirror (negated for C - C^T); the diagonal `zero`, or 0 for C - C^T.
        if (const auto* w = typed.written()) return diagonal_values<W>(*w, a, r0, c0, n, dst);
        const access::Layout L = access::layout_of(typed.bits());  // (a closure's own: strict, untransposed)
        const bool neg = typed.sign() < 0;
        if (r0 == c0) {
            const W vd = anti ? W(0) : logical_of<W>(neg ? In(0) : typed.zero(), s, conj);
            for (uint64_t i = 0; i < n; ++i) dst[i] = vd;
            return;
        }
        // A diagonal keeps c - r: wholly upper or lower, and each cell is bit c - r - 1 of its row
        // (C stores columns r + 1 ..), the same word and shift in every row.
        const bool lower = r0 > c0;
        const uint64_t r = lower ? c0 : r0, bit = (lower ? r0 - c0 : c0 - r0) - 1;
        const W v1 = logical_of<W>(lower ? typed.mirrored(typed.one()) : typed.one(), s, conj);
        const W v0 = logical_of<W>(lower ? typed.mirrored(typed.zero()) : typed.zero(), s, conj);
        const W pick[2] = {v0, v1};  // by the bit (a select per element mispredicts on random bits)
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t w = reinterpret_cast<const uint64_t*>(L.stored_row(r + i).ptr)[bit >> 6];
            dst[i] = pick[(w >> (bit & 63)) & 1u];
        }
    } else {
        static_assert(cls::kind_v<Src> == cls::Kind::Identity);
        // One value along a diagonal (its first element's; get() and the view rule per element:
        // the diagonal of a complex64 identity under conj at n = 1024 14 us, NumPy 3.7).
        if (n == 0) return;
        const W v = logical<W>(typed, r0, c0, s, conj, anti);
        for (uint64_t i = 0; i < n; ++i) dst[i] = v;
    }
}

// The structural zeros among elements (r0 + i, c0 + i): +0.0, as
// patch_structural does for rows (ViewValue.hpp's structural-zero rule).
template <typename W, typename Src>
void patch_structural_diagonal(const Src& m, const MatrixBase& a, uint64_t r0, uint64_t c0, uint64_t n, W* dst) {
    if (r0 == c0) patch_hermitian<W>(m, a, dst, n, 1);  // the main diagonal
    const std::complex<double> s = a.get_scalar();
    using In = element_t<Src>;
    if (!view_changes_zero<In>(s, a.is_conjugated())) return;
    constexpr bool kTri = cls::kind_v<Src> == cls::Kind::Triangle || cls::kind_v<Src> == cls::Kind::TriangleBits ||
                         cls::kind_v<Src> == cls::Kind::BitScaled;
    constexpr bool kDiag = cls::kind_v<Src> == cls::Kind::Diagonal || cls::kind_v<Src> == cls::Kind::Identity;
    if constexpr (kTri || kDiag) {
        const W z = W(0);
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
void diagonal_at(const MatrixBase& a, int64_t k, W* dst) {
    const uint64_t n = diagonal_length(a.rows(), a.cols(), k);
    const uint64_t r0 = k < 0 ? static_cast<uint64_t>(-k) : 0, c0 = k > 0 ? static_cast<uint64_t>(k) : 0;
    if (a.get_structure() == Structure::BLOCK) {  // a grid: each run of the diagonal from its leaf's diagonal
        const auto g = cls::expect<BlockMatrix>(a).resolved();
        const auto& rp = g->row_partitions();
        const auto& cp = g->col_partitions();
        std::vector<W> run;
        for (uint64_t t = 0; t < n;) {
            const uint64_t r = r0 + t, c = c0 + t;
            const uint64_t br = g->block_row_of(r), bc = g->block_col_of(c);
            const uint64_t len = std::min({rp[br + 1] - r, cp[bc + 1] - c, n - t});
            const MatrixBase& leaf = *g->leaf(br, bc);
            const int64_t lk = static_cast<int64_t>(c - cp[bc]) - static_cast<int64_t>(r - rp[br]);
            run.resize(diagonal_length(leaf.rows(), leaf.cols(), lk));
            diagonal_at<W>(leaf, lk, run.data());
            const uint64_t at = std::min(r - rp[br], c - cp[bc]);  // this run's start along the leaf's diagonal
            std::copy(run.begin() + at, run.begin() + at + len, dst + t);
            t += len;
        }
        return;
    }
    if (!typed_readable(a)) return virtual_values<W>(a, r0, c0, n, 1, true, dst);
    visit_matrix(a, [&](const auto& typed) {
        diagonal_values<W>(typed, a, r0, c0, n, dst);
        patch_structural_diagonal<W>(typed, a, r0, c0, n, dst);
    });
}

}  // namespace

template <typename C>
void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, C* out) { rows_as<C>(a, i0, i1, j0, j1, out); }
template <typename C>
bool reads_by_tiles(const MatrixBase& a) {
    return typed_readable(a) && values::Reader<C>(a).tiles();
}
template <typename C>
bool reads_stored(const MatrixBase& a) {
    // (No reader asked: a plan asks this, and a reader of a relation not built yet would build its bits.)
    return a.get_structure() == Structure::DENSE && a.get_data_type() == MatrixTraits<C>::data_type && is_plain(a);
}
// Storage read by its rows, dense or past the memory, goes by bands of rows, each row's run of the columns read once and turned
// in memory. Read as columns of the transposed view, its pieces of 16 columns took 128 bytes of every stored row a tile, and
// past the memory the faults' read-around read each stored row nearly whole once per tile run: 17.4 GB for the 7.2 GB A of
// a slogdet at n = 30,000 under 4 GB. Another class or dtype in memory is read straight into place: a triangle's rows took
// 1.5 ms against 2.4 turned at n = 1,000 (float64, 4 threads).
template <typename C>
static bool columns_by_bands(const MatrixBase& a) {
    if (!typed_readable(a)) return true;
    const values::Reader<C> r(a);
    return !r.tiles() && (reads_stored<C>(a) || !r.in_memory());
}
template <typename C>
void read_columns(const MatrixBase& a, uint64_t r0, uint64_t r1, uint64_t j0, uint64_t j1, C* s, uint64_t band_bytes) {
    const uint64_t ld = r1 - r0, w = j1 - j0;
    if (w == 0 || ld == 0) return;
    if (!columns_by_bands<C>(a)) return read_rows(*a.transpose(), j0, j1, r0, r1, s);
    const uint64_t band = std::clamp<uint64_t>(band_bytes / (w * sizeof(C)), 1, ld);
    const core::Plan held = scratch_plan<C>(band * w);
    const core::PoolScratch<C> buf(band * w);
    for (uint64_t i0 = r0; i0 < r1; i0 += band) {
        const uint64_t i1 = std::min(r1, i0 + band);
        read_rows(a, i0, i1, j0, j1, buf.get());
        transpose_into<C>(buf.get(), i1 - i0, w, s + (i0 - r0), ld);
    }
}
template <typename C>
void read_pieces(const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, PieceRows<C> f) {
    const values::Reader<C> r(a);
    const access::Region g{i0, i1, j0, j1};
    const auto pieces = access::plan(r.layout(), g);
    const core::Plan held = scratch_plan<char>(r.piece_scratch_bytes(i1 - i0, j1 - j0), core::Per::Thread);
    // By the region's work, not the pieces' count: ParallelFor took any 32 pieces to the pool, so
    // a 64 x 64 symmetric region (S[p], S.flatten()) woke it for microseconds of work (35 us to 117).
    const uint64_t cells = (i1 - i0) * (j1 - j0);
    ParallelBlocks(pieces.size(), std::max<uint64_t>(1, cells / std::max<size_t>(pieces.size(), 1)), [&](size_t t0, size_t t1) {
        for (size_t t = t0; t < t1; ++t)
            r.piece(g, pieces[t], [&](uint64_t i, uint64_t x0, uint64_t x1, const C* x) { f.fn(f.ctx, i, x0, x1, x); });
    });
}
template <typename C>
uint64_t piece_band_rows(const MatrixBase& a, uint64_t out_bytes, access::Bands& held) {
    held = access::bands(values::Reader<C>(a).layout(), out_bytes, access::Floor::none);  // (into the result)
    return held.rows;
}
template <typename C>
core::Plan reading_plan(const MatrixBase& a, uint64_t h, uint64_t w, uint64_t own) {
    // (Under a hundredth of budget::kSmallBytes a thread the reader is not asked: it is made for the question.)
    const uint64_t block = h * w * sizeof(C) + own;
    return scratch_plan<char>(block < core::budget::kSmallBytes / 100 ? block : block + values::Reader<C>(a).scratch_bytes(h, w), core::Per::Thread);
}
template <typename C>
void read_diagonal(const MatrixBase& a, int64_t k, C* out) { diagonal_at<C>(a, k, out); }

}  // namespace pycauset
