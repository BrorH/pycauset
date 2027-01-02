// Indexing kernels (math/Gather.hpp): gathers and scatters of the elements a subscript selects.
//
// One templated kernel per family, instantiated per dtype through visit_dtype; each generic
// lambda only calls a function template (CLAUDE.md's MSVC rule: no lambda nested in a generic
// lambda uses its type aliases). Every engine object is touched before the loop (the dynamic
// casts, the new result, ensure_unique, the pins and the data pointers); a gather's loop, over raw
// pointers only, goes through the caller's LoopRunner (the bindings release the GIL around a
// large one; a scatter keeps it: Gather.hpp). Loops are scheduled by ParallelBlocks (on the
// calling thread below 2^17 elements).
#include "../compute/cpu/Popcount.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/DtypeRules.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <complex>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/IOAccelerator.hpp"  // runs_ahead
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/Access.hpp"  // access::kTile
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "Values.hpp"  // values::Reader (a closure's rows: RowSource)

namespace pycauset {

namespace {

template <typename F>
void invoke_loop(const void* ctx) {
    (*static_cast<const F*>(ctx))();
}

// f() through the caller's runner (the GIL released around a large loop), or as it is.
template <typename F>
void run_loop(LoopRunner run, uint64_t work, const F& f) {
    if (!run) {
        f();
        return;
    }
    run(work, &invoke_loop<F>, &f);
}

// +1 for an increasing run (is_run), -1 for a decreasing one (p[k] = p[0] - k: a flip), 0 otherwise.
int run_step(Positions p) {
    if (p.is_run()) return 1;
    if (p.step()) return p.step() == -1 && p.size() > 1 ? -1 : 0;
    for (size_t k = 1; k < p.size(); ++k)
        if (p[k] + k != p[0]) return 0;
    return p.size() > 1 ? -1 : 0;
}

// The least and the greatest position (0, 0 of none; no branch per element: the loop vectorizes).
std::pair<uint64_t, uint64_t> list_ends(Positions p) {
    uint64_t lo = p[0], hi = lo;
    for (const uint64_t x : p.list()) lo = std::min(lo, x), hi = std::max(hi, x);
    return {lo, hi};
}
PYCAUSET_SCALAR_INLINE std::pair<uint64_t, uint64_t> rising_pair(uint64_t a, uint64_t b) { return {std::min(a, b), std::max(a, b)}; }
PYCAUSET_SCALAR_INLINE std::pair<uint64_t, uint64_t> ends(const Positions& p) {  // (asked several times by every assignment)
    if (p.empty()) return {0, 0};
    return p.step() ? rising_pair(p[0], p[p.size() - 1]) : list_ends(p);
}

[[noreturn]] PYCAUSET_NOINLINE void out_of_range(const char* what) { throw std::out_of_range(std::string(what) + ": position out of range"); }
PYCAUSET_NOINLINE void check_list(const Positions& p, uint64_t dim, const char* what) {
    uint64_t top = 0;
    for (const uint64_t x : p.list()) top = std::max(top, x);  // (no list needs both ends here: a third of their time)
    if (top >= dim) out_of_range(what);
}
PYCAUSET_SCALAR_INLINE void check_positions(const Positions& p, uint64_t dim, const char* what) {
    if (p.empty()) return;
    if (!p.step()) return check_list(p, dim, what);
    if (ends(p).second >= dim) out_of_range(what);
}

// Strictly increasing positions (no two equal: pieces of them can be written in parallel).
bool increasing(Positions p) {
    if (p.step()) return p.step() > 0 || p.size() < 2;
    const auto x = p.list();
    bool up = true;
    for (size_t k = 1; k < x.size(); ++k) up &= x[k] > x[k - 1];
    return up;
}
// The same of pairs (r[k], c[k]), by row and then column. No branch per pair (with one, the time moved
// by a third with where the compiler placed the loop); a block at a time: pairs out of order end it early.
bool increasing(const uint64_t* r, const uint64_t* c, uint64_t n) {
    bool up = true;
    for (uint64_t k = 1, end; up && k < n; k = end) {
        end = std::min(n, k + 1024);
        for (uint64_t q = k; q < end; ++q) up &= (r[q] > r[q - 1]) | ((r[q] == r[q - 1]) & (c[q] > c[q - 1]));
    }
    return up;
}

// A wide type that holds every value of T exactly (the bits' int64 rows; half precision), and back.
template <typename T>
using wide_t = std::conditional_t<is_complex_storage_v<T>, std::complex<double>,
                                  std::conditional_t<std::is_integral_v<T>, int64_t, double>>;
template <typename T, typename W>
inline T narrow(const W& v) {
    if constexpr (rules::Rules<T>::is_bool) return v != W(0);
    else return static_cast<T>(v);  // (half precision: rounded once, by its converting constructor)
}

// The integer factor a vector of a dense matrix's stored values folds in (the vector readers take
// no integer factor), 1 when it keeps the factor as its view instead.
template <typename T>
int64_t folded_int_factor(const MatrixBase& a) {
    if constexpr (rules::Rules<T>::is_int) {
        const std::complex<double> f = a.get_scalar();
        if (f != std::complex<double>(1.0, 0.0) && scalar::is_exact_int_factor(f)) return static_cast<int64_t>(f.real());
    }
    return 1;
}

// ---------------------------------------------------------------- dense grids

// Rows [0, nr) of a transposed grid into dst (nc a row): (r, c) is base[cp[c] * bc + rp[r]], in
// 32 x 32 tiles (the writes down a tile's columns stay in cache). Not inlined: inlined into the
// band writer's loop it ran 2.3x slower (GCC 13 -O3; A.T[p] at n = 3,000: 10 ms -> 23 ms). At a
// cache line: the same instructions with the inner loop across two lines ran 1.5x slower.
template <typename T>
#if defined(__GNUC__)
__attribute__((aligned(64)))
#endif
PYCAUSET_NOINLINE void transposed_rows(const T* base, uint64_t bc, Positions rp, uint64_t nr, Positions cp, T* dst) {
    const uint64_t nc = cp.size();
    constexpr uint64_t kTile = 32;
    for (uint64_t r0 = 0; r0 < nr; r0 += kTile) {
        const uint64_t r1 = std::min(nr, r0 + kTile);
        uint64_t at[kTile];
        for (uint64_t r = r0; r < r1; ++r) at[r - r0] = rp[r];
        for (uint64_t c0 = 0; c0 < nc; c0 += kTile) {
            const uint64_t c1 = std::min(nc, c0 + kTile);
            for (uint64_t c = c0; c < c1; ++c) {
                const T* __restrict s = base + cp[c] * bc;
                T* __restrict d = dst + c;
                for (uint64_t r = r0; r < r1; ++r) d[r * nc] = s[at[r - r0]];
            }
        }
    }
}

// get(i, j) reads storage (row_offset + i, col_offset + j), swapped when transposed: base points
// at (row_offset, col_offset), `bc` storage columns a row.
template <typename T>
void grid_dense(const DenseMatrix<T>& a, Positions rows, Positions cols, LoopRunner run, DenseMatrix<T>& out) {
    const uint64_t nr = rows.size(), nc = cols.size();
    out.set_scalar(a.get_scalar());
    out.set_conjugated(a.is_conjugated());
    if (nr == 0 || nc == 0) return;
    const auto pin = a.shared_mapper();  // the storage stays alive while the loop runs
    const uint64_t bc = a.base_cols();
    const T* base = a.data(PYCAUSET_READ) + a.row_offset() * bc + a.col_offset();
    const Positions rp = rows;
    const Positions cp = cols;
    // The result's rows in bands through the shared band writer (io::write_rows): past the memory
    // each stripe one explicit write, not dirty mapped pages.
    if (!a.is_transposed()) {
        const bool contiguous = cols.is_run();
        // A contiguous row is one memcpy: its work is its 8-byte words (int8 A[idx] of 64 rows of
        // 2,048 went to the pool as 2^17 elements: 90 us, NumPy's single-threaded copy 22).
        const uint64_t work = contiguous ? (nc * sizeof(T) + 7) / 8 : nc;
        run_loop(run, nr * nc, [&] {
            io::write_rows<T>(out, work, [&](uint64_t i0, uint64_t i1, T* dst) {
                for (uint64_t r = i0; r < i1; ++r) {
                    const T* __restrict s = base + rp[r] * bc;
                    T* __restrict d = dst + (r - i0) * nc;
                    if (contiguous) std::memcpy(d, s + cp[0], nc * sizeof(T));
                    else
                        for (uint64_t c = 0; c < nc; ++c) d[c] = s[cp[c]];
                }
            });
        });
    } else {
        // (i, j) is base[j * bc + i]: storage row cols[c] read at rows[r]. A run of stored rows of
        // a file that does not stay in memory (A.T[p] of a file) is read by the stored-rows source
        // in 16 MB pieces, on the explicit route into the walk's buffer, else the next one asked for
        // and the used ones let go. Read through the mapping, the whole file stayed mapped after the
        // call and counted as used: the next 14 MB export in a 500 MB cgroup was refused (catalog 711).
        const MemoryMapper* mp = pin.get();
        const uint64_t pitch = bc * sizeof(T), first = a.row_offset() + cp[0];
        const bool walk = cols.is_run() && mp && !mp->is_pending() && pitch > 0;
        const access::Layout L = walk ? io::pitched_rows(a.data(PYCAUSET_READ), mp->get_data_size() / pitch, pitch, &a) : access::Layout{};
        const io::Path path = walk ? io::path_of(mp, L, io::Style::Stream, first, first + nc) : io::Path();
        const auto sorted = [&](auto before) {
            for (uint64_t r = 1; r < nr; ++r)
                if (before(rp[r], rp[r - 1])) return false;
            return true;
        };
        const bool ordered = rows.step() || sorted(std::less<>()) || sorted(std::greater<>());
        if (ordered && !path.by_pieces()) {
            // Rows in order (A.T[::2], A.T[::-3], a slice) of a source in memory: a band's rows in
            // 32 x 32 tiles (the writes down a tile's columns stay in cache; a band of 32 rows at
            // least, or a stored row's line was read a band of rows at a time).
            constexpr uint64_t kTile = 32;
            run_loop(run, nr * nc, [&] {
                io::write_rows<T>(out, nc, kTile, [&](uint64_t i0, uint64_t i1, T* dst) {
                    transposed_rows<T>(base, bc, rows.from(i0), i1 - i0, cols, dst);
                });
            });
            return;
        }
        // Rows out of order (A.T[p], p a permutation), or a source read by pieces. In selection
        // order a band read a value of every stored row's page a row, each value its own page walk
        // (A.T[p] at n = 40,000: 920 s on one thread); through the mapping in position order its
        // rows landed anywhere in the result, and the write-behind flushed them while the call
        // waited (PC: 85% of 33 s blocked in it, r2 17 s). So the result goes out in file order, in
        // tall bands through the band writer (at least 64 MB, as tall as the plan grants past it,
        // as access::bands), a band's rows taken by position inside it: 32 of them are
        // neighbouring stored columns, read as one run of each stored row. A result of one band
        // reads the source once, so a source read by pieces is (catalog 711); with more bands each
        // band reads the whole source, copied out of the file each time by the pieces (n = 28,000
        // under a 2 GB limit: 7.0-9.2 s in place, 11.8 s by pieces), so they read it in place.
        constexpr uint64_t kTile = 32;
        const uint64_t row = nc * sizeof(T);
        constexpr uint64_t kHeld = uint64_t{64} << 20;
        run_loop(run, nr * nc, [&] {
            io::Stored s(out, /*whole=*/true);
            access::Bands band{0, core::Plan()};
            uint64_t held = kHeld;
            if (s.layout().file && nr * row > kHeld) {
                band.claim = core::Plan::step("gather.transposed_bands", 0, kHeld, nr * row);
                if (band.claim.claimed()) held = band.claim.claimed();
            }
            band.rows = std::min(nr, std::max(kTile, held / row));
            s.hold(band);
            std::vector<uint64_t> o(band.rows);
            for (uint64_t i0 = 0; i0 < nr; i0 += band.rows) {
                const uint64_t i1 = std::min(nr, i0 + band.rows), m = i1 - i0;
                for (uint64_t k = 0; k < m; ++k) o[k] = k;
                std::sort(o.begin(), o.begin() + m, [p = rp.from(i0)](uint64_t x, uint64_t y) { return p[x] < p[y]; });
                const io::Span sp = s.write({i0, i1});
                T* const dst = reinterpret_cast<T*>(sp.p);
                // Output columns [c0, c1): stored row cols[c] at s0 + (cols[c] - cols[c0]) * bc (a
                // piece of a run) or at base + cols[c] * bc (s0 null).
                auto columns = [&](uint64_t c0, uint64_t c1, const T* s0) {
                    ParallelBlocks((m + kTile - 1) / kTile, kTile * (c1 - c0), [&, rp, cp](size_t b0, size_t b1) {
                        uint64_t at[kTile];
                        T* d[kTile];
                        for (size_t b = b0; b < b1; ++b) {
                            const uint64_t q0 = b * kTile, h = std::min(m, q0 + kTile) - q0;
                            for (uint64_t q = 0; q < h; ++q) at[q] = rp[i0 + o[q0 + q]], d[q] = dst + o[q0 + q] * nc;
                            for (uint64_t c = c0; c < c1; ++c) {
                                const T* __restrict src = s0 ? s0 + (cp[c] - cp[c0]) * bc : base + cp[c] * bc;
                                for (uint64_t q = 0; q < h; ++q) d[q][c] = src[at[q]];
                            }
                        }
                    });
                };
                if (path.by_pieces() && band.rows >= nr) {
                    io::StoredRows(L, io::pieces_by_bytes(L, first, first + nc, 1, uint64_t{16} << 20), path)
                        .for_each([&](const io::RowPiece& q) {
                            columns(q.r0 - first, q.r1 - first, reinterpret_cast<const T*>(q.data) + a.col_offset());
                        });
                } else {
                    columns(0, nc, nullptr);
                }
                s.done(sp);
            }
            s.finish();
        });
    }
}

// f(tag) with the dtype tag of a dense storage `a` (f then takes it as its DenseMatrix<T>:
// cls::expect); nothing for any other structure. The gathers' and scatters' one dense question.
template <class F>
void dense_typed(const MatrixBase& a, F&& f) {
    if (a.get_structure() == Structure::DENSE) visit_dtype(a.get_data_type(), f);
}

// A gather's result, a dense matrix of rows x cols or a vector of rows * cols values of a's dtype, and the call's plan
// (`mask`: what chooses them, read beside a; or null).
template <class M>
Made<M> gather_result(const MatrixBase& a, uint64_t rows, uint64_t cols, const MatrixBase* mask = nullptr) {
    const MatrixBase* const in[] = {&a, mask};
    const DataType dt = a.get_data_type();
    work::add(double(rows) * double(cols), work::Route::gather);  // (the values gathered: core/WorkCount.hpp)
    if constexpr (std::is_base_of_v<VectorBase, M>) return new_vector(rows * cols, dt, every_value(dt), in);
    else return new_matrix({rows, cols, dt}, every_value(dt), in);
}

// The one front of the gather entries (E4 site 31): the result, then kernel(tag, out) for a's element type, which writes
// every value of it.
template <class M, typename F>
std::unique_ptr<M> gathered(const MatrixBase& a, uint64_t rows, uint64_t cols, F&& kernel) {
    Made<M> made = gather_result<M>(a, rows, cols);
    visit_dtype(a.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        kernel(tag, cls::expect<std::conditional_t<std::is_same_v<M, VectorBase>, DenseVector<T>, DenseMatrix<T>>>(*made.out));
    });
    return std::move(made.out);
}

// ---------------------------------------------------------------- dense points (1-D results)

// a's view kept on `out`, the values gathered from it, or the integer factor returned for the caller to fold in
// (not 1: folded_int_factor).
template <typename T>
int64_t keep_view(const DenseMatrix<T>& a, DenseVector<T>& out) {
    const int64_t k = folded_int_factor<T>(a);
    if (k == 1) {
        out.set_scalar(a.get_scalar());
        out.set_conjugated(a.is_conjugated());
    }
    return k;
}

template <typename T>
void points_dense(const DenseMatrix<T>& a, Positions rows, Positions cols, uint64_t count, LoopRunner run,
                  DenseVector<T>& out) {
    const uint64_t rs = rows.size() == 1 ? 0 : 1, cs = cols.size() == 1 ? 0 : 1;
    const uint64_t* const rp = rows.pair_axis();
    const uint64_t* const cp = cols.pair_axis();
    const bool t = a.is_transposed();
    if constexpr (rules::Rules<T>::is_bool) {
        keep_view(a, out);
        if (count == 0) return;
        if (a.is_subview()) throw std::logic_error("gather_dense_points: a bit matrix window");
        const auto pin = a.shared_mapper();
        const uint64_t* sw = a.data(PYCAUSET_READ);
        const uint64_t ss = a.stride_bytes() / 8;
        uint64_t* ow = out.data(PYCAUSET_RAW);
        const uint64_t words = words_of(count);
        run_loop(run, count, [&] {
            // One fixed stored row read at varying positions (a vector, a row of a matrix, a
            // column of a transposed one): its word pointer once, a bit per position (with the
            // row and the transpose decided per bit, a vector's reversal of 10^7 took 46 ms).
            const bool one_row = t ? (cs == 0 && rs == 1) : (rs == 0 && cs == 1);
            if (one_row) {
                const uint64_t* row = sw + (t ? cp[0] : rp[0]) * ss;
                const uint64_t* const pos = t ? rp : cp;
                ParallelBlocks(words, 64, [&](size_t q0, size_t q1) {
                    for (size_t q = q0; q < q1; ++q) {
                        const uint64_t k0 = 64 * q, k1 = std::min(count, k0 + 64);
                        uint64_t v = 0;
                        for (uint64_t k = k0; k < k1; ++k) v |= static_cast<uint64_t>(bit_at(row, pos[k])) << (k - k0);
                        ow[q] = v;
                    }
                });
                return;
            }
            ParallelBlocks(words, 64, [&](size_t q0, size_t q1) {
                for (size_t q = q0; q < q1; ++q) {
                    const uint64_t k0 = 64 * q, k1 = std::min(count, k0 + 64);
                    uint64_t v = 0;
                    for (uint64_t k = k0; k < k1; ++k) {
                        const uint64_t i = rp[k * rs], j = cp[k * cs];
                        v |= static_cast<uint64_t>(t ? bit_at(sw + j * ss, i) : bit_at(sw + i * ss, j)) << (k - k0);
                    }
                    ow[q] = v;
                }
            });
        });
    } else {
        const int64_t k = keep_view(a, out);
        if (count == 0) return;
        const auto pin = a.shared_mapper();
        const uint64_t bc = a.base_cols();
        const T* base = a.data(PYCAUSET_READ) + a.row_offset() * bc + a.col_offset();
        // A row of a row-major source or a column of a transposed one: runs of its stored row.
        const T* run_from = (rs == 0 && cs == 1 && !t && cols.is_run())  ? base + rp[0] * bc + cp[0]
                            : (cs == 0 && rs == 1 && t && rows.is_run()) ? base + cp[0] * bc + rp[0]
                                                                         : nullptr;
        // Points of a file: each one's page asked for first, a chunk ahead of the reads (a
        // fault's read-around read 32 pages a point: catalog 551). As many points as pages:
        // the whole span once, where it stays in memory.
        const uint64_t span = (((t ? a.cols() : a.rows()) - 1) * bc + (t ? a.rows() : a.cols())) * sizeof(T);
        const PersistentObject* asked = !run_from && core::read_soon_whole(a, base, span, count) ? nullptr : &a;
        auto at = [&](size_t q) {
            const uint64_t i = rp[q * rs], j = cp[q * cs];
            return base + (t ? j * bc + i : i * bc + j);
        };
        // The values in bands through the shared band writer (io::write_rows).
        run_loop(run, count, [&] {
            io::write_rows<T>(out, 1, [&](uint64_t k0, uint64_t k1, T* dst) {
                T* __restrict d = dst;
                if (run_from) std::memcpy(d, run_from + k0, (k1 - k0) * sizeof(T));
                else
                    core::runs_ahead_at(asked, at, sizeof(T), k0, k1, [&](size_t c0, size_t c1) {
                        for (size_t q = c0; q < c1; ++q) d[q - k0] = *at(q);
                    });
                if (k != 1)
                    for (uint64_t q = 0; q < k1 - k0; ++q) d[q] = scalar::wrap_scale(d[q], k);
            });
        });
    }
}

template <typename T>
void line_dense(const DenseMatrix<T>& a, bool row_fixed, uint64_t fixed, int64_t start, int64_t step, uint64_t count,
                LoopRunner run, DenseVector<T>& out) {
    const int64_t k = keep_view(a, out);
    if (count == 0) return;
    const auto pin = a.shared_mapper();
    const int64_t bc = static_cast<int64_t>(a.base_cols());
    const T* base = a.data(PYCAUSET_READ) + a.row_offset() * a.base_cols() + a.col_offset();
    // Element q at base[first + q * delta]: the moving axis is the storage's column axis when
    // it is the logical column of a row-major source or the logical row of a transposed one.
    const bool t = a.is_transposed();
    const int64_t i0 = row_fixed ? static_cast<int64_t>(fixed) : start, j0 = row_fixed ? start : static_cast<int64_t>(fixed);
    const int64_t first = t ? j0 * bc + i0 : i0 * bc + j0;
    const int64_t delta = step * ((row_fixed != t) ? 1 : bc);
    run_loop(run, count, [&] {
        io::write_rows<T>(out, 1, [&](uint64_t q0, uint64_t q1, T* dst) {
            T* __restrict d = dst;
            if (delta == 1) {
                std::memcpy(d, base + first + static_cast<int64_t>(q0), (q1 - q0) * sizeof(T));
            } else {
                core::runs_ahead(&a, base + first, delta * static_cast<int64_t>(sizeof(T)), sizeof(T), q0, q1,
                                 [&](size_t k0, size_t k1) {
                                     for (size_t q = k0; q < k1; ++q) d[q - q0] = base[first + static_cast<int64_t>(q) * delta];
                                 });
            }
            if (k != 1)
                for (uint64_t q = 0; q < q1 - q0; ++q) d[q] = scalar::wrap_scale(d[q], k);
        });
    });
}

// The same for bits: storage row `fixed` at storage columns start + q * step, or storage column
// `fixed` of storage rows start + q * step, 64 bits into each output word. Bit lines went through
// a position list and the points kernel (v[::-1] of 10^7 bools: 46 ms, an 80 MB list).
void line_bits(const DenseMatrix<bool>& a, bool row_fixed, uint64_t fixed, int64_t start, int64_t step, uint64_t count,
               LoopRunner run, DenseVector<bool>& out) {
    if (a.is_subview()) throw std::logic_error("gather_dense_line: a bit matrix window");
    keep_view(a, out);
    if (count == 0) return;
    const auto pin = a.shared_mapper();
    const uint64_t* sw = a.data(PYCAUSET_READ);
    const uint64_t ss = a.stride_bytes() / 8;
    const bool along_row = row_fixed != a.is_transposed();  // the moving axis is a storage row's bits
    uint64_t* ow = out.data(PYCAUSET_RAW);
    const uint64_t words = words_of(count);
    // Across the stored rows of a file, each chunk's words asked for first (core::runs_ahead): a
    // fault reads 128 KB around it, so a column of a 2.8 GB bit file (18.75 KB rows) read all of it
    // (2.8 GB, a column; 32 of them 90 GB past a 2 GB cgroup).
    run_loop(run, count, [&] {
        ParallelBlocks(words, 64, [&](size_t q0, size_t q1) {
            if (along_row) {
                const uint64_t* row = sw + fixed * ss;
                if (step == 1) return row_window(row, ss, 0, static_cast<uint64_t>(start) + 64 * q0, std::min<uint64_t>(count, 64 * q1) - 64 * q0, ow + q0);
                for (size_t q = q0; q < q1; ++q) {
                    const uint64_t k0 = 64 * q, k1 = std::min(count, k0 + 64);
                    uint64_t v = 0;
                    for (uint64_t k = k0; k < k1; ++k)
                        v |= static_cast<uint64_t>(bit_at(row, static_cast<uint64_t>(start + static_cast<int64_t>(k) * step))) << (k - k0);
                    ow[q] = v;
                }
                return;
            }
            core::runs_ahead(&a, sw + (fixed >> 6) + static_cast<int64_t>(start) * static_cast<int64_t>(ss), step * static_cast<int64_t>(ss * 8), 8,
                             64 * q0, std::min<uint64_t>(count, 64 * q1), [&](size_t c0, size_t c1) {  // (chunks of whole words)
                for (uint64_t k = c0; k < c1; ++k)
                    if (bit_at(sw + static_cast<uint64_t>(start + static_cast<int64_t>(k) * step) * ss, fixed)) set_bit(ow, k);
            });
        });
    });
}

// ---------------------------------------------------------------- any class, by rows

// Selections read by pieces or tiles in any order (catalog 602): the output indices of `p` in order
// of position (stable), and the chunks of them read together (their starts, then the end): entries
// spanning less than `span` positions, a gap wider than `gap` ending one too.
std::vector<uint64_t> by_position(Positions p) {
    std::vector<uint64_t> o(p.size());
    for (uint64_t k = 0; k < o.size(); ++k) o[k] = k;
    if (const int s = run_step(p); s < 0) std::reverse(o.begin(), o.end());
    else if (s == 0) std::stable_sort(o.begin(), o.end(), [&](uint64_t x, uint64_t y) { return p[x] < p[y]; });
    return o;
}
std::vector<uint64_t> chunks(Positions p, const std::vector<uint64_t>& o, uint64_t span, uint64_t gap) {
    std::vector<uint64_t> at{0};
    for (uint64_t e = 1; e < o.size(); ++e)
        if (p[o[e]] - p[o[at.back()]] >= span || p[o[e]] - p[o[e - 1]] > gap) at.push_back(e);
    at.push_back(o.size());
    return at;
}

// The selection readers' one walk of the planner's pieces (rows_into, points_pieces): entries in
// order, entry q at row pos(q) (ascending), read in bands of rows spanning at most h rows (each
// stored page read about once a band: piece_band_rows), a band ending at a gap wider than `gap`
// rows too (~0: none); band(i0, i1, at) with row i's entries [at[i - i0], at[i - i0 + 1]).
template <typename Pos, typename Band>
void row_bands(uint64_t count, const Pos& pos, uint64_t h, uint64_t gap, const Band& band) {
    const auto first_from = [&](uint64_t q, uint64_t e, uint64_t i) {  // the first of [q, e) at a row from i
        while (q < e) {
            const uint64_t mid = q + (e - q) / 2;
            if (pos(mid) < i) q = mid + 1;
            else e = mid;
        }
        return q;
    };
    std::vector<uint64_t> at;
    for (uint64_t q0 = 0; q0 < count;) {
        const uint64_t i0 = pos(q0);
        uint64_t q1 = first_from(q0, count, i0 + h);
        if (gap != ~uint64_t{0})
            for (uint64_t q = q0 + 1; q < q1; ++q)
                if (pos(q) - pos(q - 1) > gap) {
                    q1 = q;
                    break;
                }
        const uint64_t i1 = pos(q1 - 1) + 1;
        at.resize(i1 - i0 + 1);
        // (A binary search a row: by its work, not the rows' count, which took 32 rows to the pool.)
        ParallelBlocks(i1 - i0, std::bit_width(q1 - q0), [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) at[r] = first_from(q0, q1, i0 + r);
        });
        at[i1 - i0] = q1;
        band(i0, i1, at);
        q0 = q1;
    }
}

// The blocks a gather reads its rows in (each_selected): about kBlockValues values, whatever the
// rows' length, so short rows are read many at a time and a long row a part at a time. Of rows up to
// kLongRow wide at least kBlockRows (a symmetric row's mirrored half is a strided read: a block of
// rows reads it a cache line at a time).
constexpr uint64_t kBlockValues = uint64_t{1} << 12;
constexpr uint64_t kBlockRows = 16;
constexpr uint64_t kLongRow = uint64_t{1} << 16;
// A part of a row read for picked columns: at most this many columns, none more than kPartGap from
// the pick before it. Picks fewer than one in kSparse columns are read by such parts alone.
constexpr uint64_t kPart = uint64_t{1} << 12;
constexpr uint64_t kPartGap = 64;
constexpr uint64_t kSparse = 128;

// Rows of `a` in R for the row routes below, a block of rows or a part of each (read_rows), with one
// exception: a closure C +- C^T read from its bits, whose lower half is C's stored columns. When the
// rows to be read cover a sixteenth of it (`selected` of a.rows()), C^T is written out once as dense
// bits (values::lower_bits: bit_words' 64 x 64 bit block transposes, a band of the stored rows at a
// time) and each row is its runs of C's and of C^T's bits and the diagonal's value (Reader::bit_run).
// Read by tiles of 16 rows, each tile read a word of every stored row of C: flatten, flip, a mask
// and nonzero of C + C.T read its bits 16 times and more through the read gate (catalog 780).
// `parts`: parts of a few values will be asked for (part()): the class is then found once, not for each.
template <typename R>
class RowSource {
public:
    RowSource(const MatrixBase& a, uint64_t selected, bool parts = false) : a_(a) {
        const bool covered = selected * 16 >= a.rows();
        if (!covered && !parts) return;
        reader_ = std::make_unique<values::Reader<R>>(a);
        if (covered) lower_ = values::lower_bits(*reader_);  // (null but for a closure read from its bits)
        if (!lower_ && !parts) reader_.reset();
    }
    // Rows [i0, i1) x columns [j0, j1) into dst (row-major, j1 - j0 wide).
    void rows(uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, R* dst) const {
        if (!lower_) return read_rows(a_, i0, i1, j0, j1, dst);
        R d{};
        const bool dc = reader_->diagonal_constant(d);
        for (uint64_t i = i0; i < i1; ++i) {
            R* const o = dst + (i - i0) * (j1 - j0);
            for (uint64_t j = j0; j < j1;) {
                typename values::Reader<R>::BitRun run;
                if (reader_->bit_run(i, j, run)) {
                    const uint64_t e = std::min(run.end, j1);
                    select_words(run.words, run.bit0, e - j, run.v0, run.v1, o + (j - j0));
                    j = e;
                } else if (dc && j == i) {
                    o[j++ - j0] = d;
                } else {
                    throw std::logic_error("RowSource: a closure cell outside its bit runs");
                }
            }
        }
    }
    // Row i's columns [j0, j1), in buf or (a few values) where they lie in storage.
    const R* part(uint64_t i, uint64_t j0, uint64_t j1, R* buf) const {
        if (reader_ && !lower_ && j1 - j0 <= kPartGap) return reader_->segment(i, j0, j1, buf);
        rows(i, i + 1, j0, j1, buf);
        return buf;
    }

private:
    const MatrixBase& a_;
    std::unique_ptr<values::Reader<R>> reader_;
    std::unique_ptr<MatrixBase> lower_;  // C^T's bits, alive while reader_ reads them
};

// Row i's columns cols[c0 .. c1), read in parts (kPart): f(c, e, x, lo) for each, the value at
// cols[k], c <= k < e, being x[cols[k] - lo]. buf: kPart values, or the row's.
template <typename R, typename F>
void row_parts(const RowSource<R>& src, uint64_t i, Positions cols, uint64_t c0, uint64_t c1, R* buf, const F& f) {
    for (uint64_t c = c0, e; c < c1; c = e) {
        uint64_t lo = cols[c], hi = lo, last = lo;
        for (e = c + 1; e < c1; ++e) {
            const uint64_t x = cols[e], l = std::min(lo, x), h = std::max(hi, x);
            if (h - l >= kPart || (x > last ? x - last : last - x) > kPartGap) break;
            lo = l, hi = h, last = x;
        }
        f(c, e, src.part(i, lo, hi + 1, buf), lo);
    }
}

// The columns a gather selects of each row: a run or not, and the columns [lo, lo + span) holding
// them. by_parts: too far apart, or too few among them, for that whole span to be read (row_parts).
struct Columns {
    explicit Columns(Positions cols) : p(cols), run(cols.is_run()) {
        const auto [a, b] = ends(cols);
        lo = a, span = b - a + 1;
        by_parts = span > kLongRow || (!run && span / kSparse > cols.size());
        most = !by_parts ? span : run ? 4 * kPart : kPart;
    }
    // The work of one selected value, in values read.
    uint64_t work() const { return run ? 1 : by_parts ? kPartGap : std::max<uint64_t>(1, span / p.size()); }
    Positions p;
    bool run, by_parts;
    uint64_t lo, span;
    uint64_t most;  // the most columns of a row read at once: what the loop reads by and its plan counts
};

// The end of the run of consecutive selected rows from r on, at most r1.
uint64_t run_end(Positions rows, uint64_t r, uint64_t r1) {
    if (rows.step() == 1) return r1;
    uint64_t e = r + 1;
    while (e < r1 && rows[e] == rows[r] + (e - r)) ++e;
    return e;
}

// Selected rows [r0, r1) x columns [c0, c1), on this thread: f(r, c, e, x, lo) for a part of each, as
// row_parts'. Consecutive rows are read a block at a time.
template <typename R, typename F>
void each_selected(const RowSource<R>& src, Positions rows, const Columns& cols, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1, const F& f) {
    if (cols.by_parts) {
        const core::PoolScratch<R> buf(kPart);
        for (uint64_t r = r0; r < r1; ++r)
            row_parts(src, rows[r], cols.p, c0, c1, buf.get(), [&](uint64_t c, uint64_t e, const R* x, uint64_t lo) { f(r, c, e, x, lo); });
        return;
    }
    const uint64_t lo = cols.run ? cols.lo + c0 : cols.lo, w = cols.run ? c1 - c0 : cols.span;
    const uint64_t h = std::min(r1 - r0, std::max(kBlockRows, kBlockValues / w));
    const core::PoolScratch<R> buf(h * w);
    for (uint64_t r = r0, e; r < r1; r = e) {
        e = run_end(rows, r, std::min(r1, r + h));
        src.rows(rows[r], rows[r] + (e - r), lo, lo + w, buf.get());
        for (uint64_t q = r; q < e; ++q) f(q, c0, c1, buf.get() + (q - r) * w, lo);
    }
}

// What each_selected or selected_block holds on every thread of a loop over the selected rows, granted while the
// plan lives: both read by cols.most, so a row cut among many threads is not read by a thread's whole share of it.
template <typename R>
core::Plan selected_plan(const MatrixBase& a, Positions rows, const Columns& cols) {
    return reading_plan<R>(a, cols.by_parts ? 1 : std::min(rows.size(), std::max(kBlockRows, kBlockValues / cols.most)), cols.most);
}

// Whether rows_into reads in the access planner's pieces (see there).
template <typename R>
bool rows_by_pieces(const MatrixBase& a, Positions rows, Positions cols) {
    return reads_by_tiles<R>(a) && (run_step(rows) == 0 || run_step(cols) != 0 || a.is_file_backed());
}

// n values of a read row into the output row: a run of columns side by side, or value q (column c[q])
// to output column k[q]. Functions of their own, not loops inside a walk's lambda: there the picked
// loop served runs too, and its speed moved with the code compiled around it (S.flatten()).
template <typename T, typename R>
void place_run(T* __restrict d, const R* __restrict v, uint64_t n) {
    for (uint64_t q = 0; q < n; ++q) d[q] = narrow<T>(v[q]);
}
template <typename T, typename R>
void place_picked(T* __restrict d, const uint64_t* __restrict k, const R* __restrict v, const uint64_t* __restrict c, uint64_t n, uint64_t x0) {
    for (uint64_t q = 0; q < n; ++q) d[k[q]] = narrow<T>(v[c[q] - x0]);
}

// Selected rows [r0, r1) x columns [c0, c1) of rows_into's row route into dst (c1 - c0 values a row),
// on this thread. A run of columns in its own type is read into its place, no buffer between, or
// (`buffered`) a block at a time into one, each row then one copy.
template <typename T, typename R>
void selected_block(const RowSource<R>& src, Positions rows, const Columns& cols, bool buffered, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1, T* dst) {
    const uint64_t w = c1 - c0;
    if constexpr (std::is_same_v<R, T>) {
        if (buffered)
            return each_selected(src, rows, cols, r0, r1, c0, c1, [&](uint64_t r, uint64_t, uint64_t, const R* x, uint64_t) {
                std::memcpy(dst + (r - r0) * w, x, w * sizeof(T));
            });
        if (cols.run) {
            const uint64_t j0 = cols.lo + c0, j1 = cols.lo + c1;
            for (uint64_t r = r0, e; r < r1; r = e) {
                e = cols.by_parts ? r + 1 : run_end(rows, r, r1);
                for (uint64_t j = j0; j < j1; j += cols.most)  // (a long row: a part at a time, however few of it a thread has)
                    src.rows(rows[r], rows[r] + (e - r), j, std::min(j1, j + cols.most), dst + (r - r0) * w + (j - j0));
            }
            return;
        }
    }
    each_selected(src, rows, cols, r0, r1, c0, c1, [&, cp = cols.p](uint64_t r, uint64_t c, uint64_t e, const R* x, uint64_t lo) {
        T* const __restrict d = dst + (r - r0) * w + (c - c0);
        if (cols.run) return place_run(d, x + (cols.lo + c - lo), e - c);
        for (uint64_t k = c; k < e; ++k) d[k - c] = narrow<T>(x[cp[k] - lo]);
    });
}

// points_pieces' write side: a chunk's points [q0, q1) arrive in the reader's order, so they go
// into scratch first (point q at q - q0), then to the result through the shared writer, point q
// at place(q): a run of consecutive places as one piece of at most 4 MiB (any order is correct and
// bounded: the writer's bound, W2; points in no order of the result are scattered pieces).
template <typename T, typename Place>
void put_points(io::Rows<T>& out, const T* scratch, uint64_t q0, uint64_t q1, const Place& place) {
    const uint64_t most = (uint64_t{4} << 20) / sizeof(T);
    ParallelBlocks(q1 - q0, 1, [&](size_t b0, size_t b1) {
        for (uint64_t q = q0 + b0, e; q < q0 + b1; q = e) {
            const uint64_t at = place(q);
            for (e = q + 1; e < q0 + b1 && e - q < most && place(e) == at + (e - q);) ++e;
            T* const p = out.flat(at, e - q);
            std::memcpy(p, scratch + (q - q0), (e - q) * sizeof(T));
            out.put_flat(p, at, e - q);
        }
    });
}

// The pieces walk of rows_by_pieces' selections (pieces_into, bits_by_pieces). A class whose
// whole rows read its storage's columns (the symmetric family, a transposed dense matrix) is read
// in the access planner's pieces (read_pieces), not rows a value of every stored row at a time.
// Selected rows and columns, in any order, are taken sorted (rows in `ro`, by_position): rows in
// bands spanning at most `h` rows (piece_band_rows: each stored page read about once a band),
// columns in spans. A band also ends at a gap wider than a page of `elem`-byte values in a file
// (rows sharing the pages of a stored column strip: one strip read for them all) or a cache line
// of them in memory (a sparse selection reads no more than its rows alone), a span at a gap wider
// than a tile. band(i0, i1, at) before a band's pieces (its rows' entries at[i - i0] ..
// at[i - i0 + 1] of ro), piece(r, c, e, k, x0, v) for each piece row r = i - i0 with selected
// columns: positions [c, e) (ascending) at output columns k[0 ..], (i, *c) at v[*c - x0], from
// any thread; done(i0, i1, at) after them. Catalog 601: flip(S) of a 4.2 GB symmetric float32 file
// past the memory read 481 GB in 600 s and had not finished; catalog 602: a random row order of
// it, every row alone, the same. 512-square tiles read the storage 3-8 times through the read
// gate (runs of 512 values: their pages read again by the next band's tiles).
template <typename R, typename Band, typename Piece, typename Done>
void walk_pieces(const MatrixBase& a, Positions rows, Positions cols, const std::vector<uint64_t>& ro, uint64_t h,
                 uint64_t elem, const Band& band, const Piece& piece, const Done& done) {
    const uint64_t gap = std::max<uint64_t>(1, (a.is_file_backed() ? 4096 : 64) / elem);
    const std::vector<uint64_t> co = by_position(cols);
    const std::vector<uint64_t> cc = chunks(cols, co, ~uint64_t{0}, access::kTile);
    std::vector<uint64_t> cpos(co.size());  // the selected columns' positions, ascending
    for (uint64_t c = 0; c < co.size(); ++c) cpos[c] = cols[co[c]];
    row_bands(ro.size(), [&](uint64_t q) { return rows[ro[q]]; }, h, gap, [&](uint64_t i0, uint64_t i1, const std::vector<uint64_t>& at) {
        band(i0, i1, at);
        for (uint64_t y = 0; y + 1 < cc.size(); ++y) {
            const uint64_t* const cb = cpos.data() + cc[y];
            const uint64_t* const ce = cpos.data() + cc[y + 1];
            for_each_piece_row<R>(a, i0, i1, *cb, ce[-1] + 1, [&](uint64_t i, uint64_t x0, uint64_t x1, const R* v) {
                if (at[i - i0 + 1] == at[i - i0]) return;
                const uint64_t* const c = std::lower_bound(cb, ce, x0);
                piece(i - i0, c, std::lower_bound(c, ce, x1), co.data() + (c - cpos.data()), x0, v);
            });
        }
        done(i0, i1, at);
    });
}

// rows_into's pieces route (rows_by_pieces): the selected values into `result` (rows.size() x
// cols.size() values, row-major: a matrix, a vector or a reshape), read in any order (walk_pieces).
// Consecutive rows with columns in another order are read by rows in memory (each_selected) (the
// class's own row tiles: 3x faster there), by pieces from a file (S[:, p] of that file past the
// memory: over 600 s -> 74 s).
template <typename T, typename Out>
void pieces_into(const MatrixBase& a, Positions rows, Positions cols, Out& result) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    const uint64_t nc = cols.size();
    const bool run = cols.is_run();
    debug_trace::set_last("gather_rows.pieces");
    const std::vector<uint64_t> ro = by_position(rows);
    // A band's selected rows are written in place, in the writer's bytes (in RAM and through the
    // mapping the result's own, past the memory its stripes: the band's claim widens its bound),
    // a row selected again copied from the first: a band's rows in scratch beside the writer's
    // took the source's cache (S[p] of a 1.6 GB symmetric file under a 2 GB cgroup read 4.3 GB,
    // not 2.3; PR 597). Rows in another order are scattered pieces (core::choose_write_route).
    io::Stored s(result, /*whole=*/true, /*scattered=*/!std::is_sorted(ro.begin(), ro.end()));
    io::Rows<T> out = s.rows<T>();
    access::Bands band{};
    const uint64_t h = piece_band_rows<R>(a, sizeof(T), band);
    s.hold(band);
    std::vector<T*> dst;
    walk_pieces<R>(a, rows, cols, ro, h, sizeof(R), [&](uint64_t i0, uint64_t i1, const std::vector<uint64_t>& at) {
        dst.assign(i1 - i0, nullptr);
        // (A band's rows by their work, nc values each, not their count: ParallelFor took any 32
        // rows to the pool, so S[p] of a 64 x 64 symmetric matrix went 35 us to 117.)
        ParallelBlocks(i1 - i0, nc, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r)
                if (at[r + 1] > at[r]) dst[r] = out.flat(ro[at[r]] * nc, nc);
        });
    }, [&](uint64_t r, const uint64_t* c, const uint64_t* e, const uint64_t* k, uint64_t x0, const R* v) {
        if (c == e) return;
        if (run) place_run(dst[r] + *k, v + (*c - x0), e - c);
        else place_picked(dst[r], k, v, c, e - c, x0);
    }, [&](uint64_t, uint64_t, const std::vector<uint64_t>& at) {
        ParallelBlocks(dst.size(), nc, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                if (!dst[r]) continue;
                for (uint64_t q = at[r] + 1; q < at[r + 1]; ++q) {
                    T* const p = out.flat(ro[q] * nc, nc);
                    std::memcpy(p, dst[r], nc * sizeof(T));
                    out.put_flat(p, ro[q] * nc, nc);
                }
                out.put_flat(dst[r], ro[at[r]] * nc, nc);
            }
        });
    });
    s.finish();
}

// Selected rows of `a` read by the row reader (view folded in) in T, or in double /
// complex128 for half precision (no compute type holds it; rounded once), their selected columns
// into a new dense result of rows.size() x cols.size() values in C order, `width` values
// a stored row (a matrix of that shape, a vector: 1, a reshape: its columns): selected rows read
// in order go through the shared band writer (io::write_rows: past the memory each stripe one
// explicit write), a band's values [f0, f1) read by their place in the selection: whole rows a
// block at a time, a part of a row at either end as a part (a long vector's flatten took 16 whole
// rows of scratch a thread and read the row again for every band: catalog 875); the planner's
// pieces put theirs in any order, through the same writer (pieces_into).
template <typename T, typename Out>
void rows_into(const MatrixBase& a, Positions rows, Positions cols, Out& out, uint64_t width) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    if (rows_by_pieces<R>(a, rows, cols)) return pieces_into<T>(a, rows, cols, out);
    const uint64_t nc = cols.size();
    const Columns sel(cols);
    const RowSource<R> src(a, rows.size(), sel.by_parts);
    // A result the processor's cache does not hold: its rows are read into a buffer it holds and written
    // with one copy each, not in the parts a class reads them in (a triangle's zeros and its values).
    const bool buffered = sel.run && !sel.by_parts && rows.size() * nc * sizeof(T) > last_cache_bytes();
    const core::Plan held = selected_plan<R>(a, rows, sel);
    io::write_rows<T>(out, width * sel.work(), [&](uint64_t i0, uint64_t i1, T* dst) {
        const uint64_t f0 = i0 * width, f1 = i1 * width;
        for (uint64_t f = f0; f < f1;) {
            const uint64_t r = f / nc, c = f % nc, c1 = std::min(nc, c + (f1 - f));
            const uint64_t r1 = c1 - c == nc ? f1 / nc : r + 1;
            selected_block<T>(src, rows, sel, buffered, r, r1, c, c1, dst + (f - f0));
            f += (r1 - r) * (c1 - c);
        }
    });
}

// ---------------------------------------------------------------- bit results

// Where a bit gather's output (r, c) of a selection nc wide lies: bit c of word row r (`stride`
// words a row: a matrix), flat position f = r * nc + c (stride 0: a vector), or with `flat_cols`
// flat position f of a matrix that many columns wide, `flat_stride` words a row (a reshape).
// put(r, c, v, n): bits [0, n) of v (n <= 64) at (r, c) .. (r, c + n) of zeroed words, OR-ed in
// atomically (the pieces of one word, a flat result's neighbouring rows, are written from any
// thread). row(r): a matrix's row r as its own words (the aligned copies), null otherwise.
struct BitSink {
    uint64_t* words;
    uint64_t stride, nc, flat_cols = 0, flat_stride = 0;
    uint64_t* row(uint64_t r) const { return stride ? words + r * stride : nullptr; }
    void put(uint64_t r, uint64_t c, uint64_t v, uint64_t n) const {
        if (stride) return or_at(r * stride * 64 + c, v, n);
        uint64_t f = r * nc + c;
        if (!flat_cols) return or_at(f, v, n);
        while (n) {  // (a reshape's row ending inside: each part at its row)
            const uint64_t k = std::min(n, flat_cols - f % flat_cols);
            or_at(f / flat_cols * flat_stride * 64 + f % flat_cols, v, k);
            v = k < 64 ? v >> k : 0, f += k, n -= k;
        }
    }
    void or_at(uint64_t b, uint64_t v, uint64_t n) const {
        v &= low_bits(n);
        if (!v) return;
        const uint64_t s = b & 63;
        std::atomic_ref<uint64_t>(words[b >> 6]).fetch_or(v << s, std::memory_order_relaxed);
        if (s && s + n > 64) std::atomic_ref<uint64_t>(words[(b >> 6) + 1]).fetch_or(v >> (64 - s), std::memory_order_relaxed);
    }
};

// Output row r's bits at output columns k[0 ..] from the values v[c - x0] of positions [c, e)
// (`!= 0`): runs of consecutive output columns put 64 at a time.
template <typename R>
void gather_row_bits(const BitSink& out, uint64_t r, const uint64_t* c, const uint64_t* e, const uint64_t* k, uint64_t x0, const R* v) {
    uint64_t word = 0, at = 0, n = 0;
    for (; c < e; ++c, ++k) {
        if (n && (*k != at + n || n == 64)) out.put(r, at, word, n), word = 0, n = 0;
        if (!n) at = *k;
        word |= static_cast<uint64_t>(v[*c - x0] != R(0)) << n++;
    }
    if (n) out.put(r, at, word, n);
}

// The rows of a band of a bool `a` gathered as bits (points_pieces): the planner's bands of its
// tiles (piece_band_rows), or of its bit storage, a bit row's bytes as its columns (a band's run
// of each stored bit row 32 KB: access::bands).
uint64_t bit_band_rows(const MatrixBase& a, access::Bands& held) {
    if (reads_by_tiles<int64_t>(a)) return piece_band_rows<int64_t>(a, 1, held);
    // (elem 0: bits; a bit row's bytes as its columns)
    held = access::bands(access::strided_layout(a, 0, (a.cols() + 7) / 8, 0, nullptr, false), 1);
    return held.rows;
}

// The selected rows x cols of a bool `a` as bits (`!= 0` of its view's values) into `out`: the
// planner's pieces where rows_by_pieces (walk_pieces; the tiled bool class stores a byte an
// element; a row selected again is put again), else each selected row read by the row reader
// (int64), in order.
void rows_into_bits(const MatrixBase& a, Positions rows, Positions cols, const BitSink& out) {
    if (rows_by_pieces<int64_t>(a, rows, cols)) {
        debug_trace::set_last("bit_words.pieces");
        const std::vector<uint64_t> ro = by_position(rows);
        access::Bands band{};
        const uint64_t h = piece_band_rows<int64_t>(a, 1, band);
        const std::vector<uint64_t>* at = nullptr;
        walk_pieces<int64_t>(a, rows, cols, ro, h, /*elem=*/1, [&](uint64_t, uint64_t, const std::vector<uint64_t>& x) { at = &x; },
            [&](uint64_t r, const uint64_t* c, const uint64_t* e, const uint64_t* k, uint64_t x0, const int64_t* v) {
                for (uint64_t q = (*at)[r]; q < (*at)[r + 1]; ++q) gather_row_bits(out, ro[q], c, e, k, x0, v);
            }, [](uint64_t, uint64_t, const std::vector<uint64_t>&) {});
        return;
    }
    const Columns sel(cols);
    const RowSource<int64_t> src(a, rows.size(), sel.by_parts);
    const core::Plan held = selected_plan<int64_t>(a, rows, sel);
    ParallelBlocks(rows.size(), cols.size() * sel.work(), [&](size_t r0, size_t r1) {
        each_selected(src, rows, sel, r0, r1, 0, cols.size(), [&, cp = cols](uint64_t r, uint64_t c, uint64_t e, const int64_t* x, uint64_t lo) {
            for (uint64_t k = c; k < e; k += 64) {
                const uint64_t m = std::min<uint64_t>(64, e - k);
                uint64_t w = 0;
                for (uint64_t j = 0; j < m; ++j) w |= static_cast<uint64_t>(x[cp[k + j] - lo] != 0) << j;
                out.put(r, k, w, m);
            }
        });
    });
}

// ---------------------------------------------------------------- bool values as words

// Bit storage a stored row at a time: its words, the column its bit 0 holds, its word count.
struct DenseBitRows {
    const uint64_t* w;
    uint64_t stride, nw;
    bool file;
    const uint64_t* row(uint64_t r) const { return w + r * stride; }
    uint64_t first(uint64_t) const { return 0; }
    uint64_t words(uint64_t) const { return nw; }
};
// A bit triangle's stored rows (its Layout: packed rows of bits, `elem` 0).
access::Layout bit_rows_of(const TriangularMatrix<bool>& t) {
    return access::packed_layout(t, 0, t.data(PYCAUSET_READ), t.require_mapper()->get_data_size(), false);
}
struct TriangleBitRows {
    access::Layout L;
    bool file = L.file;
    const uint64_t* row(uint64_t r) const { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); }
    uint64_t first(uint64_t r) const { return L.first(r); }
    uint64_t words(uint64_t r) const {
        const access::Layout::Row x = L.stored_row(r);
        return x.first < x.last ? words_of(x.last - x.first) : 0;
    }
};

// The 64 bits of v in reverse order (bit r to bit 63 - r).
inline uint64_t reversed_bits(uint64_t v) {
    v = ((v >> 1) & 0x5555555555555555ULL) | ((v & 0x5555555555555555ULL) << 1);
    v = ((v >> 2) & 0x3333333333333333ULL) | ((v & 0x3333333333333333ULL) << 2);
    v = ((v >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((v & 0x0F0F0F0F0F0F0F0FULL) << 4);
    v = ((v >> 8) & 0x00FF00FF00FF00FFULL) | ((v & 0x00FF00FF00FF00FFULL) << 8);
    v = ((v >> 16) & 0x0000FFFF0000FFFFULL) | ((v & 0x0000FFFF0000FFFFULL) << 16);
    return (v >> 32) | (v << 32);
}

// Rows `rows` x columns `cols` of bit storage (`transposed`: its stored rows are the columns)
// into `out`. Not transposed, for an increasing run of columns (false otherwise): row by row, each
// stored row's words shifted into place (row_window). Transposed, for runs of rows and of columns,
// either way (a flip; false otherwise): 64 x 64 bit blocks of the stored rows transposed in
// registers, 64 stored rows per task, the blocks before the stored rows' first columns (a
// triangle's empty half) skipped, a block's rows put in reverse for decreasing rows and its words
// bit-reversed for decreasing columns. (Through int64 rows: ~C at n = 4000 took 0.05 s, C.T ~30
// ms; element by element a closure's lower half was most of X < Y of two closures; C.T's flatten,
// flip and mask read its pages 16 times and more through the read gate, a stored column a row.)
template <typename Src>
bool stored_bit_words(const Src& src, bool transposed, Positions rows, Positions cols, const BitSink& out, uint64_t band) {
    const uint64_t nr = rows.size(), width = cols.size(), nw = words_of(width);
    const int rs = run_step(rows), cs = width == 1 ? 1 : run_step(cols);
    if (!transposed) {
        if (cs != 1) return false;
        debug_trace::set_last("bit_words.rows");
        // A word shifted into place counts 8 steps of ParallelBlocks' rule (2^14 words inline): a
        // row a task handed every copy of 32 rows or more to the pool (C[idx] of a 200 causal
        // matrix 62 us, NumPy 3), blocks of 8K words left 2,500-4,096 row copies on one thread.
        const uint64_t c0 = cols[0];
        ParallelBlocks(nr, 8 * nw, [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) {
                const uint64_t r = rows[k];
                if (uint64_t* w = out.row(k)) {
                    row_window(src.row(r), src.words(r), src.first(r), c0, width, w);
                    continue;
                }
                for (uint64_t q = 0; q < nw; ++q)
                    out.put(k, 64 * q, bits_from(src.row(r), src.words(r), src.first(r), c0 + 64 * q), std::min<uint64_t>(64, width - 64 * q));
            }
        });
        return true;
    }
    if (cs == 0 || (rs == 0 && nr != 1)) return false;
    debug_trace::set_last("bit_words.transposed");
    const uint64_t r0 = rs < 0 ? rows[nr - 1] : rows[0], c0 = cs < 0 ? cols[width - 1] : cols[0];
    const bool aligned = rs >= 0 && cs > 0 && out.row(0);  // (the block's words straight into place)
    // Groups of 64-row blocks of the stored rows (output columns), about 256 KB of them, each
    // read across all its output rows before the next: a block of output rows at a time over all
    // the stored rows read 8 bytes of every stored row per block, so each stored page was read by
    // every block over it in turn (C.T's bit words of a bool n = 4096 matrix read 16 times its
    // pages through the read gate, on 1 thread too). A group's words of an output row are side by side.
    // (A group at least 8 blocks: a task's words of an output row fill whole cache lines, which
    // tasks writing 2 words each shared: 1.5x slower at n = 4096.)
    const uint64_t row_bytes = std::max<uint64_t>(8, src.words(c0) * 8);
    const uint64_t group = std::clamp<uint64_t>((uint64_t{256} << 10) / (64 * row_bytes), 8, 64);
    // Output rows in bands of `band` (bit_band_rows: a page of each stored row a band, the band's
    // result held): a group's words of every output row at once were the result's pages written
    // again by each group past the memory (C.T.flatten() of a 2.8 GB file under a 2 GB cgroup read
    // 25 GB and more in 8 minutes).
    // A file's runs of a group's stored rows over the band are asked for first: a fault reads
    // around it (128 KB), which read every band's whole rows (that run: 45 passes).
    // More than one band (past the memory): a band's words built in scratch, then copied into the
    // result row after row, its pages written once in order (put into in place, by 64 x 64 blocks
    // over the band's every row, they were paged out mid-band and read back: C.T.flatten() of a
    // 2.8 GB file under a 2 GB cgroup wrote 3.8-5.9 GB and read 4.4-7.2, 28-60 s).
    const uint64_t nkb = words_of(nr), hb = std::max<uint64_t>(1, words_of(band));
    const bool staged = nkb > hb;
    const core::Plan held = scratch_plan<uint64_t>(staged ? std::min(nr, 64 * hb) * nw : 0);
    core::PoolScratch<uint64_t> stage(staged ? std::min(nr, 64 * hb) * nw : 0);
    for (uint64_t k0 = 0; k0 < nkb; k0 += hb) {
        const uint64_t x0 = 64 * k0, x1 = std::min(nr, 64 * (k0 + hb));
        if (staged) std::memset(stage.get(), 0, (x1 - x0) * nw * 8);
        const BitSink to = staged ? BitSink{stage.get(), nw, width} : out;
        // (output row x of the band: its own row in the stage, flipped by rs < 0 in the result)
        const auto at = [&](uint64_t x) { return staged ? x - x0 : rs < 0 ? nr - 1 - x : x; };
        ParallelBlocks((nw + group - 1) / group, group * 64 * std::min(hb, nkb - k0), [&](size_t b0, size_t b1) {
            uint64_t blk[64];
            for (uint64_t g = b0; g < b1; ++g) {
                const uint64_t g0 = g * group, g1 = std::min<uint64_t>(nw, g0 + group);
                if (src.file) {
                    const uint64_t lo = r0 + 64 * k0, hi = r0 + std::min(nr, 64 * (k0 + hb));  // (the band's stored columns)
                    const uint64_t s1 = c0 + std::min(width, 64 * g1);
                    core::PoolScratch<const char*> starts(s1 - (c0 + 64 * g0));
                    core::PoolScratch<size_t> sizes(s1 - (c0 + 64 * g0));
                    size_t count = 0;
                    for (uint64_t s = c0 + 64 * g0; s < s1; ++s) {
                        const uint64_t f = src.first(s), w0 = (std::max(lo, f) - f) / 64, w1 = std::min(src.words(s), words_of(hi - std::min(hi, f)));
                        if (hi > f && w0 < w1) starts.get()[count] = reinterpret_cast<const char*>(src.row(s) + w0), sizes.get()[count++] = (w1 - w0) * 8;
                    }
                    core::read_soon_runs(starts.get(), sizes.get(), count);
                }
                for (uint64_t kb = k0; kb < std::min(nkb, k0 + hb); ++kb) {
                    const uint64_t col = r0 + 64 * kb;  // the stored column of row 64 kb of the runs
                    for (uint64_t q = g0; q < g1; ++q) {
                        const uint64_t s0 = c0 + 64 * q;  // the stored row of column 64 q of the runs
                        if (src.first(s0) >= col + 64) continue;  // (before the stored rows' first columns: zero)
                        const uint64_t m = std::min<uint64_t>(64, width - 64 * q);
                        // blk[r] bit c: stored (s0 + r, col + c), logical (r0 + 64 kb + c, c0 + 64 q + r).
                        for (uint64_t r = 0; r < 64; ++r)
                            blk[r] = r < m ? bits_from(src.row(s0 + r), src.words(s0 + r), src.first(s0 + r), col) : 0;
                        transpose_bits64(blk);
                        for (uint64_t c = 0; c < 64 && 64 * kb + c < nr; ++c) {
                            const uint64_t x = 64 * kb + c;
                            if (aligned || (staged && cs > 0)) to.row(at(x))[q] = blk[c];
                            else if (cs > 0) to.put(at(x), 64 * q, blk[c], m);
                            else to.put(at(x), width - 64 * q - m, reversed_bits(blk[c]) >> (64 - m), m);
                        }
                    }
                }
            }
        });
        if (staged)
            ParallelBlocks(x1 - x0, 8 * nw, [&](size_t l0, size_t l1) {
                for (uint64_t l = l0; l < l1; ++l) {
                    const uint64_t r = rs < 0 ? nr - 1 - (x0 + l) : x0 + l;
                    const uint64_t* w = stage.get() + l * nw;
                    if (uint64_t* d = out.row(r)) {
                        std::memcpy(d, w, nw * 8);
                        continue;
                    }
                    for (uint64_t q = 0; q < nw; ++q) out.put(r, 64 * q, w[q], std::min<uint64_t>(64, width - 64 * q));
                }
            });
    }
    return true;
}

// A bool symmetric matrix (a byte an element, its upper triangle stored), whole into a matrix:
// its stored rows packed into bits, 8 bytes to 8 bits by one multiply (byte q of v lands in bit
// 56 + q of v * 0x0102040810204080; a bit at a time: 0.6 ms of S @ x's 1.5 at n = 1024), the lower
// half mirrored by 64 x 64 bit block transposes. False for any other selection (the planner's
// pieces read it: rows_into_bits).
bool symmetric_bit_words(const SymmetricMatrix<bool>& m, Positions rows, Positions cols, const BitSink& out) {
    const uint64_t n = m.rows();
    if (!(out.row(0) && rows.size() == n && cols.size() == n && rows[0] == 0 && cols[0] == 0 && rows.is_run() && cols.is_run()))
        return false;
    debug_trace::set_last("bit_words.symmetric");
    const access::Layout L = access::layout_of(m);  // (bytes: stored (i, j) at L.at(i, j), j >= i)
    uint64_t* const words = out.words;
    const uint64_t stride = out.stride;
    ParallelFor(0, n, [&](size_t i) {
        const auto* r = reinterpret_cast<const bool*>(L.at(i, i));  // columns i .., one 0 / 1 byte each
        uint64_t* w = words + i * stride;
        const uint64_t len = n - i;
        uint64_t k = 0;
        for (; k + 64 <= len; k += 64) {
            const uint64_t word = pack_bytes(r + k, 64);
            or_bits(w, i + k, &word, 64);
        }
        for (; k < len; ++k)
            if (r[k]) set_bit(w, i + k);
    });
    mirror_upper_bits(words, stride, n, [](size_t count, auto&& f) { ParallelFor(0, count, f); });
    return true;
}

// The classes read from their storage (no factor, no window): bit storage, a bool symmetric
// matrix whole. False: not read so.
template <typename M>
bool typed_bit_words(const M&, Positions, Positions, const BitSink&) {
    return false;
}
bool typed_bit_words(const DenseMatrix<bool>& m, Positions rows, Positions cols, const BitSink& out) {
    access::Bands held;
    return stored_bit_words(DenseBitRows{m.data(PYCAUSET_READ), m.stride_bytes() / 8, words_of(m.base_cols()), m.is_file_backed()}, m.is_transposed(), rows, cols,
                            out, bit_band_rows(m, held));
}
bool typed_bit_words(const TriangularMatrix<bool>& m, Positions rows, Positions cols, const BitSink& out) {
    access::Bands held;
    return stored_bit_words(TriangleBitRows{bit_rows_of(m)}, m.is_transposed(), rows, cols, out, bit_band_rows(m, held));
}
bool typed_bit_words(const SymmetricMatrix<bool>& m, Positions rows, Positions cols, const BitSink& out) {
    return symmetric_bit_words(m, rows, cols, out);
}

// A bool matrix's logical values at rows x cols into `out` (zeroed): values::bit_words, and any
// selection of any shape of result (a matrix, a vector, a reshape: BitSink).
void bits_into(const MatrixBase& a, Positions rows, Positions cols, const BitSink& out) {
    const uint64_t nr = rows.size(), nc = cols.size();
    if (nr == 0 || nc == 0) return;
    const auto pin = a.shared_mapper();
    // (bits: no conjugation; a grid has no bit storage of its own: its values)
    if (a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_subview() && a.get_structure() != Structure::BLOCK) {
        const Structure st = a.get_structure();
        if (const int cs = nc == 1 ? 1 : run_step(cols); is_diagonal_family(st) && cs != 0) {
            // Its n diagonal bits where a selected row meets the columns (a run either way), O(n)
            // (through int64 rows it read n^2 elements: D == D at n = 1024 took 3.2 ms, NumPy 0.11).
            debug_trace::set_last("bit_words.diagonal");
            const uint64_t n = std::min(a.rows(), a.cols()), c0 = cols[0];
            const core::Plan held = scratch_plan<int64_t>(n);
            core::PoolScratch<int64_t> d(n);
            read_diagonal(a, d.get());
            for (uint64_t k = 0; k < nr; ++k) {
                const uint64_t i = rows[k], at = cs > 0 ? i - c0 : c0 - i;  // (column i's place)
                if (i < n && (cs > 0 ? i >= c0 : i <= c0) && at < nc && d.get()[i] != 0) out.put(k, at, 1, 1);
            }
            return;
        }
        auto stored = [&](Positions rs, Positions cs, const BitSink& o) {
            return visit_matrix(a, [&](const auto& typed) { return typed_bit_words(typed, rs, cs, o); });
        };
        if (stored(rows, cols, out)) return;
        // What the word paths take whole (a transpose: a run of rows; a symmetric matrix: all of
        // it, a file once in its stored order), written once when the selection covers a
        // sixteenth of it, then the selection's words copied from it, columns either way (C.T[idx],
        // S[idx, a:b], flip(S): element by element 5x slower, by pieces 2-4x in RAM). By pieces where
        // the copy would take more than half the room (core::Plan::derived_fits).
        const bool sym = st == Structure::SYMMETRIC;
        if (const int cs = nc == 1 ? 1 : run_step(cols); (a.is_transposed() || sym) && cs != 0) {
            const auto [lo, hi] = ends(rows);
            const uint64_t c_lo = cs > 0 ? cols[0] : cols[nc - 1];
            const uint64_t r0 = sym ? 0 : lo, nr0 = sym ? a.rows() : hi + 1 - lo;
            const uint64_t b0 = sym ? 0 : c_lo, nb = sym ? a.cols() : nc;
            const uint64_t ps = words_of(nb), bytes = nr0 * ps * 8;
            if (nr * nc * 16 >= nr0 * nb && (bytes < core::budget::kSmallBytes || core::Plan::derived_fits(bytes))) {
                const core::Plan held = scratch_plan<uint64_t>(nr0 * ps);
                const core::PoolScratch<uint64_t> part(nr0 * ps, /*zeroed=*/true);
                const uint64_t nw = words_of(nc);
                if (stored(Positions::run(r0, nr0), Positions::run(b0, nb), BitSink{part.get(), ps, nb})) {
                    const uint64_t* p = part.get();
                    ParallelBlocks(nr, 8 * nw, [&](size_t k0, size_t k1) {
                        for (size_t k = k0; k < k1; ++k) {
                            const uint64_t* const w = p + (rows[k] - r0) * ps;
                            if (uint64_t* const o = out.row(k); o && cs > 0) {
                                row_window(w, ps, 0, c_lo - b0, nc, o);
                                continue;
                            }
                            for (uint64_t q = 0; q < nw; ++q) {
                                const uint64_t m = std::min<uint64_t>(64, nc - 64 * q);
                                if (cs > 0) out.put(k, 64 * q, bits_from(w, ps, 0, c_lo - b0 + 64 * q), m);
                                else out.put(k, 64 * q, reversed_bits(bits_from(w, ps, 0, cols[0] - b0 - 64 * q - (m - 1))) >> (64 - m), m);
                            }
                        }
                    });
                    return;
                }
            }
        }
    }
    debug_trace::set_last("bit_words.values");
    rows_into_bits(a, rows, cols, out);
}

// Bits: (i, j) is bit j of storage row i, bit i of storage row j when transposed (a bit matrix has
// no windows). The factor and conjugation are kept on the copy, as for every dense dtype; a plain
// one's contiguous columns as whole words shifted into place (values::bit_words).
void grid_bits(const DenseMatrix<bool>& a, Positions rows, Positions cols, LoopRunner run, DenseMatrix<bool>& out) {
    const uint64_t nr = rows.size(), nc = cols.size();
    if (a.is_subview()) throw std::logic_error("gather_dense: a bit matrix window");
    // (A transpose's runs either way: its 64 x 64 blocks, a stored page read once.)
    const int cs = run_step(cols);
    if (a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_conjugated() && nr > 0 && (cs > 0 || (cs < 0 && a.is_transposed()))) {
        bits_into(a, rows, cols, BitSink{out.data(PYCAUSET_RAW), out.stride_bytes() / 8, nc});  // whole words shifted into place
        return;
    }
    out.set_scalar(a.get_scalar());
    out.set_conjugated(a.is_conjugated());
    if (nr == 0 || nc == 0) return;
    const auto pin = a.shared_mapper();
    const uint64_t* sw = a.data(PYCAUSET_READ);
    const uint64_t ss = a.stride_bytes() / 8;
    io::Stored res(out, /*whole=*/true);
    io::Bits w = res.bits();
    const Positions rp = rows;
    const Positions cp = cols;
    const uint64_t tc = words_of(nc);  // a row's words
    if (!a.is_transposed()) {
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(nr, nc, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const uint64_t* s = sw + rp[r] * ss;
                    uint64_t* o = w.get(r, 0, tc);
                    for (uint64_t c0 = 0; c0 < nc; c0 += 64) {
                        const uint64_t c1 = std::min(nc, c0 + 64);
                        uint64_t v = 0;
                        for (uint64_t c = c0; c < c1; ++c) v |= static_cast<uint64_t>(bit_at(s, cp[c])) << (c - c0);
                        o[c0 >> 6] = v;
                    }
                    w.put(o, r, 0, tc);
                }
            });
        });
    } else {
        // Tiles of 64 output rows x 64 output columns: a tile owns its output words (one word of
        // each of its rows), so the tiles run in parallel (a thread's tiles side by side put as one).
        const uint64_t tr = words_of(nr);
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(tr * tc, 64 * 64, [&](size_t t0, size_t t1) {
                for (size_t t = t0; t < t1;) {
                    const uint64_t r0 = (t / tc) * 64, r1 = std::min(nr, r0 + 64);
                    const uint64_t q0 = t % tc, q1 = std::min<uint64_t>(tc, q0 + (t1 - t));
                    uint64_t* o[64];
                    for (uint64_t r = r0; r < r1; ++r) o[r - r0] = w.get(r, q0, q1);
                    for (uint64_t q = q0; q < q1; ++q) {
                        const uint64_t c0 = q * 64, c1 = std::min(nc, c0 + 64);
                        for (uint64_t r = r0; r < r1; ++r) {
                            const uint64_t i = rp[r];
                            uint64_t v = 0;
                            for (uint64_t c = c0; c < c1; ++c) v |= static_cast<uint64_t>(bit_at(sw + cp[c] * ss, i)) << (c - c0);
                            o[r - r0][q] = v;
                        }
                    }
                    for (uint64_t r = r0; r < r1; ++r) w.put(o[r - r0], r, q0, q1);
                    t += q1 - q0;
                }
            });
        });
    }
    res.finish();
}

// Points (rows[k], cols[k]) of a class whose whole rows read its storage's columns (reads_by_tiles)
// in the access planner's pieces, where they are many (at least 1 / 64 of the matrix: a mask's
// selection; fewer are read one by one): taken sorted by row and column, in bands of rows
// spanning at most piece_band_rows (row_bands), each band's region read once and its points picked from the
// pieces (A.T[A.T != 0] read its storage 16 times and more through the read gate, a row of
// every stored row's page a point). Values through the view, rounded to T once, a band's points
// through scratch to their places (put_points: a mask's points in order, one piece a run). False, with
// nothing written, where the pieces do not apply. (One position of rows or cols: the same for every point.) A bool's
// only when it is streamed (core::Plan::of): resident, the point reader is 1.3-1.6x faster (x[x]
// of C.T in RAM at n = 4096, 1024; of S even).
template <typename T>
bool points_pieces(const MatrixBase& a, Positions rows, Positions cols, uint64_t count, DenseVector<T>& out) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    constexpr bool bits = rules::Rules<T>::is_bool;
    if (count == 0 || count * 64 < a.rows() * a.cols()) return false;
    if (bits ? !(a.is_transposed() || reads_by_tiles<int64_t>(a)) || !a.shared_mapper() ||
                   core::Plan::of(*a.shared_mapper()) != core::Residency::Streamed
             : !reads_by_tiles<R>(a))
        return false;
    debug_trace::set_last("gather_points.pieces");
    const uint64_t rs = rows.size() == 1 ? 0 : 1, cs = cols.size() == 1 ? 0 : 1;
    const auto row = [&](uint64_t k) { return rows[k * rs]; };
    const auto col = [&](uint64_t k) { return cols[k * cs]; };
    const auto before = [&](uint64_t x, uint64_t y) { return row(x) != row(y) ? row(x) < row(y) : col(x) < col(y); };
    std::atomic<bool> up{true};  // (a mask's points are in row-major order already: no order to keep)
    ParallelBlocks(count - 1, 4, [&](size_t k0, size_t k1) {
        for (size_t k = k0; k < k1 && up.load(std::memory_order_relaxed); ++k)
            if (before(k + 1, k)) up.store(false, std::memory_order_relaxed);
    });
    const bool sorted = up.load();
    std::vector<uint64_t> o(sorted ? 0 : count);
    for (uint64_t k = 0; k < o.size(); ++k) o[k] = k;
    if (!sorted) std::sort(o.begin(), o.end(), before);
    const auto pt = [&](uint64_t q) { return sorted ? q : o[q]; };  // the q-th point in order
    if constexpr (bits) {
        // Bits: a band's rows x its points' column span gathered as a matrix (the pieces, the
        // transposed word blocks), its points' bits picked from it.
        const BitSink sink{out.data(PYCAUSET_RAW), 0, count};
        access::Bands band{};
        const uint64_t h = bit_band_rows(a, band);
        const core::Plan held = past_work(std::min(h, a.rows()) * words_of(a.cols()) * sizeof(uint64_t), band.claim.claimed());
        row_bands(count, [&](uint64_t q) { return row(pt(q)); }, h, ~uint64_t{0}, [&](uint64_t i0, uint64_t i1, const std::vector<uint64_t>& at) {
            uint64_t j0 = ~uint64_t{0}, j1 = 0;  // (a row's points by column: its first and last)
            for (uint64_t r = 0; r < i1 - i0; ++r)
                if (at[r] < at[r + 1]) j0 = std::min(j0, col(pt(at[r]))), j1 = std::max(j1, col(pt(at[r + 1] - 1)) + 1);
            const uint64_t ts = words_of(j1 - j0);
            const core::PoolScratch<uint64_t> tile((i1 - i0) * ts, /*zeroed=*/true);
            const auto br = Positions::run(i0, i1 - i0), bc = Positions::run(j0, j1 - j0);
            const BitSink to{tile.get(), ts, j1 - j0};
            if (reads_by_tiles<int64_t>(a)) rows_into_bits(a, br, bc, to);  // (not bits_into's whole copy a band)
            else bits_into(a, br, bc, to);
            const uint64_t* const t = tile.get();
            ParallelBlocks(i1 - i0, (at.back() - at[0]) / (i1 - i0) + 1, [&](size_t r0, size_t r1) {
                for (uint64_t r = r0; r < r1; ++r) {  // (a band row's points: runs of places put 64 at a time)
                    const uint64_t* const tr = t + r * ts;
                    uint64_t word = 0, from = 0, m = 0;
                    for (uint64_t q = at[r]; q < at[r + 1]; ++q) {
                        const uint64_t k = pt(q);
                        if (m && (k != from + m || m == 64)) sink.put(0, from, word, m), word = 0, m = 0;
                        if (!m) from = k;
                        word |= static_cast<uint64_t>(bit_at(tr, col(k) - j0)) << m++;
                    }
                    if (m) sink.put(0, from, word, m);
                }
            });
        });
        return true;
    } else {
        io::Stored s(out, /*whole=*/true, /*scattered=*/!sorted);
        io::Rows<T> w = s.rows<T>();
        access::Bands band{};  // (held for the bands: the scratch's memory)
        const uint64_t h = piece_band_rows<R>(a, sizeof(T), band), most = std::max<uint64_t>(1, h * a.cols());
        const core::Plan held = past_work(std::min(most, count) * sizeof(T), band.claim.claimed());
        row_bands(count, [&](uint64_t q) { return row(pt(q)); }, h, ~uint64_t{0}, [&](uint64_t i0, uint64_t, const std::vector<uint64_t>& at) {
            // A band's points in chunks of at most a band's values (the memory it claimed): points
            // that repeat or share a stored row are any number in one band (A.T[r, zeros(60M)] of a
            // 4000-square file held 2.8 GB of scratch with 120 MB available). A chunk reads its
            // points' rows and the span of their columns.
            for (uint64_t c0 = at[0], end = at.back(); c0 < end;) {
                const uint64_t c1 = std::min(end, c0 + most), r0 = row(pt(c0)), r1 = row(pt(c1 - 1)) + 1;
                uint64_t j0 = col(pt(c0)), j1 = j0 + 1;
                for (uint64_t q = c0; q < c1; ++q) j0 = std::min(j0, col(pt(q))), j1 = std::max(j1, col(pt(q)) + 1);
                core::PoolScratch<T> buf(c1 - c0);  // the chunk's points in order, then to their places
                for_each_piece_row<R>(a, r0, r1, j0, j1, [&](uint64_t i, uint64_t x0, uint64_t x1, const R* v) {
                    uint64_t lo = std::max(c0, at[i - i0]), hi = std::min(c1, at[i - i0 + 1]);
                    const uint64_t e = hi;
                    while (lo < hi) {  // the row's first point at a column from x0
                        const uint64_t mid = lo + (hi - lo) / 2;
                        if (col(pt(mid)) < x0) lo = mid + 1;
                        else hi = mid;
                    }
                    for (uint64_t q = lo; q < e; ++q) {
                        const uint64_t c = col(pt(q));
                        if (c >= x1) break;
                        buf.get()[q - c0] = narrow<T>(v[c - x0]);
                    }
                });
                put_points<T>(w, buf.get(), c0, c1, pt);
                c0 = c1;
            }
        });
        s.finish();
        return true;
    }
}

// The values of a's rows x cols, row after row, into `out`, a dense matrix of q columns of as many elements.
template <typename T>
void rows_matrix(const MatrixBase& a, Positions rows, Positions cols, uint64_t q, DenseMatrix<T>& out) {
    if (rows.empty() || cols.empty()) return;
    if constexpr (rules::Rules<T>::is_bool) {
        const uint64_t stride = out.stride_bytes() / 8;
        uint64_t* const w = out.data(PYCAUSET_RAW);
        bits_into(a, rows, cols, q == cols.size() ? BitSink{w, stride, q} : BitSink{w, 0, cols.size(), q, stride});
    } else {
        rows_into<T>(a, rows, cols, out, q);
    }
}

template <typename T>
void rows_vector(const MatrixBase& a, Positions rows, Positions cols, DenseVector<T>& out) {
    if constexpr (rules::Rules<T>::is_bool) bits_into(a, rows, cols, BitSink{out.data(PYCAUSET_RAW), 0, cols.size()});
    else if (!rows.empty() && !cols.empty()) rows_into<T>(a, rows, cols, out, 1);
}

// Paired positions (rows[k], cols[k]), k < count, of any class: of each run of equal rows the columns
// from its first to its last pick read once by the row reader, or where they are far apart the parts
// of the row holding them (row_parts), and the picks taken from them. The values in bands
// through the shared band writer; a bit result's in chunks of 4096 positions (whole words).
template <typename T>
void points_rows(const MatrixBase& a, Positions rows, Positions cols, uint64_t count, DenseVector<T>& out) {
    using R = wide_t<T>;
    if (count == 0) return;
    const uint64_t sc = a.cols();
    const RowSource<R> src(a, count, /*parts=*/true);
    const core::Plan held = reading_plan<R>(a, 1, std::min(sc, kLongRow));
    // Positions [k0, k1): put(k, x) places point k's value.
    auto points = [&](uint64_t k0, uint64_t k1, auto&& put) {
        const core::PoolScratch<R> buf(std::min(sc, kLongRow));
        const auto picked = [&](uint64_t c, uint64_t e, const R* x, uint64_t lo) {
            for (uint64_t k = c; k < e; ++k) put(k, x[cols[k] - lo]);
        };
        for (uint64_t k = k0, e; k < k1; k = e) {
            const uint64_t i = rows[k];
            uint64_t lo = cols[k], hi = lo;
            for (e = k + 1; e < k1 && rows[e] == i; ++e) lo = std::min<uint64_t>(lo, cols[e]), hi = std::max<uint64_t>(hi, cols[e]);
            if (hi - lo < std::min(kLongRow, (e - k) * kSparse)) picked(k, e, src.part(i, lo, hi + 1, buf.get()), lo);
            else row_parts(src, i, cols, k, e, buf.get(), picked);
        }
    };
    if constexpr (rules::Rules<T>::is_bool) {
        constexpr uint64_t kChunk = 4096;  // (whole words of the bits: through the mapping)
        auto* o = out.data(PYCAUSET_RAW);
        ParallelBlocks((count + kChunk - 1) / kChunk, kChunk * 8, [&](size_t c0, size_t c1) {
            points(c0 * kChunk, std::min(count, c1 * kChunk), [&](uint64_t k, const R& x) {
                if (x != R(0)) set_bit(o, k);
            });
        });
    } else {
        io::write_rows<T>(out, 8, [&](uint64_t k0, uint64_t k1, T* d) {
            points(k0, k1, [&](uint64_t k, const R& x) { d[k - k0] = narrow<T>(x); });
        });
    }
}

// ---------------------------------------------------------------- masks

// Set positions of row i of a word mask (the padding past `cols` ignored).
uint64_t mask_row_count(const uint64_t* w, uint64_t cols) {
    return cpu_detail::popcount_bits(w, cols);
}

// ---------------------------------------------------------------- index results

// The values of read_rows for dtype T: T, or double / complex128 for half precision (no compute
// type holds it; every non-zero half stays non-zero).
template <typename T>
using read_t = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;

// Logical rows [i0, i1) of a non-bool `a` as the bits of `!= 0` (nan is non-zero, -0.0 zero, a
// complex value with a non-zero part non-zero), into `words` (`stride` words a row, every word
// written): a block of rows, or of a part of each (whole words of it), per task, or where whole rows read the storage's columns
// (reads_by_tiles: a transposed dense matrix, the symmetric family) the band in the access
// planner's pieces, each piece's bits OR-ed into the words it shares with another piece
// (nonzero(A.T) through the read gate: 16 reads and more).
template <typename R>
uint64_t nonzero_bits(const R* x, uint64_t m) {
    uint64_t v = 0;
    for (uint64_t j = 0; j < m; ++j) v |= static_cast<uint64_t>(x[j] != R(0)) << j;
    return v;
}
template <typename T>
void nonzero_words(const MatrixBase& a, const RowSource<read_t<T>>& src, uint64_t i0, uint64_t i1, uint64_t* words, uint64_t stride) {
    using R = read_t<T>;
    const uint64_t nc = a.cols(), nw = words_of(nc);
    if (reads_by_tiles<R>(a)) {
        for (uint64_t i = i0; i < i1; ++i) std::fill(words + (i - i0) * stride, words + (i - i0) * stride + nw, uint64_t{0});
        for_each_piece_row<R>(a, i0, i1, 0, nc, [&](uint64_t i, uint64_t j0, uint64_t j1, const R* x) {
            uint64_t* w = words + (i - i0) * stride;
            for (uint64_t j = j0; j < j1;) {
                const uint64_t q = j / 64, e = std::min(j1, 64 * q + 64);
                const uint64_t v = nonzero_bits(x + (j - j0), e - j) << (j & 63);
                if (j == 64 * q && e == 64 * q + 64) w[q] = v;  // (a whole word: this piece's alone)
                else std::atomic_ref<uint64_t>(w[q]).fetch_or(v, std::memory_order_relaxed);
                j = e;
            }
        });
        return;
    }
    const uint64_t w = std::min(nc, kPart), h = std::max(kBlockRows, kBlockValues / w);  // (kPart: whole words)
    const uint64_t across = (nc + w - 1) / w;
    const core::Plan held = reading_plan<R>(a, std::min(h, i1 - i0), w);
    ParallelBlocks((i1 - i0 + h - 1) / h * across, h * w, [&](size_t t0, size_t t1) {
        const core::PoolScratch<R> buf(std::min(h, i1 - i0) * w);
        for (size_t t = t0; t < t1; ++t) {
            const uint64_t r0 = i0 + t / across * h, r1 = std::min(i1, r0 + h);
            const uint64_t j0 = t % across * w, m = std::min(nc, j0 + w) - j0;
            src.rows(r0, r1, j0, j0 + m, buf.get());
            for (uint64_t r = r0; r < r1; ++r) {
                const R* x = buf.get() + (r - r0) * m;
                uint64_t* o = words + (r - i0) * stride + words_of(j0);  // (j0: whole words)
                for (uint64_t q = 0; q * 64 < m; ++q) o[q] = nonzero_bits(x + 64 * q, std::min<uint64_t>(64, m - 64 * q));
            }
        }
    });
}

// A mask's rows as bit words, a band of rows at a time, each row in pieces of kPieceBits columns (one long row, a
// vector's mask, is shared by the threads too). Bit 0 of a piece is its first column; prepare(p0, p1) on the calling
// thread makes pieces [p0, p1) readable, then piece(p) is read from any thread. Plain dense bits and a plain bit
// triangle (a causal matrix) are their own storage, all rows at once; any other operand is
// written into a band tile: a bool one through values::bit_words (every class and view), a
// non-bool one as `!= 0` of its logical rows, a NumPy mask's bytes packed. The tile holds at most
// kBandBytes (a band of at least one row).
class MaskBits {
public:
    static constexpr uint64_t kBandBytes = uint64_t{32} << 20;
    static constexpr uint64_t kPieceBits = uint64_t{1} << 17;

    explicit MaskBits(const MatrixBase& a) : rows_(a.rows()), cols_(a.cols()), nw_(words_of(cols_)) {
        pin_ = a.shared_mapper();
        if (rows_ == 0 || cols_ == 0) return;  // (no row holds a bit)
        if (a.get_data_type() == DataType::BIT && is_plain(a)) {
            if (const auto* d = cls::dense_bits(a)) {
                words_ = d->data(PYCAUSET_READ), stride_ = d->stride_bytes() / 8;
                trace_ = "index.dense_bits";
                return;
            }
            if (const auto* t = cls::bit_triangle(a)) {
                tri_ = bit_rows_of(*t), has_tri_ = true;
                trace_ = "index.bit_triangle";
                return;
            }
        }
        // (Read again at every band, when a may be gone: a view of its own. A turned mask of 17,000 x 17,000, two bands, was
        // read through the view its binding had let go.)
        view_ = a.view_clone(), a_ = view_.get();
        tile_rows();
        alloc_tile();
        if (a.get_data_type() == DataType::BIT) {
            trace_ = "index.bit_words";
            fill_ = [this](uint64_t i0, uint64_t i1) {
                std::memset(tile_->get(), 0, band_ * stride_ * 8);  // (bit_words writes into zeroed words)
                bits_into(*a_, Positions::run(i0, i1 - i0), Positions::run(0, cols_), BitSink{tile_->get(), stride_, cols_});
            };
            return;
        }
        trace_ = "index.nonzero_rows";
        visit_dtype(a.get_data_type(), [&](auto tag) { set_nonzero_fill<typename decltype(tag)::type>(); });
    }

    explicit MaskBits(const MaskRows& m) : rows_(m.rows), cols_(m.cols), nw_(words_of(cols_)), trace_("index.bytes") {
        if (rows_ == 0 || cols_ == 0) return;
        tile_rows();
        alloc_tile();
        // Eight bytes to a word's bits without a branch (a branch per byte of a random mask
        // mispredicts half the time: np.compress of 40,000 such bytes takes 100 us).
        fill_ = [this, m](uint64_t i0, uint64_t i1) {
            uint64_t* t = tile_->get();
            ParallelBlocks(i1 - i0, cols_ / 8 + 1, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const uint8_t* b = m.bytes + (i0 + r) * m.byte_stride;
                    for (uint64_t q = 0; q < nw_; ++q) {
                        t[r * nw_ + q] = nonzero_bits(b + 64 * q, std::min<uint64_t>(64, cols_ - 64 * q));
                    }
                }
            });
        };
    }

    uint64_t rows() const { return rows_; }
    uint64_t cols() const { return cols_; }
    uint64_t per_row() const { return std::max<uint64_t>((cols_ + kPieceBits - 1) / kPieceBits, 1); }
    uint64_t pieces() const { return rows_ * per_row(); }
    // Whether no two pieces lie in one word of a bit row (a triangle's rows begin anywhere in one).
    bool own_words() const { return per_row() == 1 || !has_tri_; }
    uint64_t band() const { return (fill_ ? band_ : std::max<uint64_t>(rows_, 1)) * per_row(); }
    const char* trace() const { return trace_; }

    void prepare(uint64_t p0, uint64_t p1) {
        const uint64_t i0 = p0 / per_row(), i1 = (p1 + per_row() - 1) / per_row();
        if (!fill_ || (i0 == ready0_ && i1 == ready1_)) return;
        fill_(i0, i1);
        ready0_ = i0, ready1_ = i1;
    }
    // Rows [i0, the returned end) made readable, at most to i1 (a walk of its own rows, rising).
    uint64_t prepare_rows(uint64_t i0, uint64_t i1) {
        if (!fill_) return i1;
        if (i0 < ready0_ || i0 >= ready1_) prepare(i0 * per_row(), std::min(rows_, i0 + band_) * per_row());
        return std::min(i1, ready1_);
    }
    // Every row readable at once, whatever the band (find()'s reads anywhere): the mask's bits.
    void hold_whole() {
        if (!fill_ || band_ >= rows_) return prepare(0, pieces());
        band_ = rows_, ready0_ = ~uint64_t{0};
        alloc_tile();
        prepare(0, pieces());
    }

    MaskSelection::Piece piece(uint64_t p) const {
        const uint64_t i = p / per_row(), c = (p % per_row()) * kPieceBits;
        const uint64_t* w = nullptr;
        uint64_t first = 0, bits = cols_;
        if (has_tri_) {
            const access::Layout::Row x = tri_.stored_row(i);
            w = reinterpret_cast<const uint64_t*>(x.ptr), first = x.first, bits = x.first < x.last ? x.last - x.first : 0;
        } else {
            w = words_ + (fill_ ? i - ready0_ : i) * stride_;
        }
        if (c >= bits) return {w, i, first, 0, 0};
        return {w + words_of(c), i, first + c, std::min(bits - c, kPieceBits), 0};
    }

private:
    // (A function template, not a lambda nested in visit_dtype's: CLAUDE.md's MSVC rule.)
    template <typename T>
    void set_nonzero_fill() {
        if constexpr (!rules::Rules<T>::is_bool)
            fill_ = [this, src = std::make_shared<const RowSource<read_t<T>>>(*a_, rows_)](uint64_t i0, uint64_t i1) {
                nonzero_words<T>(*a_, *src, i0, i1, tile_->get(), stride_);
            };
    }
    void tile_rows() { band_ = std::clamp<uint64_t>(kBandBytes / (8 * std::max<uint64_t>(nw_, 1)), 1, std::max<uint64_t>(rows_, 1)); }
    void alloc_tile() {
        held_ = scratch_plan<uint64_t>(band_ * nw_);
        tile_.emplace(band_ * nw_);
        words_ = tile_->get(), stride_ = nw_;
    }

    std::unique_ptr<const MatrixBase> view_;  // (read by the bands after the first)
    const MatrixBase* a_ = nullptr;
    std::shared_ptr<MemoryMapper> pin_;
    uint64_t rows_, cols_, nw_, band_ = 0;
    const uint64_t* words_ = nullptr;
    uint64_t stride_ = 0;
    access::Layout tri_;  // (a bit triangle's stored rows)
    bool has_tri_ = false;
    core::Plan held_;  // (the tile's)
    std::optional<core::PoolScratch<uint64_t>> tile_;
    std::function<void(uint64_t, uint64_t)> fill_;
    uint64_t ready0_ = ~uint64_t{0}, ready1_ = 0;
    const char* trace_ = "index";
};

// Every mask piece's set bits, by pieces in parallel (`in_order`: on this thread): part(x, q0, q1, fill) for each piece
// x, its set bits the selection's positions [q0, q1); fill(put) calls put(q, i, j) for each (the q-th set bit, (i, j)).
// A writer opens the piece's slice of the result around it. (What a position becomes is a template argument of the bit
// loop only.) Pieces [first, last) of them.
template <class Part>
void fill_pieces(MaskBits& src, const uint64_t* off, const Part& part, bool in_order = false, uint64_t first = 0, uint64_t last = UINT64_MAX) {
    for (uint64_t p0 = first, p1, n = std::min(src.pieces(), last), band = src.band(); p0 < n; p0 = p1) {
        p1 = std::min(n, (p0 / band + 1) * band);
        src.prepare(p0, p1);
        const auto body = [&](size_t a, size_t b) {
            for (size_t p = p0 + a; p < p0 + b; ++p) {
                if (off[p] == off[p + 1]) continue;
                const MaskSelection::Piece x = src.piece(p);
                part(x, off[p], off[p + 1], [&](const auto& put) {
                    uint64_t k = off[p];
                    for_each_bit(x.w, x.bits, [&](uint64_t bit) { put(k++, x.i, x.first + bit); });
                });
            }
        };
        if (in_order) body(0, p1 - p0);
        else ParallelBlocks(p1 - p0, src.cols() / src.per_row() / 8 + 1, body);
    }
}

// Every set bit's position into its place in a result of `Width` numbers a position (`second`: the
// pair's other half, or null), each mask piece's slice through the shared writer: value(i, j, p, p2)
// writes one.
template <uint64_t Width, class Out, class Value>
void write_positions(MaskBits& src, const uint64_t* off, Out& first, VectorBase* second, const Value& value) {
    io::Stored a(first, /*whole=*/true);
    std::optional<io::Stored> b;
    if (second) b.emplace(*second, /*whole=*/true);
    fill_pieces(src, off, [&](const MaskSelection::Piece&, uint64_t q0, uint64_t q1, const auto& fill) {
        const uint64_t at = q0 * Width, len = (q1 - q0) * Width;
        int64_t* const p = a.rows<int64_t>().flat(at, len);
        int64_t* const p2 = b ? b->rows<int64_t>().flat(at, len) : p;
        fill([=](uint64_t q, uint64_t i, uint64_t j) { value(i, j, p + (q - q0) * Width, p2 + (q - q0) * Width); });
        a.rows<int64_t>().put_flat(p, at, len);
        if (b) b->rows<int64_t>().put_flat(p2, at, len);
    });
    a.finish();
    if (b) b->finish();
}

// Pass 1 of every mask's use: a popcount per piece, then the prefix sum (each piece's first
// position) into off[0 .. pieces]; the count is off[pieces].
void piece_offsets(MaskBits& src, uint64_t* off) {
    const uint64_t n = src.pieces(), band = src.band();
    work::add(double(src.rows()) * double(src.cols()), work::Route::gather);  // (the mask's elements: core/WorkCount.hpp)
    off[0] = 0;
    for (uint64_t p0 = 0; p0 < n; p0 += band) {
        const uint64_t p1 = std::min(n, p0 + band);
        src.prepare(p0, p1);
        ParallelBlocks(p1 - p0, words_of(src.cols() / src.per_row()) + 1, [&](size_t a, size_t b) {
            for (size_t p = p0 + a; p < p0 + b; ++p) {
                const MaskSelection::Piece x = src.piece(p);
                off[p + 1] = x.bits ? mask_row_count(x.w, x.bits) : 0;
            }
        });
    }
    for (uint64_t p = 0; p < n; ++p) off[p + 1] += off[p];
}

}  // namespace

// The first step of every mask's use: the set bits of `mask` (a matrix, or a NumPy mask's bytes) counted under a
// plan of their own. The second step declares its results at their exact length, and the mask again: it is read twice.
struct MaskSelection::Counted {
    const MatrixBase* matrix = nullptr;  // (null: a NumPy mask)
    std::optional<core::Plan> plan;
    MaskBits src;
    core::Plan held;  // (the offsets', read by the second step too)
    core::PoolScratch<uint64_t> offsets;
    const uint64_t* off = offsets.get();
    uint64_t count = 0;

    template <class Mask>
    explicit Counted(const Mask& mask)
        : matrix(storage_of(mask)),
          plan(core::Plan::answer([&] { return std::optional(entry_plan(EntryCost(std::span(&matrix, 1)))); },
                                  [] { return std::optional<core::Plan>(); })), src(mask),
          held(scratch_plan<uint64_t>(src.pieces() + 1)), offsets(src.pieces() + 1) {
        debug_trace::set_last(src.trace());  // (how the mask is read)
        uint64_t* const to = offsets.get();
        if (plan) {
            piece_offsets(src, to);
        } else {  // (a preview: every bit set)
            to[0] = 0;
            for (uint64_t p = 0; p < src.pieces(); ++p)
                to[p + 1] = to[p] + std::min(src.cols() - p % src.per_row() * MaskBits::kPieceBits, MaskBits::kPieceBits);
        }
        count = off[src.pieces()];
        plan.reset();
    }
    static const MatrixBase* storage_of(const MatrixBase& mask) { return &mask; }
    static const MatrixBase* storage_of(const MaskRows&) { return nullptr; }
};

MaskSelection::MaskSelection(const MatrixBase& mask) : at_(std::make_unique<Counted>(mask)) {}
MaskSelection::MaskSelection(const MaskRows& mask) : at_(std::make_unique<Counted>(mask)) {}
MaskSelection::MaskSelection(MaskSelection&&) noexcept = default;
MaskSelection::~MaskSelection() = default;
uint64_t MaskSelection::rows() const { return at_->src.rows(); }
uint64_t MaskSelection::cols() const { return at_->src.cols(); }
uint64_t MaskSelection::count() const { return at_->count; }
uint64_t MaskSelection::pieces() const { return at_->src.pieces(); }
uint64_t MaskSelection::band() const { return at_->src.band(); }
void MaskSelection::prepare(uint64_t p0, uint64_t p1) { at_->src.prepare(p0, p1); }
MaskSelection::Piece MaskSelection::piece(uint64_t p) const {
    Piece x = at_->src.piece(p);
    x.k = at_->off[p];
    return x;
}
void MaskSelection::hold_whole() { at_->src.hold_whole(); }
std::optional<uint64_t> MaskSelection::find(uint64_t i, uint64_t j) const {
    const MaskBits& src = at_->src;
    for (uint64_t p = i * src.per_row(), end = p + src.per_row(); p < end; ++p) {
        const Piece x = piece(p);
        if (j < x.first || j >= x.first + x.bits) continue;
        const uint64_t before = mask_row_count(x.w, j - x.first);
        if (mask_row_count(x.w, j - x.first + 1) == before) return std::nullopt;  // (not set)
        return x.k + before;
    }
    return std::nullopt;
}

namespace {

// The positions of the set bits of `mask`.
template <class Mask>
IndexResult positions_of(const Mask& mask, IndexForm form) {
    MaskSelection::Counted counted(mask);
    MaskBits& src = counted.src;
    const uint64_t* const off = counted.off;
    IndexResult out;
    out.count = counted.count;
    if (form == IndexForm::Count) return out;
    EntryCost cost(std::span(&counted.matrix, 1));
    const core::Shape line = core::Shape::vector(out.count, promotion::kInt);
    core::StoreId first, second;
    if (form == IndexForm::Pairs) {
        first = cost.returned("row positions", line, core::How::Once);
        second = cost.returned("column positions", line, core::How::Once);
    } else if (form == IndexForm::Flat) {
        first = cost.returned("positions", line, core::How::Once);
    } else {
        first = cost.returned("positions", {out.count, form == IndexForm::Argwhere ? uint64_t{2} : 1, promotion::kInt}, core::How::Once);
    }
    core::Plan plan = entry_plan(cost);
    if (form == IndexForm::Pairs) out.rows = plan.make_vector(first), out.cols = plan.make_vector(second);
    else if (form == IndexForm::Flat) out.flat = plan.make_vector(first);
    else out.matrix = plan.make(first);
    if (out.count == 0) return out;
    const auto nc = static_cast<int64_t>(src.cols());
    const auto s = [](uint64_t x) { return static_cast<int64_t>(x); };
    switch (form) {
        case IndexForm::Pairs:
            write_positions<1>(src, off, *out.rows, out.cols.get(), [&](uint64_t i, uint64_t j, int64_t* p, int64_t* p2) { *p = s(i), *p2 = s(j); });
            break;
        case IndexForm::Argwhere:
            write_positions<2>(src, off, *out.matrix, nullptr, [&](uint64_t i, uint64_t j, int64_t* p, int64_t*) { p[0] = s(i), p[1] = s(j); });
            break;
        default: {
            const auto flat = [=](uint64_t i, uint64_t j, int64_t* p, int64_t*) { *p = s(i) * nc + s(j); };
            if (form == IndexForm::Flat) write_positions<1>(src, off, *out.flat, nullptr, flat);
            else write_positions<1>(src, off, *out.matrix, nullptr, flat);
        }
    }
    return out;
}

// a[mask] of a dense matrix read in its row order (not transposed: a transposed one's rows read
// its storage's columns, and its points go through the pieces): each mask row's set bits read
// the values straight into the row's slice of the result, no position lists between them (they
// cost two int64 vectors and a check of every position: B[B > 0] of 2000 x 2000 took 7.2 ms
// against NumPy's 2.3).
template <typename T>
std::unique_ptr<VectorBase> masked_dense(const DenseMatrix<T>& a, MaskSelection::Counted& counted) {
    MaskBits& src = counted.src;
    const uint64_t* const off = counted.off;
    const uint64_t count = counted.count;
    Made<VectorBase> made = gather_result<VectorBase>(a, count, 1, counted.matrix);
    auto& out = cls::expect<DenseVector<T>>(*made.out);
    const int64_t k = keep_view(a, out);
    if (count == 0) return std::move(made.out);
    const auto pin = a.shared_mapper();
    const access::Layout L = access::layout_of(a);  // (the window's rows and columns)
    const auto at = [&](uint64_t i, uint64_t j) { return *reinterpret_cast<const T*>(L.at(i, j)); };
    // Each mask piece's values into its slice of the result, through the shared writer (past the
    // memory each stripe one explicit write).
    io::Stored s(out, /*whole=*/true);
    auto w = s.rows<T>();
    fill_pieces(src, off, [&](const MaskSelection::Piece&, uint64_t q0, uint64_t q1, const auto& fill) {
        T* const p = w.flat(q0, q1 - q0);
        T* const d = p - q0;
        if (k == 1) fill([&](uint64_t q, uint64_t i, uint64_t j) { d[q] = at(i, j); });
        else fill([&](uint64_t q, uint64_t i, uint64_t j) { d[q] = scalar::wrap_scale(at(i, j), k); });
        w.put_flat(p, q0, q1 - q0);
    });
    s.finish();
    return std::move(made.out);
}

template <class Mask>
std::unique_ptr<VectorBase> masked(const MatrixBase& a, const Mask& mask, uint64_t rows, uint64_t cols) {
    std::unique_ptr<VectorBase> out;
    dense_typed(a, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if (a.rows() != rows || a.cols() != cols) throw std::invalid_argument("gather_dense_masked: the mask's shape");
        const auto& d = cls::expect<DenseMatrix<T>>(a);
        // (Bits, transposed, or read by tiles (a file past the memory): the positions and
        // gather_dense_points, whose points_pieces walks the planner's pieces.)
        using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
        if constexpr (!rules::Rules<T>::is_bool) {
            if (d.is_transposed() || reads_by_tiles<R>(a)) return;
            MaskSelection::Counted counted(mask);
            debug_trace::set_last("gather_dense_masked");
            out = masked_dense<T>(d, counted);
        }
    });
    return out;
}

// ---------------------------------------------------------------- dense scatter

// Bytes [first, second) of a storage line that places `at` lie in (bits: in whole words).
template <typename T>
std::pair<uint64_t, uint64_t> line_part(const DenseMatrix<T>& d, const Positions& at) {
    const auto [lo, hi] = ends(at);
    if constexpr (rules::Rules<T>::is_bool) return {word_of(lo) * 8, (word_of(hi) + 1) * 8};
    else return {(d.col_offset() + lo) * sizeof(T), (d.col_offset() + hi + 1) * sizeof(T)};
}
// That part of `n` lines, the window's `lo` to `hi`, as runs (lines apart unevenly: as if evenly).
template <typename T>
WriteRun lines_run(const DenseMatrix<T>& d, uint64_t lo, uint64_t hi, uint64_t n, std::pair<uint64_t, uint64_t> part) {
    uint64_t line, l0 = 0;
    if constexpr (rules::Rules<T>::is_bool) line = d.stride_bytes();
    else line = d.base_cols() * sizeof(T), l0 = d.row_offset();
    return {(l0 + lo) * line + part.first, part.second - part.first, n > 1 ? (hi - lo) * line / (n - 1) : std::max(line, part.second - part.first), n};
}

// The plan of a scatter into d, its write gate opened under it (PersistentObject::open_write), for the bytes it
// changes: `lines` the storage's rows it writes (the target's rows, or the columns of a transposed one), `at` the
// places in each. A loaded file is charged the pages it writes, so there the runs are said: a grid's lines from their
// first to their last written place (evenly spaced ones one strided run), pairs and a mask's positions a run of one element
// each (past 2^20 of them the whole storage); an upper bound of the pages, never less. `whole`: every stored element.
template <typename T>
PYCAUSET_SCALAR_INLINE core::Plan open_scatter(DenseMatrix<T>& d, const Targets& to, Positions lines, Positions at, uint64_t count, bool whole, EntryCost cost,
                        PersistentObject::Left& left, core::CopyEdit& edit) {
    const WriteRun all{0, d.require_mapper()->get_data_size(), 0, 1};
    const uint64_t nl = lines.size(), na = at.size();
    uint64_t bytes = whole ? all.bytes : rules::Rules<T>::is_bool ? count / 8 : count * sizeof(T);
    if (!whole && !d.require_mapper()->is_heap()) {  // (a file's: what scatter_t reports as written)
        if (to.mask && !d.is_transposed()) {
            const MaskSelection::Counted& m = to.mask->counted();
            const auto part = line_part(d, Positions::run(0, d.cols()));
            bytes = 0;
            for (uint64_t i = 0, per = m.src.per_row(); i < d.rows(); ++i)
                bytes += lines_run(d, i, i, 1, part).disk_bytes(m.off[(i + 1) * per] - m.off[i * per]);
        } else if (to.mask || to.paired) {
            bytes = all.disk_bytes(count);
        } else {
            const auto [l0, l1] = ends(lines);
            bytes = lines_run(d, l0, l1, nl, line_part(d, at)).disk_bytes(na);
        }
    }
    if (whole || !d.require_mapper()->is_private()) return d.open_write({&all, 1}, bytes, whole, cost, &left, &edit);
    // In bits: an element, a storage line, and storage element (0, 0) of the view.
    uint64_t es, line, origin;
    if constexpr (rules::Rules<T>::is_bool) {
        es = 1, line = d.stride_bytes() * 8, origin = 0;  // (the bit loops' own addressing)
    } else {
        es = 8 * sizeof(T), line = d.base_cols() * es, origin = (d.row_offset() * d.base_cols() + d.col_offset()) * es;
    }
    const auto run_of = [&](uint64_t l, uint64_t lo, uint64_t hi) {
        const uint64_t a = origin + l * line + lo * es, b = origin + l * line + (hi + 1) * es;
        return WriteRun{a / 8, (b + 7) / 8 - a / 8, 0, 1};
    };
    const auto many = [&](uint64_t n, const auto& fill) {
        const core::Plan held = scratch_plan<WriteRun>(n);
        const core::PoolScratch<WriteRun> runs(n);
        fill(runs.data());
        return d.open_write({runs.data(), n}, bytes, false, cost, nullptr, &edit);
    };
    if (to.mask || to.paired) {
        if (count > (uint64_t{1} << 20)) return d.open_write({&all, 1}, bytes, false, cost, nullptr, &edit);
        const bool t = d.is_transposed();
        return many(count, [&](WriteRun* runs) {
            to.each([&](size_t k, uint64_t i, uint64_t j) { runs[k] = t ? run_of(j, i, i) : run_of(i, j, j); });
        });
    }
    const auto [lo, hi] = ends(at);
    bool even = nl > 1 && lines[1] > lines[0];
    const uint64_t step = even ? lines[1] - lines[0] : 0;
    for (uint64_t k = 2; even && k < nl; ++k) even = lines[k] - lines[k - 1] == step;
    if (nl == 1 || even) {
        WriteRun r = run_of(lines[0], lo, hi);
        r.stride = step * line / 8, r.count = nl;
        return d.open_write({&r, 1}, bytes, false, cost, nullptr, &edit);
    }
    return many(nl, [&](WriteRun* runs) {
        for (uint64_t k = 0; k < nl; ++k) runs[k] = run_of(lines[k], lo, hi);
    });
}

// The values of a scatter as its loops read them: element (line l, place p) of the target takes value l * line + p * place
// from `first` on (bits: that bit), NumPy's broadcast in the steps (0: an axis of length 1 repeats).
struct Spread {
    uint64_t line = 0, place = 0;
};

// Values x[x0 + k * step], k < n, at places `at` of a stored line.
template <typename T>
void put_line(T* line, const Positions& at, bool run, const T* x, uint64_t x0, uint64_t step) {
    const uint64_t n = at.size();
    x += x0;
    if (run) {
        T* const s = line + at[0];
        if (step == 1) std::memcpy(s, x, n * sizeof(T));
        else if (step == 0) std::fill(s, s + n, *x);
        else
            for (uint64_t k = 0; k < n; ++k) s[k] = x[k * step];
    } else if (step == 0) {
        const T v = *x;
        for (uint64_t k = 0; k < n; ++k) line[at[k]] = v;
    } else if (step == 1) {
        for (uint64_t k = 0; k < n; ++k) line[at[k]] = x[k];
    } else {
        for (uint64_t k = 0; k < n; ++k) line[at[k]] = x[k * step];
    }
}

// The first k < n with past(k), which holds from there on (n: none).
template <typename F>
uint64_t first_past(uint64_t n, const F& past) {
    uint64_t a = 0;
    while (a < n) {
        const uint64_t k = a + (n - a) / 2;
        if (past(k)) n = k;
        else a = k + 1;
    }
    return a;
}
// The places of `p`, strictly rising or falling, that lie in [lo, hi): their first index and the one past the last.
std::pair<uint64_t, uint64_t> places_in(const Positions& p, uint64_t lo, uint64_t hi) {
    const uint64_t n = p.size();
    if (n < 2 || p[1] > p[0]) return {first_past(n, [&](uint64_t k) { return p[k] >= lo; }), first_past(n, [&](uint64_t k) { return p[k] >= hi; })};
    return {first_past(n, [&](uint64_t k) { return p[k] < hi; }), first_past(n, [&](uint64_t k) { return p[k] < lo; })};
}
bool falling(const Positions& p) {
    if (p.step()) return p.step() < 0;
    for (uint64_t k = 1; k < p.size(); ++k)
        if (p[k] >= p[k - 1]) return false;
    return true;
}

// A matrix in a file that a scatter assigns from: `x` (the scatter's own pointer to value 0) as its loops need it. Values that
// the target's stored bytes take in their order come from the stored-rows source, a band of the write's units (lines, places,
// pairs, mask pieces) at a time, the next one read while it is written: x is then good for the band in hand. Others stay whole in
// the mapping. (Made for a file only, and out of line: an assignment in memory asks whether there is one.)
template <typename T>
class AssignedValues {
public:
    using W = std::conditional_t<rules::Rules<T>::is_bool, uint64_t, T>;  // what the storage and the values are made of
    // The write: a mask's pieces, pairs, lines, or a single line's places, from line l0 and place a0 of the storage's lines
    // of `width` W. `rising`: its units lie in the order of the storage's bytes (or the reverse).
    struct Write {
        const Targets& to;
        Positions lines, at;
        Spread spread;
        uint64_t step;  // from a place's, a pair's or a bit's value to the next
        uint64_t l0, a0, width;
        bool rising;
    };

    PYCAUSET_NOINLINE AssignedValues(const MatrixBase& m, const W*& x, const Write& w) : m_(m), x_(x), w_(w) {
        const bool mask = w.to.mask != nullptr, pairs = w.to.paired;
        const uint64_t nl = w.lines.size(), na = w.at.size();
        by_line_ = !mask && !pairs && nl > 1;
        units_ = mask ? w.to.mask->pieces() : by_line_ || pairs ? nl : na;
        // (Bits: in words of their own, so by whole lines.)
        in_order_ = w.rising && (by_line_ ? w.spread.line > (na - 1) * w.spread.place && w.spread.line % kPer == 0
                                          : kPer == 1 && w.step == 1);
    }
    bool in_order() const { return in_order_; }

    // `work`: what two bands may hold. The write has `n` units, unit u's values begin at value first(u) (rising; first(n):
    // their end), and a band begins at a multiple of `step`.
    template <class First>
    void open(uint64_t n, uint64_t step, const First& first, uint64_t work) {
        bool read = in_order_ && first(n) > 0;
        const uint64_t bytes = read ? first(n) * sizeof(W) : m_.shared_mapper()->get_data_size(), most = work / 2 / sizeof(W);
        io::Pieces pieces{{0}};
        for (uint64_t u = 0; read && u < n;) {
            const uint64_t fit = first_past(n - u, [&](uint64_t k) { return first(u + k + 1) - first(u) > most; }) / step * step;
            if (fit == 0) read = u + step >= n && first(n) - first(u) <= most;  // (a line wider than that: in the mapping, as it was)
            bands_.push_back(u);
            u = fit == 0 ? n : u + fit;
            pieces.starts.push_back(first(u) * sizeof(W));
        }
        const access::Layout L = io::pitched_rows(x_, bytes, 1, true);
        const io::Path path = io::path_of(&m_, L, read ? io::Style::Stream : io::Style::Mapped);
        if (!read || !path.by_pieces()) return core::io_ledger::mapped_read(x_, bytes);
        bands_.push_back(n);
        rows_.emplace(L, std::move(pieces), path);
        read_.emplace(*rows_);
    }
    PYCAUSET_NOINLINE void open(uint64_t work) {
        const MaskSelection::Counted* const m = w_.to.mask ? &w_.to.mask->counted() : nullptr;
        const uint64_t step = m && !m->src.own_words() ? m->src.per_row() : 1;  // (a triangle's pieces begin anywhere in a row)
        open(units_, step, [&](uint64_t u) { return m ? m->off[u] : by_line_ ? u * line_values() : u; }, work);
    }
    uint64_t line_values() const { return w_.spread.line / kPer; }  // (W from a line's values to the next's)

    // The band that begins at unit u (of n) in hand: its end.
    PYCAUSET_NOINLINE uint64_t take(uint64_t u, uint64_t n) {
        if (!read_) return n;
        const size_t b = static_cast<size_t>(std::upper_bound(bands_.begin(), bands_.end(), u) - bands_.begin()) - 1;
        hold(b, b + 1);
        return bands_[b + 1];
    }
    // For a write into a copy, which walks the storage up: the values of its bytes from b0 in hand, and where they end (at most b1).
    PYCAUSET_NOINLINE uint64_t until(uint64_t b0, uint64_t b1, uint64_t work) {
        if (!opened_) opened_ = true, open(work);
        if (!read_) return b1;
        const size_t nb = bands_.size() - 1;
        const bool down = nb > 1 && start(bands_[1]) < start(bands_[0]);
        const auto begin = [&](size_t s) { return down ? start(bands_[nb - s] - 1) : start(bands_[s]); };  // band s from below
        const size_t s = std::max<size_t>(first_past(nb, [&](uint64_t k) { return begin(k) > b0 / sizeof(W); }), 1) - 1;
        hold(down ? nb - 1 - s : s, down ? nb - 2 - s : s + 1);
        return s + 1 < nb ? std::min(b1, begin(s + 1) * sizeof(W)) : b1;
    }

private:
    static constexpr uint64_t kPer = rules::Rules<T>::is_bool ? 64 : 1;  // (values a W)
    uint64_t start(uint64_t u) const {  // the W of the storage where unit u begins
        const uint64_t origin = w_.l0 * w_.width + w_.a0;
        if (w_.to.mask) {
            const uint64_t per = w_.to.mask->counted().src.per_row();
            return origin + u / per * w_.width + u % per * MaskBits::kPieceBits;
        }
        if (w_.to.paired) return origin + w_.lines.pair_axis()[u] * w_.width + w_.at.pair_axis()[u];
        return by_line_ ? (w_.l0 + w_.lines[u]) * w_.width : origin + w_.lines[0] * w_.width + w_.at[u];
    }
    void hold(size_t b, size_t next) {
        if (b == in_hand_) return;
        const io::RowPiece q = read_->get(b);
        if (next < rows_->pieces()) read_->prefetch(next);
        in_hand_ = b;
        x_ = reinterpret_cast<const W*>(q.data) - q.r0 / sizeof(W);
    }
    const MatrixBase& m_;
    const W*& x_;
    const Write w_;
    bool by_line_, in_order_, opened_ = false;
    uint64_t units_;
    std::vector<uint64_t> bands_;  // where they begin
    size_t in_hand_ = SIZE_MAX;
    std::optional<io::StoredRows> rows_;
    std::optional<io::StoredRows::Cursor> read_;
};

// The next band [u0, u1) of a write's n units, its values in hand (begin with u0 = u1 = 0): in memory all of them.
template <typename T>
bool next_band(AssignedValues<T>* from, uint64_t n, uint64_t& u0, uint64_t& u1) {
    if (u1 >= n) return false;
    u0 = u1, u1 = from ? from->take(u0, n) : n;
    return true;
}

// A scatter's write into a copy as it is made: its loops' answers by W of the storage (scatter_t's lambdas, by reference).
template <typename W, class Rising, class Ready, class Write>
class PartsEdit final : public core::CopyEdit {
public:
    PartsEdit(const Rising& rising, const Ready& ready, const Write& write) : rising_(rising), ready_(ready), write_(write) {}
    bool by_parts() const override { return rising_(); }
    uint64_t ready(uint64_t b0, uint64_t b1) override { return ready_(b0, b1, work); }
    void write(char* p, uint64_t b0, uint64_t b1) const override {
        write_(reinterpret_cast<W*>(p) - b0 / sizeof(W), b0 / sizeof(W), b1 / sizeof(W));
    }

private:
    const Rising& rising_;
    const Ready& ready_;
    const Write& write_;
};

// Whether `p` is every position of an axis of `dim`, each once, in a run up or down.
bool covers(Positions p, uint64_t dim) { return p.size() == dim && (run_step(p) == 1 || run_step(p) == -1); }

template <typename T>
bool scatter_t(MatrixBase& a, const Targets& to, const ScatterValues& values) {
    constexpr bool kBits = rules::Rules<T>::is_bool;
    using W = std::conditional_t<kBits, uint64_t, T>;  // what the storage and the values are made of
    auto* d = &cls::expect<DenseMatrix<T>>(a);  // scatter_dense checked the structure
    if (d->get_scalar() != std::complex<double>(1.0, 0.0) || (d->is_conjugated() && is_complex_storage_v<T>))
        throw std::logic_error("scatter_dense: the target's view is not folded");
    const DenseMatrix<T>* v = nullptr;
    if (values.matrix) {
        const MatrixBase& vm = *values.matrix;
        if (vm.get_structure() != Structure::DENSE || vm.get_data_type() != a.get_data_type() || !is_plain(vm))
            throw std::logic_error("scatter_dense: values must be a plain dense matrix of the target's dtype");
        v = &cls::expect<DenseMatrix<T>>(vm);
    } else if (!values.scalar) {
        throw std::logic_error("scatter_dense: no values");
    }
    const uint64_t count = to.size();
    if (count == 0) return true;
    const bool mask = to.mask != nullptr, paired = to.paired;
    const Positions rows = mask ? Positions::run(0, to.mask->rows()) : to.rows;
    const Positions cols = mask ? Positions::run(0, to.mask->cols()) : to.cols;
    const uint64_t nr = rows.size(), nc = cols.size();
    if (mask && (nr != d->rows() || nc != d->cols())) throw std::invalid_argument("scatter_dense: the mask's shape");
    if (paired && nr != nc && nr != 1 && nc != 1) throw std::invalid_argument("scatter_dense: positions do not pair");
    check_positions(rows, d->rows(), "scatter_dense");
    check_positions(cols, d->cols(), "scatter_dense");
    // The storage's own lines, whichever way the target lies: one walk for both, the values' steps turned with it.
    const bool t = d->is_transposed();
    Positions lines = t ? cols : rows, at = t ? rows : cols;
    uint64_t nl = lines.size(), na = at.size();
    // (Written whole, the storage a view shares is left and not copied: then the values are not the target itself.)
    const bool whole = !mask && !paired && v != d && !d->is_subview() && covers(lines, d->base_rows()) && covers(at, d->base_cols());

    // A 1 x n value of a column target runs down it (as_column).
    uint64_t value_row;  // from a row of the values to the next, in elements (bits)
    W one{};
    const W* x;
    if constexpr (kBits) {
        one = values.scalar && *static_cast<const bool*>(values.scalar) ? 1 : 0;
        x = v ? v->data(PYCAUSET_READ) : &one, value_row = v ? v->stride_bytes() * 8 : 0;
    } else {
        x = v ? v->data(PYCAUSET_READ) : static_cast<const T*>(values.scalar), value_row = v ? v->cols() : 0;
    }
    const uint64_t vr = v ? v->rows() : 1, vc = v ? v->cols() : 1;
    const uint64_t down = values.as_column ? (vc == 1 ? 0 : 1) : (vr == 1 ? 0 : value_row);
    const uint64_t across = values.as_column || vc == 1 ? 0 : 1;
    const Spread spread = t ? Spread{across, down} : Spread{down, across};
    const auto bit_of = [](const W* s, uint64_t k) {  // bit k of bit values
        if constexpr (kBits) return bit_at(s, k);
        else return false;
    };
    const auto bit = [&](uint64_t k) { return bit_of(x, k); };

    // The window's first line and place in the storage, and a storage line in W.
    uint64_t l0 = 0, a0 = 0, width;
    if constexpr (kBits) width = d->stride_bytes() / 8;
    else l0 = d->row_offset(), a0 = d->col_offset(), width = d->base_cols();
    // By a mask or by pairs: element (l, j) of the storage's lines takes value k. (By value: no reload beside the writes.)
    const uint64_t step = across;
    const auto put_at = [=](W* base, const W* s) {  // (s: the values in hand)
        return [=](uint64_t k, uint64_t l, uint64_t j) {
            if constexpr (kBits) put_bit(base + l * width, j, bit_of(s, k * step));
            else base[l * width + j] = s[k * step];
        };
    };
    // A mask piece's set bits in its line, the first of them value k.
    const auto put_piece = [=, &x](W* line, const MaskSelection::Piece& p, uint64_t k) {
        if constexpr (kBits) put_masked_bits(line, p.first, p.w, p.bits, x, k * step, step);
        else for_each_bit(p.w, p.bits, [line, first = p.first, x = x, step, &k](uint64_t b) { line[first + b] = x[k++ * step]; });
    };
    const uint64_t* const lp = paired ? lines.pair_axis() : nullptr;
    const uint64_t* const ap = paired ? at.pair_axis() : nullptr;
    const auto put_pairs = [=, &x](W* base, size_t k0, size_t k1) {
        const auto put = put_at(base, x);
        const uint64_t *const l = lp, *const a = ap;
        const bool one_line = nl == 1, one_place = na == 1;
        for (size_t k = k0; k < k1; ++k) put(k, l[one_line ? 0 : k], a[one_place ? 0 : k]);
    };
    const bool run = at.is_run();
    // (Bits written whole: a line's last word and its padding, zeros before its values.)
    std::pair<uint64_t, uint64_t> whole_line{};  // (the W of a line that its places lie in: held(), below)
    const auto pad = [&](W* line, uint64_t w1) {
        if constexpr (kBits)
            if (whole && w1 == width) std::fill(line + word_of(d->base_cols()), line + width, uint64_t{0});
    };
    // Places `places` of line k, from the p0-th of the line's on.
    const auto put = [&](W* line, const Positions& places, uint64_t k, uint64_t p0) {
        const uint64_t x0 = k * spread.line + p0 * spread.place;
        if constexpr (!kBits) put_line(line, places, run, x, x0, spread.place);
        else if (run && spread.place == 1) copy_bits(line, places[0], x, x0, places.size());
        else if (run && spread.place == 0) fill_bits(line, places[0], places.size(), bit(x0));
        else put_bits(line, places.size(), [&](uint64_t p) { return places[p]; }, [&](uint64_t p) { return bit(x0 + p * spread.place); });
    };
    const auto lines_at = [&](W* const base, size_t q0, size_t q1) {  // lines [q0, q1), line 0's first place at `base`
        if constexpr (!kBits)
            if (na == 1) {  // a place of each line
                const uint64_t j = at[0];
                const W* const s = x;
                for (size_t k = q0; k < q1; ++k) base[lines[k] * width + j] = s[k * spread.line];
                return;
            }
        // Values read down their columns (a turned target's): 64 places of 64 lines at a time.
        const uint64_t tile = spread.place > 1 ? 64 : na;
        for (uint64_t k0 = q0; k0 < q1; k0 += 64)
            for (uint64_t p0 = 0; p0 < na; p0 += tile) {
                const Positions places = at.part(p0, std::min(tile, na - p0));
                for (uint64_t k = k0; k < std::min<uint64_t>(q1, k0 + 64); ++k) {
                    W* const line = base + lines[k] * width;
                    if (p0 == 0) pad(line, whole_line.second);
                    put(line, places, k, p0);
                }
            }
    };

    // The write into a copy as it is made (core::CopyEdit), by W of the storage.
    const uint64_t dl = t ? d->cols() : d->rows(), da = t ? d->rows() : d->cols();  // the window's lines, and places in one
    constexpr uint64_t kPer = kBits ? 64 : 1;                                     // (places a W)
    // The window's lines that W [w0, w1) hold any of, and the places of its line l that lie there.
    const auto lines_of = [&](uint64_t w0, uint64_t w1) {
        const uint64_t lo = std::max(w0 / width, l0) - l0, hi = std::min((w1 + width - 1) / width, l0 + dl);
        return std::pair<uint64_t, uint64_t>(lo, std::max(hi, l0 + lo) - l0);
    };
    const auto places_of = [&](uint64_t l, uint64_t w0, uint64_t w1) {
        const uint64_t start = (l0 + l) * width + a0;
        const uint64_t lo = w0 > start ? std::min((w0 - start) * kPer, da) : 0;
        return std::pair<uint64_t, uint64_t>(lo, w1 > start ? std::max(std::min((w1 - start) * kPer, da), lo) : lo);
    };
    const auto rising = [&] {
        if (mask) return !t;
        if (paired) return nl == na && increasing(lp, ap, nl);
        return (increasing(lines) || falling(lines)) && (increasing(at) || falling(at));
    };
    std::unique_ptr<AssignedValues<T>> from;
    if (v && !v->require_mapper()->is_heap()) [[unlikely]]
        from = std::make_unique<AssignedValues<T>>(
            *v, x, typename AssignedValues<T>::Write{to, lines, at, spread, mask || paired ? step : spread.place, l0, a0, width, rising()});
    const auto ready = [&](uint64_t b0, uint64_t b1, uint64_t work) {  // (a mask is readable a band of its rows at a time)
        if (from) b1 = from->until(b0, b1, work);
        if (!mask) return b1;
        const auto [i0, i1] = lines_of(b0 / sizeof(W), b1 / sizeof(W));
        const uint64_t end = i0 < i1 ? to.mask->counted().src.prepare_rows(i0, i1) : i1;
        return end == i1 ? b1 : (l0 + end) * width * sizeof(W);
    };
    const auto write = [&](W* storage, uint64_t w0, uint64_t w1) {
        W* const base = storage + l0 * width + a0;
        const auto [l, l_end] = lines_of(w0, w1);
        if (mask) {
            const MaskSelection::Counted& m = to.mask->counted();
            const uint64_t per = m.src.per_row();
            for (uint64_t i = l; i < l_end; ++i) {
                const std::pair<uint64_t, uint64_t> j = places_of(i, w0, w1);
                const uint64_t first = m.src.piece(i * per).first;
                for (uint64_t p = i * per + (j.first > first ? (j.first - first) / MaskBits::kPieceBits : 0); p < (i + 1) * per; ++p) {
                    MaskSelection::Piece q = m.src.piece(p);
                    if (q.bits == 0 || q.first >= j.second) break;
                    if (m.off[p] == m.off[p + 1]) continue;
                    q.bits = std::min(q.bits, j.second - q.first);
                    const uint64_t from = j.first > q.first ? std::min(j.first - q.first, q.bits) : 0;
                    uint64_t k = m.off[p] + mask_row_count(q.w, from);
                    if (from == 0) put_piece(base + i * width, q, k);
                    else for_each_bit(q.w, from, q.bits, [&, put = put_at(base, x)](uint64_t b) { put(k++, i, q.first + b); });
                }
            }
        } else if (paired) {
            const auto before = [&](uint64_t w) {  // the pairs that lie before W w
                return first_past(nl, [&](uint64_t k) { return (l0 + lp[k]) * width + a0 + ap[k] / kPer >= w; });
            };
            put_pairs(base, before(w0), before(w1));
        } else {
            auto [k0, k1] = places_in(lines, l, l_end);
            const auto cut = [&](uint64_t k) {  // whether line k has places outside: those inside are written here then
                const auto [j0, j1] = places_of(lines[k], w0, w1);
                if (j0 == 0 && j1 == da) return false;
                const auto [p0, p1] = places_in(at, j0, j1);
                if (p0 < p1) put(base + lines[k] * width, at.part(p0, p1 - p0), k, p0);
                return true;
            };
            if (k0 < k1 && cut(k0)) ++k0;
            if (k0 < k1 && cut(k1 - 1)) --k1;
            if (k0 < k1) lines_at(base, k0, k1);
        }
    };
    PartsEdit<W, decltype(rising), decltype(ready), decltype(write)> edit(rising, ready, write);
    // (Opened after the values are read: a pending one is computed there, and stopped by Ctrl-C it leaves the target as it was.)
    const MatrixBase* const read[] = {v};
    PersistentObject::Left left;
    const bool bands = from && from->in_order();
    const core::Plan plan = open_scatter(*d, to, lines, at, count, whole,
                                         EntryCost(std::span(read, v ? 1 : 0), bands ? band_walk_bytes(*v) : 0, bands ? Work::wanted : Work::needed), left, edit);
    if (edit.done) return true;
    io::Stored out(*d, whole);

    auto cells = [&] {
        if constexpr (kBits) return out.bits();
        else return out.rows<T>();
    }();

    if (mask || paired) {
        if (from) from->open(plan.working());
        W* const base = cells.flat(0, 0) + l0 * width + a0;
        // Values [k0, k1) written in bytes `part` of lines [lo, hi). Anywhere in the storage (a transposed target's) a page
        // is counted once, not again for each of its values: their share of the storage's pages.
        const auto reach = [&](uint64_t lo, uint64_t hi, uint64_t k0, uint64_t k1, std::pair<uint64_t, uint64_t> part, bool anywhere) {
            const double pages = static_cast<double>(d->require_mapper()->get_data_size()) / 4096 + 1;
            const double share = anywhere ? std::min(1.0, pages / static_cast<double>(count)) : 1.0;
            const auto places = [&](uint64_t k) { return share < 1.0 ? static_cast<uint64_t>(static_cast<double>(k) * share) : k; };
            WriteRun r = lines_run(*d, lo, lo, 1, part);
            r.bytes += (hi - 1 - lo) * width * sizeof(W), r.stride = 0;  // (one run over the lines)
            out.wrote(r, places(k1) - places(k0));
        };
        const auto line_of = line_part(*d, Positions::run(0, t ? d->rows() : d->cols()));
        const uint64_t all = t ? d->cols() : d->rows();
        if (mask) {  // its set bits in order, rows in parallel (but bits where two pieces share a word: a transposed target's)
            MaskSelection::Counted& m = to.mask->counted();
            for (uint64_t u0 = 0, u1 = 0; next_band(from.get(), m.src.pieces(), u0, u1);) {
                const auto put = put_at(base, x);
                fill_pieces(m.src, m.off, [&](const MaskSelection::Piece& p, uint64_t q0, uint64_t q1, const auto& fill) {
                    if (t) {
                        fill([=](uint64_t k, uint64_t i, uint64_t j) { put(k, j, i); });
                        return reach(0, all, q0, q1, line_of, true);
                    }
                    put_piece(base + p.i * width, p, q0);
                    reach(p.i, p.i + 1, q0, q1, line_part(*d, Positions::run(p.first, p.bits)), false);
                }, /*in_order=*/kBits && (t || !m.src.own_words()), u0, u1);
            }
            return true;
        }
        const auto body = [&](size_t k0, size_t k1) { put_pairs(base, k0, k1); };
        // Increasing pairs do not repeat: written in parallel. Else in order (the last of repeated positions wins, as
        // NumPy). Bits on one thread: pairs share words. (Which lines they reach is not asked: a pass over their list.)
        if (!kBits && nr == nc && increasing(rows.pair_axis(), cols.pair_axis(), count))
            for (uint64_t u0 = 0, u1 = 0; next_band(from.get(), count, u0, u1);)
                ParallelBlocks(u1 - u0, 1, [&](size_t a, size_t b) {
                    const size_t k0 = u0 + a, k1 = u0 + b;
                    body(k0, k1);
                    if (t) reach(0, all, k0, k1, line_of, true);
                    else reach(lp[k0], lp[k1 - 1] + 1, k0, k1, line_of, false);
                });
        else {
            for (uint64_t u0 = 0, u1 = 0; next_band(from.get(), count, u0, u1);) body(u0, u1);
            reach(0, all, 0, count, line_of, true);
        }
        return true;
    }

    // Whole lines one after another, of one value or of values that lie so too, are one long line.
    if constexpr (!kBits)
        if (nl > 1 && run && na == width && spread.place == (spread.line ? 1u : 0u) && spread.line == spread.place * na && lines.is_run())
            lines = Positions::run(lines[0], 1), at = Positions::run(0, nl * na), na *= nl, nl = 1;

    // A grid, a part of a line at a time: whole lines, or pieces of kPiece places where a line is the whole work (a
    // vector's v[::2] = w; one thread: 10^6 int8 1.7 ms, NumPy 0.15) or the writer holds what it is given (a file written
    // whole and once). Pieces need places that do not repeat; bits' pieces begin in a word of their own.
    constexpr uint64_t kPiece = uint64_t{1} << 15;
    const uint64_t parts = (nl == 1 || !out.direct()) && na >= 2 * kPiece && (whole || increasing(at) || falling(at)) ? (na + kPiece - 1) / kPiece : 1;
    const auto begin = [&](uint64_t q) -> uint64_t {  // part q's first place
        uint64_t k = q * kPiece;
        if (q == 0 || q >= parts) return q == 0 ? 0 : na;
        if constexpr (kBits)
            for (const uint64_t before = word_of(at[k - 1]); k < na && word_of(at[k]) == before;) ++k;
        return std::min(k, na);
    };
    // The line's W that places [p0, p1) lie in (a line written whole takes its padding too).
    const auto held = [&](uint64_t p0, uint64_t p1) -> std::pair<uint64_t, uint64_t> {
        const auto [lo, hi] = parts == 1 ? ends(at) : rising_pair(at[p0], at[p1 - 1]);
        if constexpr (!kBits) return {a0 + lo, a0 + hi + 1};
        else return {word_of(lo), whole && hi + 1 == d->base_cols() ? width : word_of(hi) + 1};
    };
    whole_line = held(0, na);
    const auto part = [&](uint64_t k, uint64_t q) {
        const uint64_t p0 = begin(q), p1 = begin(q + 1);
        if (p0 >= p1) return;
        const auto [w0, w1] = parts == 1 ? whole_line : held(p0, p1);
        const uint64_t first = (l0 + lines[k]) * width;
        W* const s = cells.flat(first + w0, w1 - w0) - w0;  // (the line's first W)
        pad(s, w1);
        put(s + a0, at.part(p0, p1 - p0), k, p0);
        if (!out.direct()) cells.put_flat(s + w0, first + w0, w1 - w0);
    };
    // (The writer's pieces: whole lines that follow one another go to it together, 256 KiB at a time. A matrix of
    // 4,000,000 x 1 went a line at a time: 727 ms, 74 as one.)
    const uint64_t together = whole && nl > 1 ? std::max<uint64_t>((uint64_t{1} << 18) / (width * sizeof(W)), 1) : 1;
    const auto body = [&](size_t q0, size_t q1) {
        if (parts == 1 && out.direct()) return lines_at(cells.flat(l0 * width + a0, 0), q0, q1);
        if (parts > 1 || together == 1) {
            for (size_t q = q0; q < q1; ++q) part(q / parts, q % parts);
            return;
        }
        for (size_t k0 = q0; k0 < q1; k0 += together) {
            const size_t k1 = std::min<size_t>(q1, k0 + together);
            const uint64_t lo = std::min(lines[k0], lines[k1 - 1]), first = (l0 + lo) * width, len = (k1 - k0) * width;
            W* const s = cells.flat(first, len);
            lines_at(s - lo * width + a0, k0, k1);
            cells.put_flat(s, first, len);
        }
    };
    const auto work = [&](size_t q0, size_t q1) {
        body(q0, q1);
        if (!out.direct()) return;
        const auto [lo, hi] = rising_pair(lines[q0 / parts], lines[(q1 - 1) / parts]);
        const uint64_t p0 = parts == 1 ? 0 : begin(q0), p1 = parts == 1 ? na : begin(q1);
        const auto [w0, w1] = parts == 1 ? whole_line : held(p0, p1);
        out.wrote(lines_run(*d, lo, hi, parts == 1 ? q1 - q0 : 1, {w0 * sizeof(W), w1 * sizeof(W)}), p1 - p0);
    };
    const uint64_t a_part = parts == 1 ? na : kPiece;  // (a run of bits is written a word at a time)
    // (A part of a file that does not stay in memory waits for its pages, however few its places: one column of 54,000 rows
    // took 17 s on one thread, ten took 2.3 s on all.)
    const MemoryMapper& stored = *d->require_mapper();
    const uint64_t waits = !stored.is_heap() && stored.get_data_size() >= core::explicit_read_min_bytes() ? 4096 / sizeof(W) : 0;
    const bool side_by_side = nl == 1 || whole || increasing(lines);
    if (from) from->open(nl * parts, nl == 1 ? 1 : parts, [&](uint64_t q) { return nl == 1 ? begin(q) * spread.place : q / parts * from->line_values(); },
                         plan.working());
    for (uint64_t u0 = 0, u1 = 0; next_band(from.get(), nl * parts, u0, u1);) {
        if (side_by_side)
            ParallelBlocks(u1 - u0, std::max(waits, kBits && run && spread.place <= 1 ? words_of(a_part) : a_part),
                           [&](size_t a, size_t b) { work(u0 + a, u0 + b); });
        else work(u0, u1);
    }
    out.finish(), left.done();
    return true;
}

// ---------------------------------------------------------------- shapes

// a's values with the elements outside lo <= j - i <= hi set to zero (lo, hi already clamped to
// [-rows - 1, cols + 1]): the copy, then each row's two outer runs zeroed.
template <typename T>
void banded(const MatrixBase& a, Positions rows, Positions cols, int64_t lo, int64_t hi, DenseMatrix<T>& out) {
    rows_matrix<T>(a, rows, cols, cols.size(), out);
    const int64_t nc = static_cast<int64_t>(cols.size());
    auto kept = [=](size_t i, uint64_t& b, uint64_t& e) {
        const int64_t first = std::clamp<int64_t>(static_cast<int64_t>(i) + lo, 0, nc);
        b = static_cast<uint64_t>(first);
        e = static_cast<uint64_t>(std::clamp<int64_t>(static_cast<int64_t>(i) + hi + 1, first, nc));
    };
    const uint64_t n = cols.size();
    if constexpr (rules::Rules<T>::is_bool) {
        uint64_t* w = out.data(PYCAUSET_RAW);
        const uint64_t stride = out.stride_bytes() / 8;
        ParallelBlocks(rows.size(), n / 64 + 1, [&](size_t r0, size_t r1) {
            for (size_t i = r0; i < r1; ++i) {
                uint64_t b = 0, e = 0;
                kept(i, b, e);
                fill_bits(w + i * stride, 0, b, false);
                fill_bits(w + i * stride, e, n - e, false);
            }
        });
    } else {
        T* d = out.data(PYCAUSET_RAW);
        ParallelBlocks(rows.size(), n, [&](size_t r0, size_t r1) {
            for (size_t i = r0; i < r1; ++i) {
                uint64_t b = 0, e = 0;
                kept(i, b, e);
                std::memset(static_cast<void*>(d + i * n), 0, b * sizeof(T));  // zero bits: 0 in every dtype
                std::memset(static_cast<void*>(d + i * n + e), 0, (n - e) * sizeof(T));
            }
        });
    }
}

}  // namespace

// ---------------------------------------------------------------- entry points

std::unique_ptr<MatrixBase> gather_dense(const MatrixBase& a, Positions rows, Positions cols, LoopRunner run) {
    check_positions(rows, a.rows(), "gather_dense");
    check_positions(cols, a.cols(), "gather_dense");
    if (a.get_structure() != Structure::DENSE) return nullptr;
    return gathered<MatrixBase>(a, rows.size(), cols.size(), [&](auto tag, auto& out) {
        using T = typename decltype(tag)::type;
        const auto* d = &cls::expect<DenseMatrix<T>>(a);
        debug_trace::set_last("gather_dense");
        if constexpr (rules::Rules<T>::is_bool) grid_bits(*d, rows, cols, run, out);
        else grid_dense<T>(*d, rows, cols, run, out);
    });
}

std::unique_ptr<VectorBase> gather_dense_points(const MatrixBase& a, Positions rows, Positions cols, uint64_t count,
                                                LoopRunner run) {
    check_positions(rows, a.rows(), "gather_dense_points");
    check_positions(cols, a.cols(), "gather_dense_points");
    if (count > 0 && ((rows.size() != 1 && rows.size() < count) || (cols.size() != 1 && cols.size() < count)))
        throw std::invalid_argument("gather_dense_points: fewer positions than values");
    if (a.get_structure() != Structure::DENSE) return nullptr;
    return gathered<VectorBase>(a, 1, count, [&](auto tag, auto& out) {
        using T = typename decltype(tag)::type;
        if (points_pieces<T>(a, rows, cols, count, out)) return;
        const auto* d = &cls::expect<DenseMatrix<T>>(a);
        debug_trace::set_last("gather_dense_points");
        points_dense<T>(*d, rows, cols, count, run, out);
    });
}

std::unique_ptr<VectorBase> gather_dense_line(const MatrixBase& a, bool row_fixed, uint64_t fixed, int64_t start,
                                              int64_t step, uint64_t count, LoopRunner run) {
    const uint64_t len = row_fixed ? a.cols() : a.rows();
    if (fixed >= (row_fixed ? a.rows() : a.cols()) ||
        (count > 0 && (start < 0 || static_cast<uint64_t>(start) >= len ||
                       start + static_cast<int64_t>(count - 1) * step < 0 ||
                       static_cast<uint64_t>(start + static_cast<int64_t>(count - 1) * step) >= len)))
        throw std::out_of_range("gather_dense_line: position out of range");
    if (a.get_structure() != Structure::DENSE) return nullptr;
    return gathered<VectorBase>(a, 1, count, [&](auto tag, auto& out) {
        using T = typename decltype(tag)::type;
        const auto* d = &cls::expect<DenseMatrix<T>>(a);
        debug_trace::set_last("gather_dense_line");
        if constexpr (rules::Rules<T>::is_bool) line_bits(*d, row_fixed, fixed, start, step, count, run, out);
        else line_dense<T>(*d, row_fixed, fixed, start, step, count, run, out);
    });
}

namespace values {

void bit_words(const MatrixBase& a, uint64_t* out, uint64_t stride) {
    bits_into(a, Positions::run(0, a.rows()), Positions::run(0, a.cols()), BitSink{out, stride, a.cols()});
}

void bit_words(const MatrixBase& a, DenseMatrix<bool>& out) { bit_words(a, out.data(PYCAUSET_RAW), out.stride_bytes() / 8); }

}  // namespace values

std::unique_ptr<MatrixBase> gather_rows(const MatrixBase& a, Positions rows, Positions cols) {
    check_positions(rows, a.rows(), "gather_rows");
    check_positions(cols, a.cols(), "gather_rows");
    return gathered<MatrixBase>(a, rows.size(), cols.size(), [&](auto tag, auto& out) {
        debug_trace::set_last("gather_rows");
        rows_matrix<typename decltype(tag)::type>(a, rows, cols, cols.size(), out);
    });
}

std::unique_ptr<VectorBase> gather_rows_points(const MatrixBase& a, Positions rows, Positions cols) {
    if (rows.size() != cols.size()) throw std::invalid_argument("gather_rows_points: as many rows as columns");
    check_positions(rows, a.rows(), "gather_rows_points");
    check_positions(cols, a.cols(), "gather_rows_points");
    return gathered<VectorBase>(a, 1, rows.size(), [&](auto tag, auto& out) {
        using T = typename decltype(tag)::type;
        if (points_pieces<T>(a, rows, cols, rows.size(), out)) return;
        debug_trace::set_last("gather_rows_points");
        points_rows<T>(a, rows, cols, rows.size(), out);
    });
}

std::unique_ptr<VectorBase> gather_rows_flat(const MatrixBase& a, Positions rows, Positions cols) {
    check_positions(rows, a.rows(), "gather_rows_flat");
    check_positions(cols, a.cols(), "gather_rows_flat");
    return gathered<VectorBase>(a, 1, rows.size() * cols.size(), [&](auto tag, auto& out) {
        debug_trace::set_last("gather_rows");
        rows_vector<typename decltype(tag)::type>(a, rows, cols, out);
    });
}

std::span<const uint64_t> IndexResult::row_positions() const {
    return {count ? reinterpret_cast<const uint64_t*>(cls::expect<DenseVector<int64_t>>(*rows).data(PYCAUSET_READ)) : nullptr, count};
}
std::span<const uint64_t> IndexResult::col_positions() const {
    return {count ? reinterpret_cast<const uint64_t*>(cls::expect<DenseVector<int64_t>>(*cols).data(PYCAUSET_READ)) : nullptr, count};
}

IndexResult index_positions(const MatrixBase& a, IndexForm form) { return positions_of(a, form); }
IndexResult index_positions(const MaskRows& m, IndexForm form) { return positions_of(m, form); }

std::unique_ptr<VectorBase> gather_dense_masked(const MatrixBase& a, const MatrixBase& mask) {
    return masked(a, mask, mask.rows(), mask.cols());
}
std::unique_ptr<VectorBase> gather_dense_masked(const MatrixBase& a, const MaskRows& mask) {
    return masked(a, mask, mask.rows, mask.cols);
}

bool scatter_dense(MatrixBase& a, const Targets& to, const ScatterValues& values) {
    bool done = false;
    dense_typed(a, [&](auto tag) {
        debug_trace::set_last("scatter_dense");
        done = scatter_t<typename decltype(tag)::type>(a, to, values);
    });
    return done;
}

std::unique_ptr<MatrixBase> gather_reshaped(const MatrixBase& a, uint64_t rows, uint64_t cols) {
    if (rows * cols != a.rows() * a.cols() || (rows != 0 && cols > UINT64_MAX / rows))
        throw std::invalid_argument("gather_reshaped: the new shape must hold as many elements");
    return gathered<MatrixBase>(a, rows, cols, [&](auto tag, auto& out) {
        debug_trace::set_last("gather_reshaped");
        rows_matrix<typename decltype(tag)::type>(a, Positions::run(0, a.rows()), Positions::run(0, a.cols()), cols, out);  // (the flat order)
    });
}

std::unique_ptr<MatrixBase> gather_band(const MatrixBase& a, int64_t lo, int64_t hi) {
    const int64_t nr = static_cast<int64_t>(a.rows()), nc = static_cast<int64_t>(a.cols());
    lo = std::clamp<int64_t>(lo, -nr - 1, nc + 1);
    hi = std::clamp<int64_t>(hi, -nr - 1, nc + 1);
    return gathered<MatrixBase>(a, a.rows(), a.cols(), [&](auto tag, auto& out) {
        debug_trace::set_last("gather_band");
        banded<typename decltype(tag)::type>(a, Positions::run(0, a.rows()), Positions::run(0, a.cols()), lo, hi, out);
    });
}

std::unique_ptr<MatrixBase> gather_flipped(const MatrixBase& a, bool rows, bool cols) {
    const auto axis = [](uint64_t n, bool reversed) -> Positions { return reversed && n ? StepAxis{n - 1, -1, n} : StepAxis{0, 1, n}; };
    return gather_rows(a, axis(a.rows(), rows), axis(a.cols(), cols));
}

std::unique_ptr<VectorBase> gather_flat(const MatrixBase& a) {
    return gather_rows_flat(a, Positions::run(0, a.rows()), Positions::run(0, a.cols()));
}

std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, Positions rows, uint64_t c0, uint64_t width) {
    const DataType dt = a.get_data_type();
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || (a.is_conjugated() && is_complex_dtype(dt))) return nullptr;
    if (c0 + width > a.cols()) throw std::out_of_range("window_copy: columns out of range");
    check_positions(rows, a.rows(), "window_copy");
    debug_trace::set_last("window_copy");
    return gather_rows(a, rows, Positions::run(c0, width));  // rows read in bulk in a's own type (bits: as words)
}

std::unique_ptr<MatrixBase> packed_principal_window(const MatrixBase& m, uint64_t a, uint64_t len) {
    const Structure st = m.get_structure();
    const DataType dt = m.get_data_type();
    if (!is_packed_triangle(st) || dt == DataType::BIT || cls::bit_view(m) ||
        cls::closure(m) || m.is_subview() || (st == Structure::TRIANGULAR && m.is_transposed()) || len == 0 ||
        a + len > m.rows() || !m.shared_mapper() || m.shared_mapper()->is_pending())
        return nullptr;
    const auto* src = &cls::expect<TriangularMatrixBase>(m);
    const core::Shape shape{len, len, dt, st, cls::stored_diagonal(m)};
    EntryCost cost({});  // (m's window read, not all of it)
    const core::StoreId id = cost.returned("result", shape, core::How::Once);  // (rows written whole, padding included)
    core::Plan plan = entry_plan(cost);
    auto out = plan.make(id);
    const bool diag = st != Structure::TRIANGULAR || shape.has_diagonal;
    const uint64_t esize = visit_dtype(dt, [](auto tag) -> uint64_t { return sizeof(typename decltype(tag)::type); });
    io::Stored res(*out, /*whole=*/true);
    const access::Layout& to = res.layout();
    const uint64_t total = out->require_mapper()->get_data_size();
    const MemoryMapper& sm = *m.require_mapper();
    const access::Layout from = access::packed_layout(*src, esize, sm.get_data(PYCAUSET_READ), sm.get_data_size(), false);
    auto end_of = [&](uint64_t i) { return to.offset(i + 1); };
    debug_trace::set_last("gather.packed_principal_window");
    // Parts of about equal bytes (rows shrink), each row's span written whole (its padding zeros).
    const uint64_t parts = std::min<uint64_t>(len, 256);
    std::vector<uint64_t> cut{0};
    for (uint64_t i = 0, k = 1; i < len && k < parts; ++i)
        if (end_of(i) * parts >= total * k) {
            cut.push_back(i + 1);
            while (k < parts && end_of(i) * parts >= total * k) ++k;
        }
    if (cut.back() != len) cut.push_back(len);
    auto from_of = [&](uint64_t i) { return from.stored_row(a + i).ptr; };
    auto bytes_of = [&](uint64_t i) { return (len - i - (diag ? 0 : 1)) * esize; };  // the window's part of row a + i
    ParallelFor(0, cut.size() - 1, [&](size_t p) {
        if (from.file) access::ask_piece(from, {a, a + len, a, a + len}, {a + cut[p], a + cut[p + 1], false});  // (the part's runs in one request)
        // The part's whole rows, each its window's values and then zeros to the row's end (padding).
        const io::Span s = res.write({cut[p], cut[p + 1]});
        for (uint64_t i = cut[p]; i < cut[p + 1]; ++i) {
            char* o = s.p + (to.offset(i) - to.offset(cut[p]));
            const uint64_t bytes = bytes_of(i);
            std::memcpy(o, from_of(i), bytes);
            std::memset(o + bytes, 0, end_of(i) - to.offset(i) - bytes);
        }
        res.done(s);
    });
    res.finish();
    out->set_scalar(m.get_scalar());
    out->set_conjugated(m.is_conjugated());
    out->set_transposed(m.is_transposed());
    return out;
}

}  // namespace pycauset
