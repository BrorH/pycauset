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
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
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

// Consecutive positions p[0], p[0] + 1, ...: one memcpy instead of a gather.
bool is_run(Positions p) {
    for (size_t k = 1; k < p.size(); ++k)
        if (p[k] != p[0] + k) return false;
    return !p.empty();
}

// +1 for an increasing run (is_run), -1 for a decreasing one (p[k] = p[0] - k: a flip), 0 otherwise.
int run_step(Positions p) {
    if (is_run(p)) return 1;
    for (size_t k = 1; k < p.size(); ++k)
        if (p[k] + k != p[0]) return 0;
    return p.size() > 1 ? -1 : 0;
}

void check_positions(Positions p, uint64_t dim, const char* what) {
    uint64_t top = 0;  // the largest position (no branch per element: the loop vectorizes)
    for (const uint64_t x : p) top = std::max(top, x);
    if (!p.empty() && top >= dim) throw std::out_of_range(std::string(what) + ": position out of range");
}

// Strictly increasing positions (no two equal: pieces of them can be written in parallel).
bool increasing(Positions p) {
    bool up = true;
    for (size_t k = 1; k < p.size(); ++k) up &= p[k] > p[k - 1];
    return up;
}

inline bool bit_of(const uint64_t* words, uint64_t b) { return ((words[b >> 6] >> (b & 63)) & 1u) != 0; }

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
// band writer's loop it ran 2.3x slower (GCC 13 -O3; A.T[p] at n = 3,000: 10 ms -> 23 ms).
template <typename T>
PYCAUSET_NOINLINE void transposed_rows(const T* base, uint64_t bc, const uint64_t* rp, uint64_t nr, const uint64_t* cp, uint64_t nc,
                     T* dst) {
    constexpr uint64_t kTile = 32;
    for (uint64_t r0 = 0; r0 < nr; r0 += kTile) {
        const uint64_t r1 = std::min(nr, r0 + kTile);
        for (uint64_t c0 = 0; c0 < nc; c0 += kTile) {
            const uint64_t c1 = std::min(nc, c0 + kTile);
            for (uint64_t c = c0; c < c1; ++c) {
                const T* __restrict s = base + cp[c] * bc;
                T* __restrict d = dst + c;
                for (uint64_t r = r0; r < r1; ++r) d[r * nc] = s[rp[r]];
            }
        }
    }
}

// get(i, j) reads storage (row_offset + i, col_offset + j), swapped when transposed: base points
// at (row_offset, col_offset), `bc` storage columns a row.
template <typename T>
std::unique_ptr<MatrixBase> grid_dense(const DenseMatrix<T>& a, Positions rows, Positions cols, LoopRunner run) {
    const uint64_t nr = rows.size(), nc = cols.size();
    std::unique_ptr<DenseMatrix<T>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseMatrix<T>>(nr, nc, std::string());
    }
    out->set_scalar(a.get_scalar());
    out->set_conjugated(a.is_conjugated());
    if (nr == 0 || nc == 0) return out;
    const auto pin = a.shared_mapper();  // the storage stays alive while the loop runs
    const uint64_t bc = a.base_cols();
    const T* base = a.data(PYCAUSET_READ) + a.row_offset() * bc + a.col_offset();
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    // The result's rows in bands through the shared band writer (io::write_rows): past the memory
    // each stripe one explicit write, not dirty mapped pages.
    if (!a.is_transposed()) {
        const bool contiguous = is_run(cols);
        // A contiguous row is one memcpy: its work is its 8-byte words (int8 A[idx] of 64 rows of
        // 2,048 went to the pool as 2^17 elements: 90 us, NumPy's single-threaded copy 22).
        const uint64_t work = contiguous ? (nc * sizeof(T) + 7) / 8 : nc;
        run_loop(run, nr * nc, [&] {
            io::write_rows<T>(*out, work, [&](uint64_t i0, uint64_t i1, T* dst) {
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
        const bool walk = is_run(cols) && mp && !mp->is_pending() && pitch > 0;
        const uint64_t at0 = static_cast<uint64_t>(base + cp[0] * bc - a.data(PYCAUSET_READ)) * sizeof(T);
        const std::optional<io::Walk> by = walk ? io::walk_of(a, a.data(PYCAUSET_READ), at0, nc * pitch) : std::nullopt;
        const bool ordered = std::is_sorted(rp, rp + nr) || std::is_sorted(rp, rp + nr, std::greater<>());
        if (ordered && !by) {
            // Rows in order (A.T[::2], A.T[::-3], a slice) of a source in memory: a band's rows in
            // 32 x 32 tiles (the writes down a tile's columns stay in cache; a band of 32 rows at
            // least, or a stored row's line was read a band of rows at a time).
            constexpr uint64_t kTile = 32;
            run_loop(run, nr * nc, [&] {
                io::write_rows<T>(*out, nc, kTile, [&](uint64_t i0, uint64_t i1, T* dst) {
                    transposed_rows<T>(base, bc, rp + i0, i1 - i0, cp, nc, dst);
                });
            });
            return out;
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
            io::Stored s(*out, /*whole=*/true);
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
                std::sort(o.begin(), o.begin() + m, [&](uint64_t x, uint64_t y) { return rp[i0 + x] < rp[i0 + y]; });
                const io::Span sp = s.write({i0, i1});
                T* const dst = reinterpret_cast<T*>(sp.p);
                // Output columns [c0, c1): stored row cols[c] at s0 + (cols[c] - cols[c0]) * bc (a
                // piece of a run) or at base + cols[c] * bc (s0 null).
                auto columns = [&](uint64_t c0, uint64_t c1, const T* s0) {
                    ParallelBlocks((m + kTile - 1) / kTile, kTile * (c1 - c0), [&](size_t b0, size_t b1) {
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
                if (by && band.rows >= nr) {
                    const access::Layout L = io::pitched_rows(a.data(PYCAUSET_READ), mp->get_data_size() / pitch, pitch, true);
                    io::StoredRows(L, io::pieces_by_bytes(L, first, first + nc, 1, uint64_t{16} << 20), io::Passes::once, {},
                                   by->explicit_route())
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
    return out;
}

// f(tag) with the dtype tag of a dense storage `a` (f then takes it as its DenseMatrix<T>:
// cls::expect); nothing for any other structure. The gathers' and scatters' one dense question.
template <class F>
void dense_typed(const MatrixBase& a, F&& f) {
    if (a.get_structure() == Structure::DENSE) visit_dtype(a.get_data_type(), f);
}

// The call's plan of a gather entry (E4 site 31): a's record and a rows x cols result
// of a's dtype (pycauset::entry_plan). gathered() makes it before its kernel; the mask gather once
// it has counted its values.
inline core::Plan gather_plan(const char* name, const MatrixBase& a, uint64_t rows, uint64_t cols) {
    const MatrixBase* const in[] = {&a};
    work::add(double(rows) * double(cols), work::Route::gather);  // (the values gathered: core/WorkCount.hpp)
    return entry_plan(name, in, result_bytes_of(rows, cols, a.get_data_type(), Structure::DENSE));
}

// ---------------------------------------------------------------- dense points (1-D results)

// A new uninitialised dense vector of `count` values gathered from `a`, a's view kept on it, or
// with the integer factor `k` returned for the caller to fold in (k != 1: folded_int_factor).
template <typename T>
std::unique_ptr<DenseVector<T>> points_out(const DenseMatrix<T>& a, uint64_t count, int64_t& k) {
    std::unique_ptr<DenseVector<T>> out;
    {
        UninitializedStorage u;  // every element is written by the caller
        out = std::make_unique<DenseVector<T>>(count, std::string());
    }
    k = folded_int_factor<T>(a);
    if (k == 1) {
        out->set_scalar(a.get_scalar());
        out->set_conjugated(a.is_conjugated());
    }
    return out;
}

template <typename T>
std::unique_ptr<VectorBase> points_dense(const DenseMatrix<T>& a, Positions rows, Positions cols, uint64_t count,
                                         LoopRunner run) {
    const uint64_t rs = rows.size() == 1 ? 0 : 1, cs = cols.size() == 1 ? 0 : 1;
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    const bool t = a.is_transposed();
    if constexpr (rules::Rules<T>::is_bool) {
        auto out = std::make_unique<DenseVector<bool>>(count, std::string());  // zeroed
        out->set_scalar(a.get_scalar());  // kept as the vector's view, as every dense dtype's
        out->set_conjugated(a.is_conjugated());
        if (count == 0) return out;
        if (a.is_subview()) throw std::logic_error("gather_dense_points: a bit matrix window");
        const auto pin = a.shared_mapper();
        const uint64_t* sw = a.data(PYCAUSET_READ);
        const uint64_t ss = a.stride_bytes() / 8;
        uint64_t* ow = out->data(PYCAUSET_RAW);
        const uint64_t words = (count + 63) / 64;
        run_loop(run, count, [&] {
            // One fixed stored row read at varying positions (a vector, a row of a matrix, a
            // column of a transposed one): its word pointer once, a bit per position (with the
            // row and the transpose decided per bit, a vector's reversal of 10^7 took 46 ms).
            const bool one_row = t ? (cs == 0 && rs == 1) : (rs == 0 && cs == 1);
            if (one_row) {
                const uint64_t* row = sw + (t ? cp[0] : rp[0]) * ss;
                const uint64_t* pos = t ? rp : cp;
                ParallelBlocks(words, 64, [&](size_t q0, size_t q1) {
                    for (size_t q = q0; q < q1; ++q) {
                        const uint64_t k0 = 64 * q, k1 = std::min(count, k0 + 64);
                        uint64_t v = 0;
                        for (uint64_t k = k0; k < k1; ++k) v |= static_cast<uint64_t>(bit_of(row, pos[k])) << (k - k0);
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
                        v |= static_cast<uint64_t>(t ? bit_of(sw + j * ss, i) : bit_of(sw + i * ss, j)) << (k - k0);
                    }
                    ow[q] = v;
                }
            });
        });
        return out;
    } else {
        int64_t k = 1;
        auto out = points_out(a, count, k);
        if (count == 0) return out;
        const auto pin = a.shared_mapper();
        const uint64_t bc = a.base_cols();
        const T* base = a.data(PYCAUSET_READ) + a.row_offset() * bc + a.col_offset();
        // A row of a row-major source or a column of a transposed one: runs of its stored row.
        const T* run_from = (rs == 0 && cs == 1 && !t && is_run(cols))  ? base + rp[0] * bc + cp[0]
                            : (cs == 0 && rs == 1 && t && is_run(rows)) ? base + cp[0] * bc + rp[0]
                                                                         : nullptr;
        // Points of a file: each one's page asked for first, a chunk ahead of the reads (a
        // fault's read-around read 32 pages a point: catalog 551).
        auto at = [&](size_t q) {
            const uint64_t i = rp[q * rs], j = cp[q * cs];
            return base + (t ? j * bc + i : i * bc + j);
        };
        // The values in bands through the shared band writer (io::write_rows).
        run_loop(run, count, [&] {
            io::write_rows<T>(*out, 1, [&](uint64_t k0, uint64_t k1, T* dst) {
                T* __restrict d = dst;
                if (run_from) std::memcpy(d, run_from + k0, (k1 - k0) * sizeof(T));
                else
                    core::runs_ahead_at(&a, at, sizeof(T), k0, k1, [&](size_t c0, size_t c1) {
                        for (size_t q = c0; q < c1; ++q) d[q - k0] = *at(q);
                    });
                if (k != 1)
                    for (uint64_t q = 0; q < k1 - k0; ++q) d[q] = scalar::wrap_scale(d[q], k);
            });
        });
        return out;
    }
}

template <typename T>
std::unique_ptr<VectorBase> line_dense(const DenseMatrix<T>& a, bool row_fixed, uint64_t fixed, int64_t start,
                                       int64_t step, uint64_t count, LoopRunner run) {
    int64_t k = 1;
    auto out = points_out(a, count, k);
    if (count == 0) return out;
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
        io::write_rows<T>(*out, 1, [&](uint64_t q0, uint64_t q1, T* dst) {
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
    return out;
}

// The same for bits: storage row `fixed` at storage columns start + q * step, or storage column
// `fixed` of storage rows start + q * step, 64 bits into each output word. Bit lines went through
// a position list and the points kernel (v[::-1] of 10^7 bools: 46 ms, an 80 MB list).
std::unique_ptr<VectorBase> line_bits(const DenseMatrix<bool>& a, bool row_fixed, uint64_t fixed, int64_t start,
                                      int64_t step, uint64_t count, LoopRunner run) {
    if (a.is_subview()) throw std::logic_error("gather_dense_line: a bit matrix window");
    auto out = std::make_unique<DenseVector<bool>>(count, std::string());  // zeroed
    out->set_scalar(a.get_scalar());
    out->set_conjugated(a.is_conjugated());
    if (count == 0) return out;
    const auto pin = a.shared_mapper();
    const uint64_t* sw = a.data(PYCAUSET_READ);
    const uint64_t ss = a.stride_bytes() / 8;
    const bool along_row = row_fixed != a.is_transposed();  // the moving axis is a storage row's bits
    uint64_t* ow = out->data(PYCAUSET_RAW);
    const uint64_t words = (count + 63) / 64;
    // Across the stored rows of a file, each chunk's words asked for first (core::runs_ahead): a
    // fault reads 128 KB around it, so a column of a 2.8 GB bit file (18.75 KB rows) read all of it
    // (2.8 GB, a column; 32 of them 90 GB past a 2 GB cgroup).
    run_loop(run, count, [&] {
        ParallelBlocks(words, 64, [&](size_t q0, size_t q1) {
            if (along_row) {
                const uint64_t* row = sw + fixed * ss;
                for (size_t q = q0; q < q1; ++q) {
                    const uint64_t k0 = 64 * q, k1 = std::min(count, k0 + 64);
                    uint64_t v = 0;
                    for (uint64_t k = k0; k < k1; ++k)
                        v |= static_cast<uint64_t>(bit_of(row, static_cast<uint64_t>(start + static_cast<int64_t>(k) * step))) << (k - k0);
                    ow[q] = v;
                }
                return;
            }
            const uint64_t* const w = sw + fixed / 64;  // (the word of `fixed` in stored row 0)
            core::runs_ahead(&a, w + static_cast<int64_t>(start) * static_cast<int64_t>(ss), step * static_cast<int64_t>(ss * 8), 8,
                             64 * q0, std::min<uint64_t>(count, 64 * q1), [&](size_t c0, size_t c1) {  // (chunks of whole words)
                for (uint64_t k = c0; k < c1; ++k)
                    if ((w[static_cast<uint64_t>(start + static_cast<int64_t>(k) * step) * ss] >> (fixed & 63)) & 1u) ow[k >> 6] |= uint64_t{1} << (k & 63);
            });
        });
    });
    return out;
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

// Up to this many consecutive selected rows are read as one tile (a symmetric row's mirrored
// half is a strided read: a tile reads it a cache line at a time).
constexpr uint64_t kRowTile = 16;

// Whole logical rows of `a` in R for the row routes below (read_rows), with one exception: a
// closure C +- C^T read from its bits, whose lower half is C's stored columns. When the rows to be
// read cover a sixteenth of it (`selected` of a.rows()), C^T is written out once as dense bits
// (values::lower_bits: bit_words' 64 x 64 bit block transposes, a band of the stored rows at a
// time) and each row is its runs of C's and of C^T's bits and the diagonal's value (Reader::bit_run).
// Read by tiles of 16 rows, each tile read a word of every stored row of C: flatten, flip, a mask
// and nonzero of C + C.T read its bits 16 times and more through the read gate (catalog 780).
template <typename R>
class RowSource {
public:
    RowSource(const MatrixBase& a, uint64_t selected) : a_(a) {
        if (selected * 16 < a.rows()) return;
        reader_ = std::make_unique<values::Reader<R>>(a);
        lower_ = values::lower_bits(*reader_);  // (null but for a closure read from its bits)
        if (!lower_) reader_.reset();
    }
    void rows(uint64_t i0, uint64_t i1, R* dst) const {
        if (!lower_) return read_rows(a_, i0, i1, dst);
        const uint64_t n = a_.cols();
        R d{};
        const bool dc = reader_->diagonal_constant(d);
        for (uint64_t i = i0; i < i1; ++i) {
            R* const o = dst + (i - i0) * n;
            for (uint64_t j = 0; j < n;) {
                typename values::Reader<R>::BitRun run;
                if (reader_->bit_run(i, j, run)) {
                    select_words(run.words, run.bit0, run.end - j, run.v0, run.v1, o + j);
                    j = run.end;
                } else if (dc && j == i) {
                    o[j++] = d;
                } else {
                    throw std::logic_error("RowSource: a closure cell outside its bit runs");
                }
            }
        }
    }

private:
    const MatrixBase& a_;
    std::unique_ptr<values::Reader<R>> reader_;
    std::unique_ptr<MatrixBase> lower_;  // C^T's bits, alive while reader_ reads them
};

// Whether rows_into reads in the access planner's pieces (see there).
template <typename R>
bool rows_by_pieces(const MatrixBase& a, Positions rows, Positions cols) {
    return reads_by_tiles<R>(a) && (run_step(rows) == 0 || run_step(cols) != 0 || a.is_file_backed());
}

// Selected rows [r0, r1) of rows_into's row route, on this thread: read whole by the row reader,
// consecutive rows as one tile, their selected columns into dst (row r0 first).
template <typename T>
void rows_band(const MatrixBase& a, const RowSource<std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>>& src,
               Positions rows, Positions cols, uint64_t r0, uint64_t r1, T* dst) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    const uint64_t nc = cols.size(), sc = a.cols();
    const uint64_t* cp = cols.data();
    const bool contiguous = is_run(cols);
    core::PoolScratch<R> buf(kRowTile * sc);
    for (uint64_t r = r0; r < r1;) {
        uint64_t e = r + 1;
        while (e < r1 && e - r < kRowTile && rows[e] == rows[r] + (e - r)) ++e;
        src.rows(rows[r], rows[r] + (e - r), buf.get());
        for (uint64_t q = r; q < e; ++q) {
            const R* s = buf.get() + (q - r) * sc;
            T* d = dst + (q - r0) * nc;
            if constexpr (std::is_same_v<R, T>) {
                if (contiguous) {
                    std::memcpy(d, s + cp[0], nc * sizeof(T));
                    continue;
                }
            }
            for (uint64_t c = 0; c < nc; ++c) d[c] = narrow<T>(s[cp[c]]);
        }
        r = e;
    }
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
// Consecutive rows with columns in another order are read whole in memory (rows_band) (the
// class's own row tiles: 3x faster there), by pieces from a file (S[:, p] of that file past the
// memory: over 600 s -> 74 s).
template <typename T, typename Out>
void pieces_into(const MatrixBase& a, Positions rows, Positions cols, Out& result) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    const uint64_t nc = cols.size();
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
        T* const d = dst[r];
        for (; c < e; ++c, ++k) d[*k] = narrow<T>(v[*c - x0]);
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

// Selected rows of `a` read whole by the row reader (view folded in) in T, or in double /
// complex128 for half precision (no compute type holds it; rounded once), their selected columns
// into a new dense result of rows.size() x cols.size() values in C order, `width` values
// a stored row (a matrix of that shape, a vector: 1, a reshape: its columns): selected rows read
// in order go through the shared band writer (io::write_rows: past the memory each stripe one
// explicit write), a band's values [f0, f1) from the selected rows holding them (a part of a row
// at either end through a row of scratch); the planner's pieces put theirs in any order, through
// the same writer (pieces_into).
template <typename T, typename Out>
void rows_into(const MatrixBase& a, Positions rows, Positions cols, Out& out, uint64_t width) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    if (rows_by_pieces<R>(a, rows, cols)) return pieces_into<T>(a, rows, cols, out);
    const uint64_t nc = cols.size();
    const RowSource<R> src(a, rows.size());
    // The work of a stored row of `out`: its width / nc selected rows, each read whole (a flat
    // result's stored rows are single values: a.cols() a value put a 64 x 64 flatten on the pool,
    // 3.6 us to 47 us).
    io::write_rows<T>(out, std::max<uint64_t>(1, width * a.cols() / nc), [&](uint64_t i0, uint64_t i1, T* dst) {
        uint64_t f = i0 * width;
        const uint64_t f1 = i1 * width;
        auto part = [&](uint64_t r, uint64_t c0, uint64_t c1) {  // values [c0, c1) of selected row r
            core::PoolScratch<T> row(nc);
            rows_band<T>(a, src, rows, cols, r, r + 1, row.get());
            std::memcpy(dst + (f - i0 * width), row.get() + c0, (c1 - c0) * sizeof(T));
            f += c1 - c0;
        };
        if (f % nc) part(f / nc, f % nc, std::min(nc, f % nc + (f1 - f)));
        if (const uint64_t r0 = f / nc, r1 = f1 / nc; r1 > r0) {
            rows_band<T>(a, src, rows, cols, r0, r1, dst + (f - i0 * width));
            f = r1 * nc;
        }
        if (f < f1) part(f / nc, 0, f1 - f);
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
        if (n < 64) v &= (uint64_t{1} << n) - 1;
        if (!v) return;
        const uint64_t s = b & 63;
        std::atomic_ref<uint64_t>(words[b >> 6]).fetch_or(v << s, std::memory_order_relaxed);
        if (s && s + n > 64) std::atomic_ref<uint64_t>(words[(b >> 6) + 1]).fetch_or(v >> (64 - s), std::memory_order_relaxed);
    }
};

// Output row r's bits at output columns k[0 ..] from the values v[c - x0] of positions [c, e)
// (`!= 0`): runs of consecutive output columns put 64 at a time.
template <typename R>
void put_bits(const BitSink& out, uint64_t r, const uint64_t* c, const uint64_t* e, const uint64_t* k, uint64_t x0, const R* v) {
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
// element; a row selected again is put again), else each selected row read whole by the row
// reader (int64), in order.
void rows_into_bits(const MatrixBase& a, Positions rows, Positions cols, const BitSink& out) {
    const uint64_t nc = cols.size(), sc = a.cols();
    if (rows_by_pieces<int64_t>(a, rows, cols)) {
        debug_trace::set_last("bit_words.pieces");
        const std::vector<uint64_t> ro = by_position(rows);
        access::Bands band{};
        const uint64_t h = piece_band_rows<int64_t>(a, 1, band);
        const std::vector<uint64_t>* at = nullptr;
        walk_pieces<int64_t>(a, rows, cols, ro, h, /*elem=*/1, [&](uint64_t, uint64_t, const std::vector<uint64_t>& x) { at = &x; },
            [&](uint64_t r, const uint64_t* c, const uint64_t* e, const uint64_t* k, uint64_t x0, const int64_t* v) {
                for (uint64_t q = (*at)[r]; q < (*at)[r + 1]; ++q) put_bits(out, ro[q], c, e, k, x0, v);
            }, [](uint64_t, uint64_t, const std::vector<uint64_t>&) {});
        return;
    }
    const uint64_t* cp = cols.data();
    ParallelBlocks(rows.size(), sc, [&](size_t r0, size_t r1) {
        core::PoolScratch<int64_t> buf(sc);
        for (size_t r = r0; r < r1; ++r) {
            read_rows(a, rows[r], rows[r] + 1, buf.get());
            const int64_t* const x = buf.get();
            for (uint64_t c0 = 0; c0 < nc; c0 += 64) {
                const uint64_t m = std::min<uint64_t>(64, nc - c0);
                uint64_t w = 0;
                for (uint64_t j = 0; j < m; ++j) w |= static_cast<uint64_t>(x[cp[c0 + j]] != 0) << j;
                out.put(r, c0, w, m);
            }
        }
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
        return x.first < x.last ? (x.last - x.first + 63) / 64 : 0;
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
    const uint64_t nr = rows.size(), width = cols.size(), nw = (width + 63) / 64;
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
    const uint64_t nkb = (nr + 63) / 64, hb = std::max<uint64_t>(1, (band + 63) / 64);
    const bool staged = nkb > hb;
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
                        const uint64_t f = src.first(s), w0 = (std::max(lo, f) - f) / 64, w1 = std::min(src.words(s), (hi - std::min(hi, f) + 63) / 64);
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
    if (!(out.row(0) && rows.size() == n && cols.size() == n && rows[0] == 0 && cols[0] == 0 && is_run(rows) && is_run(cols)))
        return false;
    debug_trace::set_last("bit_words.symmetric");
    const access::Layout L = access::layout_of(m);  // (bytes: stored (i, j) at L.at(i, j), j >= i)
    uint64_t* const words = out.words;
    const uint64_t stride = out.stride;
    ParallelFor(0, n, [&](size_t i) {
        const auto* r = reinterpret_cast<const uint8_t*>(L.at(i, i));  // columns i .., one 0 / 1 byte each
        uint64_t* w = words + i * stride;
        const uint64_t len = n - i;
        uint64_t k = 0;
        for (; k + 64 <= len; k += 64) {
            uint64_t word = 0;
            for (uint64_t q = 0; q < 8; ++q) {
                uint64_t v;
                std::memcpy(&v, r + k + 8 * q, 8);
                word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * q);
            }
            const uint64_t pos = i + k, sh = pos % 64;
            w[pos / 64] |= word << sh;
            if (sh) w[pos / 64 + 1] |= word >> (64 - sh);
        }
        for (; k < len; ++k)
            if (r[k]) w[(i + k) / 64] |= uint64_t{1} << ((i + k) % 64);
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
    return stored_bit_words(DenseBitRows{m.data(PYCAUSET_READ), m.stride_bytes() / 8, (m.base_cols() + 63) / 64, m.is_file_backed()}, m.is_transposed(), rows, cols,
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
        if (const int cs = nc == 1 ? 1 : run_step(cols); (st == Structure::DIAGONAL || st == Structure::IDENTITY) && cs != 0) {
            // Its n diagonal bits where a selected row meets the columns (a run either way), O(n)
            // (through int64 rows it read n^2 elements: D == D at n = 1024 took 3.2 ms, NumPy 0.11).
            debug_trace::set_last("bit_words.diagonal");
            const uint64_t n = std::min(a.rows(), a.cols()), c0 = cols[0];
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
        // S[idx, a:b], flip(S): element by element 5x slower, by pieces 2-4x in RAM).
        const bool sym = st == Structure::SYMMETRIC;
        if (const int cs = nc == 1 ? 1 : run_step(cols); (a.is_transposed() || sym) && cs != 0) {
            const auto [lo, hi] = std::minmax_element(rows.begin(), rows.end());
            const uint64_t c_lo = cs > 0 ? cols[0] : cols[nc - 1];
            const uint64_t r0 = sym ? 0 : *lo, nr0 = sym ? a.rows() : *hi + 1 - *lo;
            const uint64_t b0 = sym ? 0 : c_lo, nb = sym ? a.cols() : nc;
            if (nr * nc * 16 >= nr0 * nb) {
                DenseMatrix<bool> part(nr0, nb, std::string());  // zeroed
                core::PoolScratch<uint64_t> ix(nr0 + nb);
                for (uint64_t k = 0; k < nr0; ++k) ix.get()[k] = r0 + k;
                for (uint64_t k = 0; k < nb; ++k) ix.get()[nr0 + k] = b0 + k;
                const uint64_t ps = part.stride_bytes() / 8, pw = (nb + 63) / 64, nw = (nc + 63) / 64;
                if (stored(Positions(ix.get(), nr0), Positions(ix.get() + nr0, nb), BitSink{part.data(PYCAUSET_RAW), ps, nb})) {
                    const uint64_t* p = part.data(PYCAUSET_READ);
                    ParallelBlocks(nr, 8 * nw, [&](size_t k0, size_t k1) {
                        for (size_t k = k0; k < k1; ++k) {
                            const uint64_t* const w = p + (rows[k] - r0) * ps;
                            if (uint64_t* const o = out.row(k); o && cs > 0) {
                                row_window(w, pw, 0, c_lo - b0, nc, o);
                                continue;
                            }
                            for (uint64_t q = 0; q < nw; ++q) {
                                const uint64_t m = std::min<uint64_t>(64, nc - 64 * q);
                                if (cs > 0) out.put(k, 64 * q, bits_from(w, pw, 0, c_lo - b0 + 64 * q), m);
                                else out.put(k, 64 * q, reversed_bits(bits_from(w, pw, 0, cols[0] - b0 - 64 * q - (m - 1))) >> (64 - m), m);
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
std::unique_ptr<MatrixBase> grid_bits(const DenseMatrix<bool>& a, Positions rows, Positions cols, LoopRunner run) {
    const uint64_t nr = rows.size(), nc = cols.size();
    if (a.is_subview()) throw std::logic_error("gather_dense: a bit matrix window");
    // (A transpose's runs either way: its 64 x 64 blocks, a stored page read once.)
    const int cs = run_step(cols);
    if (a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_conjugated() && nr > 0 && (cs > 0 || (cs < 0 && a.is_transposed()))) {
        auto out = std::make_unique<DenseMatrix<bool>>(nr, nc, std::string());  // zeroed
        bits_into(a, rows, cols, BitSink{out->data(PYCAUSET_RAW), out->stride_bytes() / 8, nc});  // whole words shifted into place
        return out;
    }
    auto out = std::make_unique<DenseMatrix<bool>>(nr, nc, std::string());  // zeroed
    out->set_scalar(a.get_scalar());
    out->set_conjugated(a.is_conjugated());
    if (nr == 0 || nc == 0) return out;
    const auto pin = a.shared_mapper();
    const uint64_t* sw = a.data(PYCAUSET_READ);
    const uint64_t ss = a.stride_bytes() / 8;
    io::Stored res(*out, /*whole=*/true);
    io::Bits w = res.bits();
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    const uint64_t tc = (nc + 63) / 64;  // a row's words
    if (!a.is_transposed()) {
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(nr, nc, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const uint64_t* s = sw + rp[r] * ss;
                    uint64_t* o = w.get(r, 0, tc);
                    for (uint64_t c0 = 0; c0 < nc; c0 += 64) {
                        const uint64_t c1 = std::min(nc, c0 + 64);
                        uint64_t v = 0;
                        for (uint64_t c = c0; c < c1; ++c) v |= static_cast<uint64_t>(bit_of(s, cp[c])) << (c - c0);
                        o[c0 >> 6] = v;
                    }
                    w.put(o, r, 0, tc);
                }
            });
        });
    } else {
        // Tiles of 64 output rows x 64 output columns: a tile owns its output words (one word of
        // each of its rows), so the tiles run in parallel (a thread's tiles side by side put as one).
        const uint64_t tr = (nr + 63) / 64;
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
                            for (uint64_t c = c0; c < c1; ++c) v |= static_cast<uint64_t>(bit_of(sw + cp[c] * ss, i)) << (c - c0);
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
    return out;
}

// Points (rows[k], cols[k]) of a class whose whole rows read its storage's columns (reads_by_tiles)
// in the access planner's pieces, where they are many (at least 1 / 64 of the matrix: a mask's
// selection; fewer are read one by one): taken sorted by row and column, in bands of rows
// spanning at most piece_band_rows (row_bands), each band's region read once and its points picked from the
// pieces (A.T[A.T != 0] read its storage 16 times and more through the read gate, a row of
// every stored row's page a point). Values through the view, rounded to T once, a band's points
// through scratch to their places (put_points: a mask's points in order, one piece a run). Null
// where the pieces do not apply. (One position of rows or cols: the same for every point.) A bool's
// only when it is streamed (core::Plan::of): resident, the point reader is 1.3-1.6x faster (x[x]
// of C.T in RAM at n = 4096, 1024; of S even).
template <typename T>
std::unique_ptr<VectorBase> points_pieces(const MatrixBase& a, Positions rows, Positions cols, uint64_t count) {
    using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
    constexpr bool bits = rules::Rules<T>::is_bool;
    if (count == 0 || count * 64 < a.rows() * a.cols()) return nullptr;
    if (bits ? !(a.is_transposed() || reads_by_tiles<int64_t>(a)) || !a.shared_mapper() ||
                   core::Plan::of(*a.shared_mapper()) != core::Residency::Streamed
             : !reads_by_tiles<R>(a))
        return nullptr;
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
        auto out = std::make_unique<DenseVector<bool>>(count, std::string());  // zeroed
        const BitSink sink{out->data(PYCAUSET_RAW), 0, count};
        access::Bands band{};
        row_bands(count, [&](uint64_t q) { return row(pt(q)); }, bit_band_rows(a, band), ~uint64_t{0}, [&](uint64_t i0, uint64_t i1, const std::vector<uint64_t>& at) {
            uint64_t j0 = ~uint64_t{0}, j1 = 0;  // (a row's points by column: its first and last)
            for (uint64_t r = 0; r < i1 - i0; ++r)
                if (at[r] < at[r + 1]) j0 = std::min(j0, col(pt(at[r]))), j1 = std::max(j1, col(pt(at[r + 1] - 1)) + 1);
            DenseMatrix<bool> tile(i1 - i0, j1 - j0, std::string());  // zeroed
            core::PoolScratch<uint64_t> ix(i1 - i0 + j1 - j0);
            for (uint64_t i = i0; i < i1; ++i) ix.get()[i - i0] = i;
            for (uint64_t j = j0; j < j1; ++j) ix.get()[i1 - i0 + j - j0] = j;
            const uint64_t ts = tile.stride_bytes() / 8;
            const Positions br(ix.get(), i1 - i0), bc(ix.get() + (i1 - i0), j1 - j0);
            const BitSink to{tile.data(PYCAUSET_RAW), ts, j1 - j0};
            if (reads_by_tiles<int64_t>(a)) rows_into_bits(a, br, bc, to);  // (not bits_into's whole copy a band)
            else bits_into(a, br, bc, to);
            const uint64_t* const t = tile.data(PYCAUSET_READ);
            ParallelBlocks(i1 - i0, (at.back() - at[0]) / (i1 - i0) + 1, [&](size_t r0, size_t r1) {
                for (uint64_t r = r0; r < r1; ++r) {  // (a band row's points: runs of places put 64 at a time)
                    const uint64_t* const tr = t + r * ts;
                    uint64_t word = 0, from = 0, m = 0;
                    for (uint64_t q = at[r]; q < at[r + 1]; ++q) {
                        const uint64_t k = pt(q);
                        if (m && (k != from + m || m == 64)) sink.put(0, from, word, m), word = 0, m = 0;
                        if (!m) from = k;
                        word |= static_cast<uint64_t>(bit_of(tr, col(k) - j0)) << m++;
                    }
                    if (m) sink.put(0, from, word, m);
                }
            });
        });
        return out;
    } else {
        std::unique_ptr<DenseVector<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseVector<T>>(count, std::string());
        }
        io::Stored s(*out, /*whole=*/true, /*scattered=*/!sorted);
        io::Rows<T> w = s.rows<T>();
        access::Bands band{};  // (held for the bands: the scratch's memory)
        const uint64_t h = piece_band_rows<R>(a, sizeof(T), band), most = std::max<uint64_t>(1, h * a.cols());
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
        return out;
    }
}

template <typename T>
std::unique_ptr<DenseMatrix<T>> rows_matrix(const MatrixBase& a, Positions rows, Positions cols) {
    const uint64_t nr = rows.size(), nc = cols.size();
    if constexpr (rules::Rules<T>::is_bool) {
        auto out = std::make_unique<DenseMatrix<bool>>(nr, nc, std::string());  // zeroed
        bits_into(a, rows, cols, BitSink{out->data(PYCAUSET_RAW), out->stride_bytes() / 8, nc});
        return out;
    } else {
        std::unique_ptr<DenseMatrix<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseMatrix<T>>(nr, nc, std::string());
        }
        if (nr && nc) rows_into<T>(a, rows, cols, *out, nc);
        return out;
    }
}

template <typename T>
std::unique_ptr<VectorBase> rows_vector(const MatrixBase& a, Positions rows, Positions cols) {
    const uint64_t n = rows.size() * cols.size();
    if constexpr (rules::Rules<T>::is_bool) {
        auto out = std::make_unique<DenseVector<bool>>(n, std::string());  // zeroed
        bits_into(a, rows, cols, BitSink{out->data(PYCAUSET_RAW), 0, cols.size()});
        return out;
    } else {
        std::unique_ptr<DenseVector<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseVector<T>>(n, std::string());
        }
        if (n) rows_into<T>(a, rows, cols, *out, 1);
        return out;
    }
}

// Paired positions (rows[k], cols[k]), k < count, of any class: each selected row read whole by
// the row reader (once per run of equal rows), its selected columns picked. The values in bands
// through the shared band writer; a bit result's in chunks of 4096 positions (whole words).
template <typename T>
std::unique_ptr<VectorBase> points_rows(const MatrixBase& a, Positions rows, Positions cols, uint64_t count) {
    using R = wide_t<T>;
    std::unique_ptr<DenseVector<T>> out;
    if constexpr (rules::Rules<T>::is_bool) {
        out = std::make_unique<DenseVector<T>>(count, std::string());  // zeroed
    } else {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseVector<T>>(count, std::string());
    }
    if (count == 0) return out;
    const uint64_t sc = a.cols();
    const RowSource<R> src(a, count);
    // Positions [k0, k1): a row read once per run of equal rows; put(k, x) places point k's value.
    auto points = [&](uint64_t k0, uint64_t k1, auto&& put) {
        core::PoolScratch<R> buf(sc);
        uint64_t cur = ~uint64_t{0};
        for (uint64_t k = k0; k < k1; ++k) {
            if (rows[k] != cur) src.rows(rows[k], rows[k] + 1, buf.get()), cur = rows[k];
            put(k, buf.get()[cols[k]]);
        }
    };
    if constexpr (rules::Rules<T>::is_bool) {
        constexpr uint64_t kChunk = 4096;  // (whole words of the bits: through the mapping)
        auto* o = out->data(PYCAUSET_RAW);
        ParallelBlocks((count + kChunk - 1) / kChunk, kChunk * 8, [&](size_t c0, size_t c1) {
            points(c0 * kChunk, std::min(count, c1 * kChunk), [&](uint64_t k, const R& x) {
                if (x != R(0)) o[k >> 6] |= uint64_t{1} << (k & 63);
            });
        });
    } else {
        io::write_rows<T>(*out, 8, [&](uint64_t k0, uint64_t k1, T* d) {
            points(k0, k1, [&](uint64_t k, const R& x) { d[k - k0] = narrow<T>(x); });
        });
    }
    return out;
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
// written): sixteen rows read at a time per task, or where whole rows read the storage's columns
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
    const uint64_t nc = a.cols(), nw = (nc + 63) / 64;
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
    ParallelBlocks((i1 - i0 + kRowTile - 1) / kRowTile, kRowTile * nc, [&](size_t t0, size_t t1) {
        core::PoolScratch<R> buf(kRowTile * nc);
        for (size_t t = t0; t < t1; ++t) {
            const uint64_t r0 = i0 + t * kRowTile, r1 = std::min(i1, r0 + kRowTile);
            src.rows(r0, r1, buf.get());
            for (uint64_t r = r0; r < r1; ++r) {
                const R* x = buf.get() + (r - r0) * nc;
                uint64_t* w = words + (r - i0) * stride;
                for (uint64_t q = 0; q < nw; ++q) w[q] = nonzero_bits(x + 64 * q, std::min<uint64_t>(64, nc - 64 * q));
            }
        }
    });
}

// A mask's rows as bit words, a band of rows at a time. Row i holds columns [first(i), first(i) +
// bits(i)) from bit 0 of row(i) (clear past them); prepare(i0, i1) on the calling thread makes
// rows [i0, i1) readable, then row(i) is read from any thread. Plain dense bits and a plain bit
// triangle (a causal matrix) are their own storage, all rows at once; any other operand is
// written into a band tile: a bool one through values::bit_words (every class and view), a
// non-bool one as `!= 0` of its logical rows, a NumPy mask's bytes packed. The tile holds at most
// kBandBytes (a band of at least one row).
class MaskBits {
public:
    static constexpr uint64_t kBandBytes = uint64_t{32} << 20;

    explicit MaskBits(const MatrixBase& a) : a_(&a), rows_(a.rows()), cols_(a.cols()), nw_((cols_ + 63) / 64) {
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
        tile_rows();
        if (a.get_data_type() == DataType::BIT) {
            bits_tile_ = std::make_unique<DenseMatrix<bool>>(band_, cols_, std::string());
            words_ = bits_tile_->data(PYCAUSET_READ), stride_ = bits_tile_->stride_bytes() / 8;
            trace_ = "index.bit_words";
            fill_ = [this](uint64_t i0, uint64_t i1) {
                std::memset(bits_tile_->data(PYCAUSET_RAW), 0, band_ * stride_ * 8);  // (bit_words writes into zeroed words)
                core::PoolScratch<uint64_t> ix(i1 - i0);
                for (uint64_t i = i0; i < i1; ++i) ix.get()[i - i0] = i;
                values::bit_words(*a_, Positions(ix.get(), i1 - i0), 0, cols_, *bits_tile_);
            };
            return;
        }
        alloc_tile();
        trace_ = "index.nonzero_rows";
        visit_dtype(a.get_data_type(), [&](auto tag) { set_nonzero_fill<typename decltype(tag)::type>(); });
    }

    explicit MaskBits(const MaskRows& m) : rows_(m.rows), cols_(m.cols), nw_((cols_ + 63) / 64) {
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
                        const uint64_t j0 = 64 * q, j1 = std::min(cols_, j0 + 64);
                        uint64_t v = 0;
                        for (uint64_t j = j0; j < j1; ++j) v |= static_cast<uint64_t>(b[j] != 0) << (j - j0);
                        t[r * nw_ + q] = v;
                    }
                }
            });
        };
    }

    uint64_t rows() const { return rows_; }
    uint64_t cols() const { return cols_; }
    uint64_t band() const { return fill_ ? band_ : std::max<uint64_t>(rows_, 1); }
    const char* trace() const { return trace_; }

    void prepare(uint64_t i0, uint64_t i1) {
        if (!fill_ || (i0 == ready0_ && i1 == ready1_)) return;
        fill_(i0, i1);
        ready0_ = i0, ready1_ = i1;
    }

    struct Row {
        const uint64_t* w;
        uint64_t first, bits;
    };
    Row row(uint64_t i) const {
        if (has_tri_) {
            const access::Layout::Row x = tri_.stored_row(i);
            return {reinterpret_cast<const uint64_t*>(x.ptr), x.first, x.first < x.last ? x.last - x.first : 0};
        }
        if (fill_) return {words_ + (i - ready0_) * stride_, 0, cols_};
        return {words_ + i * stride_, 0, cols_};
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
        tile_.emplace(band_ * nw_);
        words_ = tile_->get(), stride_ = nw_;
    }

    const MatrixBase* a_ = nullptr;
    std::shared_ptr<MemoryMapper> pin_;
    uint64_t rows_, cols_, nw_, band_ = 0;
    const uint64_t* words_ = nullptr;
    uint64_t stride_ = 0;
    access::Layout tri_;  // (a bit triangle's stored rows)
    bool has_tri_ = false;
    std::unique_ptr<DenseMatrix<bool>> bits_tile_;
    std::optional<core::PoolScratch<uint64_t>> tile_;
    std::function<void(uint64_t, uint64_t)> fill_;
    uint64_t ready0_ = ~uint64_t{0}, ready1_ = 0;
    const char* trace_ = "index";
};

// Each set bit of a row, in order, given to put(k, i, j): position k of the result is (i, j). The
// sink (what a position becomes: its indices by form, or the value there) is a template argument
// of the row loop only.
template <class Put>
void fill_row(const MaskBits::Row& r, uint64_t i, uint64_t k, const Put& put) {
    const uint64_t nw = (r.bits + 63) / 64;
    for (uint64_t q = 0; q < nw; ++q) {
        uint64_t v = r.w[q];
        if (q + 1 == nw && (r.bits & 63)) v &= (uint64_t{1} << (r.bits & 63)) - 1;
        while (v) {
            put(k++, i, r.first + 64 * q + static_cast<uint64_t>(std::countr_zero(v)));
            v &= v - 1;
        }
    }
}

// Every mask row's set bits, by rows: row(q0, q1, fill) for each row, its set bits the result's
// values [q0, q1); fill(put) calls put(q, i, j) for each (the q-th set bit, (i, j)). A writer
// opens the row's slice of the result around it.
template <class Row>
void fill_rows_by(MaskBits& src, const uint64_t* off, const Row& row) {
    const uint64_t nr = src.rows(), band = src.band();
    for (uint64_t i0 = 0; i0 < nr; i0 += band) {
        const uint64_t i1 = std::min(nr, i0 + band);
        src.prepare(i0, i1);
        ParallelBlocks(i1 - i0, src.cols() / 8 + 1, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const uint64_t i = i0 + r;
                row(off[i], off[i + 1], [&](const auto& put) { fill_row(src.row(i), i, off[i], put); });
            }
        });
    }
}

// Every set bit's position into its place in a result of `Width` numbers a position (`second`: the
// pair's other half, or null), each mask row's slice through the shared writer: value(i, j, p, p2)
// writes one.
template <uint64_t Width, class Out, class Value>
void write_positions(MaskBits& src, const uint64_t* off, Out& first, VectorBase* second, const Value& value) {
    io::Stored a(first, /*whole=*/true);
    std::optional<io::Stored> b;
    if (second) b.emplace(*second, /*whole=*/true);
    fill_rows_by(src, off, [&](uint64_t q0, uint64_t q1, const auto& fill) {
        if (q1 == q0) return;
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

// Pass 1 of every mask result: a popcount per row, then the prefix sum (each row's first
// position) into off[0 .. rows]; the count is off[rows].
void row_offsets(MaskBits& src, uint64_t* off) {
    const uint64_t nr = src.rows(), band = src.band();
    off[0] = 0;
    for (uint64_t i0 = 0; i0 < nr; i0 += band) {
        const uint64_t i1 = std::min(nr, i0 + band);
        src.prepare(i0, i1);
        ParallelBlocks(i1 - i0, src.cols() / 64 + 1, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const MaskBits::Row row = src.row(i0 + r);
                off[i0 + r + 1] = row.bits ? mask_row_count(row.w, row.bits) : 0;
            }
        });
    }
    for (uint64_t i = 0; i < nr; ++i) off[i + 1] += off[i];
}

IndexResult positions_of(MaskBits& src, IndexForm form) {
    const uint64_t nr = src.rows();
    core::PoolScratch<uint64_t> offsets(nr + 1);
    const uint64_t* off = offsets.get();
    row_offsets(src, offsets.get());
    IndexResult out;
    out.count = off[nr];
    if (form == IndexForm::Count) return out;
    // Pass 2: the results, exactly sized (every element written below), then each row's slice.
    auto vec = [&]() {
        UninitializedStorage u;
        return ObjectFactory::create_vector(out.count, promotion::kInt, Structure::VECTOR);
    };
    const bool any = out.count > 0;
    if (form == IndexForm::Pairs) {
        out.rows = vec(), out.cols = vec();
    } else if (form == IndexForm::Flat) {
        out.flat = vec();
    } else {
        {
            UninitializedStorage u;
            out.matrix = ObjectFactory::create_matrix(out.count, form == IndexForm::Argwhere ? 2 : 1, promotion::kInt,
                                                      Structure::DENSE);
        }
    }
    if (!any) return out;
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
// against NumPy's 2.3). Null for bits and a transposed source.
template <typename T>
std::unique_ptr<VectorBase> masked_dense(const DenseMatrix<T>& a, MaskBits& src) {
    if constexpr (rules::Rules<T>::is_bool) {
        return nullptr;
    } else {
        if (a.is_transposed()) return nullptr;
        const uint64_t nr = src.rows();
        core::PoolScratch<uint64_t> offsets(nr + 1);
        const uint64_t* off = offsets.get();
        row_offsets(src, offsets.get());
        const uint64_t count = off[nr];
        const core::Plan plan = gather_plan("gather_dense_masked", a, 1, count);
        int64_t k = 1;
        auto out = points_out(a, count, k);
        if (count == 0) return out;
        const auto pin = a.shared_mapper();
        const access::Layout L = access::layout_of(a);  // (the window's rows and columns)
        const auto at = [&](uint64_t i, uint64_t j) { return *reinterpret_cast<const T*>(L.at(i, j)); };
        // Each mask row's values into its slice of the result, through the shared writer (past the
        // memory each stripe one explicit write).
        io::Stored s(*out, /*whole=*/true);
        auto w = s.rows<T>();
        fill_rows_by(src, off, [&](uint64_t q0, uint64_t q1, const auto& fill) {
            if (q1 == q0) return;
            T* const p = w.flat(q0, q1 - q0);
            T* const d = p - q0;
            if (k == 1) fill([&](uint64_t q, uint64_t i, uint64_t j) { d[q] = at(i, j); });
            else fill([&](uint64_t q, uint64_t i, uint64_t j) { d[q] = scalar::wrap_scale(at(i, j), k); });
            w.put_flat(p, q0, q1 - q0);
        });
        s.finish();
        return out;
    }
}

template <class Mask>
std::unique_ptr<VectorBase> masked(const MatrixBase& a, const Mask& mask, uint64_t rows, uint64_t cols) {
    std::unique_ptr<VectorBase> out;
    dense_typed(a, [&](auto tag) {  // (bits: masked_dense's null)
        using T = typename decltype(tag)::type;
        if (a.rows() != rows || a.cols() != cols) throw std::invalid_argument("gather_dense_masked: the mask's shape");
        const auto& d = cls::expect<DenseMatrix<T>>(a);
        // (Transposed, or read by tiles (a file past the memory): the positions and
        // gather_dense_points, whose points_pieces walks the planner's pieces.)
        using R = std::conditional_t<std::is_same_v<T, float16_t>, wide_t<T>, T>;
        if (d.is_transposed()) return;
        if constexpr (!rules::Rules<T>::is_bool)
            if (reads_by_tiles<R>(a)) return;
        MaskBits src(mask);
        debug_trace::set_last(src.trace());  // (how the mask is read, then the gather)
        debug_trace::set_last("gather_dense_masked");
        out = masked_dense<T>(d, src);
    });
    return out;
}

// ---------------------------------------------------------------- dense scatter

// Bits [bit, bit + n) of a word array set to x.
void fill_bit_run(uint64_t* w, uint64_t bit, uint64_t n, bool x) {
    while (n > 0) {
        const uint64_t off = bit & 63, take = std::min<uint64_t>(64 - off, n);
        const uint64_t mask = (take == 64 ? ~uint64_t{0} : ((uint64_t{1} << take) - 1)) << off;
        uint64_t& word = w[bit >> 6];
        word = x ? (word | mask) : (word & ~mask);
        bit += take;
        n -= take;
    }
}
// Bits [bit, bit + n) of dst set to bits [0, n) of src.
void copy_bit_run(uint64_t* dst, uint64_t bit, const uint64_t* src, uint64_t n) {
    uint64_t sbit = 0;
    while (n > 0) {
        const uint64_t off = bit & 63, take = std::min<uint64_t>(64 - off, n);
        const uint64_t so = sbit & 63;
        uint64_t x = src[sbit >> 6] >> so;
        if (so != 0 && so + take > 64) x |= src[(sbit >> 6) + 1] << (64 - so);
        const uint64_t low = take == 64 ? ~uint64_t{0} : ((uint64_t{1} << take) - 1);
        uint64_t& word = dst[bit >> 6];
        word = (word & ~(low << off)) | ((x & low) << off);
        bit += take;
        sbit += take;
        n -= take;
    }
}

// The byte runs a scatter into d changes, for the write gate (a loaded file is charged the pages
// it writes: PersistentObject::ensure_unique). A grid: each storage line it writes (a row, or a
// column of a transposed target), from its first to its last written position; lines evenly
// spaced (a slice) are one strided run. Pairs: a run of one element each (past 2^20 of them, the
// whole storage). An upper bound of the pages written, never less.
template <typename T>
std::vector<WriteRun> scatter_runs(const DenseMatrix<T>& d, Positions rows, Positions cols, bool paired, uint64_t count,
                                   bool listless, uint64_t run_start, uint64_t run_len) {
    const bool t = d.is_transposed();
    const uint64_t nr = rows.size(), nc = listless ? run_len : cols.size();
    const auto col_at = [&](uint64_t k) { return listless ? run_start + k : cols[k]; };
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
    std::vector<WriteRun> runs;
    if (paired) {
        if (count > (uint64_t{1} << 20)) return {WriteRun{0, d.require_mapper()->get_data_size(), 0, 1}};
        runs.reserve(count);
        for (uint64_t k = 0; k < count; ++k) {
            const uint64_t i = rows[nr == 1 ? 0 : k], j = col_at(nc == 1 ? 0 : k);
            runs.push_back(t ? run_of(j, i, i) : run_of(i, j, j));
        }
        return runs;
    }
    // Lines and the positions in them.
    const uint64_t nl = t ? nc : nr, np = t ? nr : nc;
    const auto line_at = [&](uint64_t k) { return t ? col_at(k) : rows[k]; };
    const auto pos_at = [&](uint64_t k) { return t ? rows[k] : col_at(k); };
    uint64_t lo = pos_at(0), hi = lo;
    for (uint64_t k = 1; k < np; ++k) lo = std::min(lo, pos_at(k)), hi = std::max(hi, pos_at(k));
    bool even = nl > 1 && line_at(1) > line_at(0);
    const uint64_t step = even ? line_at(1) - line_at(0) : 0;
    for (uint64_t k = 2; even && k < nl; ++k) even = line_at(k) - line_at(k - 1) == step;
    if (nl == 1 || even) {
        WriteRun r = run_of(line_at(0), lo, hi);
        r.stride = step * line / 8, r.count = nl;
        return {r};
    }
    runs.reserve(nl);
    for (uint64_t k = 0; k < nl; ++k) runs.push_back(run_of(line_at(k), lo, hi));
    return runs;
}

template <typename T>
bool scatter_t(MatrixBase& a, Positions rows, Positions cols, bool paired, const ScatterValues& values,
               uint64_t run_start = 0, uint64_t run_len = 0) {
    auto* d = &cls::expect<DenseMatrix<T>>(a);  // scatter_dense checked the structure
    // Columns given as a run (start, length) and no list: the list is built only where the loops
    // below read one (bits, a transposed target).
    const bool col_run = run_len > 0;
    std::vector<uint64_t> run_cols;
    if (col_run && d->is_transposed()) {
        run_cols.resize(run_len);
        for (uint64_t k = 0; k < run_len; ++k) run_cols[k] = run_start + k;
        cols = Positions(run_cols);
    }
    const bool listless = col_run && run_cols.empty();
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
    const uint64_t nr = rows.size(), nc = listless ? run_len : cols.size();
    const uint64_t count = paired ? (nr == 0 || nc == 0 ? 0 : std::max(nr, nc)) : nr * nc;
    if (count == 0) return true;
    if (paired && nr != nc && nr != 1 && nc != 1) throw std::invalid_argument("scatter_dense: positions do not pair");
    check_positions(rows, d->rows(), "scatter_dense");
    if (listless) {
        if (run_start + run_len > d->cols()) throw std::out_of_range("scatter_dense: position out of range");
    } else {
        check_positions(cols, d->cols(), "scatter_dense");
    }
    const uint64_t vr = v ? v->rows() : 1, vc = v ? v->cols() : 1;
    const bool as_column = values.as_column;
    // The value for target (rr, cc), as NumPy broadcasts (an axis of length 1 repeats); a 1 x n
    // value of a column target runs down it.
    const auto vpos = [vr, vc, as_column](uint64_t rr, uint64_t cc) -> std::pair<uint64_t, uint64_t> {
        if (as_column) return {0, vc == 1 ? 0 : rr};
        return {vr == 1 ? 0 : rr, vc == 1 ? 0 : cc};
    };
    const bool t = d->is_transposed();
    // Positions that cannot repeat write in parallel: increasing row positions of a grid, or
    // increasing (row, column) pairs (a mask's positions). Otherwise in order (the last of
    // repeated positions wins, as NumPy).
    bool distinct = true;
    if (paired) {
        if (nr != count || nc != count) distinct = count == 1;
        for (uint64_t k = 1; distinct && k < count; ++k)
            distinct = rows[k] > rows[k - 1] || (rows[k] == rows[k - 1] && cols[k] > cols[k - 1]);
    } else {
        for (uint64_t rr = 1; distinct && rr < nr; ++rr) distinct = rows[rr] > rows[rr - 1];
    }
    // The write gate, once (copy on write: a view sharing the storage keeps its values), told what it writes.
    d->ensure_unique(scatter_runs(*d, rows, cols, paired, count, listless, run_start, run_len));
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    if constexpr (rules::Rules<T>::is_bool) {
        // One thread: a transposed target's rows share words, and so do a row's columns.
        uint64_t* w = d->data(PYCAUSET_RAW);
        const uint64_t ss = d->stride_bytes() / 8;
        uint64_t one_word = (values.scalar && *static_cast<const bool*>(values.scalar)) ? 1 : 0;
        const uint64_t* vw = v ? v->data(PYCAUSET_READ) : &one_word;
        const uint64_t vs = v ? v->stride_bytes() / 8 : 0;
        // A run of columns of an untransposed target: whole words at a time (a value row copied
        // with shifts, or one value filled), not a bit at a time (a bit-at-a-time fill of 4M bools
        // is far slower than NumPy's).
        if (!paired && !t && (col_run || is_run(cols))) {
            const uint64_t c0 = col_run ? run_start : cols[0];
            for (uint64_t rr = 0; rr < nr; ++rr) {
                uint64_t* row = w + rp[rr] * ss;
                const uint64_t vi = as_column ? 0 : (vr == 1 ? 0 : rr);
                const uint64_t* src = vw + vi * vs;
                if (!as_column && vc == nc && nc > 1) {
                    copy_bit_run(row, c0, src, nc);
                } else {
                    const uint64_t vj = as_column ? (vc == 1 ? 0 : rr) : 0;
                    fill_bit_run(row, c0, nc, bit_of(src, vj));
                }
            }
            return true;
        }
        // Any other column list of an untransposed target: a row's bits set without a branch, rows
        // in parallel when they are distinct (they own their words). Through put() below, one bit at
        // a time on one thread: M[:, ::2] = b[:, ::2] at n = 2000 14 ms, NumPy 0.9.
        if (!paired && !t) {
            const bool col_varies = !as_column && vc != 1;
            // Columns c0 <= cc < c1 of row rr (a range of a row whose neighbours own other words).
            const auto row_part = [&](size_t rr, uint64_t c0, uint64_t c1) {
                    if (c0 >= c1) return;
                    uint64_t* row = w + rp[rr] * ss;
                    const auto [vi, vj0] = vpos(rr, 0);
                    const uint64_t* src = vw + vi * vs;
                    // The current word kept in a register while the positions stay in it (a
                    // read-modify-write of memory per bit serialised the loop).
                    uint64_t cw = cp[c0] >> 6, acc = row[cw];
                    for (uint64_t cc = c0; cc < c1; ++cc) {
                        const uint64_t x = bit_of(src, col_varies ? cc : vj0) ? 1 : 0;
                        const uint64_t sj = cp[cc];
                        if ((sj >> 6) != cw) {
                            row[cw] = acc;
                            cw = sj >> 6;
                            acc = row[cw];
                        }
                        acc = (acc & ~(uint64_t{1} << (sj & 63))) | (x << (sj & 63));
                    }
                    row[cw] = acc;
            };
            const auto rows_body = [&](size_t r0, size_t r1) {
                for (size_t rr = r0; rr < r1; ++rr) row_part(rr, 0, nc);
            };
            // One long row (a vector's v[::2] = w): pieces of increasing columns in parallel, each
            // piece starting at its first column past the previous piece's last word, so no two
            // write one word (one thread: 10^6 bools 2.0 ms, NumPy 0.15).
            constexpr uint64_t kPiece = uint64_t{1} << 15;
            if (nr == 1 && nc >= 2 * kPiece && increasing(cols)) {
                const auto start = [&](uint64_t b) {  // the piece's first column
                    if (b == 0 || b >= nc) return std::min(b, nc);
                    const uint64_t prev = cp[b - 1] >> 6;
                    while (b < nc && (cp[b] >> 6) == prev) ++b;
                    return b;
                };
                ParallelBlocks((nc + kPiece - 1) / kPiece, kPiece, [&](size_t p0, size_t p1) {
                    for (size_t p = p0; p < p1; ++p) row_part(0, start(p * kPiece), start((p + 1) * kPiece));
                });
            } else if (distinct && nr > 1) {
                ParallelBlocks(nr, nc, rows_body);
            } else {
                rows_body(0, nr);
            }
            return true;
        }
        const auto put = [&](uint64_t i, uint64_t j, uint64_t rr, uint64_t cc) {
            const auto [vi, vj] = vpos(rr, cc);
            const bool x = bit_of(vw + vi * vs, vj);
            const uint64_t si = t ? j : i, sj = t ? i : j;
            uint64_t& word = w[si * ss + (sj >> 6)];
            const uint64_t bit = uint64_t{1} << (sj & 63);
            word = x ? (word | bit) : (word & ~bit);
        };
        if (paired) {
            for (uint64_t k = 0; k < count; ++k) put(rp[nr == 1 ? 0 : k], cp[nc == 1 ? 0 : k], 0, k);
        } else {
            for (uint64_t rr = 0; rr < nr; ++rr)
                for (uint64_t cc = 0; cc < nc; ++cc) put(rp[rr], cp[cc], rr, cc);
        }
    } else {
        const uint64_t bc = d->base_cols();
        T* base = d->data(PYCAUSET_RAW) + d->row_offset() * bc + d->col_offset();
        const T* vp = v ? v->data(PYCAUSET_READ) : static_cast<const T*>(values.scalar);
        const auto at = [&](uint64_t rr, uint64_t cc) -> const T& {
            const auto [vi, vj] = vpos(rr, cc);
            return vp[vi * vc + vj];
        };
        if (paired) {
            const auto body = [&](size_t k0, size_t k1) {
                for (size_t k = k0; k < k1; ++k) {
                    const uint64_t i = rp[nr == 1 ? 0 : k], j = cp[nc == 1 ? 0 : k];
                    (t ? base[j * bc + i] : base[i * bc + j]) = at(0, k);
                }
            };
            if (distinct) ParallelBlocks(count, 1, body);
            else body(0, count);
        } else {
            const bool contiguous = !t && (listless || is_run(cols));
            const uint64_t c0 = listless ? run_start : cols[0];
            const bool row_values = !as_column && vc == nc && nc > 1;
            const bool one_per_row = as_column || vc == 1;
            const auto body = [&](size_t r0, size_t r1) {
                for (size_t rr = r0; rr < r1; ++rr) {
                    if (contiguous) {  // a row of the value copied, or one value filled
                        T* s = base + rp[rr] * bc + c0;
                        if (row_values) std::memcpy(s, &at(rr, 0), nc * sizeof(T));
                        else if (one_per_row) std::fill(s, s + nc, at(rr, 0));
                        else
                            for (uint64_t cc = 0; cc < nc; ++cc) s[cc] = at(rr, cc);
                    } else if (!t) {
                        T* s = base + rp[rr] * bc;
                        if (row_values) {
                            const T* src = &at(rr, 0);
                            for (uint64_t cc = 0; cc < nc; ++cc) s[cp[cc]] = src[cc];
                        } else if (one_per_row) {
                            const T x = at(rr, 0);
                            for (uint64_t cc = 0; cc < nc; ++cc) s[cp[cc]] = x;
                        } else {
                            for (uint64_t cc = 0; cc < nc; ++cc) s[cp[cc]] = at(rr, cc);
                        }
                    } else {
                        const uint64_t i = rp[rr];
                        for (uint64_t cc = 0; cc < nc; ++cc) base[cp[cc] * bc + i] = at(rr, cc);
                    }
                }
            };
            // One long row of distinct columns (a vector's v[::2] = w): pieces of its columns in
            // parallel (one thread: 10^6 int8 1.7 ms, NumPy 0.15).
            constexpr uint64_t kPiece = uint64_t{1} << 15;
            if (nr == 1 && !t && !contiguous && nc >= 2 * kPiece && (row_values || one_per_row) && increasing(cols)) {
                T* s = base + rp[0] * bc;
                const T* src = &at(0, 0);
                ParallelBlocks((nc + kPiece - 1) / kPiece, kPiece, [&](size_t p0, size_t p1) {
                    const uint64_t c0 = p0 * kPiece, c1 = std::min<uint64_t>(nc, p1 * kPiece);
                    if (row_values)
                        for (uint64_t cc = c0; cc < c1; ++cc) s[cp[cc]] = src[cc];
                    else
                        for (uint64_t cc = c0; cc < c1; ++cc) s[cp[cc]] = *src;
                });
            } else if (distinct && nr > 1) {
                ParallelBlocks(nr, nc, body);
            } else {
                body(0, nr);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------- shapes

// 0, 1, ..., n - 1 (or reversed).
std::unique_ptr<core::PoolScratch<uint64_t>> positions(uint64_t n, bool reversed = false) {
    auto p = std::make_unique<core::PoolScratch<uint64_t>>(n);
    for (uint64_t k = 0; k < n; ++k) p->get()[k] = reversed ? n - 1 - k : k;
    return p;
}

// a's values in C order (every row of a, in turn) as a new dense p x q matrix.
template <typename T>
std::unique_ptr<MatrixBase> reshaped(const MatrixBase& a, Positions rows, Positions cols, uint64_t p, uint64_t q) {
    if constexpr (rules::Rules<T>::is_bool) {
        auto out = std::make_unique<DenseMatrix<bool>>(p, q, std::string());  // zeroed
        if (p && q) bits_into(a, rows, cols, BitSink{out->data(PYCAUSET_RAW), 0, cols.size(), q, out->stride_bytes() / 8});
        return out;
    } else {
        std::unique_ptr<DenseMatrix<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseMatrix<T>>(p, q, std::string());
        }
        if (p && q) rows_into<T>(a, rows, cols, *out, q);  // row-major: the flat order
        return out;
    }
}

// a's values with the elements outside lo <= j - i <= hi set to zero (lo, hi already clamped to
// [-rows - 1, cols + 1]), as a new dense matrix: the copy, then each row's two outer runs zeroed.
template <typename T>
std::unique_ptr<MatrixBase> banded(const MatrixBase& a, Positions rows, Positions cols, int64_t lo, int64_t hi) {
    auto out = rows_matrix<T>(a, rows, cols);
    const int64_t nc = static_cast<int64_t>(cols.size());
    auto kept = [=](size_t i, uint64_t& b, uint64_t& e) {
        const int64_t first = std::clamp<int64_t>(static_cast<int64_t>(i) + lo, 0, nc);
        b = static_cast<uint64_t>(first);
        e = static_cast<uint64_t>(std::clamp<int64_t>(static_cast<int64_t>(i) + hi + 1, first, nc));
    };
    const uint64_t n = cols.size();
    if constexpr (rules::Rules<T>::is_bool) {
        uint64_t* w = out->data(PYCAUSET_RAW);
        const uint64_t stride = out->stride_bytes() / 8;
        ParallelBlocks(rows.size(), n / 64 + 1, [&](size_t r0, size_t r1) {
            for (size_t i = r0; i < r1; ++i) {
                uint64_t b = 0, e = 0;
                kept(i, b, e);
                fill_bit_run(w + i * stride, 0, b, false);
                fill_bit_run(w + i * stride, e, n - e, false);
            }
        });
    } else {
        T* d = out->data(PYCAUSET_RAW);
        ParallelBlocks(rows.size(), n, [&](size_t r0, size_t r1) {
            for (size_t i = r0; i < r1; ++i) {
                uint64_t b = 0, e = 0;
                kept(i, b, e);
                std::memset(static_cast<void*>(d + i * n), 0, b * sizeof(T));  // zero bits: 0 in every dtype
                std::memset(static_cast<void*>(d + i * n + e), 0, (n - e) * sizeof(T));
            }
        });
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------- entry points

namespace {
// The one front of the gather entries (E4 site 31): the call's plan (a's record, a result of
// rows x cols elements of a's dtype, a vector as one row; pycauset::entry_plan), then kernel(tag)
// for a's element type. (The shape, not the count: a bit matrix's rows are padded to 64 bytes, so
// N values as N rows of one were planned 512 times their size, and a band of a 33,000 causal
// matrix was refused at 67 GB.)
template <typename R, typename F>
R gathered(const char* name, const MatrixBase& a, uint64_t rows, uint64_t cols, F&& kernel) {
    const core::Plan plan = gather_plan(name, a, rows, cols);
    R out;
    visit_dtype(a.get_data_type(), [&](auto tag) { out = kernel(tag); });
    return out;
}
}  // namespace

std::unique_ptr<MatrixBase> gather_dense(const MatrixBase& a, Positions rows, Positions cols, LoopRunner run) {
    check_positions(rows, a.rows(), "gather_dense");
    check_positions(cols, a.cols(), "gather_dense");
    if (a.get_structure() != Structure::DENSE) return nullptr;
    return gathered<std::unique_ptr<MatrixBase>>("gather_dense", a, rows.size(), cols.size(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* d = &cls::expect<DenseMatrix<T>>(a);
        debug_trace::set_last("gather_dense");
        if constexpr (rules::Rules<T>::is_bool) return grid_bits(*d, rows, cols, run);
        else return grid_dense<T>(*d, rows, cols, run);
    });
}

std::unique_ptr<VectorBase> gather_dense_points(const MatrixBase& a, Positions rows, Positions cols, uint64_t count,
                                                LoopRunner run) {
    check_positions(rows, a.rows(), "gather_dense_points");
    check_positions(cols, a.cols(), "gather_dense_points");
    if (count > 0 && ((rows.size() != 1 && rows.size() < count) || (cols.size() != 1 && cols.size() < count)))
        throw std::invalid_argument("gather_dense_points: fewer positions than values");
    if (a.get_structure() != Structure::DENSE) return nullptr;
    return gathered<std::unique_ptr<VectorBase>>("gather_dense_points", a, 1, count, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if (auto out = points_pieces<T>(a, rows, cols, count)) return out;
        const auto* d = &cls::expect<DenseMatrix<T>>(a);
        debug_trace::set_last("gather_dense_points");
        return points_dense<T>(*d, rows, cols, count, run);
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
    return gathered<std::unique_ptr<VectorBase>>("gather_dense_line", a, 1, count, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* d = &cls::expect<DenseMatrix<T>>(a);
        debug_trace::set_last("gather_dense_line");
        if constexpr (rules::Rules<T>::is_bool) return line_bits(*d, row_fixed, fixed, start, step, count, run);
        else return line_dense<T>(*d, row_fixed, fixed, start, step, count, run);
    });
}

namespace values {

void bit_words(const MatrixBase& a, Positions rows, uint64_t c0, uint64_t width, DenseMatrix<bool>& out) {
    core::PoolScratch<uint64_t> cols(width);
    for (uint64_t j = 0; j < width; ++j) cols.get()[j] = c0 + j;
    bits_into(a, rows, Positions(cols.get(), width), BitSink{out.data(PYCAUSET_RAW), out.stride_bytes() / 8, width});
}

void bit_words(const MatrixBase& a, DenseMatrix<bool>& out) {
    const uint64_t n = a.rows();
    core::PoolScratch<uint64_t> rows(n);
    for (uint64_t i = 0; i < n; ++i) rows.get()[i] = i;
    bit_words(a, Positions(rows.get(), n), 0, a.cols(), out);
}

}  // namespace values

std::unique_ptr<MatrixBase> gather_rows(const MatrixBase& a, Positions rows, Positions cols) {
    check_positions(rows, a.rows(), "gather_rows");
    check_positions(cols, a.cols(), "gather_rows");
    return gathered<std::unique_ptr<MatrixBase>>("gather_rows", a, rows.size(), cols.size(), [&](auto tag) {
        debug_trace::set_last("gather_rows");
        return rows_matrix<typename decltype(tag)::type>(a, rows, cols);
    });
}

std::unique_ptr<VectorBase> gather_rows_points(const MatrixBase& a, Positions rows, Positions cols) {
    if (rows.size() != cols.size()) throw std::invalid_argument("gather_rows_points: as many rows as columns");
    check_positions(rows, a.rows(), "gather_rows_points");
    check_positions(cols, a.cols(), "gather_rows_points");
    return gathered<std::unique_ptr<VectorBase>>("gather_rows_points", a, 1, rows.size(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if (auto out = points_pieces<T>(a, rows, cols, rows.size())) return out;
        debug_trace::set_last("gather_rows_points");
        return points_rows<T>(a, rows, cols, rows.size());
    });
}

std::unique_ptr<VectorBase> gather_rows_flat(const MatrixBase& a, Positions rows, Positions cols) {
    check_positions(rows, a.rows(), "gather_rows_flat");
    check_positions(cols, a.cols(), "gather_rows_flat");
    return gathered<std::unique_ptr<VectorBase>>("gather_rows_flat", a, 1, rows.size() * cols.size(), [&](auto tag) {
        debug_trace::set_last("gather_rows");
        return rows_vector<typename decltype(tag)::type>(a, rows, cols);
    });
}

Positions IndexResult::row_positions() const {
    return {count ? reinterpret_cast<const uint64_t*>(cls::expect<DenseVector<int64_t>>(*rows).data(PYCAUSET_READ)) : nullptr, count};
}
Positions IndexResult::col_positions() const {
    return {count ? reinterpret_cast<const uint64_t*>(cls::expect<DenseVector<int64_t>>(*cols).data(PYCAUSET_READ)) : nullptr, count};
}

IndexResult index_positions(const MatrixBase& a, IndexForm form) {
    MaskBits src(a);
    debug_trace::set_last(src.trace());
    return positions_of(src, form);
}

IndexResult index_positions(const MaskRows& m, IndexForm form) {
    MaskBits src(m);
    debug_trace::set_last("index.bytes");
    return positions_of(src, form);
}

std::unique_ptr<VectorBase> gather_dense_masked(const MatrixBase& a, const MatrixBase& mask) {
    return masked(a, mask, mask.rows(), mask.cols());
}
std::unique_ptr<VectorBase> gather_dense_masked(const MatrixBase& a, const MaskRows& mask) {
    return masked(a, mask, mask.rows, mask.cols);
}

bool scatter_dense(MatrixBase& a, Positions rows, Positions cols, bool paired, const ScatterValues& values) {
    bool done = false;
    dense_typed(a, [&](auto tag) {
        debug_trace::set_last("scatter_dense");
        done = scatter_t<typename decltype(tag)::type>(a, rows, cols, paired, values);
    });
    return done;
}

bool scatter_dense_run(MatrixBase& a, Positions rows, uint64_t col_start, uint64_t col_count, const ScatterValues& values) {
    if (col_count == 0) return scatter_dense(a, rows, Positions(), false, values);
    bool done = false;
    dense_typed(a, [&](auto tag) {
        debug_trace::set_last("scatter_dense");
        done = scatter_t<typename decltype(tag)::type>(a, rows, Positions(), false, values, col_start, col_count);
    });
    return done;
}

std::unique_ptr<MatrixBase> gather_reshaped(const MatrixBase& a, uint64_t rows, uint64_t cols) {
    if (rows * cols != a.rows() * a.cols() || (rows != 0 && cols > UINT64_MAX / rows))
        throw std::invalid_argument("gather_reshaped: the new shape must hold as many elements");
    const auto r = positions(a.rows()), c = positions(a.cols());
    return gathered<std::unique_ptr<MatrixBase>>("gather_reshaped", a, rows, cols, [&](auto tag) {
        debug_trace::set_last("gather_reshaped");
        return reshaped<typename decltype(tag)::type>(a, Positions(r->get(), a.rows()), Positions(c->get(), a.cols()),
                                                      rows, cols);
    });
}

std::unique_ptr<MatrixBase> gather_band(const MatrixBase& a, int64_t lo, int64_t hi) {
    const int64_t nr = static_cast<int64_t>(a.rows()), nc = static_cast<int64_t>(a.cols());
    lo = std::clamp<int64_t>(lo, -nr - 1, nc + 1);
    hi = std::clamp<int64_t>(hi, -nr - 1, nc + 1);
    const auto r = positions(a.rows()), c = positions(a.cols());
    return gathered<std::unique_ptr<MatrixBase>>("gather_band", a, a.rows(), a.cols(), [&](auto tag) {
        debug_trace::set_last("gather_band");
        return banded<typename decltype(tag)::type>(a, Positions(r->get(), a.rows()), Positions(c->get(), a.cols()), lo, hi);
    });
}

std::unique_ptr<MatrixBase> gather_flipped(const MatrixBase& a, bool rows, bool cols) {
    const auto r = positions(a.rows(), rows), c = positions(a.cols(), cols);
    return gather_rows(a, Positions(r->get(), a.rows()), Positions(c->get(), a.cols()));
}

std::unique_ptr<VectorBase> gather_flat(const MatrixBase& a) {
    const auto r = positions(a.rows()), c = positions(a.cols());
    return gather_rows_flat(a, Positions(r->get(), a.rows()), Positions(c->get(), a.cols()));
}

std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, const std::vector<uint64_t>& rows, uint64_t c0,
                                        uint64_t width) {
    const DataType dt = a.get_data_type();
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || (a.is_conjugated() && is_complex_dtype(dt))) return nullptr;
    if (c0 + width > a.cols()) throw std::out_of_range("window_copy: columns out of range");
    for (const uint64_t i : rows)
        if (i >= a.rows()) throw std::out_of_range("window_copy: row out of range");
    debug_trace::set_last("window_copy");
    std::vector<uint64_t> cols(width);
    for (uint64_t j = 0; j < width; ++j) cols[j] = c0 + j;
    return gather_rows(a, rows, cols);  // rows read in bulk in a's own type (bits: values::bit_words)
}

std::unique_ptr<MatrixBase> packed_principal_window(const MatrixBase& m, uint64_t a, uint64_t len) {
    const Structure st = m.get_structure();
    const DataType dt = m.get_data_type();
    if ((st != Structure::TRIANGULAR && !is_symmetric_family(st)) || dt == DataType::BIT || cls::bit_view(m) ||
        cls::closure(m) || m.is_subview() || (st == Structure::TRIANGULAR && m.is_transposed()) || len == 0 ||
        a + len > m.rows() || !m.shared_mapper() || m.shared_mapper()->is_pending())
        return nullptr;
    const auto* src = &cls::expect<TriangularMatrixBase>(m);
    MatrixOptions opts;
    opts.has_diagonal = cls::stored_diagonal(m);
    auto out = ObjectFactory::create_matrix(len, len, dt, st, "", opts);
    const bool diag = st != Structure::TRIANGULAR || opts.has_diagonal;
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
        if (from.file) {  // the part's runs in one request
            std::vector<const char*> at;
            std::vector<size_t> by;
            for (uint64_t i = cut[p]; i < cut[p + 1]; ++i) {
                at.push_back(from_of(i));
                by.push_back(bytes_of(i));
            }
            core::read_soon_runs(at.data(), by.data(), at.size());
        }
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
