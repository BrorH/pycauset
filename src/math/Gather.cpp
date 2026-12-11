// Indexing kernels (math/Gather.hpp): gathers and scatters of the elements a subscript selects.
//
// One templated kernel per family, instantiated per dtype through visit_dtype; each generic
// lambda only calls a function template (CLAUDE.md's MSVC rule: no lambda nested in a generic
// lambda uses its type aliases). Every engine object is touched before the loop (the dynamic
// casts, the new result, ensure_unique, the pins and the data pointers); a gather's loop, over raw
// pointers only, goes through the caller's LoopRunner (the bindings release the GIL around a
// large one; a scatter keeps it: Gather.hpp). Loops are scheduled by ParallelBlocks (on the
// calling thread below 2^17 elements).
#include "pycauset/math/Gather.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/TileRead.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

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

// The type the row reader reads T in (ViewRead.hpp: int64 / double / complex128 hold every value
// exactly), and back.
template <typename T>
using wide_t = std::conditional_t<is_complex_storage_v<T>, std::complex<double>,
                                  std::conditional_t<std::is_integral_v<T>, int64_t, double>>;
template <typename T, typename W>
inline T narrow(const W& v) {
    if constexpr (std::is_same_v<T, bool>) return v != W(0);
    else if constexpr (std::is_same_v<T, float16_t>) return float16_t(v);
    else if constexpr (std::is_same_v<T, complex_half>) return complex_half(v);
    else return static_cast<T>(v);
}

// The integer factor a vector of a dense matrix's stored values folds in (the vector readers take
// no integer factor), 1 when it keeps the factor as its view instead.
template <typename T>
int64_t folded_int_factor(const MatrixBase& a) {
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
        const std::complex<double> f = a.get_scalar();
        if (f != std::complex<double>(1.0, 0.0) && scalar::is_exact_int_factor(f)) return static_cast<int64_t>(f.real());
    }
    return 1;
}

// ---------------------------------------------------------------- dense grids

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
    const T* base = a.data() + a.row_offset() * bc + a.col_offset();
    T* dst = out->data();
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    if (!a.is_transposed()) {
        const bool contiguous = is_run(cols);
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(nr, nc, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const T* __restrict s = base + rp[r] * bc;
                    T* __restrict d = dst + r * nc;
                    if (contiguous) std::memcpy(d, s + cp[0], nc * sizeof(T));
                    else
                        for (uint64_t c = 0; c < nc; ++c) d[c] = s[cp[c]];
                }
            });
        });
    } else {
        // (i, j) is base[j * bc + i]: storage row cols[c] read at rows[r], in 32 x 32 tiles (the
        // writes down a tile's columns stay in cache), the tiles in parallel.
        constexpr uint64_t kTile = 32;
        const uint64_t tr = (nr + kTile - 1) / kTile, tc = (nc + kTile - 1) / kTile;
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(tr * tc, kTile * kTile, [&](size_t t0, size_t t1) {
                for (size_t t = t0; t < t1; ++t) {
                    const uint64_t r0 = (t / tc) * kTile, r1 = std::min(nr, r0 + kTile);
                    const uint64_t c0 = (t % tc) * kTile, c1 = std::min(nc, c0 + kTile);
                    for (uint64_t c = c0; c < c1; ++c) {
                        const T* __restrict s = base + cp[c] * bc;
                        T* __restrict d = dst + c;
                        for (uint64_t r = r0; r < r1; ++r) d[r * nc] = s[rp[r]];
                    }
                }
            });
        });
    }
    return out;
}

// Bits: (i, j) is bit j of storage row i, bit i of storage row j when transposed (a bit matrix has
// no windows). The factor and conjugation are kept on the copy, as for every dense dtype; the
// word-shifting window_copy only for a plain one (it declines a factor).
std::unique_ptr<MatrixBase> grid_bits(const DenseMatrix<bool>& a, Positions rows, Positions cols, LoopRunner run) {
    const uint64_t nr = rows.size(), nc = cols.size();
    if (a.is_subview()) throw std::logic_error("gather_dense: a bit matrix window");
    if (is_plain(a) && nr > 0 && is_run(cols)) {
        const std::vector<uint64_t> rv(rows.begin(), rows.end());
        if (auto w = window_copy(a, rv, cols[0], nc)) return w;  // whole words shifted into place
    }
    auto out = std::make_unique<DenseMatrix<bool>>(nr, nc, std::string());  // zeroed
    out->set_scalar(a.get_scalar());
    out->set_conjugated(a.is_conjugated());
    if (nr == 0 || nc == 0) return out;
    const auto pin = a.shared_mapper();
    const uint64_t* sw = a.data();
    const uint64_t ss = a.stride_bytes() / 8;
    uint64_t* ow = out->data();
    const uint64_t os = out->stride_bytes() / 8;
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    if (!a.is_transposed()) {
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(nr, nc, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const uint64_t* s = sw + rp[r] * ss;
                    uint64_t* o = ow + r * os;
                    for (uint64_t c0 = 0; c0 < nc; c0 += 64) {
                        const uint64_t c1 = std::min(nc, c0 + 64);
                        uint64_t v = 0;
                        for (uint64_t c = c0; c < c1; ++c) v |= static_cast<uint64_t>(bit_of(s, cp[c])) << (c - c0);
                        o[c0 >> 6] = v;
                    }
                }
            });
        });
    } else {
        // Tiles of 64 output rows x 64 output columns: a tile owns its output words (one word of
        // each of its rows), so the tiles run in parallel.
        const uint64_t tr = (nr + 63) / 64, tc = (nc + 63) / 64;
        run_loop(run, nr * nc, [&] {
            ParallelBlocks(tr * tc, 64 * 64, [&](size_t t0, size_t t1) {
                for (size_t t = t0; t < t1; ++t) {
                    const uint64_t r0 = (t / tc) * 64, r1 = std::min(nr, r0 + 64);
                    const uint64_t q = t % tc, c0 = q * 64, c1 = std::min(nc, c0 + 64);
                    for (uint64_t r = r0; r < r1; ++r) {
                        const uint64_t i = rp[r];
                        uint64_t v = 0;
                        for (uint64_t c = c0; c < c1; ++c) v |= static_cast<uint64_t>(bit_of(sw + cp[c] * ss, i)) << (c - c0);
                        ow[r * os + q] = v;
                    }
                }
            });
        });
    }
    return out;
}

// ---------------------------------------------------------------- dense points (1-D results)

template <typename T>
std::unique_ptr<VectorBase> points_dense(const DenseMatrix<T>& a, Positions rows, Positions cols, uint64_t count,
                                         LoopRunner run) {
    const uint64_t rs = rows.size() == 1 ? 0 : 1, cs = cols.size() == 1 ? 0 : 1;
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    const bool t = a.is_transposed();
    if constexpr (std::is_same_v<T, bool>) {
        auto out = std::make_unique<DenseVector<bool>>(count, std::string());  // zeroed
        out->set_scalar(a.get_scalar());  // kept as the vector's view, as every dense dtype's
        out->set_conjugated(a.is_conjugated());
        if (count == 0) return out;
        if (a.is_subview()) throw std::logic_error("gather_dense_points: a bit matrix window");
        const auto pin = a.shared_mapper();
        const uint64_t* sw = a.data();
        const uint64_t ss = a.stride_bytes() / 8;
        uint64_t* ow = out->data();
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
        std::unique_ptr<DenseVector<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseVector<T>>(count, std::string());
        }
        const int64_t k = folded_int_factor<T>(a);
        if (k == 1) {
            out->set_scalar(a.get_scalar());
            out->set_conjugated(a.is_conjugated());
        }
        if (count == 0) return out;
        const auto pin = a.shared_mapper();
        const uint64_t bc = a.base_cols();
        const T* base = a.data() + a.row_offset() * bc + a.col_offset();
        T* dst = out->data();
        run_loop(run, count, [&] {
            if (rs == 0 && cs == 1 && !t && is_run(cols)) {  // a row of a row-major source
                std::memcpy(dst, base + rp[0] * bc + cp[0], count * sizeof(T));
            } else if (cs == 0 && rs == 1 && t && is_run(rows)) {  // a column of a transposed one
                std::memcpy(dst, base + cp[0] * bc + rp[0], count * sizeof(T));
            } else {
                ParallelBlocks(count, 1, [&](size_t k0, size_t k1) {
                    T* __restrict d = dst;
                    for (size_t q = k0; q < k1; ++q) {
                        const uint64_t i = rp[q * rs], j = cp[q * cs];
                        d[q] = t ? base[j * bc + i] : base[i * bc + j];
                    }
                });
            }
            if (k != 1) {
                ParallelBlocks(count, 1, [&](size_t k0, size_t k1) {
                    T* __restrict d = dst;
                    for (size_t q = k0; q < k1; ++q) d[q] = scalar::wrap_scale(d[q], k);
                });
            }
        });
        return out;
    }
}

template <typename T>
std::unique_ptr<VectorBase> line_dense(const DenseMatrix<T>& a, bool row_fixed, uint64_t fixed, int64_t start,
                                       int64_t step, uint64_t count, LoopRunner run) {
    std::unique_ptr<DenseVector<T>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseVector<T>>(count, std::string());
    }
    const int64_t k = folded_int_factor<T>(a);
    if (k == 1) {
        out->set_scalar(a.get_scalar());
        out->set_conjugated(a.is_conjugated());
    }
    if (count == 0) return out;
    const auto pin = a.shared_mapper();
    const int64_t bc = static_cast<int64_t>(a.base_cols());
    const T* base = a.data() + a.row_offset() * a.base_cols() + a.col_offset();
    // Element q at base[first + q * delta]: the moving axis is the storage's column axis when
    // it is the logical column of a row-major source or the logical row of a transposed one.
    const bool t = a.is_transposed();
    const int64_t i0 = row_fixed ? static_cast<int64_t>(fixed) : start, j0 = row_fixed ? start : static_cast<int64_t>(fixed);
    const int64_t first = t ? j0 * bc + i0 : i0 * bc + j0;
    const int64_t delta = step * ((row_fixed != t) ? 1 : bc);
    T* dst = out->data();
    run_loop(run, count, [&] {
        ParallelBlocks(count, 1, [&](size_t q0, size_t q1) {
            T* __restrict d = dst;
            if (delta == 1) {
                std::memcpy(d + q0, base + first + static_cast<int64_t>(q0), (q1 - q0) * sizeof(T));
            } else {
                for (size_t q = q0; q < q1; ++q) d[q] = base[first + static_cast<int64_t>(q) * delta];
            }
            if (k != 1)
                for (size_t q = q0; q < q1; ++q) d[q] = scalar::wrap_scale(d[q], k);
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
    const uint64_t* sw = a.data();
    const uint64_t ss = a.stride_bytes() / 8;
    const bool along_row = row_fixed != a.is_transposed();  // the moving axis is a storage row's bits
    uint64_t* ow = out->data();
    const uint64_t words = (count + 63) / 64;
    run_loop(run, count, [&] {
        ParallelBlocks(words, 64, [&](size_t q0, size_t q1) {
            for (size_t q = q0; q < q1; ++q) {
                const uint64_t k0 = 64 * q, k1 = std::min(count, k0 + 64);
                uint64_t v = 0;
                if (along_row) {
                    const uint64_t* row = sw + fixed * ss;
                    for (uint64_t k = k0; k < k1; ++k)
                        v |= static_cast<uint64_t>(bit_of(row, static_cast<uint64_t>(start + static_cast<int64_t>(k) * step))) << (k - k0);
                } else {
                    for (uint64_t k = k0; k < k1; ++k)
                        v |= static_cast<uint64_t>(bit_of(sw + static_cast<uint64_t>(start + static_cast<int64_t>(k) * step) * ss, fixed))
                             << (k - k0);
                }
                ow[q] = v;
            }
        });
    });
    return out;
}

// ---------------------------------------------------------------- any class, by rows

// Up to this many consecutive selected rows are read as one tile (a symmetric row's mirrored
// half is a strided read: a tile reads it a cache line at a time).
constexpr uint64_t kRowTile = 16;

// Selected rows of `a` read whole by the row reader (view folded in), their selected columns into
// dst (rows.size() x cols.size(), row-major). False when the reader cannot read `a`.
template <typename T>
bool rows_into(const MatrixBase& a, Positions rows, Positions cols, T* dst) {
    using W = wide_t<T>;
    const uint64_t nc = cols.size(), sc = a.cols();
    const uint64_t* cp = cols.data();
    const bool contiguous = is_run(cols);
    std::atomic<bool> ok{true};
    if (tile::bulk_readable<T>(a)) {
        // No view to apply: the stored rows in T (tile::read_tile, as window_copy), consecutive
        // rows as one tile. The row reader's int64 / double / complex128 rows read a tile of 16
        // rows one row at a time: S[:, idx] of a 200 symmetric matrix 53 us, this way about half.
        ParallelBlocks(rows.size(), sc, [&](size_t r0, size_t r1) {
            core::PoolScratch<T> buf(kRowTile * sc);
            for (size_t r = r0; r < r1;) {
                size_t e = r + 1;
                while (e < r1 && e - r < kRowTile && rows[e] == rows[r] + (e - r)) ++e;
                if (!tile::read_tile<T>(a, rows[r], rows[r] + (e - r), buf.get())) {
                    ok = false;
                    return;
                }
                for (size_t q = r; q < e; ++q) {
                    const T* s = buf.get() + (q - r) * sc;
                    T* d = dst + q * nc;
                    if (contiguous) std::memcpy(d, s + cp[0], nc * sizeof(T));
                    else
                        for (uint64_t c = 0; c < nc; ++c) d[c] = s[cp[c]];
                }
                r = e;
            }
        });
        if (ok) return true;
        ok = true;  // the reader declined: the wide rows below
    }
    ParallelBlocks(rows.size(), sc, [&](size_t r0, size_t r1) {
        core::PoolScratch<W> buf(kRowTile * sc);
        for (size_t r = r0; r < r1;) {
            size_t e = r + 1;
            while (e < r1 && e - r < kRowTile && rows[e] == rows[r] + (e - r)) ++e;
            if (!read_rows(a, rows[r], rows[r] + (e - r), buf.get())) {
                ok = false;
                return;
            }
            for (size_t q = r; q < e; ++q) {
                const W* s = buf.get() + (q - r) * sc;
                T* d = dst + q * nc;
                if (contiguous) {
                    for (uint64_t c = 0; c < nc; ++c) d[c] = narrow<T>(s[cp[0] + c]);
                } else {
                    for (uint64_t c = 0; c < nc; ++c) d[c] = narrow<T>(s[cp[c]]);
                }
            }
            r = e;
        }
    });
    return ok;
}

// The same for bits: output (r, c) is bit c of word row r (`stride` words a row), or with stride 0
// bit r * cols.size() + c (a vector; one thread: rows share words).
bool rows_into_bits(const MatrixBase& a, Positions rows, Positions cols, uint64_t* words, uint64_t stride) {
    const uint64_t nc = cols.size(), sc = a.cols();
    const uint64_t* cp = cols.data();
    std::atomic<bool> ok{true};
    auto body = [&](size_t r0, size_t r1) {
        core::PoolScratch<int64_t> buf(sc);
        for (size_t r = r0; r < r1; ++r) {
            if (!read_rows(a, rows[r], rows[r] + 1, buf.get())) {
                ok = false;
                return;
            }
            const int64_t* s = buf.get();
            uint64_t* w = stride ? words + r * stride : words;
            for (uint64_t c = 0; c < nc; ++c) {
                if (s[cp[c]] == 0) continue;
                const uint64_t b = stride ? c : r * nc + c;
                w[b >> 6] |= uint64_t{1} << (b & 63);
            }
        }
    };
    if (stride) ParallelBlocks(rows.size(), sc, body);
    else body(0, rows.size());
    return ok;
}

template <typename T>
std::unique_ptr<MatrixBase> rows_matrix(const MatrixBase& a, Positions rows, Positions cols) {
    const uint64_t nr = rows.size(), nc = cols.size();
    if constexpr (std::is_same_v<T, bool>) {
        auto out = std::make_unique<DenseMatrix<bool>>(nr, nc, std::string());  // zeroed
        if (nr && nc && !rows_into_bits(a, rows, cols, out->data(), out->stride_bytes() / 8)) return nullptr;
        return out;
    } else {
        std::unique_ptr<DenseMatrix<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseMatrix<T>>(nr, nc, std::string());
        }
        if (nr && nc && !rows_into<T>(a, rows, cols, out->data())) return nullptr;
        return out;
    }
}

template <typename T>
std::unique_ptr<VectorBase> rows_vector(const MatrixBase& a, Positions rows, Positions cols) {
    const uint64_t n = rows.size() * cols.size();
    if constexpr (std::is_same_v<T, bool>) {
        auto out = std::make_unique<DenseVector<bool>>(n, std::string());  // zeroed
        if (n && !rows_into_bits(a, rows, cols, out->data(), 0)) return nullptr;
        return out;
    } else {
        std::unique_ptr<DenseVector<T>> out;
        {
            UninitializedStorage u;  // every element is written below
            out = std::make_unique<DenseVector<T>>(n, std::string());
        }
        if (n && !rows_into<T>(a, rows, cols, out->data())) return nullptr;
        return out;
    }
}

// ---------------------------------------------------------------- masks

// Set positions of row i of a word mask (the padding past `cols` ignored).
uint64_t mask_row_count(const uint64_t* w, uint64_t cols) {
    const uint64_t full = cols >> 6;
    uint64_t c = 0;
    for (uint64_t q = 0; q < full; ++q) c += static_cast<uint64_t>(std::popcount(w[q]));
    if (cols & 63) c += static_cast<uint64_t>(std::popcount(w[full] & ((uint64_t{1} << (cols & 63)) - 1)));
    return c;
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

template <typename T>
bool scatter_t(MatrixBase& a, Positions rows, Positions cols, bool paired, const ScatterValues& values,
               uint64_t run_start = 0, uint64_t run_len = 0) {
    auto* d = dynamic_cast<DenseMatrix<T>*>(&a);
    if (!d) return false;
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
        v = dynamic_cast<const DenseMatrix<T>*>(values.matrix);
        if (!v || !is_plain(*v)) throw std::logic_error("scatter_dense: values must be a plain dense matrix of the target's dtype");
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
    d->ensure_unique();  // the write gate, once (copy on write: a view sharing the storage keeps its values)
    const uint64_t* rp = rows.data();
    const uint64_t* cp = cols.data();
    if constexpr (std::is_same_v<T, bool>) {
        // One thread: a transposed target's rows share words, and so do a row's columns.
        uint64_t* w = d->data();
        const uint64_t ss = d->stride_bytes() / 8;
        uint64_t one_word = (values.scalar && *static_cast<const bool*>(values.scalar)) ? 1 : 0;
        const uint64_t* vw = v ? v->data() : &one_word;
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
        T* base = d->data() + d->row_offset() * bc + d->col_offset();
        const T* vp = v ? v->data() : static_cast<const T*>(values.scalar);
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

}  // namespace

// ---------------------------------------------------------------- entry points

std::unique_ptr<MatrixBase> gather_dense(const MatrixBase& a, Positions rows, Positions cols, LoopRunner run) {
    check_positions(rows, a.rows(), "gather_dense");
    check_positions(cols, a.cols(), "gather_dense");
    std::unique_ptr<MatrixBase> out;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* d = dynamic_cast<const DenseMatrix<T>*>(&a);
        if (!d) return;
        debug_trace::set_last("gather_dense");
        if constexpr (std::is_same_v<T, bool>) out = grid_bits(*d, rows, cols, run);
        else out = grid_dense<T>(*d, rows, cols, run);
    });
    return out;
}

std::unique_ptr<VectorBase> gather_dense_points(const MatrixBase& a, Positions rows, Positions cols, uint64_t count,
                                                LoopRunner run) {
    check_positions(rows, a.rows(), "gather_dense_points");
    check_positions(cols, a.cols(), "gather_dense_points");
    if (count > 0 && ((rows.size() != 1 && rows.size() < count) || (cols.size() != 1 && cols.size() < count)))
        throw std::invalid_argument("gather_dense_points: fewer positions than values");
    std::unique_ptr<VectorBase> out;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* d = dynamic_cast<const DenseMatrix<T>*>(&a);
        if (!d) return;
        debug_trace::set_last("gather_dense_points");
        out = points_dense<T>(*d, rows, cols, count, run);
    });
    return out;
}

std::unique_ptr<VectorBase> gather_dense_line(const MatrixBase& a, bool row_fixed, uint64_t fixed, int64_t start,
                                              int64_t step, uint64_t count, LoopRunner run) {
    const uint64_t len = row_fixed ? a.cols() : a.rows();
    if (fixed >= (row_fixed ? a.rows() : a.cols()) ||
        (count > 0 && (start < 0 || static_cast<uint64_t>(start) >= len ||
                       start + static_cast<int64_t>(count - 1) * step < 0 ||
                       static_cast<uint64_t>(start + static_cast<int64_t>(count - 1) * step) >= len)))
        throw std::out_of_range("gather_dense_line: position out of range");
    std::unique_ptr<VectorBase> out;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* d = dynamic_cast<const DenseMatrix<T>*>(&a);
        if (!d) return;
        debug_trace::set_last("gather_dense_line");
        if constexpr (std::is_same_v<T, bool>) out = line_bits(*d, row_fixed, fixed, start, step, count, run);
        else out = line_dense<T>(*d, row_fixed, fixed, start, step, count, run);
    });
    return out;
}

// A bool symmetric matrix (C | C.T, a byte per stored element of its upper rows) at selected rows
// and columns into packed bits: element (i, j) is byte |j - i| of stored row min(i, j), each output
// word built from 64 of them. Through the row reader each selected row was read whole as int64 and
// packed a bit at a time: S[10:800, 10:1200] of a 4000 x 4000 matrix 10 ms, NumPy's copy 0.08.
static std::unique_ptr<MatrixBase> symmetric_bits(const MatrixBase& a, Positions rows, Positions cols) {
    const auto* sb = dynamic_cast<const SymmetricMatrix<bool>*>(&a);
    if (!sb || sb->kind() != Structure::SYMMETRIC || a.is_subview() || a.get_scalar() != std::complex<double>(1.0, 0.0))
        return nullptr;
    const uint64_t nr = rows.size(), nc = cols.size();
    auto out = std::make_unique<DenseMatrix<bool>>(nr, nc, std::string());  // zeroed
    if (nr == 0 || nc == 0) return out;
    const auto pin = a.shared_mapper();
    const auto* base = static_cast<const uint8_t*>(sb->require_mapper()->get_data());
    uint64_t* words = out->data();
    const uint64_t stride = out->stride_bytes() / 8;
    const uint64_t* cp = cols.data();
    ParallelBlocks(nr, nc, [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const uint64_t i = rows[r];
            const uint8_t* own = base + sb->get_row_offset(i);  // columns j >= i
            uint64_t* w = words + r * stride;
            for (uint64_t c0 = 0; c0 < nc; c0 += 64) {
                const uint64_t c1 = std::min(nc, c0 + 64);
                uint64_t v = 0;
                for (uint64_t c = c0; c < c1; ++c) {
                    const uint64_t j = cp[c];
                    const uint8_t x = j >= i ? own[j - i] : base[sb->get_row_offset(j) + (i - j)];
                    v |= static_cast<uint64_t>(x != 0) << (c - c0);
                }
                w[c0 >> 6] = v;
            }
        }
    });
    return out;
}

std::unique_ptr<MatrixBase> gather_rows(const MatrixBase& a, Positions rows, Positions cols) {
    if (!rows_readable(a)) return nullptr;
    check_positions(rows, a.rows(), "gather_rows");
    check_positions(cols, a.cols(), "gather_rows");
    if (auto bits = symmetric_bits(a, rows, cols)) {
        debug_trace::set_last("gather_rows.symmetric_bits");
        return bits;
    }
    std::unique_ptr<MatrixBase> out;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        debug_trace::set_last("gather_rows");
        out = rows_matrix<typename decltype(tag)::type>(a, rows, cols);
    });
    return out;
}

std::unique_ptr<VectorBase> gather_rows_flat(const MatrixBase& a, Positions rows, Positions cols) {
    if (!rows_readable(a)) return nullptr;
    check_positions(rows, a.rows(), "gather_rows_flat");
    check_positions(cols, a.cols(), "gather_rows_flat");
    std::unique_ptr<VectorBase> out;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        debug_trace::set_last("gather_rows");
        out = rows_vector<typename decltype(tag)::type>(a, rows, cols);
    });
    return out;
}

MaskPositions mask_positions(const MaskRows& m, LoopRunner run) {
    if ((m.words == nullptr) == (m.bytes == nullptr)) throw std::logic_error("mask_positions: one of words and bytes");
    const uint64_t nr = m.rows, nc = m.cols;
    // A byte mask packed once into words, eight bytes at a time without a branch (a branch per
    // byte of a random mask mispredicts half the time: np.compress of 40,000 such bytes takes
    // 100 us).
    std::unique_ptr<core::PoolScratch<uint64_t>> packed;
    const uint64_t* words = m.words;
    uint64_t stride = m.word_stride;
    const uint64_t nw = (nc + 63) / 64;
    core::PoolScratch<uint64_t> offsets(nr + 1);
    uint64_t* off = offsets.get();
    if (!words) {
        packed = std::make_unique<core::PoolScratch<uint64_t>>(nr * nw);
        words = packed->get();
        stride = nw;
    }
    uint64_t* pw = packed ? packed->get() : nullptr;
    run_loop(run, nr * nc, [&] {
        ParallelBlocks(nr, nc / 8 + 1, [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                if (pw) {
                    const uint8_t* b = m.bytes + i * m.byte_stride;
                    for (uint64_t q = 0; q < nw; ++q) {
                        const uint64_t j0 = 64 * q, j1 = std::min(nc, j0 + 64);
                        uint64_t v = 0;
                        for (uint64_t j = j0; j < j1; ++j) v |= static_cast<uint64_t>(b[j] != 0) << (j - j0);
                        pw[i * nw + q] = v;
                    }
                }
                off[i + 1] = mask_row_count(words + i * stride, nc);
            }
        });
    });
    off[0] = 0;
    for (uint64_t i = 0; i < nr; ++i) off[i + 1] += off[i];
    MaskPositions out;
    out.count = off[nr];
    out.row_buf = std::make_unique<core::PoolScratch<uint64_t>>(out.count);
    out.col_buf = std::make_unique<core::PoolScratch<uint64_t>>(out.count);
    uint64_t* rp = out.row_buf->get();
    uint64_t* cp = out.col_buf->get();
    run_loop(run, nr * nc, [&] {
        ParallelBlocks(nr, nc / 8 + 1, [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                const uint64_t* w = words + i * stride;
                uint64_t k = off[i];
                for (uint64_t q = 0; q < nw; ++q) {
                    uint64_t v = w[q];
                    if (q + 1 == nw && (nc & 63)) v &= (uint64_t{1} << (nc & 63)) - 1;
                    while (v) {
                        rp[k] = i;
                        cp[k] = 64 * q + static_cast<uint64_t>(std::countr_zero(v));
                        ++k;
                        v &= v - 1;
                    }
                }
            }
        });
    });
    debug_trace::set_last("mask_positions");
    return out;
}

bool scatter_dense(MatrixBase& a, Positions rows, Positions cols, bool paired, const ScatterValues& values) {
    bool done = false;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        debug_trace::set_last("scatter_dense");
        done = scatter_t<typename decltype(tag)::type>(a, rows, cols, paired, values);
    });
    return done;
}

bool scatter_dense_run(MatrixBase& a, Positions rows, uint64_t col_start, uint64_t col_count, const ScatterValues& values) {
    if (col_count == 0) return scatter_dense(a, rows, Positions(), false, values);
    bool done = false;
    visit_dtype(a.get_data_type(), [&](auto tag) {
        debug_trace::set_last("scatter_dense");
        done = scatter_t<typename decltype(tag)::type>(a, rows, Positions(), false, values, col_start, col_count);
    });
    return done;
}

}  // namespace pycauset
