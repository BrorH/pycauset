#pragma once
// The scan family (documentation/dev/design/SCAN_FAMILY.md): a running value along each line, every
// prefix kept, in NumPy's order. One loop per axis for every scan; the scan is the step `F`, a
// template argument of those loops only. The family reads the operand through the value reader
// (Values.hpp) in the zip family's pieces (values, bits, a constant), writes its result through the
// families' sink (io::Stored::rows, core/RangeWriter.hpp) and picks the result's class.
//
// A step is a struct with
//     template <typename R> static constexpr bool accepts;   // the running types it has a loop for
//     template <typename R> R first(R x) const;              // the running value after a line's first element
//     template <typename R> bool operator()(R& r, R x) const; // r <- r op x; false where an integer
//                                                            // result does not fit R (OverflowError)
// R is the result's integer type, or the compute type of a float result; a half precision result
// is rounded after every step (NumPy stores every prefix in the result's dtype).
//
// Lines: rows (axis 1), columns (axis 0: a running value a column, a band of rows at a time) or the
// C-order flattening (axis None: one line on one thread). A line's carry is sequential, so a long
// line is never split: the values depend on the shape alone, not on the thread count.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "MapFamily.hpp"
#include "ZipFamily.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"

namespace pycauset::scan {

enum class Lines { Rows, Columns, Flat };

// A band of rows read at once (axis 0), and a row's piece written at once (long rows).
inline constexpr uint64_t kBandBytes = uint64_t{4} << 20;
// Rows read in bulk whose lower part is stored columns (the symmetric family's mirror, a transposed
// operand's tiles): a band of at least a page of each stored row's run, so each stored page is read
// once a band, not once a tile of 32 rows (n / 32 passes: the read gate's 13-16 reads a page).
inline constexpr uint64_t kPageRun = 4096;
inline constexpr uint64_t kPiece = uint64_t{1} << 16;

[[noreturn]] inline void overflow(const char* name, DataType dt) {
    throw std::overflow_error(std::string(name) + ": a running value does not fit " + dtype_name(dt) +
                              " (PyCauset does not wrap; NumPy would)");
}

template <typename R>
PYCAUSET_SCALAR_INLINE bool same_bits(const R& a, const R& b) {
    return std::memcmp(&a, &b, sizeof(R)) == 0;
}

// One line's running state: its value, and whether the line has started (a line's first element is
// taken by F::first).
template <typename R, typename Out, typename F>
struct Run {
    const F& f;
    R r{};
    bool started = false;
    const char* name;
    DataType dt;
    // r rounded as the result holds it (half precision: every prefix rounded once; else itself).
    PYCAUSET_SCALAR_INLINE void step(R x) {
        if (!started) {
            r = f.template first<R>(x), started = true;
        } else if (!f(r, x)) {
            overflow(name, dt);
        }
        r = static_cast<R>(static_cast<Out>(r));
    }
    // len values x into o (null: not stored). (The line's first element and the null test out of
    // the loop: the flattening of 2^20 complex values ran at 0.3x NumPy with both inside it.)
    void values(const R* __restrict x, uint64_t len, Out* __restrict o) {
        uint64_t k = 0;
        if (!started && len) {
            step(x[0]);
            if (o) o[0] = static_cast<Out>(r);
            k = 1;
        }
        R v = r;
        if (o) {
            for (; k < len; ++k) {
                if (!f(v, x[k])) overflow(name, dt);
                v = static_cast<R>(static_cast<Out>(v));
                o[k] = static_cast<Out>(v);
            }
        } else {
            for (; k < len; ++k) {
                if (!f(v, x[k])) overflow(name, dt);
                v = static_cast<R>(static_cast<Out>(v));
            }
        }
        r = v;
    }
    // count copies of v into o (null: not stored): once a step leaves r as it was, the rest of the
    // run is r (a sum over zeros, a product past a zero, a triangle's empty part in O(1)).
    void repeat(R v, uint64_t count, Out* o) {
        for (uint64_t k = 0; k < count; ++k) {
            const R before = r;
            const bool was = started;
            step(v);
            if (was && same_bits(before, r)) {
                if (o) std::fill(o + k, o + count, static_cast<Out>(r));
                return;
            }
            if (o) o[k] = static_cast<Out>(r);
        }
    }
};

// Row i's columns [j0, j1) of the operand into run, o[j] the result's (i, j) (null: not stored);
// `block`: the row's values from column 0, read in bulk (null: read here).
template <typename R, typename Out, typename F>
void scan_row(const zip::Side<R>& S, uint64_t i, uint64_t j0, uint64_t j1, Run<R, Out, F>& run, zip::Scratch<R>& sc,
              const R* block, Out* o) {
    for (uint64_t j = j0; j < j1;) {
        const zip::Piece<R> p = zip::piece_of(S, i, j, j1, sc.a);
        const uint64_t e = std::min(p.end, j1);
        if (p.mode == zip::Mode::Const) run.repeat(p.value, e - j, o ? o + j : nullptr);
        else run.values(zip::values_of(S, p, i, j, e, sc.a, sc.sa, block, 0), e - j, o ? o + j : nullptr);
        j = e;
    }
}

// Whether the reader reads whole rows in bulk (the symmetric family's lower half by tiles, a
// transposed operand by mirror tiles, closures): rows_of then reads them, in bands of band_of rows.
template <typename R>
bool bulk(const zip::Side<R>& S) {
    return !S.bits && (S.r.tiles() || S.r.reads_rows());
}
template <typename R>
uint64_t band_of(const zip::Side<R>& S, uint64_t rows, uint64_t n, uint64_t most) {
    if (bulk(S)) return std::clamp<uint64_t>(kPageRun / sizeof(R), std::min<uint64_t>(rows, 32), std::max<uint64_t>(rows, 1));
    // (Bands the walk can hold: values::walk_tile.)
    return values::walk_tile(rows, std::clamp<uint64_t>(kBandBytes / (n * sizeof(R)), 1, most));
}
// Rows [i0, i1) into buf (n wide): in bulk where the reader reads so, else a row at a time in pieces.
template <typename R>
void rows_of(const zip::Side<R>& S, uint64_t i0, uint64_t i1, uint64_t n, R* buf, zip::Scratch<R>& sc) {
    if (!S.bits && S.r.tiles()) return S.r.block(i0, i1, 0, n, buf);
    if (bulk(S) && S.r.rows(i0, i1, buf)) return;
    for (uint64_t i = i0; i < i1; ++i)
        for (uint64_t j = 0; j < n;) {
            const zip::Piece<R> p = zip::piece_of(S, i, j, n, sc.a);
            const uint64_t e = std::min(p.end, n);
            const R* x = zip::values_of(S, p, i, j, e, sc.a, sc.sa, static_cast<const R*>(nullptr));
            std::copy(x, x + (e - j), buf + (i - i0) * n + j);
            j = e;
        }
}

// A band of rows [i0, i1) into buf: one bulk read where the reader reads so (its lower part a run
// of each stored row), else pieces, 32 rows a task in parallel.
template <typename R>
void read_band(const zip::Side<R>& S, uint64_t i0, uint64_t i1, uint64_t n, R* buf) {
    if (bulk(S)) {
        zip::Scratch<R> sc(n, n, 1);
        return rows_of(S, i0, i1, n, buf, sc);
    }
    ParallelBlocks((i1 - i0 + 31) / 32, 32 * n, [&](size_t b0, size_t b1) {
        zip::Scratch<R> sc(n, n, 1);
        for (size_t b = b0; b < b1; ++b) {
            const uint64_t r0 = i0 + 32 * b, r1 = std::min(i1, r0 + 32);
            rows_of(S, r0, r1, n, buf + (r0 - i0) * n, sc);
        }
    });
}

// The result: the destination's storage where one is open (out=), else new storage (each stored
// element written once below).
inline std::unique_ptr<MatrixBase> result(const MatrixBase& a, uint64_t rows, uint64_t cols, DataType dt, Structure st,
                                          bool diag, bool& created) {
    const MatrixBase* operand = &a;
    std::unique_ptr<MatrixBase> out = core::Destination::take(rows, cols, dt, st, diag, true, {&operand, 1});
    created = !out;
    if (!out) {
        MatrixOptions opts;
        opts.has_diagonal = st == Structure::TRIANGULAR && diag;
        UninitializedStorage u;
        out = ObjectFactory::create_matrix(rows, cols, dt, st, "", opts);
    }
    return out;
}

// Rows (axis 1) or the flattening (axis None) of a, read in R, stored as Out, of class st.
template <typename R, typename Out, typename F>
std::unique_ptr<MatrixBase> rows(const MatrixBase& a, const F& f, bool flat, Structure st, bool diag, DataType dt,
                                 const char* name) {
    const uint64_t rows = a.rows(), n = a.cols();
    bool created = false;
    auto out = flat ? result(a, 1, rows * n, dt, Structure::DENSE, false, created) : result(a, rows, n, dt, st, diag, created);
    if (rows == 0 || n == 0) return out;
    pattern::count_loop(*out, work::Route::scan);
    zip::Side<R> S(a, rows, n);
    const std::unique_ptr<MatrixBase> lower = zip::lower_bits(S);  // (a closure: its lower half from C^T's bits)
    io::Stored result_io(*out, created);
    auto dst = result_io.rows<Out>();
    if (flat) {
        // One line through every row, in order: each band read once, in parallel (read_band), then
        // scanned from the buffer on one thread (the running value is sequential: NumPy's order
        // of rounding).
        const uint64_t band = band_of(S, rows, n, 256);
        const core::PoolScratch<R> buf(band * n);
        Run<R, Out, F> run{f, R{}, false, name, dt};
        // (Its bands held by the stored-rows source where the operand is a file past the memory:
        // values::walk_bands, ONE_READ_PATH.md.)
        values::walk_bands(rows, band, [&](uint64_t b0, uint64_t b1) {
            for (uint64_t b = b0; b < b1; ++b) {
                const uint64_t i0 = b * band, i1 = std::min(rows, i0 + band);
                read_band(S, i0, i1, n, buf.get());
                for (uint64_t i = i0; i < i1; ++i)
                    for (uint64_t j0 = 0; j0 < n; j0 += kPiece) {
                        const uint64_t j1 = std::min(n, j0 + kPiece);
                        Out* o = dst.flat(i * n + j0, j1 - j0) - j0;
                        run.values(buf.get() + (i - i0) * n + j0, j1 - j0, o + j0);
                        dst.put_flat(o + j0, i * n + j0, j1 - j0);
                    }
                core::long_run_check_interrupt();
            }
        }, S.r);
        result_io.finish();
        debug_trace::set_last("scan.flat");
        return out;
    }
    // Tiles of rows (at most 32, kBandBytes; bands of kPageRun where they are read in bulk), each
    // row read in pieces where the reader does not read bulk rows.
    const bool whole = bulk(S);
    const uint64_t tile = band_of(S, rows, n, 32);
    const auto one_tile = [&](uint64_t t) {
        const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
        zip::Scratch<R> sc(n, n, 1);
        const core::PoolScratch<R> blk(whole ? (i1 - i0) * n : 0);
        if (whole) rows_of(S, i0, i1, n, blk.get(), sc);
        for (uint64_t i = i0; i < i1; ++i) {
            const R* row = whole ? blk.get() + (i - i0) * n : nullptr;
            Run<R, Out, F> run{f, R{}, false, name, dt};
            // A triangular result stores columns [c.j0, n): the leading zeros go into the running
            // value only (they scan to 0: the class was chosen for it).
            const auto c = pattern::stored_columns(st, diag, i, n);
            if (c.j0 > 0) scan_row(S, i, 0, std::min(c.j0, n), run, sc, row, static_cast<Out*>(nullptr));
            for (uint64_t j0 = c.j0; j0 < n; j0 += kPiece) {
                const uint64_t j1 = std::min(n, j0 + kPiece);
                Out* o = dst.get(i, j0, j1, c.j0);
                scan_row(S, i, j0, j1, run, sc, row, o);
                dst.put(o, i, j0, j1, c.j0);
            }
        }
    };
    // (One tile's rows and row buffers for each thread at once.)
    const core::Plan held_scratch = core::Plan::loop("scan.rows: tiles", (rows + tile - 1) / tile,
                                                     (whole ? tile * n * sizeof(R) : 0) + zip::scratch_bytes<R>(n, n, 1));
    // The tiles in bands the stored-rows source holds (ONE_READ_PATH.md).
    values::walk_bands(rows, tile, [&](uint64_t t0, uint64_t t1) {
        ParallelBlocks(t1 - t0, tile * n, [&](size_t b0, size_t b1) {
            for (size_t t = b0; t < b1; ++t) one_tile(t0 + t);
        });
    }, S.r);
    result_io.finish();
    debug_trace::set_last("scan.rows");
    return out;
}

// Columns (axis 0) of a, read in R, stored as Out (dense): bands of rows in order, each read once
// into a buffer; in a band the columns in spans in parallel, each column's running value a lane,
// each row of the band written before the next band is read (the sink's stripes complete in order).
template <typename R, typename Out, typename F>
std::unique_ptr<MatrixBase> columns(const MatrixBase& a, const F& f, DataType dt, const char* name) {
    const uint64_t rows = a.rows(), n = a.cols();
    bool created = false;
    auto out = result(a, rows, n, dt, Structure::DENSE, false, created);
    if (rows == 0 || n == 0) return out;
    pattern::count_loop(*out, work::Route::scan);
    zip::Side<R> S(a, rows, n);
    const std::unique_ptr<MatrixBase> lower = zip::lower_bits(S);
    io::Stored result_io(*out, created);
    auto dst = result_io.rows<Out>();
    const uint64_t band = band_of(S, rows, n, 256);
    const core::PoolScratch<R> buf(band * n), lanes(n);
    R* z = lanes.get();
    const uint64_t span = 256, spans = (n + span - 1) / span;
    values::walk_bands(rows, band, [&](uint64_t b0, uint64_t b1) {
    for (uint64_t i0 = b0 * band; i0 < std::min(rows, b1 * band); i0 += band) {
        const uint64_t i1 = std::min(rows, i0 + band);
        read_band(S, i0, i1, n, buf.get());
        ParallelBlocks(spans, (i1 - i0) * span, [&](size_t s0, size_t s1) {
            for (size_t s = s0; s < s1; ++s) {
                const uint64_t j0 = s * span, j1 = std::min(n, j0 + span);
                for (uint64_t i = i0; i < i1; ++i) {
                    const R* x = buf.get() + (i - i0) * n;
                    Out* o = dst.get(i, j0, j1, 0);
                    for (uint64_t j = j0; j < j1; ++j) {
                        if (i == 0) {
                            z[j] = f.template first<R>(x[j]);
                        } else if (!f(z[j], x[j])) {
                            overflow(name, dt);
                        }
                        z[j] = static_cast<R>(static_cast<Out>(z[j]));
                        o[j] = static_cast<Out>(z[j]);
                    }
                    dst.put(o, i, j0, j1, 0);
                }
            }
        });
        core::long_run_check_interrupt();
    }
    }, S.r);  // (the bands held by the stored-rows source: ONE_READ_PATH.md)
    result_io.finish();
    debug_trace::set_last("scan.columns");
    return out;
}

// The result types a scan running in R stores: R itself, or half precision for a single
// precision R.
template <typename R> struct stored_as { using types = std::tuple<R>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };

// Whether a line's leading structural zeros scan to 0 (so a triangle's empty part stays empty).
template <typename R, typename F>
bool zeros_stay(const F& f, R zero) {
    R r = f.template first<R>(zero);
    if (!same_bits(r, R(0))) return false;
    return f(r, zero) && same_bits(r, R(0));
}

template <typename R, typename F, typename... Outs>
std::unique_ptr<MatrixBase> run_stored(const MatrixBase& a, const F& f, Lines lines, DataType dt, const char* name,
                                       std::tuple<Outs...>*) {
    std::unique_ptr<MatrixBase> out;
    const auto one = [&](auto tag) {
        using Out = typename decltype(tag)::type;
        const MatrixBase* const in[] = {&a};
        if (lines == Lines::Columns) {
            const core::Plan plan = entry_plan(name, in, result_bytes_of(a.rows(), a.cols(), dt, Structure::DENSE));
            return columns<R, Out>(a, f, dt, name);
        }
        // An upper triangle or a diagonal (the reader's pattern) along its rows: the leading zeros
        // stay zeros where they scan to 0; a diagonal's row i is then d_i from column i on.
        Structure st = Structure::DENSE;
        bool diag = false;
        if (lines == Lines::Rows) {
            const values::Reader<R> reader(a);
            if (reader.patterned() && a.rows() == a.cols() && zeros_stay<R>(f, reader.zero())) {
                st = Structure::TRIANGULAR;
                diag = a.get_structure() == Structure::TRIANGULAR ? pattern::has_diagonal(a) : true;
            }
        }
        // The plan once the result's class is known: a triangle's rows, not a dense result's (twice
        // its size: with PR 632 that estimate also decides a disk refusal).
        const core::Plan plan = entry_plan(name, in, result_bytes_of(a.rows(), a.cols(), dt, st));
        return rows<R, Out>(a, f, lines == Lines::Flat, st, diag, dt, name);
    };
    visit_dtype_in<Outs...>(dt, [&](auto tag) { out = one(tag); });
    if (!out) throw std::logic_error(std::string(name) + ": no result type " + dtype_name(dt));
    return out;
}

// The family's one entry: the scan F of a along `lines`, running in `compute`, stored as `result`.
// A transposed dense or triangular operand is scanned as stored along the other axis (its rows are
// the logical columns), the result transposed; an operand equal to its transpose (the symmetric
// class, a diagonal) scans its columns as its rows, the result transposed.
template <typename F>
std::unique_ptr<MatrixBase> run(const MatrixBase& a, Lines lines, DataType compute, DataType result, const F& f,
                                 const char* name) {
    // (The plan is made where the result's class is known: run_stored.)
    if (lines != Lines::Flat) {
        const Structure s = a.get_structure();
        if (a.is_transposed() && (s == Structure::DENSE || s == Structure::TRIANGULAR))
            return run(*a.transpose(), lines == Lines::Rows ? Lines::Columns : Lines::Rows, compute, result, f, name)->transpose();
        const bool own_transpose = !a.is_subview() && a.rows() == a.cols() &&
                                   (s == Structure::SYMMETRIC || is_diagonal_family(s));
        if (lines == Lines::Columns && own_transpose) return run(a, Lines::Rows, compute, result, f, name)->transpose();
    }
    return visit_dtype(compute, [&](auto ct) -> std::unique_ptr<MatrixBase> {
        using R = typename decltype(ct)::type;
        if constexpr (!values::is_compute_v<R>) {
            throw std::logic_error(std::string(name) + ": " + dtype_name(compute) + " has no compute type here");
        } else if constexpr (!F::template accepts<R>) {
            throw std::logic_error(std::string(name) + ": the scan has no loop for this compute type");
        } else {
            return run_stored<R>(a, f, lines, result, name, static_cast<typename stored_as<R>::types*>(nullptr));
        }
    });
}

}  // namespace pycauset::scan
