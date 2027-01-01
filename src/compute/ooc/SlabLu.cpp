// The slab LU and its solves: see SlabLu.hpp (blocks-ooc item 9).
#include "SlabLu.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "Panels.hpp"  // kPanelBytes, read_block
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

#include "../cpu/LuFactor.hpp"

namespace pycauset::ooc {

namespace {
constexpr uint64_t kDefaultSlabBytes = uint64_t{256} << 20;  // (SlabLu.hpp: why 256 MiB)
std::atomic<uint64_t> g_slab_bytes{kDefaultSlabBytes};
std::atomic<uint64_t> g_slab_group{0};  // 0: the budget's
}  // namespace

uint64_t slab_bytes() { return g_slab_bytes.load(std::memory_order_relaxed); }
uint64_t set_slab_bytes(uint64_t bytes) {
    return g_slab_bytes.exchange(bytes ? bytes : kDefaultSlabBytes, std::memory_order_relaxed);
}
uint64_t set_slab_group(uint64_t group) { return g_slab_group.exchange(group, std::memory_order_relaxed); }

// The value reader's block of rows (read_columns): a sixteenth of a slab (16 MiB). Only a copy's
// staging, so no value depends on it; a panel (64 MiB) made the reader as large as a whole
// one-slab matrix of 64 MiB, doubling the room the call needed.
static uint64_t reader_bytes() { return std::min(kPanelBytes, std::max<uint64_t>(slab_bytes() / 16, 1)); }
// The reader's block of an m x n operand: at most the operand.
static uint64_t reader_bytes(uint64_t m, uint64_t n, uint64_t elem) { return std::min(reader_bytes(), m * n * elem); }

uint64_t slab_columns(uint64_t m, uint64_t n, uint64_t elem) {
    const uint64_t col = std::max<uint64_t>(m, 1) * elem;
    if (col * n <= slab_bytes()) return std::max<uint64_t>(n, 1);
    // The fewest slabs of at most about slab_bytes(), of equal width (a multiple of 64): a factor
    // a little over one slab is two halves, not a whole slab and a sliver beside its chunks.
    const uint64_t slabs = (col * n + slab_bytes() - 1) / slab_bytes();
    const uint64_t w = ((n + slabs - 1) / slabs + 63) / 64 * 64;
    return std::min<uint64_t>(std::max<uint64_t>(w, 64), n);
}

uint64_t chunk_columns(uint64_t w) { return std::min(w, std::max<uint64_t>(64, w / 4 / 64 * 64)); }

// The columns of the two chunk buffers of the earlier slabs (in use, next): none with one slab.
static uint64_t chunk_buffer_columns(uint64_t w, uint64_t n) { return w < n ? 2 * chunk_columns(w) : 0; }

uint64_t slab_lu_work(uint64_t m, uint64_t n, uint64_t elem, uint64_t group) {
    const uint64_t w = slab_columns(m, n, elem);
    return (group * w + chunk_buffer_columns(w, n)) * m * elem + reader_bytes(m, n, elem);
}

// (Past one slab, one chunk more: an earlier chunk gathered from its packed rows into the layout
// the updates read, beside the source's two while they are read; after them, past one slab in a
// group, beside a group's own earlier columns put into the layout a slab alone reads them in, the
// Cholesky's chunks running across the slabs' boundaries.)
uint64_t slab_cholesky_work(uint64_t n, uint64_t elem, uint64_t group) {
    const uint64_t w = slab_columns(n, n, elem);
    return (group * w + chunk_buffer_columns(w, n) + (w < n ? chunk_columns(w) : 0)) * n * elem + reader_bytes(n, n, elem);
}

uint64_t slab_group(uint64_t m, uint64_t n, uint64_t elem, uint64_t work, bool cholesky) {
    const uint64_t w = slab_columns(m, n, elem), slabs = (n + w - 1) / w;
    if (const uint64_t fixed = g_slab_group.load(std::memory_order_relaxed)) return std::clamp<uint64_t>(fixed, 1, slabs);
    auto need = [&](uint64_t g) { return cholesky ? slab_cholesky_work(n, elem, g) : slab_lu_work(m, n, elem, g); };
    uint64_t g = 1;
    while (g < slabs && need(g + 1) <= work) ++g;
    return g;
}

// The device bytes of a slab's columns of a row-major operand read past the memory, per byte of
// it: each row's run of the slab's columns starts and ends inside a page (a page each side).
static double column_run_factor(uint64_t run_bytes) {
    return run_bytes ? 1.0 + 2.0 * 4096.0 / static_cast<double>(run_bytes) : 1.0;
}

// The earlier slabs the groups of `g` slabs read, over all groups, in slabs: the groups end at
// the last slab (the first the smallest, slab_lu_factor), and each reads every slab before it.
static double earlier_slabs(uint64_t slabs, uint64_t g) {
    double sum = 0;
    for (uint64_t s0 = (slabs - 1) % g + 1; s0 < slabs; s0 += g) sum += static_cast<double>(s0);
    return sum;
}

LuCost slab_lu_cost(uint64_t m, uint64_t n, DataType dt, std::span<const core::Operand> ops,
                    std::span<const uint64_t> cols, bool want_l) {
    const uint64_t elem = static_cast<uint64_t>(rules::element_bits(dt)) / 8;
    const uint64_t w = slab_columns(m, n, elem), slabs = (n + w - 1) / w;
    LuCost c;
    c.label = "lu_factor";
    c.makes_all = true;
    c.factor = c.returned("factor", {n, m, dt}, core::How::Once);
    c.pivots = c.returned("interchanges", core::Shape::vector<int32_t>(std::min(m, n)), core::How::Once);
    for (const core::Operand& o : ops) c.add_operand(o.storage, o.bytes);
    // In memory: the factor is the result (in place), the reader's block of A beside it; only with
    // F in RAM (a file F needs the buffers of the route below, which it claims: catalog 676).
    const uint64_t reader = reader_bytes(m, n, elem);
    c.routes[0] = core::Route{"ram.slab_lu", reader, reader, 0, 1.0};
    c.routes[0].result_in_ram = true;
    // Past it: a group of slabs (at least one), each group reading the earlier ones once; A once,
    // the fix-up (want_l: L put in LAPACK's row order) one more. It may take every slab in one
    // group (the plan weighs the room a group takes against the earlier slabs' reads it saves:
    // groups of half the slabs read the factor once more than the room held at 0.86 of it).
    const double fixup = want_l && slabs > 1 ? 1.0 : 0.0;
    // (L's columns only: those before min(m, n); per byte of F)
    const double l_part = static_cast<double>(std::min(m, n)) / static_cast<double>(std::max<uint64_t>(n, 1));
    auto earlier = [=](uint64_t work) {
        return std::min(1.0, l_part) * earlier_slabs(slabs, slab_group(m, n, elem, work, false)) / static_cast<double>(slabs);
    };
    c.routes[1] = core::Route{"ooc.slab_lu", slab_lu_work(m, n, elem), slab_lu_work(m, n, elem, slabs), 0,
                              1.0 + fixup + static_cast<double>(slabs - 1) / 2.0};
    c.routes[1].passes_at = [=](uint64_t work) { return 1.0 + fixup + earlier(work); };
    // The storages past the memory: each operand read once a group's columns at a time (rows of a
    // row-major operand in runs of the group's width, or of its columns where it has fewer:
    // slab_lu_factor reads a group's columns of A in one read); in memory its stored rows read
    // whole, once, in their order (slab_lu_factor): each page once, the rows' runs adjacent (a page
    // each side of each row counted 1.13 reads of A at n = 8,000 and put solve past its class in
    // the plan's grid). F (the result) on the route past the memory written once and its earlier
    // slabs read by each later group, then read and written once more by the fix-up (want_l).
    const int n_ops = c.n_operands;
    std::vector<uint64_t> stored(ops.size(), 0), op_cols(ops.size(), n);
    for (size_t i = 0; i < ops.size(); ++i) {
        op_cols[i] = i < cols.size() ? cols[i] : n;
        stored[i] = m && op_cols[i] ? ops[i].bytes / (m * op_cols[i]) : 0;
    }
    c.routes[0].sweeps = [=](int i, uint64_t) {
        return i < n_ops ? core::Sweeps{1.0, 0} : core::Sweeps{0, 1};
    };
    c.routes[1].sweeps = [=](int i, uint64_t work) {
        if (i < n_ops) {
            const uint64_t g = slab_group(m, n, elem, work, false);
            const uint64_t si = stored[static_cast<size_t>(i)];
            return core::Sweeps{si ? column_run_factor(std::min(g * w, op_cols[static_cast<size_t>(i)]) * si) : 1.0, 0};
        }
        return core::Sweeps{earlier(work) + fixup, 1.0 + fixup};
    };
    // (the counter's formula: blas::cost, multiply-adds)
    const double lu_flops = blas::cost::getrf(static_cast<int64_t>(m), static_cast<int64_t>(n));
    c.routes[0].arithmetic = c.routes[1].arithmetic = [lu_flops](uint64_t) { return lu_flops; };
    c.n_routes = 2;
    c.why = "the slab LU holds a column slab of the factor in memory, and past one slab two chunks of the earlier ones";
    return c;
}

CholeskyCost slab_cholesky_cost(uint64_t n, DataType dt) {
    const uint64_t elem = static_cast<uint64_t>(rules::element_bits(dt)) / 8;
    const uint64_t w = slab_columns(n, n, elem), slabs = (n + w - 1) / w;
    CholeskyCost c;
    c.label = "cholesky";
    c.makes_all = true;
    c.lt = c.returned("result", {n, n, dt, Structure::TRIANGULAR, true}, core::How::Placed);  // (its rows' padding is not written)
    // (A slab buffer on both routes: L^T is packed, so no slab is its storage; past the memory a
    // group of slabs. With L^T in memory the earlier chunks are its own rows: not the stored-rows
    // source's two buffers, only the chunk gathered from them.)
    // (Route 0's passes: a slab at a time past the memory, P / 3, as the LU's.)
    const uint64_t work = slab_cholesky_work(n, elem);
    const uint64_t in_ram = work - chunk_buffer_columns(w, n) * n * elem;
    c.routes[0] = core::Route{"ram.slab_cholesky", in_ram, in_ram, 0, 1.0 + static_cast<double>(slabs) / 3.0};
    c.routes[1] = core::Route{"ooc.slab_cholesky", work, slab_cholesky_work(n, elem, (slabs + 1) / 2), 0, 2.0};
    c.routes[1].passes_at = [=](uint64_t granted) {
        return 1.0 + static_cast<double>(slabs) / (2.0 * static_cast<double>(slab_group(n, n, elem, granted, true)));
    };
    // A (the entry declares it: math/EntryPlan.hpp) is read once; the passes past it are the factor's.
    for (core::Route& r : {std::ref(c.routes[0]), std::ref(c.routes[1])})
        r.sweeps = [passes = r.passes_at, fixed = r.passes](int, uint64_t granted) {
            return core::Sweeps{(passes ? passes(granted) : fixed) - 1.0, 1.0};
        };
    c.n_routes = 2;
    c.why = "the slab Cholesky holds a column slab of the factor in memory, and past one slab two chunks of the earlier ones";
    return c;
}

uint64_t slab_solve_work(uint64_t n, uint64_t nrhs, uint64_t elem, uint64_t group) {
    const uint64_t cb = slab_columns(n, nrhs, elem), w = slab_columns(n, n, elem);
    return (std::min(nrhs, group * cb) + 2 * chunk_columns(w)) * n * elem + reader_bytes(n, nrhs, elem);
}

uint64_t solve_group(uint64_t n, uint64_t nrhs, uint64_t elem, uint64_t work) {
    const uint64_t cb = slab_columns(n, nrhs, elem), blocks = (nrhs + cb - 1) / std::max<uint64_t>(cb, 1);
    if (const uint64_t fixed = g_slab_group.load(std::memory_order_relaxed)) return std::clamp<uint64_t>(fixed, 1, blocks);
    uint64_t g = 1;
    while (g < blocks && slab_solve_work(n, nrhs, elem, g + 1) <= work) ++g;
    return g;
}

SolveCost slab_solve_cost(uint64_t n, uint64_t nrhs, DataType dt, uint64_t temps, const core::Operand& f, bool inverse) {
    const uint64_t elem = static_cast<uint64_t>(rules::element_bits(dt)) / 8;
    const uint64_t cb = slab_columns(n, nrhs, elem);
    const uint64_t blocks = (nrhs + cb - 1) / std::max<uint64_t>(cb, 1);
    SolveCost c;
    c.label = inverse ? "inv" : "solve";
    c.makes_all = true;
    c.x = c.returned("result", {n, nrhs, dt}, core::How::Once);
    c.add_operand(f.storage, f.bytes);
    // A block of X's columns (column-major) and two chunks of the factor (the one in use, the next).
    const uint64_t work = slab_solve_work(n, nrhs, elem, 1);
    // One block at a time (the factor in memory: nothing to save by more), or a group of blocks
    // (solve_group, from the work the plan grants), up to every block at once: the factor read past
    // the memory once a group (its lower half forwards, its upper half backwards: an inverse at
    // n = 54,000 read its 23 GB factor about 95 times a block at a time, catalog 852), X written a
    // group's columns at a time. The plan weighs both by their bytes (sweeps).
    c.routes[0] = core::Route{"ram.slab_solve", work, work, temps, 2.0};
    c.routes[1] = core::Route{"ooc.slab_solve", work, slab_solve_work(n, nrhs, elem, blocks), temps,
                              1.0 + static_cast<double>(blocks)};
    c.routes[1].passes_at = [=](uint64_t granted) {
        const uint64_t g = solve_group(n, nrhs, elem, granted);
        return 1.0 + static_cast<double>((blocks + g - 1) / g);
    };
    // F (operand 0) read once a group (half forwards, half backwards); X (the result), row-major,
    // written a group's columns at a time: each row's run of them starts and ends inside a page.
    // The inverse: a group from column g0 reads L's rows and columns from g0 on forwards
    // ((1 - g0 / n)^2 of that half), and writes whole stored rows (X^T's).
    auto sweeps = [=](int i, uint64_t granted) {
        const uint64_t g = solve_group(n, nrhs, elem, granted), span = std::min(nrhs, g * cb);
        if (i == 0) {
            double reads = 0;
            for (uint64_t g0 = 0; g0 < nrhs; g0 += span) {
                const double rest = inverse ? 1.0 - static_cast<double>(g0) / static_cast<double>(n) : 1.0;
                reads += 0.5 + 0.5 * rest * rest;
            }
            return core::Sweeps{reads, 0};
        }
        return core::Sweeps{0, inverse || span >= nrhs ? 1.0 : 1.0 + 4096.0 / static_cast<double>(span * elem)};
    };
    c.routes[0].passes_at = c.routes[1].passes_at;
    // (two triangular solves, the counter's formula: blas::cost; the inverse's forward one on a
    // block from column c0 of rows [c0, n) only)
    double solve_flops = blas::cost::trsm(true, static_cast<int64_t>(n), static_cast<int64_t>(nrhs));
    for (uint64_t c0 = 0; c0 < nrhs; c0 += cb)
        solve_flops += blas::cost::trsm(true, static_cast<int64_t>(inverse ? n - c0 : n), static_cast<int64_t>(std::min(nrhs, c0 + cb) - c0));
    c.routes[0].arithmetic = c.routes[1].arithmetic = [solve_flops](uint64_t) { return solve_flops; };
    c.routes[0].sweeps = sweeps;
    c.routes[1].sweeps = sweeps;
    c.n_routes = 2;
    c.why = "the slab solve holds a block of the solution's columns and two chunks of the factor in memory";
    return c;
}

namespace {

using lu_detail::solve_unit_lower;
using lu_detail::subtract_product;
using lu_detail::swap_rows;

// Rows [r0, r1) of `cols` columns of a column-major matrix (leading dimension ld) from `src` to
// `dst`, both laid out alike: a file's columns are runs of its stored rows.
template <typename T>
void copy_rows(const T* src, T* dst, uint64_t ld, uint64_t cols, uint64_t r0, uint64_t r1) {
    if (r1 <= r0 || cols == 0) return;
    ParallelFor(0, static_cast<size_t>(cols), [&](size_t c) {
        std::memcpy(dst + c * ld + r0, src + c * ld + r0, (r1 - r0) * sizeof(T));
    });
}

// The factor's stored rows for the stored-rows source: its columns, `rows` values each (column-major
// F, `cols` of them from f), every byte of F's storage. A chunk of them is a piece, the rows it uses
// its window (io::Pieces::cols): its file bytes read on F's read route, only the window's, past the
// memory (no fault's read-around over the rows a pass skips; the I/O ledger counts them).
access::Layout factor_rows(const void* f, uint64_t rows, uint64_t cols, uint64_t elem, bool file) {
    access::Layout L;
    L.base = static_cast<const char*>(f), L.elem = elem, L.rows = cols, L.cols = rows, L.stride = rows * elem;
    L.bytes = rows * cols * elem, L.file = file;
    return L;
}

// F's read route for walks from now on (none in memory): chosen once F's bytes read next are
// written (a direct read sees the file, so the mapping's writes are flushed first: Windows).
std::optional<core::ReadRoute> factor_route(const MatrixBase& fs, const access::Layout& L) {
    return L.file ? io::explicit_route(&fs, L.base) : std::nullopt;
}

// Chunks [c0, c1) of the factor's stored rows as a walk's pieces, each with its window of rows
// (none: whole columns): the pieces of a pass, in order.
struct ChunkPieces {
    io::Pieces pieces;
    void add(uint64_t c0, uint64_t c1, uint64_t r0, uint64_t r1) {
        if (pieces.starts.empty()) pieces.starts.push_back(c0);
        if (pieces.starts.back() != c0) throw std::logic_error("slab chunks: a walk's chunks are adjacent");
        pieces.starts.push_back(c1);
        pieces.cols.push_back({r0, std::max(r0, r1)});
    }
};

// go(piece) for each chunk of the walk (on `route`: F's; none: the mapping, its runs asked for and
// let go past what stays in memory), the next one read meanwhile.
template <typename Go>
void walk(const access::Layout& L, io::Pieces pieces, io::Passes passes, const std::optional<core::ReadRoute>& route, Go&& go) {
    if (pieces.starts.size() < 2) return;
    io::StoredRows(L, std::move(pieces), passes, {}, route ? &*route : nullptr).for_each(go);
}

// Rows [r0, r1) of `cols` columns of `buf` written into the factor's file at column c0, each
// written byte reported to the write-behind's budget.
template <typename T>
void write_rows(const T* buf, T* f, uint64_t ld, uint64_t c0, uint64_t cols, uint64_t r0, uint64_t r1) {
    if (r1 <= r0) return;
    const uint64_t step = std::max<uint64_t>(1, kPanelBytes / (ld * sizeof(T)));
    for (uint64_t a = 0; a < cols; a += step) {
        const uint64_t b = std::min(cols, a + step);
        copy_rows(buf + a * ld, f + (c0 + a) * ld, ld, b - a, r0, r1);
        core::write_behind_account(f + (c0 + a) * ld, (b - a) * ld * sizeof(T));
    }
}

// The chunks [c0, c1) of the slabs [0, end) (slabs of w columns, chunks of u within each), the
// unit an earlier slab is read and applied in; `first`: the chunk starts its slab.
struct Chunk {
    uint64_t c0, c1;
    bool first;
};
std::vector<Chunk> chunks_of(uint64_t end, uint64_t w, uint64_t u) {
    std::vector<Chunk> out;
    for (uint64_t k0 = 0; k0 < end; k0 += w)
        for (uint64_t c0 = k0; c0 < std::min(end, k0 + w); c0 += u) out.push_back({c0, std::min({end, k0 + w, c0 + u}), c0 == k0});
    return out;
}

// A's rows [r0, r1) of its columns [j0, j1) into s, column-major (leading dimension r1 - r0),
// through the value reader. A dense matrix stored by rows: bands of its rows, each row's run of
// the columns read once, turned into s's columns in memory. Read as columns of the
// transposed view, its pieces of 16 columns took 128 bytes of every stored row a tile, and past
// the memory the faults' read-around read each stored row nearly whole once per tile run: 17.4 GB
// for the 7.2 GB A of a slogdet at n = 30,000 under 4 GB. Otherwise rows [j0, j1) x columns
// [r0, r1) of the transposed view, read row-major straight into s (a transposed dense matrix: its
// stored rows).
template <typename T>
void read_columns(const MatrixBase& a, uint64_t r0, uint64_t r1, uint64_t j0, uint64_t j1, T* s) {
    const uint64_t ld = r1 - r0;
    if (j1 == j0 || ld == 0) return;
    if (!a.is_transposed() && cls::typed_window(a)) {  // (dense storage)
        const uint64_t w = j1 - j0;
        const uint64_t band = std::clamp<uint64_t>(reader_bytes() / (w * sizeof(T)), 1, ld);
        const core::Plan held = scratch_plan<T>(band * w);
        const core::PoolScratch<T> buf(band * w);
        constexpr uint64_t B = 64;  // columns of s a task writes, a band's rows each
        for (uint64_t i0 = r0; i0 < r1; i0 += band) {
            const uint64_t i1 = std::min(r1, i0 + band), h = i1 - i0;
            read_block(a, i0, i1, j0, j1, buf.get());
            const T* b = buf.get();
            ParallelFor(0, static_cast<size_t>((w + B - 1) / B), [&](size_t cb) {
                for (uint64_t c = cb * B; c < std::min(w, cb * B + B); ++c) {
                    T* col = s + c * ld + (i0 - r0);
                    for (uint64_t i = 0; i < h; ++i) col[i] = b[i * w + c];
                }
            });
        }
        return;
    }
    read_block(*a.transpose(), j0, j1, r0, r1, s);
}

}  // namespace

template <typename T>
void slab_lu_factor(const MatrixBase& a, T* f, bool f_file, const MatrixBase& fs, uint64_t m, uint64_t n, int32_t* piv,
                    uint64_t work, const MatrixBase* rhs, bool want_l) {
    const uint64_t na = n - (rhs ? rhs->cols() : 0), k = std::min(m, na);
    if (m == 0 || n == 0) return;
    const uint64_t w = slab_columns(m, n, sizeof(T));
    const uint64_t slabs = (n + w - 1) / w;
    std::vector<lapack_int> ipiv(std::max<uint64_t>(k, 1));  // 1-based, absolute
    // Past the memory: a group of g slabs and two chunks of the earlier ones (in use, next) in
    // buffers; in memory the slabs are F's own columns, one at a time. The same calls either way.
    const uint64_t g = f_file ? slab_group(m, n, sizeof(T), work, false) : 1;
    const uint64_t u = chunk_columns(w);
    // (The earlier chunks' two buffers, the one in use and the next, are the stored-rows source's
    // past the memory: its reads, drawn from the plan's work; in memory F's own columns.)
    const core::Plan least = past_work(f_file ? (g * w + 2 * u) * m * sizeof(T) : 0, work);
    const core::PoolScratch<T> sbuf(f_file ? g * w * m : 1);
    const access::Layout F = factor_rows(f, m, n, sizeof(T), f_file);
    core::LoopProgress progress(static_cast<size_t>(slabs * (slabs + 1) / 2 + slabs));
    size_t done = 0;
    // (One slab is the whole kernel, its own blocking step: no tick or check of ours, as before.)
    auto tick = [&](size_t steps) {
        if (slabs > 1) progress.check_interrupt(done += steps);
    };
    // Chunk c of an earlier slab (L columns [c.c0, c.c1), column c.c0 + i at l + i m, rows from
    // c.c0 down) applied to slab j0 (s, wj columns): the slab's row interchanges at its first
    // chunk, then the unit lower solve and the product (blocked forward elimination with the
    // slab's L, kept in the row order of its own interchanges).
    auto apply = [&](const Chunk& c, const T* l, T* s, uint64_t j0, uint64_t wj) {
        const uint64_t kc = c.c1 - c.c0;
        if (c.first)
            swap_rows(s, static_cast<int64_t>(m), static_cast<int64_t>(wj), ipiv.data(), static_cast<int64_t>(c.c0),
                      static_cast<int64_t>(std::min(c.c0 + w, std::min(j0, k))));
        solve_unit_lower<T>(static_cast<blas_int>(kc), static_cast<blas_int>(wj), l + c.c0, static_cast<blas_int>(m), s + c.c0);
        if (m > c.c1)
            subtract_product<T>(static_cast<blas_int>(m - c.c1), static_cast<blas_int>(wj), static_cast<blas_int>(kc), l + c.c1,
                                s + c.c0, s + c.c1, static_cast<blas_int>(m));
    };

    // The groups end at the last slab (the first one the smallest): no fewer reads of the earlier
    // slabs than groups from the first, and the last group holds rhs's columns with A's last slabs.
    const uint64_t first = ((slabs - 1) % g + 1) * w;
    for (uint64_t g0 = 0; g0 < n; g0 += g0 ? g * w : first) {
        const uint64_t g1 = std::min(n, g0 ? g0 + g * w : first), here = (g1 - g0 + w - 1) / w;
        auto slab = [&](uint64_t j0) { return f_file ? sbuf.get() + (j0 - g0) * m : f + j0 * m; };
        // The earlier groups' chunks that hold L columns (columns before k): each read once and
        // applied to every slab of the group.
        // Chunk q's L: rows from its first column down (its window), the column c0 + c at
        // c m past the piece's start.
        const std::vector<Chunk> cs = chunks_of(std::min(g0, k), w, u);
        ChunkPieces earlier;
        for (const Chunk& c : cs) earlier.add(c.c0, c.c1, c.c0, m);
        // The group's columns of A in one read (its slabs are adjacent, leading dimension m): a row's
        // run of the group's columns at a time, not of one slab's.
        // ([A | rhs]: rhs's columns after A's.)
        // (In memory every column at once, before the first slab: each stored row of A read once
        // whole, not a run of it a slab: the plan's grid found 1.25 to 1.6 reads of A, growing with n.)
        if (!f_file && g0 == 0) {
            read_columns<T>(a, 0, m, 0, na, f);
            if (rhs) read_columns<T>(*rhs, 0, m, 0, n - na, f + na * m);
        }
        if (f_file && g0 < na) read_columns<T>(a, 0, m, g0, std::min(g1, na), slab(g0));
        if (f_file && g1 > na) read_columns<T>(*rhs, 0, m, std::max(g0, na) - na, g1 - na, slab(g0) + (std::max(g0, na) - g0) * m);
        // (F's columns before g0 are written by now: its route chosen here.)
        walk(F, std::move(earlier.pieces), io::Passes::again, factor_route(fs, F), [&](const io::RowPiece& piece) {
            const size_t q = piece.index;
            const T* l = reinterpret_cast<const T*>(piece.data);
            for (uint64_t j0 = g0; j0 < g1; j0 += w) apply(cs[q], l, slab(j0), j0, std::min(n, j0 + w) - j0);
            if (q + 1 == cs.size() || cs[q + 1].first) tick(here);
        });
        // The group's slabs in order, each brought up to date by the group's earlier ones (in
        // memory), factored and written.
        for (uint64_t j0 = g0; j0 < g1; j0 += w) {
            const uint64_t j1 = std::min(n, j0 + w), wj = j1 - j0;
            T* s = slab(j0);
            for (const Chunk& c : chunks_of(std::min(j0, k), w, u)) {
                if (c.c0 < g0) continue;
                const uint64_t k0 = c.c0 / w * w;  // its slab
                core::check_interrupt();
                apply(c, slab(k0) + (c.c0 - k0) * m, s, j0, wj);
                if (c.c1 == std::min({j0, k, k0 + w})) tick(1);
            }
            if (j0 < k) {
                if (j0) core::check_interrupt();
                // (A's columns only: rhs's, after them in the slab, take its L as an earlier slab's.)
                const uint64_t wa = std::min(j1, na) - j0;
                (void)lu_factor<T>(static_cast<int64_t>(m - j0), static_cast<int64_t>(wa), s + j0, static_cast<int64_t>(m),
                                   ipiv.data() + j0);  // a zero pivot: singular, still factored
                for (uint64_t i = j0; i < std::min(j1, k); ++i) ipiv[i] += static_cast<lapack_int>(j0);
                if (j1 > na)
                    for (const Chunk& c : chunks_of(std::min(j0 + wa, k), w, u))
                        if (c.c0 >= j0) apply(c, s + (c.c0 - j0) * m, s + wa * m, na, j1 - na);
            }
            if (f_file) write_rows(s, f, m, j0, wj, 0, m);
            tick(1);
        }
    }
    // The later slabs' interchanges on each slab's L columns (rows from the slab's end down), a
    // chunk at a time (a read and a write of L: not when L is not wanted).
    // Each chunk's rows from its slab's end down (its window) swapped in place in memory, else in
    // the slab buffer and written back. Read through the mapping (its runs asked for): the bytes
    // are rewritten where they were read, and pages a direct read let go were read again by the
    // write's faults (lu_factor at n = 8,000 under 500 MB: 2.29 GB read against 1.63).
    const std::optional<core::ReadRoute> fix_route;
    for (uint64_t k0 = 0; want_l && k0 + w < k; k0 += w) {
        const uint64_t k1 = k0 + w;
        ChunkPieces fix;
        for (uint64_t c0 = k0; c0 < k1; c0 += u) fix.add(c0, std::min(k1, c0 + u), k1, m);
        walk(F, std::move(fix.pieces), io::Passes::once, fix_route, [&](const io::RowPiece& piece) {
            const uint64_t c0 = piece.r0, kc = piece.r1 - piece.r0;
            T* l = f_file ? sbuf.get() : f + c0 * m;
            if (f_file) copy_rows(reinterpret_cast<const T*>(piece.data), l, m, kc, k1, m);
            swap_rows(l, static_cast<int64_t>(m), static_cast<int64_t>(kc), ipiv.data(), static_cast<int64_t>(k1),
                      static_cast<int64_t>(k));
            if (f_file) write_rows(l, f, m, c0, kc, k1, m);
        });
        tick(1);
    }
    for (uint64_t i = 0; i < k; ++i) piv[i] = static_cast<int32_t>(ipiv[i] - 1);
}

namespace {
// The solves by the factor's chunks (slab_lu_solve): piv the LU's interchanges, or null: f is the
// Cholesky factor L, A = L L^H. `folded`: f is the LU of [A | B] (n + nrhs columns), B's columns
// already L^-1 P B: U backwards only. `own_order`: each slab's L in the row order of its own
// interchanges (slab_lu_solve).
// b null (an LU, trans 0): the inverse X = A^-1, into X^T's rows (x is X's transpose, row-major).
// Z = A^-1 P = U^-1 L^-1 is solved instead, column c from e_{p(c)} (the column the interchanges
// take to e_c), and column c of Z is X's column p(c): a stored row of x, written whole. L^-1's
// column c is zero above row c, so the forward pass of a block from column c0 starts at row c0
// (the chunks before it neither read nor applied, their interchanges still made: n^3 / 6
// multiply-adds instead of n^3 / 2, a quarter of the inverse's). (A^T Y = I has the same zeros
// with no interchanges, but its passes are dot-product shaped: ?gemm with A^T was 74 against
// 104 G multiply-adds/s, and lu_solve's trans 1 took 10 s against trans 0's 6-8 at n = 8,000.)
template <typename T>
void solve_by_chunks(const T* f, bool f_file, const MatrixBase& fs, uint64_t n, const int64_t* piv, const MatrixBase* b,
                     uint64_t nrhs, MatrixBase& x, int trans, uint64_t work, bool folded = false, bool own_order = false) {
    if (n == 0 || nrhs == 0) return;
    if (own_order && (trans != 0 || !piv || folded)) throw std::logic_error("slab solve: L in its slabs' order solves A X = B only");
    const bool inverse = !b && !folded;
    io::Stored xs(x, /*whole=*/true, /*scattered=*/true);  // (by groups of columns; the inverse's whole rows in any order)
    auto xr = xs.rows<T>();
    if (inverse && (!piv || trans != 0 || nrhs != n)) throw std::logic_error("slab solve: the inverse is an LU's, of A");
    constexpr bool cplx = rules::Rules<T>::is_complex;
    const uint64_t w = slab_columns(n, n, sizeof(T)), cb = slab_columns(n, nrhs, sizeof(T));
    // The blocks a pass over the factor serves (solve_group of the working memory given for them:
    // none for a factor that stays in memory): each block sees the same calls on the same shapes
    // in the same order whatever the group, so the group moves the factor's reads only, never a value.
    const uint64_t group = solve_group(n, nrhs, sizeof(T), work);
    const uint64_t span = std::min(nrhs, group * cb);  // X's columns of one group
    std::vector<lapack_int> ipiv(piv ? n : 0);
    for (uint64_t i = 0; i < ipiv.size(); ++i) ipiv[i] = static_cast<lapack_int>(piv[i] + 1);
    // The inverse's p: the interchanges in order on 0 .. n-1 (row r of P^T v is v[p(r)]).
    std::vector<uint64_t> perm(inverse ? n : 0);
    for (uint64_t i = 0; i < perm.size(); ++i) perm[i] = i;
    for (uint64_t i = 0; i < perm.size(); ++i) std::swap(perm[i], perm[static_cast<uint64_t>(piv[i])]);
    // The factor read a chunk of a slab's columns at a time (two in memory: in use, next).
    const uint64_t u = chunk_columns(w);
    // (Its two buffers past the memory are the stored-rows source's, drawn from the plan's work.)
    const core::Plan least = past_work((span + (f_file ? 2 * u : 0)) * n * sizeof(T), work);
    const core::PoolScratch<T> xbuf(span * n);
    const access::Layout F = factor_rows(f, n, folded ? n + nrhs : n, sizeof(T), f_file);
    const std::optional<core::ReadRoute> route = factor_route(fs, F);  // (F is only read)
    const blas_int N = static_cast<blas_int>(n);
    const uint64_t units = (n + u - 1) / u;
    core::LoopProgress progress(static_cast<size_t>(((nrhs + span - 1) / span) * (folded ? 1 : 2) * units));
    size_t done = 0;
    auto tick = [&] { progress.check_interrupt(++done); };

    // One block of X's columns [c0, c0 + wc), column-major (leading dimension n) at xb.
    struct Block {
        uint64_t c0, wc;
        T* xb;
    };
    std::vector<Block> blocks;

    // One pass over the factor's chunks, forwards or backwards, each chunk's rows [r0(k0), r1(k0))
    // in memory (none: the chunk is not read), applied to every block of the group in turn (with
    // the block's first row that may be nonzero: the inverse's first column, else 0; a chunk not
    // read is before it, and the step only makes its interchanges).
    auto pass = [&](bool backward, auto&& r0, auto&& r1, auto&& step) {
        ChunkPieces chunks;
        for (uint64_t k0 = 0; k0 < n; k0 += u) chunks.add(k0, std::min(n, k0 + u), r0(k0), r1(k0));
        chunks.pieces.backward = backward;
        walk(F, std::move(chunks.pieces), io::Passes::again, route, [&](const io::RowPiece& piece) {
            const uint64_t k0 = piece.r0, kc = piece.r1 - piece.r0;
            for (const Block& blk : blocks)
                step(k0, kc, reinterpret_cast<const T*>(piece.data), blk.xb, static_cast<blas_int>(blk.wc), inverse ? blk.c0 : 0);
            tick();
        });
    };
    auto from_slab = [](uint64_t k0) { return k0; };
    auto to_end = [&](uint64_t) { return n; };
    auto from_top = [](uint64_t) { return uint64_t{0}; };
    auto to_slab_end = [&](uint64_t k0) { return std::min(n, k0 + u); };
    auto conjugate = [&](const Block& blk) {
        ParallelFor(0, static_cast<size_t>(blk.wc), [&](size_t c) {
            for (uint64_t i = 0; i < n; ++i) blk.xb[c * n + i] = rules::Rules<T>::conj(blk.xb[c * n + i]);
        });
    };

    for (uint64_t g0 = 0; g0 < nrhs; g0 += span) {
        const uint64_t g1 = std::min(nrhs, g0 + span);
        blocks.clear();
        for (uint64_t c0 = g0; c0 < g1; c0 += cb) blocks.push_back({c0, std::min(g1, c0 + cb) - c0, xbuf.get() + (c0 - g0) * n});
        if (folded) {  // L^-1 P B's columns, the factor's past n: the group's, by chunks into xbuf
            ChunkPieces cols;
            for (uint64_t c0 = g0; c0 < g1; c0 += u) cols.add(n + c0, n + std::min(g1, c0 + u), 0, n);
            walk(F, std::move(cols.pieces), io::Passes::once, route, [&](const io::RowPiece& piece) {
                std::memcpy(xbuf.get() + (piece.r0 - n - g0) * n, piece.data, (piece.r1 - piece.r0) * n * sizeof(T));
            });
        }
        for (const Block& blk : blocks) {
            if (folded) break;  // (read above)
            const uint64_t c0 = blk.c0, c1 = c0 + blk.wc, wc = blk.wc;
            T* xb = blk.xb;
            if (b) {
                read_columns<T>(*b, 0, n, c0, c1, xb);
            } else {  // the inverse: P's columns, e_{p(c)}
                ParallelFor(0, static_cast<size_t>(wc), [&](size_t c) {
                    std::fill(xb + c * n, xb + (c + 1) * n, T(0));
                    xb[c * n + perm[c0 + c]] = T(1);
                });
            }
        }
        if (!piv && !folded) {
            // L L^H X = B: L forwards (each chunk's diagonal block, then the rows below it), L^H
            // backwards (a chunk's L columns against the rows below it, its diagonal block).
            pass(false, from_slab, to_end, [&](uint64_t k0, uint64_t kc, const T* l, T* xb, blas_int W, uint64_t) {
                const uint64_t k1 = k0 + kc;
                blas::trsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, static_cast<blas_int>(kc), W, T(1),
                           l + k0, N, xb + k0, N);
                if (n > k1)
                    blas::gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<blas_int>(n - k1), W, static_cast<blas_int>(kc),
                               T(-1), l + k1, N, xb + k0, N, T(1), xb + k1, N);
            });
            pass(true, from_slab, to_end, [&](uint64_t k0, uint64_t kc, const T* l, T* xb, blas_int W, uint64_t) {
                const uint64_t k1 = k0 + kc;
                if (n > k1)
                    blas::gemm(CblasColMajor, CblasConjTrans, CblasNoTrans, static_cast<blas_int>(kc), W,
                               static_cast<blas_int>(n - k1), T(-1), l + k1, N, xb + k1, N, T(1), xb + k0, N);
                blas::trsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, CblasNonUnit, static_cast<blas_int>(kc), W, T(1),
                           l + k0, N, xb + k0, N);
            });
        } else if (trans == 0) {
            // P L U X = B: the interchanges, L forwards (each slab's L below its diagonal block),
            // U backwards (each slab's U above it).
            if (!folded) {
                if (!own_order)
                    for (const Block& blk : blocks)
                        swap_rows(blk.xb, static_cast<int64_t>(n), static_cast<int64_t>(blk.wc), ipiv.data(), 0, static_cast<int64_t>(n));
                // (own_order: a slab's interchanges on X's rows from its first column down, as the
                // chunk that reaches it begins; a chunk across a slab's edge in two parts. The
                // inverse's rows above `lead`, its block's first column, are zero once the
                // interchanges up to them are made: from it on only, its group's chunks before the
                // group's first column not read.)
                const uint64_t g_lead = inverse ? g0 : 0;
                auto from_lead = [&](uint64_t k0) { return std::min(n, k0 + u) <= g_lead ? n : std::max(k0, g_lead); };
                pass(false, from_lead, to_end, [&](uint64_t k0, uint64_t kc, const T* l, T* xb, blas_int W, uint64_t lead) {
                    for (uint64_t s0 = k0, end = k0 + kc; s0 < end;) {
                        const uint64_t s1 = own_order ? std::min(end, (s0 / w + 1) * w) : end;
                        if (own_order && s0 % w == 0)
                            swap_rows(xb, static_cast<int64_t>(n), static_cast<int64_t>(W), ipiv.data(), static_cast<int64_t>(s0),
                                      static_cast<int64_t>(std::min(n, s0 + w)));
                        const uint64_t t0 = std::max(s0, lead);
                        if (t0 < s1) {
                            const T* ls = l + (t0 - k0) * n;
                            solve_unit_lower<T>(static_cast<blas_int>(s1 - t0), W, ls + t0, N, xb + t0);
                            if (n > s1)
                                subtract_product<T>(static_cast<blas_int>(n - s1), W, static_cast<blas_int>(s1 - t0), ls + s1, xb + t0,
                                                    xb + s1, N);
                        }
                        s0 = s1;
                    }
                });
            }
            pass(true, from_top, to_slab_end, [&](uint64_t k0, uint64_t kc, const T* u, T* xb, blas_int W, uint64_t) {
                blas::trsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, static_cast<blas_int>(kc), W, T(1),
                           u + k0, N, xb + k0, N);
                if (k0 > 0)
                    blas::gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<blas_int>(k0), W, static_cast<blas_int>(kc),
                               T(-1), u, N, xb + k0, N, T(1), xb, N);
            });
        } else {
            // A^T X = B: U^T forwards (a slab's U column block against the rows above it), L^T
            // backwards (against the rows below it), the interchanges in reverse. A^H X = B is
            // A^T conj(X) = conj(B).
            if (cplx && trans == 2)
                for (const Block& blk : blocks) conjugate(blk);
            pass(false, from_top, to_slab_end, [&](uint64_t k0, uint64_t kc, const T* u, T* xb, blas_int W, uint64_t) {
                if (k0 > 0)
                    blas::gemm(CblasColMajor, CblasTrans, CblasNoTrans, static_cast<blas_int>(kc), W, static_cast<blas_int>(k0),
                               T(-1), u, N, xb, N, T(1), xb + k0, N);
                blas::trsm(CblasColMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, static_cast<blas_int>(kc), W, T(1),
                           u + k0, N, xb + k0, N);
            });
            pass(true, from_slab, to_end, [&](uint64_t k0, uint64_t kc, const T* l, T* xb, blas_int W, uint64_t) {
                const uint64_t k1 = k0 + kc;
                if (n > k1)
                    blas::gemm(CblasColMajor, CblasTrans, CblasNoTrans, static_cast<blas_int>(kc), W, static_cast<blas_int>(n - k1),
                               T(-1), l + k1, N, xb + k1, N, T(1), xb + k0, N);
                blas::trsm(CblasColMajor, CblasLeft, CblasLower, CblasTrans, CblasUnit, static_cast<blas_int>(kc), W, T(1),
                           l + k0, N, xb + k0, N);
            });
            // (P's rows: the interchanges in reverse, ?laswp's; an element at a time across the
            // columns took a cache line per element.)
            for (const Block& blk : blocks)
                swap_rows(blk.xb, static_cast<int64_t>(n), static_cast<int64_t>(blk.wc), ipiv.data(), 0, static_cast<int64_t>(n), true);
            if (cplx && trans == 2)
                for (const Block& blk : blocks) conjugate(blk);
        }
        // The group's columns [g0, g1) into X's rows (row-major; the group's columns are contiguous
        // in xbuf: column c of the group at c n). The inverse's: column c of Z is x's stored row
        // p(c), whole.
        const uint64_t wg = g1 - g0;
        const T* xg = xbuf.get();
        ParallelFor(0, static_cast<size_t>(inverse ? wg : n), [&](size_t k) {
            const uint64_t i = inverse ? perm[g0 + k] : k, c0 = inverse ? 0 : g0, c1 = inverse ? n : g1;
            T* row = xr.get(i, c0, c1, 0);  // row[j] is (i, j)
            if (inverse) std::memcpy(row, xg + k * n, n * sizeof(T));
            else for (uint64_t c = 0; c < wg; ++c) row[g0 + c] = xg[c * n + k];
            xr.put(row, i, c0, c1, 0);
        });
    }
    xs.finish();
}

}  // namespace

// An exact zero on the factor's diagonal (columns of `cols` stored values, n of them): solve's
// LinAlgError, before any work. The diagonal by chunks, each column's diagonal block its window: a
// sector a column past the memory, where the diagonal read through the mapping faulted the pages
// around every pivot in (inv at n = 8,000 under 500 MB: 0.55 GB, the factor whole).
template <typename T>
void raise_on_zero_pivot(const T* f, bool f_file, const MatrixBase& fs, uint64_t n, uint64_t cols) {
    const access::Layout F = factor_rows(f, n, cols, sizeof(T), f_file);
    const uint64_t u = chunk_columns(slab_columns(n, n, sizeof(T)));
    ChunkPieces diag;
    for (uint64_t k0 = 0; k0 < n; k0 += u) diag.add(k0, std::min(n, k0 + u), k0, std::min(n, k0 + u));
    walk(F, std::move(diag.pieces), io::Passes::once, factor_route(fs, F), [&](const io::RowPiece& piece) {
        const T* l = reinterpret_cast<const T*>(piece.data);
        for (uint64_t j = piece.r0; j < piece.r1; ++j)
            if (l[(j - piece.r0) * n + j] == T(0))
                throw pycauset::linalg_error("Singular matrix (zero pivot at " + std::to_string(j + 1) + ")");
    });
}

template <typename T>
void slab_lu_solve(const T* f, bool f_file, const MatrixBase& fs, uint64_t n, const int64_t* piv, const MatrixBase* b, uint64_t nrhs, MatrixBase& x,
                   int trans, bool singular_raises, uint64_t work, bool own_order) {
    if (singular_raises) raise_on_zero_pivot(f, f_file, fs, n, n);
    solve_by_chunks<T>(f, f_file, fs, n, piv, b, nrhs, x, trans, work, false, own_order);
}

template <typename T>
void slab_lu_back(const T* f, bool f_file, const MatrixBase& fs, uint64_t n, uint64_t nrhs, MatrixBase& x, uint64_t work) {
    raise_on_zero_pivot(f, f_file, fs, n, n + nrhs);
    solve_by_chunks<T>(f, f_file, fs, n, nullptr, nullptr, nrhs, x, 0, work, true);
}

template <typename T>
void slab_cholesky(const MatrixBase& a, char* base, const uint64_t* offsets, uint64_t bytes, bool file, const MatrixBase& lt,
                   uint64_t n, uint64_t work) {
    if (n == 0) return;
    const uint64_t w = slab_columns(n, n, sizeof(T));
    // Slab J holds L's rows [j0, n) of its columns (column-major, leading dimension n - j0). The
    // earlier columns are read a chunk of u at a time (a grid from column 0, across the slabs'
    // boundaries), each chunk's L rows [j0, n) from the packed rows of L^T. Past the memory the
    // slabs go g at a time: an earlier group's chunk is read once, rows from the group's first
    // row down, and applied to each slab of the group; the chunks from the group's first column
    // on (its own slabs, in memory, and the part of the chunk across that column read before it)
    // are put together in the layout a slab alone reads them in. The same calls on every slab.
    const uint64_t g = file ? slab_group(n, n, sizeof(T), work, true) : 1;
    const uint64_t u = chunk_columns(w);
    // An earlier chunk's L rows [g0, n), column-major (leading dimension n - g0), gathered from its
    // packed rows of L^T as the stored-rows source hands them over (its window: columns [g0, n) of
    // each row; past the memory read into its two buffers, drawn from the plan's work).
    const uint64_t ub = w < n ? u * n : 1;  // (one slab: no earlier columns)
    // (Beside the slabs and the chunk the walk's two buffers, or after it the group's own chunk.)
    const core::Plan least = past_work((g * w * n + ub + (file ? 2 * ub : g > 1 ? u * n : 0)) * sizeof(T), work);
    const core::PoolScratch<T> sbuf(g * w * n), chunk(ub);
    access::Layout LT;
    LT.base = base, LT.elem = sizeof(T), LT.rows = LT.cols = n, LT.offsets = offsets, LT.bytes = bytes, LT.file = file;
    auto off = [&](uint64_t c) { return c < n ? offsets[c] : bytes; };
    auto row = [&](uint64_t c) { return reinterpret_cast<T*>(base + off(c)); };  // L[c:n, c]
    const uint64_t slabs = (n + w - 1) / w;
    core::LoopProgress progress(static_cast<size_t>(slabs * (slabs + 1) / 2 * ((w + u - 1) / u)));
    size_t done = 0;
    auto tick = [&](size_t steps) {
        if (slabs > 1) progress.check_interrupt(done += steps);
    };
    // S -= L[j0:n, K] L[J, K]^H with the chunk's L rows [j0, n) at l (leading dimension lld): the
    // diagonal block's lower triangle by the rank-k update (?syrk / ?herk), the rows below it by
    // ?gemm. (A gemm over the whole slab computed the block's upper triangle too: 37% more flops
    // for the last of two slabs, and in-RAM cholesky 15-25% slower than one ?potrf at n = 8,000.)
    auto update = [&](T* s, uint64_t ld, uint64_t wj, const T* l, uint64_t lld, uint64_t wk) {
        blas::herk(CblasColMajor, CblasLower, CblasNoTrans, static_cast<blas_int>(wj), static_cast<blas_int>(wk), -1.0, l,
                   static_cast<blas_int>(lld), 1.0, s, static_cast<blas_int>(ld));
        if (ld > wj)
            blas::gemm(CblasColMajor, CblasNoTrans, CblasConjTrans, static_cast<blas_int>(ld - wj), static_cast<blas_int>(wj),
                       static_cast<blas_int>(wk), T(-1), l + wj, static_cast<blas_int>(lld), l, static_cast<blas_int>(lld), T(1),
                       s + wj, static_cast<blas_int>(ld));
    };
    for (uint64_t g0 = 0; g0 < n; g0 += g * w) {
        const uint64_t g1 = std::min(n, g0 + g * w), lg = n - g0;
        auto slab = [&](uint64_t j0) { return sbuf.get() + (j0 - g0) / w * w * n; };  // (leading dimension n - j0)
        for (uint64_t j0 = g0; j0 < g1; j0 += w) read_columns<T>(a, j0, n, j0, std::min(n, j0 + w), slab(j0));
        // The earlier groups' chunks, [k0, k1) truncated at g0. A chunk across g0 (the last) is
        // all of the first slab's; the others' use it with the columns after g0 (kept: the chunk
        // buffer holds the last one read).
        ChunkPieces earlier;
        for (uint64_t k0 = 0; k0 < g0; k0 += u) earlier.add(k0, std::min(g0, k0 + u), g0, n);
        const T* across = nullptr;
        // (L^T's rows before g0 are written by now: its route chosen here.)
        walk(LT, std::move(earlier.pieces), io::Passes::again, factor_route(lt, LT), [&](const io::RowPiece& piece) {
            const uint64_t k0 = piece.r0, k1 = piece.r1, wk = k1 - k0;
            T* l = chunk.get();
            ParallelFor(static_cast<size_t>(k0), static_cast<size_t>(k1), [&](size_t c) {
                std::memcpy(l + (c - k0) * lg, piece.data + (off(c) - off(k0)) + (g0 - c) * sizeof(T), lg * sizeof(T));
            });
            core::check_interrupt();
            const bool whole = k0 + u <= g0;
            for (uint64_t j0 = g0; j0 < (whole ? g1 : std::min(g1, g0 + 1)); j0 += w)
                update(slab(j0), n - j0, std::min(n, j0 + w) - j0, l + (j0 - g0), lg, wk);
            if (!whole) across = l;
            tick(whole ? (g1 - g0 + w - 1) / w : 1);
        });
        // (Past the walk: its buffers given back, the room for the group's own chunks.)
        const core::PoolScratch<T> own(g > 1 ? u * n : 1);
        for (uint64_t j0 = g0; j0 < g1; j0 += w) {
            const uint64_t j1 = std::min(n, j0 + w), wj = j1 - j0, ld = n - j0;
            T* s = slab(j0);
            // The chunks from the one across g0 to j0, from memory: column c's rows [j0, n) from the
            // chunk read across g0 (c < g0) or from its slab.
            for (uint64_t k0 = g0 / u * u; j0 > g0 && k0 < j0; k0 += u) {
                const uint64_t k1 = std::min(j0, k0 + u), wk = k1 - k0;
                T* o = own.get();
                ParallelFor(static_cast<size_t>(k0), static_cast<size_t>(k1), [&](size_t c) {
                    const uint64_t kj = c < g0 ? g0 : c / w * w;  // the first row of its copy
                    const T* src = c < g0 ? across + (c - k0) * lg : slab(kj) + (c - kj) * (n - kj);
                    std::memcpy(o + (c - k0) * ld, src + (j0 - kj), ld * sizeof(T));
                });
                core::check_interrupt();
                update(s, ld, wj, o, ld, wk);
                tick(1);
            }
            if (j0) core::check_interrupt();
            // NumPy's route: ?potrf('L') on the column-major slab (the 'U' form on A^T has other nan /
            // inf parts: catalog 191).
            const lapack_int info = cpu::blocking(cpu::Work::Cholesky, blas::units<T>(blas::cost::potrf(static_cast<int64_t>(wj))), [&] {
                return blas::potrf(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(wj), s, static_cast<lapack_int>(ld));
            });
            if (info > 0) throw pycauset::linalg_error("cholesky: matrix is not positive definite");
            if (info < 0) throw std::runtime_error("cholesky: illegal argument to ?potrf");
            if (ld > wj)
                blas::trsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, CblasNonUnit, static_cast<blas_int>(ld - wj),
                           static_cast<blas_int>(wj), T(1), s, static_cast<blas_int>(ld), s + wj, static_cast<blas_int>(ld));
            // Column c of L from its diagonal down is row c of L^T.
            ParallelFor(static_cast<size_t>(j0), static_cast<size_t>(j1), [&](size_t c) {
                std::memcpy(row(c), s + (c - j0) * ld + (c - j0), (n - c) * sizeof(T));
            });
            if (file) core::write_behind_account(row(j0), off(j1) - off(j0));
            tick(1);
        }
    }
}

// Columns [j0, c1) of U (upper) or unit lower L, rows [0, rows), into out (the result's rows) from the factor's columns
// from j0 (column-major s, leading dimension m): each stored row written across, in parallel blocks of them (64 x 64
// tiles were 20% slower at n = 1000). `packed`: the square one, a packed triangle: U's rows, each from its diagonal on;
// L^T's, each a column of L from its diagonal down.
template <typename T, bool upper>
void unpack_rows(const T* s, uint64_t m, uint64_t j0, uint64_t c1, io::Rows<T>& out, uint64_t rows, bool packed) {
    if (c1 <= j0) return;
    constexpr uint64_t B = 16;
    const bool columns = packed && !upper;
    const uint64_t r0 = columns ? j0 : 0, r1 = columns ? c1 : rows;
    ParallelFor(0, static_cast<size_t>((r1 - r0 + B - 1) / B), [=, &out](size_t rb) {
        for (uint64_t i = r0 + rb * B; i < std::min(r1, r0 + rb * B + B); ++i) {
            if (columns) {
                T* o = out.get(i, i, m, i);
                o[i] = T(1);
                std::copy(s + (i - j0) * m + i + 1, s + (i - j0) * m + m, o + i + 1);
                out.put(o, i, i, m, i);
                continue;
            }
            const uint64_t c0 = packed ? i : 0, b = std::max(j0, c0);
            if (b >= c1) continue;
            T* o = out.get(i, b, c1, c0);
            const T* x = s + i - j0 * m;  // x[j m] = F(i, j)
            for (uint64_t j = b; j < c1; ++j) o[j] = upper ? (j >= i ? x[j * m] : T(0)) : (j < i ? x[j * m] : j == i ? T(1) : T(0));
            out.put(o, i, b, c1, c0);
        }
    });
}

UnpackCost slab_unpack_cost(uint64_t m, uint64_t n, DataType dt) {
    const uint64_t k = std::min(m, n), elem = static_cast<uint64_t>(rules::element_bits(dt)) / 8;
    UnpackCost c;
    c.label = "lu";
    c.makes_all = true;
    c.l = m == k ? c.returned("L", {k, k, dt, Structure::TRIANGULAR, true}, core::How::Once) : c.returned("L", {m, k, dt}, core::How::Once);
    c.u = n == k ? c.returned("U", {k, k, dt, Structure::TRIANGULAR, true}, core::How::Once) : c.returned("U", {k, n, dt}, core::How::Once);
    c.p = c.returned("p", core::Shape::vector<int64_t>(m), core::How::Once);
    c.add_operand(nullptr, m * n * elem);
    // (Two chunks of a file F's columns, slab_lu_unpack's: the factor's own buffers are given back by now.)
    const uint64_t work = std::min(2 * chunk_columns(slab_columns(m, n, elem)), n) * m * elem;
    c.routes[0] = core::Route{"slab_unpack", work, work, 0, 1.0};
    c.why = "unpacking the factor holds two chunks of its columns in memory";
    return c;
}

template <typename T>
void slab_lu_unpack(const T* f, bool f_file, const MatrixBase& fs, uint64_t m, uint64_t n, const int32_t* piv, int64_t* p, MatrixBase& l,
                    MatrixBase& u) {
    const uint64_t k = std::min(m, n), w = slab_columns(m, n, sizeof(T)), uc = chunk_columns(w);
    // F's columns a chunk at a time, whole (the stored-rows source's: past the memory read into its
    // two buffers, the one in use and the next).
    const access::Layout F = factor_rows(f, m, n, sizeof(T), f_file);
    ChunkPieces chunks;
    for (uint64_t j0 = 0; j0 < n; j0 += uc) chunks.add(j0, std::min(n, j0 + uc), 0, m);
    // (By columns: pieces of the rows of U and of a dense L; a square L's are its stored rows, in their order.)
    io::Stored ls(l, /*whole=*/true, /*scattered=*/m != k), us(u, /*whole=*/true, /*scattered=*/true);
    auto lr = ls.rows<T>(), ur = us.rows<T>();
    walk(F, std::move(chunks.pieces), io::Passes::once, factor_route(fs, F), [&](const io::RowPiece& piece) {
        const uint64_t j0 = piece.r0, j1 = piece.r1;
        const T* s = reinterpret_cast<const T*>(piece.data);
        // U's rows [0, k) and L's rows [0, m), columns [j0, j1).
        unpack_rows<T, true>(s, m, j0, j1, ur, k, us.layout().packed());
        unpack_rows<T, false>(s, m, j0, std::min(j1, k), lr, m, ls.layout().packed());
    });
    ls.finish();
    us.finish();
    // Row i of L U is row perm[i] of A (the interchanges in order): A = L[p] U, p its inverse.
    std::vector<int64_t> perm(m);
    for (uint64_t i = 0; i < m; ++i) perm[i] = static_cast<int64_t>(i);
    for (uint64_t i = 0; i < k; ++i) std::swap(perm[i], perm[static_cast<uint64_t>(piv[i])]);
    for (uint64_t i = 0; i < m; ++i) p[perm[i]] = static_cast<int64_t>(i);
}

#define PYCAUSET_SLAB_LU(T)                                                                                       \
    template void slab_lu_factor<T>(const MatrixBase&, T*, bool, const MatrixBase&, uint64_t, uint64_t, int32_t*, uint64_t,          \
                                    const MatrixBase*, bool);                                                    \
    template void slab_lu_back<T>(const T*, bool, const MatrixBase&, uint64_t, uint64_t, MatrixBase&, uint64_t);                 \
    template void slab_lu_solve<T>(const T*, bool, const MatrixBase&, uint64_t, const int64_t*, const MatrixBase*, uint64_t, MatrixBase&, \
                                   int, bool, uint64_t, bool);                                         \
    template void slab_cholesky<T>(const MatrixBase&, char*, const uint64_t*, uint64_t, bool, const MatrixBase&, uint64_t, uint64_t); \
    template void slab_lu_unpack<T>(const T*, bool, const MatrixBase&, uint64_t, uint64_t, const int32_t*, int64_t*, MatrixBase&, MatrixBase&);
PYCAUSET_SLAB_LU(float)
PYCAUSET_SLAB_LU(double)
PYCAUSET_SLAB_LU(std::complex<float>)
PYCAUSET_SLAB_LU(std::complex<double>)
#undef PYCAUSET_SLAB_LU

}  // namespace pycauset::ooc
