#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Reductions.hpp"

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <memory>
#include <optional>
#include <bit>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "Values.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include <mutex>
#include "../compute/ooc/Panels.hpp"  // panel_rows
#include "pycauset/math/Access.hpp"  // access::kTile
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "ReduceFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"

#include "ReduceAccumulators.hpp"

namespace pycauset {
namespace {
// The entry of a whole-matrix reduction: f(a, C{}) with `a` the matrix as the reduce family reads
// it (as_stored: a transpose by its storage's rows; Read::as_is: as it is, for a result that
// depends on the logical order) and C the compute type of m's reduction of kind k; then the
// kernel's name for the trace (none: a scan inside another entry, which names its own).
enum class Read { stored, as_is };
template <typename F>
void reduce_entry(const MatrixBase& m, ReductionValue::Kind k, const char* name, F&& f, Read read = Read::stored) {
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = read == Read::as_is ? m : as_stored(m, keep);
    with_reduce_compute(m, k, [&](auto c) { f(a, c); });
    if (name) debug_trace::set_last(name);
}

// Number of set bits of a bit triangle (strict or with diagonal): the order layer's counts family
// over its relation (order/Families.hpp, relation_count; stored bits out of core: explicit
// reads; RelationMatrix.hpp: the points of a causal matrix whose bits are not built).
int128 count_ones(const order::Relation& r) { return static_cast<int128>(order::relation_count(r)); }

// The causal bits a whole-matrix count asks the order layer about (any orientation; a subview is
// counted by the reduce family); null for any other matrix.
std::shared_ptr<const order::Relation> causal_counted(const MatrixBase& m) {
    if (m.is_subview()) return nullptr;
    auto r = order::relation_of(m);  // (null for any class but bits)
    return r && r->layout().triangle() ? r : nullptr;
}

}  // namespace

// Reductions of a pending product that never compute it. The kinds are the eager
// ones: Int for an integer product (exact), Real / Complex for float / complex (tier A).

static bool product_counts(const ProductView& p, DataType dt) {  // C @ C': exact integer counts
    return is_int_dtype(dt) && p.left->get_data_type() == DataType::BIT && p.right->get_data_type() == DataType::BIT;
}

// A product's factor applied to a reduction of L @ R (the factor of a view of the product: s P,
// s P^T). Integer counts take an exact integer factor only (else nullopt: computed as usual).
static std::optional<ReductionValue> with_factor(ReductionValue v, std::complex<double> s) {
    if (s == std::complex<double>(1.0, 0.0)) return v;
    switch (v.kind) {
        case ReductionValue::Kind::Int:
            if (s.imag() != 0.0 || !scalar::is_exact_int_factor(s) || std::abs(s.real()) > 4294967296.0) return std::nullopt;
            v.i *= static_cast<int64_t>(s.real());
            return v;
        case ReductionValue::Kind::Real:
            if (s.imag() != 0.0) return std::nullopt;
            v.r *= s.real();
            return v;
        case ReductionValue::Kind::Complex:
            v.c *= s;
            return v;
    }
    return std::nullopt;
}

// sum(L @ R) = (1^T L)(R 1): L's column sums against R's row sums, two matrix-vector products.
static std::optional<ReductionValue> product_sum(const MatrixBase& m) {
    const auto pv = pending_product_view(m);
    const DataType dt = m.get_data_type();
    if (!pv || !(is_blas_dtype(dt) || product_counts(*pv, dt))) return std::nullopt;
    const ProductView* p = &*pv;
    auto ones = [](uint64_t n) {
        auto v = std::make_unique<DenseVector<double>>(n, std::string());
        std::fill(v->data(PYCAUSET_RAW), v->data(PYCAUSET_RAW) + n, 1.0);
        return v;
    };
    const auto col = vector_matrix_multiply(*ones(p->left->rows()), *p->left);  // 1^T L
    const auto row = matrix_vector_multiply(*p->right, *ones(p->right->cols()));  // R 1
    const uint64_t k = p->left->cols();
    ReductionValue out;
    if (product_counts(*p, dt)) {  // counts below 2^53: exact in float64, multiplied in 128 bits
        out.kind = ReductionValue::Kind::Int;
        for (uint64_t i = 0; i < k; ++i)
            out.i += static_cast<int128>(static_cast<int64_t>(col->get_element_as_double(i))) *
                     static_cast<int64_t>(row->get_element_as_double(i));
    } else if (is_complex_dtype(dt)) {
        out.kind = ReductionValue::Kind::Complex;
        for (uint64_t i = 0; i < k; ++i) out.c += col->get_element_as_complex(i) * row->get_element_as_complex(i);
    } else {
        out.kind = ReductionValue::Kind::Real;
        for (uint64_t i = 0; i < k; ++i) out.r += col->get_element_as_double(i) * row->get_element_as_double(i);
    }
    auto scaled = with_factor(out, p->factor);
    if (scaled) debug_trace::set_last("lazy.sum");
    return scaled;
}

static ReductionValue sum_compute(const MatrixBase& m);

ReductionValue sum(const MatrixBase& m) {
    return derived_algebra::scalar<ReductionValue>(m, derived_algebra::Rule::Linear, "sum", "", [&] { return sum_compute(m); });
}

static ReductionValue trace_eager(const MatrixBase& m);

// sum(L * R^T) by blocks (MEMORY_PLAN.md §3.4.2, step 7: bug catalog 493, 524's trace; 550): each
// block the zip family's product of L's window against R^T's (mirror tiles of R's storage), summed
// by the reduce family; the blocks run in parallel (each on one thread) and their sums are added
// in order. The products are written into scratch matrices made once, in RAM, under the call's
// plan (core/Destination.hpp: no block's storage is placed by the memory pressure: at 3.3x the
// RAM each went to a file, 12 GB written for nothing). A block is one panel (ooc::kPanelBytes) of
// whole rows, or access::kTile rows (a page of each of R's stored rows) by as many columns.
//
// R^T the transpose of L's own storage (trace(A @ A): the same view of one matrix, factors aside,
// conjugated alike): L_ab R_ba is its mirror's term, so the blocks are square tiles (I, J) with
// I <= J, an off-diagonal tile counted twice, and every element is read once (the block route
// read A twice, as L and as R^T: 65 s against 43 at 3.3x).
//
// Past the memory, L and R are each read once and nothing is written: two 9.25 GB operands on a
// 15 GB machine 14.1 s, against 15.7 s for A * B^T formed whole in RAM (blocks one after another,
// each in parallel: 19.5 s; 2,048 rows: 19.8 s; whole rows, 246: 22.4 s). The blocks are a function
// of the shape and the dtype only: the same in RAM and in a file, whatever the thread count.
static ReductionValue sum_of_product_blocks(const MatrixBase& l, const MatrixBase& rt, DataType dt) {
    uint64_t e = 1;
    visit_dtype(dt, [&](auto tag) { e = sizeof(typename decltype(tag)::type); });
    const uint64_t rows = l.rows(), k = l.cols();
    const bool mirror = rows == k && l.shared_mapper() && l.shared_mapper() == rt.shared_mapper() && !l.is_subview() &&
                        !rt.is_subview() && !l.is_transposed() && rt.is_transposed() &&
                        l.is_conjugated() == rt.is_conjugated() && cls::bit_view(l) == nullptr;
    // The blocks: bands of `band` rows by spans of `width` columns. Mirrored: square blocks (I, J >= I)
    // of `side` a side (8 MB: 1,024 doubles; 2,560 took 0.43 s in RAM at n = 12,000 against 0.09),
    // taken by tiles of `ask` a side (64 KB of each stored row): a file's tile and its mirror are
    // asked for at once by the tile's first block (io::ask_band), so the disk reads 64 KB runs.
    // The blocks alone read 1-8 KB of each row: a 16 GB float64 file past the memory in 5 KB disk
    // requests, 25.0 s; tiles of 64 KB runs 13.8 s, of 32 KB 18.3 s and 16 KB 21.4 s (they read
    // the file 1.4-1.6 times: a run's partial pages at the tiles' edges).
    uint64_t band = ooc::panel_rows(k * e), width = k, side = 0, ask = 0, stored = e;
    visit_dtype(l.get_data_type(), [&](auto tag) { stored = sizeof(typename decltype(tag)::type); });
    if (mirror) {
        const uint64_t s8 = static_cast<uint64_t>(std::sqrt(static_cast<double>(ooc::kPanelBytes / 8 / e)));
        side = std::max<uint64_t>(access::kTile, s8 / access::kTile * access::kTile);
        ask = std::max(side, 2 * access::kRunBytes / stored / side * side);
        band = width = side;
    } else if (band < access::kTile) {
        band = access::kTile;
        width = std::max<uint64_t>(access::kTile, ooc::kPanelBytes / (band * e) / access::kTile * access::kTile);
    }
    struct Block {
        uint64_t r0, r1, c0, c1;
        bool twice;
        access::Region tile, mirror;  // mirrored: the block's tile and its mirror (asked for by its first block)
        bool first;
    };
    std::vector<Block> blocks;
    if (mirror) {
        for (uint64_t t0 = 0; t0 < rows; t0 += ask)
            for (uint64_t u0 = t0; u0 < k; u0 += ask) {
                const access::Region tile{t0, std::min(rows, t0 + ask), u0, std::min(k, u0 + ask)};
                const access::Region image{tile.j0, tile.j1, tile.i0, tile.i1};
                bool first = true;
                for (uint64_t r0 = tile.i0; r0 < tile.i1; r0 += side)
                    for (uint64_t c0 = u0 == t0 ? r0 : tile.j0; c0 < tile.j1; c0 += side) {
                        blocks.push_back({r0, std::min(rows, r0 + side), c0, std::min(k, c0 + side), c0 != r0, tile, image, first});
                        first = false;
                    }
            }
    } else {
        for (uint64_t r0 = 0; r0 < rows; r0 += band)
            for (uint64_t c0 = 0; c0 < k; c0 += width)
                blocks.push_back({r0, std::min(rows, r0 + band), c0, std::min(k, c0 + width), false, {}, {}, false});
    }
    // A file's tile: its rows' runs over the tile asked for at once (io::ask_band: none in RAM).
    std::optional<access::Layout> tiles;
    if (mirror)
        visit_dtype(dt, [&](auto tag) {  // (the layout is the storage's, whatever type it is read into)
            using T = typename decltype(tag)::type;
            if constexpr (values::is_compute_v<T>) tiles = values::Reader<T>(l).layout();
        });

    // Scratch for the whole blocks' products: one a thread, made here under a plan that claims them
    // (RAM), each a destination while a block's product is written into it.
    const DataType pd = promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, l.get_data_type(),
                                           rt.get_data_type()).result_dtype;
    const uint64_t h = std::min(band, rows), w = std::min(width, k);
    const uint64_t scratch_bytes = h * w * e, threads = std::min<uint64_t>(ThreadPool::get_num_threads(), blocks.size());
    // The operands' storage read once each (mirrored: one storage, every element once), declared
    // to the plan: their residency is the plan's, and the read check holds the blocks to it.
    core::Cost cost;
    cost.op = "trace";
    cost.routes[0] = {.name = "blocks", .work_min = 0, .work_want = threads * scratch_bytes, .passes = 1.0};
    cost.bound_storage = false;
    core::Operand operands[2];
    for (const MatrixBase* x : {&l, &rt}) {
        const auto mp = x->shared_mapper();
        if (mp && !mp->is_pending()) operands[cost.n_operands++] = {mp.get(), mp->get_data_size()};
    }
    cost.operands = operands;
    core::Plan plan(cost);
    std::vector<std::unique_ptr<MatrixBase>> scratch;
    if (pd != DataType::BIT)
        for (uint64_t t = 0; t < threads && (t + 1) * scratch_bytes <= plan.claimed(); ++t)
            scratch.push_back(ObjectFactory::create_matrix(h, w, pd, Structure::DENSE, ""));
    std::mutex free_mutex;
    std::vector<MatrixBase*> free;
    for (auto& m : scratch) free.push_back(m.get());

    std::vector<ReductionValue> part(blocks.size());
    ParallelFor(0, part.size(), [&](size_t q) {
        const Block& b = blocks[q];
        const io::BandAsk asked = tiles ? io::ask_band(*tiles, b.tile, b.first) : io::BandAsk{};
        const io::BandAsk image = tiles && b.mirror.i0 != b.tile.i0 ? io::ask_band(*tiles, b.mirror, b.first) : io::BandAsk{};
        const auto x = block::cut(l, b.r0, b.r1, b.c0, b.c1), y = block::cut(rt, b.r0, b.r1, b.c0, b.c1);
        MatrixBase* into = nullptr;
        {
            std::lock_guard<std::mutex> lock(free_mutex);
            if (!free.empty()) into = free.back(), free.pop_back();
        }
        ReductionValue v;
        if (into) {
            std::unique_ptr<MatrixBase> r;
            bool taken = false;
            {
                core::Destination d(*into);
                r = elementwise_multiply(*x, *y);
                taken = d.taken();
            }
            v = sum(*r);
            if (taken) core::assign(*into, *r, true);  // (its version moves: the next block's sum is its own)
            r.reset();
            std::lock_guard<std::mutex> lock(free_mutex);
            free.push_back(into);
        } else {
            v = sum(*elementwise_multiply(*x, *y));
        }
        if (b.twice) {
            if (v.kind == ReductionValue::Kind::Int) v.i = v.i + v.i;
            else if (v.kind == ReductionValue::Kind::Real) v.r += v.r;
            else v.c += v.c;
        }
        part[q] = v;
    });
    ReductionValue out;
    for (size_t q = 0; q < part.size(); ++q) {
        const ReductionValue& v = part[q];
        if (q == 0) out = v;
        else if (v.kind == ReductionValue::Kind::Int) out.i += v.i;
        else if (v.kind == ReductionValue::Kind::Real) out.r += v.r;
        else out.c += v.c;
    }
    return out;
}

static ReductionValue trace_compute(const MatrixBase& m) {
    // trace(A @ B) = sum(A * B^T) for a square pending product: O(n k), not O(n^2 k).
    if (const auto p = pending_product_view(m); p && m.rows() == m.cols() &&
                                                (is_blas_dtype(m.get_data_type()) || product_counts(*p, m.get_data_type()))) {
        ReductionValue out = sum_of_product_blocks(*p->left, *p->right->transpose(), m.get_data_type());
        if (product_counts(*p, m.get_data_type())) {
            out.kind = ReductionValue::Kind::Int;
        } else if (is_complex_dtype(m.get_data_type())) {
            if (out.kind == ReductionValue::Kind::Real) out.c = out.r;
            out.kind = ReductionValue::Kind::Complex;
        } else if (out.kind != ReductionValue::Kind::Real) {
            return trace_eager(m);
        }
        auto scaled = with_factor(out, p->factor);
        if (!scaled) return trace_eager(m);
        debug_trace::set_last("lazy.trace");
        return *scaled;
    }
    return trace_eager(m);
}

static ReductionValue trace_eager(const MatrixBase& m) {
    const uint64_t n = std::min(m.rows(), m.cols());
    const DataType dt = m.get_data_type();
    const std::complex<double> f = m.get_scalar();
    const bool int_like = dt != DataType::BIT && !is_real_float_dtype(dt) && !is_complex_dtype(dt);
    ReductionValue out;
    if ((int_like && scalar::is_exact_int_factor(f)) ||  // conj of an integer is a no-op
        (dt == DataType::BIT && f == std::complex<double>(1.0, 0.0))) {
        out.kind = ReductionValue::Kind::Int;
        // Signed / narrow storage: the typed diagonal reader (exact: integer storage times an
        // integer factor wraps in the storage type, as below) and a plain sum. Per-element get()
        // took 8 us at n = 1024 (NumPy 2.2). uint64 values do not fit its int64.
        if ((int_like && dt != DataType::UINT64) || dt == DataType::BIT) {  // bits: 0 / 1
            std::vector<int64_t> d(n);
            read_diagonal(m, d.data());
            const bool narrow = dt != DataType::INT64 && n < (uint64_t{1} << 31);  // no int64 overflow
            if (narrow) {
                int64_t acc = 0;
                for (const int64_t x : d) acc += x;
                out.i = acc;
            } else {
                int128 acc = 0;  // n values below 2^63 in magnitude: no int128 overflow
                for (const int64_t x : d) acc += x;
                out.i = acc;
            }
            return out;
        }
        // uint64: the same reader in uint64 (the view's integer factor wraps there), summed in int128.
        std::vector<uint64_t> d(n);
        read_diagonal(m, d.data());
        int128 acc = 0;
        for (const uint64_t x : d) acc += static_cast<int128>(x);
        out.i = acc;
        return out;
    }
    // Real or complex: the typed diagonal reader.
    auto diag_sum = [&](auto zero) {
        using W = decltype(zero);
        std::vector<W> d(n);
        read_diagonal(m, d.data());
        // Four accumulators (one serialised on the add's latency: ~1.5 us of a 1024 trace).
        W acc = zero, a1 = zero, a2 = zero, a3 = zero;
        uint64_t i = 0;
        for (; i + 4 <= n; i += 4) { acc += d[i]; a1 += d[i + 1]; a2 += d[i + 2]; a3 += d[i + 3]; }
        for (; i < n; ++i) acc += d[i];
        return (acc + a1) + (a2 + a3);
    };
    if (is_complex_dtype(dt) || f.imag() != 0.0) {
        out.kind = ReductionValue::Kind::Complex;
        out.c = diag_sum(std::complex<double>(0.0, 0.0));
        return out;
    }
    out.kind = ReductionValue::Kind::Real;
    out.r = diag_sum(0.0);
    return out;
}

ReductionValue trace(const MatrixBase& m) {
    return derived_algebra::scalar<ReductionValue>(m, derived_algebra::Rule::Linear, "trace", "", [&] { return trace_compute(m); });
}

ReductionValue sum(const VectorBase& v) {
    auto row = as_row_matrix(v);
    return sum(*row);
}

// Entry: extremes (protocol: Adding Operations).
//   result:     the smallest and largest logical value, in the operand's kind (Int: exact,
//               uint64 included; Real; Complex)
//   rules:      an identity: its value and 0, O(1)
//   kernel:     the reduce family (ReduceFamily.hpp) with RealExt / ComplexExt below. Real: nan
//               if any element is nan; Complex: lexicographic, the first nan in row-major order.
namespace {

// An extremes loop's `bounded` flag, where it has one. A function template, not an `if constexpr`
// in the caller's generic lambda: VS 18 (14.51) loses that lambda's captures inside it (C2065).
template <class E>
void set_bounded(E& e, bool bounded) {
    if constexpr (requires { e.bounded; }) e.bounded = bounded;
}

Extremes reduce_extremes(const MatrixBase& m) {
    const ReductionValue::Kind k = value_kind(m);
    ReductionValue lo, hi;
    lo.kind = hi.kind = k;
    const bool bits = m.get_data_type() == DataType::BIT;
    reduce_entry(m, k, "reduce.extremes", [&](const MatrixBase& a, auto c) {
        using C = decltype(c);
        ExtremesOf<C> init;
        set_bounded(init, bits);
        reduce::run<C>(a, init).store(lo, hi);
    }, k == ReductionValue::Kind::Complex ? Read::as_is : Read::stored);  // (complex: a nan result is the first in row-major order)
    return {lo, hi};
}

}  // namespace

static ReductionValue sum_compute(const MatrixBase& m) {
    if (auto v = product_sum(m)) return *v;
    ReductionValue out;
    out.kind = value_kind(m);
    if (m.rows() == 0 || m.cols() == 0) return out;
    // Causal bits: the order layer's count (a relation held as lists answers without its bits).
    if (const auto t = out.kind == ReductionValue::Kind::Int ? causal_counted(m) : nullptr) {
        out.i = count_ones(*t);
        return out;
    }
    reduce_entry(m, out.kind, "reduce.sum", [&](const MatrixBase& a, auto c) {
        reduce::run<decltype(c)>(a, SumOf<decltype(c)>{}).store(out);
    });
    return out;
}


// Entry: the Frobenius norm (NumPy's norm of a matrix; a vector's L2 norm through its 1 x n row).
//   result:  sqrt(sum |x|^2) over the view's logical values (rounded to a half / single view's
//            dtype; integers under an integer factor wrapped first), summed in double
//   kernel:  the reduce family with SquareSum: a mirror counts twice, bits by their counts, a
//            diagonal by its n values; transposition is read as stored
double frobenius_norm(const MatrixBase& m) {
    if (m.rows() == 0 || m.cols() == 0) return 0.0;
    double s = 0.0;
    reduce_entry(m, value_kind(m), "reduce.norm", [&](const MatrixBase& a, auto c) {
        s = reduce::run<decltype(c)>(a, SquareSum<decltype(c)>{}).s;
    });
    return std::sqrt(s);
}

namespace {

// A causal matrix whose bits are not built, or an integer cast view k C over them (no diagonal
// shift, factor 1): its values are 0 (below the diagonal and on it), the clear cells' value where
// a bit is clear and the set cells' where one is set, so the order layer's bit count answers which
// occur, without building the bits (541; C + 2 C plans its dtype from them). Null otherwise.
std::optional<Extremes> relation_extremes(const MatrixBase& m) {
    const DataType dt = m.get_data_type();
    if (m.get_structure() != Structure::TRIANGULAR || m.is_subview() || m.is_conjugated() ||
        m.get_scalar() != std::complex<double>(1.0, 0.0) || m.rows() != m.cols() || (dt != DataType::BIT && !is_int_dtype(dt)))
        return std::nullopt;
    const BitView* bv = m.as_bit_view();
    if (dt != DataType::BIT && !bv) return std::nullopt;
    const MatrixBase& bits = bv ? static_cast<const MatrixBase&>(bv->bits()) : m;
    const auto rel = order::pending_relation(bits);
    if (!rel || cls::stored_diagonal(bits)) return std::nullopt;
    int128 one = 1, zero = 0;
    if (bv) {
        const BitView::Cells c = bv->cells();
        if (c.diag || bv->is_materialized()) return std::nullopt;
        one = static_cast<int128>(c.one.real());
        zero = static_cast<int128>(c.zero.real());
    }
    const uint64_t n = m.rows(), set = order::relation_count(*rel);
    int128 lo = 0, hi = 0;  // (the diagonal's 0)
    auto occurs = [&](int128 v) { lo = std::min(lo, v), hi = std::max(hi, v); };
    if (set > 0) occurs(one);
    if (n > 1 && set < n * (n - 1) / 2) occurs(zero);  // packed-ok (a count of pairs)
    ReductionValue l, h;
    l.kind = h.kind = ReductionValue::Kind::Int;
    l.i = lo, h.i = hi;
    debug_trace::set_last("order.extremes");
    return Extremes{l, h};
}

Extremes extremes_compute(const MatrixBase& m) {
    if (m.rows() == 0 || m.cols() == 0)
        throw std::invalid_argument("zero-size array to reduction operation maximum which has no identity");
    const DataType dt = m.get_data_type();
    const std::complex<double> f = m.get_scalar();
    debug_trace::set_last("extremes");
    if (m.get_structure() == Structure::IDENTITY && !m.is_subview()) {
        // O(1): the values are v (the diagonal) and 0 (off it). Read v as the typed readers do
        // (the scan read every diagonal entry: 2^40 of them for identity(2^40) * 2).
        std::complex<double> v{};
        ReductionValue x;
        visit_matrix(m, [&](const auto& t) {
            using T = std::decay_t<decltype(t.get(0, 0))>;
            const T raw = t.get(0, 0);
            if constexpr (rules::Rules<T>::is_bool) {
                x.kind = ReductionValue::Kind::Int;
                x.i = raw ? 1 : 0;
                return;
            } else if constexpr (!rules::Rules<T>::is_float) {
                if (scalar::is_exact_int_factor(f)) {
                    x.kind = ReductionValue::Kind::Int;
                    x.i = static_cast<int128>(scalar::wrap_scale(raw, static_cast<int64_t>(f.real())));
                    return;
                }
            }
            v = view_value(raw, f, m.is_conjugated());
        });
        if (x.kind != ReductionValue::Kind::Int) {
            if (is_complex_dtype(dt) || f.imag() != 0.0) { x.kind = ReductionValue::Kind::Complex; x.c = v; }
            else { x.kind = ReductionValue::Kind::Real; x.r = v.real(); }
        }
        if (m.rows() == 1 && m.cols() == 1) return {x, x};
        ReductionValue zero;
        zero.kind = x.kind;
        const bool neg = x.kind == ReductionValue::Kind::Int ? x.i < 0
                       : x.kind == ReductionValue::Kind::Real ? x.r < 0
                       : (x.c.real() < 0 || (x.c.real() == 0 && x.c.imag() < 0));
        const bool nan = x.kind == ReductionValue::Kind::Real ? x.r != x.r
                       : x.kind == ReductionValue::Kind::Complex && (x.c.real() != x.c.real() || x.c.imag() != x.c.imag());
        if (nan) return {x, x};
        return neg ? Extremes{x, zero} : Extremes{zero, x};
    }
    if (auto e = relation_extremes(m)) return *e;
    return reduce_extremes(m);
}

}  // namespace

namespace {
// Where m's extremes are kept: its storage's cache under its view's key, a transpose's under the
// untransposed view's (the same values: A and A.T one scan, not two; catalog 558; integers and
// bits only: a float transpose's first nan is another element). None without a cache.
struct ExtremesSlot {
    std::shared_ptr<MemoryMapper> mapper;
    std::string key;
};
std::optional<ExtremesSlot> extremes_slot(const MatrixBase& m) {
    if (!derived_cache::ranges_on() || m.is_subview()) return std::nullopt;
    if (const auto* bv = cls::bit_view(m); bv && bv->is_materialized()) return std::nullopt;
    auto mapper = m.shared_mapper();
    if (!mapper) return std::nullopt;
    const DataType dt = m.get_data_type();
    if (m.is_transposed() && is_integer_or_bit(dt))
        return ExtremesSlot{std::move(mapper), derived_cache::view_key(*m.transpose(), "extremes", "")};
    return ExtremesSlot{std::move(mapper), derived_cache::view_key(m, "extremes", "")};
}
void put(const ExtremesSlot& slot, uint64_t version, const Extremes& e) {
    slot.mapper->cache_put(slot.key, version, std::any(e));
    derived_cache::stores().fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

std::optional<Extremes> kept_extremes(const MatrixBase& m) {
    const auto slot = extremes_slot(m);
    std::any hit;
    if (!slot || !slot->mapper->cache_get(slot->key, hit)) return std::nullopt;
    if (const auto* e = std::any_cast<Extremes>(&hit)) return *e;
    return std::nullopt;
}

Extremes extremes(const MatrixBase& m) {
    if (const auto e = kept_extremes(m)) {
        derived_cache::hits().fetch_add(1, std::memory_order_relaxed);
        return *e;
    }
    const auto slot = extremes_slot(m);
    const uint64_t version = slot ? slot->mapper->version() : 0;
    const Extremes e = extremes_compute(m);
    if (slot) put(*slot, version, e);
    return e;
}

void record_extremes(const MatrixBase& m, const Extremes& e) {
    // (A writer's values: not counted as a measured store.)
    if (const auto slot = extremes_slot(m)) slot->mapper->cache_put(slot->key, slot->mapper->version(), std::any(e));
}

namespace {
thread_local MeasuredReads* t_measured = nullptr;  // the innermost scope on this thread
}  // namespace

MeasuredReads::MeasuredReads(std::initializer_list<const MatrixBase*> operands, bool packed) : outer_(t_measured) {
    if (core::Destination::open()) return;
    for (const MatrixBase* m : operands) {
        if (count_ == 2 || !measures_extremes(*m, packed)) continue;
        bool seen = false;  // (A + A: one storage, one probe)
        for (int k = 0; k < count_; ++k) seen = seen || entries_[k].m->shared_mapper() == m->shared_mapper();
        if (seen) continue;
        entries_[count_].m = m;
        entries_[count_++].version = m->shared_mapper()->version();
    }
    if (count_ > 0) t_measured = this;
}

MeasuredReads::~MeasuredReads() {
    if (count_ == 0) return;
    t_measured = outer_;
    for (int k = 0; k < count_; ++k) {
        const Entry& e = entries_[k];
        const auto slot = extremes_slot(*e.m);
        // Measured on its stored values at least (a kernel writing a symmetric or triangular
        // result reads only them); its logical extremes theirs with what its Layout does not store
        // (a triangle's structural zeros) and their mirror by the class's rule (Reader::mirror).
        const values::Reader<double> r(*e.m);
        const access::Layout& L = r.layout();
        const uint64_t count = e.probe.count.load();
        if (!slot || !r.blocks() || count < L.stored() || count == 0) continue;
        int64_t lo = e.probe.lo.load(), hi = e.probe.hi.load();
        if (L.zeros && L.stored() < L.rows * L.cols) lo = std::min<int64_t>(lo, 0), hi = std::max<int64_t>(hi, 0);
        const int64_t a = static_cast<int64_t>(r.mirror(static_cast<double>(lo)));
        const int64_t b = static_cast<int64_t>(r.mirror(static_cast<double>(hi)));
        lo = std::min({lo, a, b}), hi = std::max({hi, a, b});
        Extremes x;
        x.lo.kind = x.hi.kind = ReductionValue::Kind::Int;
        x.lo.i = lo, x.hi.i = hi;
        put(*slot, e.version, x);
    }
}

ReadProbe* MeasuredReads::of(const MatrixBase& m) {
    if (!t_measured || m.is_subview() || m.is_conjugated()) return nullptr;
    const auto mapper = m.shared_mapper();
    for (MeasuredReads* s = t_measured; s; s = s->outer_)
        for (int k = 0; k < s->count_; ++k)
            if (s->entries_[k].m->shared_mapper() == mapper && s->entries_[k].m->get_scalar() == m.get_scalar())
                return &s->entries_[k].probe;
    return nullptr;
}

bool measures_extremes(const MatrixBase& m, bool packed) {
    const DataType dt = m.get_data_type();
    if (!derived_cache::ranges_on() || m.is_subview() || !is_int_dtype(dt) || dt == DataType::INT64 ||
        dt == DataType::UINT64 || cls::bit_view(m) || !m.shared_mapper() || m.rows() == 0 || m.cols() == 0)
        return false;
    // A storage the planner reads (its Layout): dense, or with `packed` a packed one (a square
    // triangle, the symmetric family), its factor 1 (a packed one's -1 too: an antisymmetric
    // transpose, the kernel negates what it measured).
    const values::Reader<double> r(m);
    const bool folded = r.layout().packed();
    if (!r.blocks() || (folded && !packed) ||
        (m.get_scalar() != std::complex<double>(1.0, 0.0) && !(folded && m.get_scalar() == -1.0)))
        return false;
    return !kept_extremes(m);
}

namespace {
inline void add_magnitude(StoredMagnitudes& acc, double x) {
    x = std::abs(x);
    if (!std::isfinite(x)) {
        acc.nonfinite = true;
    } else if (x != 0.0) {
        acc.hi = std::max(acc.hi, x);
        acc.lo = std::min(acc.lo, x);
    }
}
// The magnitudes of the values read (each part of a complex one), on the reduce family: which
// values occur, not how often.
template <typename C>
struct Magnitudes {
    // (|re| and |im| of -x, conj(x) and -conj(x) are x's: a packed kind's upper half holds them all.)
    static constexpr bool kCounts = false, kNegates = true, kConjugates = true;
    using R = rules::Rules<C>;
    StoredMagnitudes m;
    void values(const C* x, uint64_t len, Mirror) {
        // As minmax_body: min / max as selects and a sum of a - a (nan iff a nan or an infinity
        // was seen) vectorize; only a span with one takes the per-element rule.
        const auto* __restrict p = reinterpret_cast<const typename R::Real*>(x);
        const uint64_t e = R::parts * len;
        double lo = m.lo, hi = m.hi, bad = 0.0;
#pragma omp simd reduction(min : lo) reduction(max : hi) reduction(+ : bad)
        for (uint64_t q = 0; q < e; ++q) {
            const double a = std::abs(static_cast<double>(p[q])), nz = a == 0.0 ? lo : a;
            bad += a - a;
            hi = hi < a ? a : hi;
            lo = nz < lo ? nz : lo;
        }
        if (bad == bad) {
            m.lo = lo, m.hi = hi;
            return;
        }
        for (uint64_t q = 0; q < e; ++q) add_magnitude(m, static_cast<double>(p[q]));
    }
    void scaled(const C* x, uint64_t len, double k, Mirror) {
        for (uint64_t q = 0; q < len; ++q) add_magnitude(m, static_cast<double>(R::scaled(x[q], k)));
    }
    void repeat(C v, uint64_t, Mirror mi) { values(&v, 1, mi); }
    bool covers(C v) const {
        const auto* p = reinterpret_cast<const typename R::Real*>(&v);
        for (uint64_t q = 0; q < R::parts; ++q) {
            const double a = std::abs(static_cast<double>(p[q]));
            if (!(a == 0.0 || (std::isfinite(a) ? m.lo <= a && a <= m.hi : m.nonfinite))) return false;
        }
        return true;
    }
    void merge(const Magnitudes& o) {
        m = {std::min(m.lo, o.m.lo), std::max(m.hi, o.m.hi), m.nonfinite || o.m.nonfinite};
    }
    bool done() const { return false; }
};
template <typename V>
inline void add_magnitude(StoredMagnitudes& acc, const V& v) {
    Magnitudes<V> a{acc};
    a.values(&v, 1, Mirror::None);
    acc = a.m;
}
// The magnitudes of m's values with its view's factor and conjugation taken off (its stored
// values, read through its window).
StoredMagnitudes scan_magnitudes(const MatrixBase& m) {
    auto c = m.clone();
    auto* plain = static_cast<MatrixBase*>(c.get());
    plain->set_scalar(1.0);
    plain->set_conjugated(false);
    const auto k = is_complex_dtype(m.get_data_type()) ? ReductionValue::Kind::Complex : ReductionValue::Kind::Real;
    StoredMagnitudes out;
    reduce_entry(*plain, k, nullptr, [&](const MatrixBase& a, auto c) {
        out = reduce::run<decltype(c)>(a, Magnitudes<decltype(c)>{}).m;
    });
    return out;
}
}  // namespace

template <typename T>
void span_magnitudes(StoredMagnitudes& acc, const T* p, uint64_t len) {
    Magnitudes<T> a{acc};
    a.values(p, len, Mirror::None);
    acc = a.m;
}
template void span_magnitudes<float>(StoredMagnitudes&, const float*, uint64_t);
template void span_magnitudes<double>(StoredMagnitudes&, const double*, uint64_t);
template void span_magnitudes<std::complex<float>>(StoredMagnitudes&, const std::complex<float>*, uint64_t);
template void span_magnitudes<std::complex<double>>(StoredMagnitudes&, const std::complex<double>*, uint64_t);

namespace {
// The storage's, whatever the view: the key names the stored values only.
std::string magnitudes_key(const MatrixBase& m) {
    return std::string("magnitudes|") + dtype_name(m.get_data_type()) + "|" + std::to_string(static_cast<int>(m.get_structure()));
}
}  // namespace

void remember_magnitudes(const MatrixBase& m, uint64_t version, const StoredMagnitudes& s) {
    const auto mapper = m.shared_mapper();
    if (mapper && !m.is_subview() && derived_cache::ranges_on()) mapper->cache_put(magnitudes_key(m), version, std::any(s));
}

std::optional<StoredMagnitudes> stored_magnitudes(const MatrixBase& m, bool scan) {
    const DataType dt = m.get_data_type();
    if (m.is_subview() || !(is_real_float_dtype(dt) || is_complex_dtype(dt))) return std::nullopt;
    if (const auto* bv = cls::bit_view(m)) {
        if (bv->is_materialized()) return std::nullopt;
        // Its values are its cells' (the closure's one, -one and zero; a cast view's one, zero,
        // shift diagonal and structural zero): no storage scan.
        const BitView::Cells c = bv->cells();
        StoredMagnitudes out;
        add_magnitude(out, c.one);
        add_magnitude(out, c.zero);
        if (c.diag) add_magnitude(out, *c.diag);
        return out;
    }
    const auto mapper = m.shared_mapper();
    if (!mapper) return std::nullopt;
    const std::string key = magnitudes_key(m);
    std::any hit;
    if (mapper->cache_get(key, hit))
        if (const auto* e = std::any_cast<StoredMagnitudes>(&hit)) return *e;
    if (!scan) return std::nullopt;
    const uint64_t version = mapper->version();
    const StoredMagnitudes r = scan_magnitudes(m);
    if (derived_cache::ranges_on()) mapper->cache_put(key, version, std::any(r));
    return r;
}

namespace {
std::complex<double> view_factor(const MatrixBase& m) {
    return m.is_conjugated() ? std::conj(m.get_scalar()) : m.get_scalar();
}
bool unit_factor(std::complex<double> f) {
    return f == std::complex<double>(1.0, 0.0) || f == std::complex<double>(-1.0, 0.0);
}
}  // namespace

bool view_range_unknown(const MatrixBase& m) {
    const DataType dt = m.get_data_type();
    return !unit_factor(view_factor(m)) && !m.is_subview() && !cls::bit_view(m) &&
           (is_real_float_dtype(dt) || is_complex_dtype(dt)) && m.shared_mapper() && !stored_magnitudes(m, false);
}

bool view_leaves_range(const MatrixBase& m) {
    if (unit_factor(view_factor(m))) return false;
    auto s = stored_magnitudes(m, true);
    // A window: its own stored values, read in blocks of rows from a clone without the factor
    // (stored_magnitudes keeps the whole storage's, for unwindowed views). A window takes part
    // in the rule: (M[0:2, 0:1] * 2) * 0.5 of float32 3e38 must not fold to 3e38 (NumPy inf).
    if (!s && m.is_subview() && m.rows() > 0 && m.cols() > 0 &&
        (is_real_float_dtype(m.get_data_type()) || is_complex_dtype(m.get_data_type())))
        s = scan_magnitudes(m);
    return s && view_leaves_range(m, *s);
}

bool view_leaves_range(const MatrixBase& m, const StoredMagnitudes& magnitudes) {
    const std::complex<double> f = view_factor(m);
    if (unit_factor(f)) return false;
    const StoredMagnitudes* s = &magnitudes;
    const double re = std::abs(f.real()), im = std::abs(f.imag());
    if (!std::isfinite(re) || !std::isfinite(im)) return true;
    // 0 * inf: a zero factor, or a zero part of the factor against an inf / nan. A complex value's
    // real factor has one: NumPy multiplies by k + 0j, so (inf + 1j) * 2 is inf + nan j (issue #100).
    if (s->nonfinite && (re == 0.0 || im != 0.0 || is_complex_dtype(m.get_data_type()))) return true;
    if (s->hi == 0.0) return false;                      // all zeros
    // A zero factor over finite values reads exact zeros: 0 under every later factor, as NumPy's
    // steps give (identity((m, n)) * 0, a zero block, stays one under 2 * Z; it was written out).
    if (re == 0.0 && im == 0.0) return false;
    const double k = re + im, least = re == 0.0 ? im : im == 0.0 ? re : std::min(re, im);
    // The range of the view's own dtype: a float32 / float16 view's values are rounded to it on
    // every read, as NumPy's every step is ((2 * M) / 4 of 3e38 in float32 would fold to 1.5e38
    // where the steps give inf).
    const int bits = rules::float_part_bits(m.get_data_type());
    const double top = bits == 16   ? 65504.0
                       : bits == 32 ? std::numeric_limits<float>::max()
                                    : std::numeric_limits<double>::max();
    const double low = bits == 16   ? 6.103515625e-05  // 2^-14, float16's least normal value
                       : bits == 32 ? std::numeric_limits<float>::min()
                                    : std::numeric_limits<double>::min();
    return s->hi * k > top / 2 || s->lo * least < low;
}

Extremes extremes(const VectorBase& v) {
    auto row = as_row_matrix(v);
    return extremes(*row);
}

// Entry: contains (a.any(), not a.all()).
//   result:  whether a logical value is zero (`zero`) or non-zero; false when empty
//   kernel:  the reduce family with Seen: bits by words, a pattern's zero and a diagonal constant
//            once, parts stop once any part has seen one (a.any() on 20000^2 bits ran a full
//            comparison and its popcount: 3.4 ms)
bool contains(const MatrixBase& m, bool zero) {
    if (m.rows() == 0 || m.cols() == 0) return false;
    bool hit = false;
    reduce_entry(m, value_kind(m), "reduce.contains", [&](const MatrixBase& a, auto c) {
        hit = reduce::run<decltype(c)>(a, Seen<decltype(c)>{.zero = zero}).hit;
    });
    return hit;
}

bool contains(const VectorBase& v, bool zero) {
    return contains(*as_row_matrix(v), zero);
}

// Entries of B6 (protocol: Adding Operations), each on the reduce family with one accumulator:
//   prod            ProdOf: exact integers (OverflowError past int64 / uint64), float / complex in
//                   double; a triangle's structural zeros count; empty: 1
//   count           Count: non-zero values (bits: popcounts), or values that are not nan
//   nansum          SumOf<C, true>: nan as 0
//   nansum_count    Both<SumOf<C, true>, Count<C, true>>: nanmean's two in one pass
//   nanextremes     ExtremesOf<C, true>: nan passed over (none but nans: nan)
//   sq_deviations   SqDev: sum |x - mean|^2 (var / std), one pass (each span's mean, joined)
//   arg_extreme     ArgOf: positions in C order, read as the view is (no mirror, no transpose
//                   as stored): the first of equal values, the first nan
ReductionValue prod(const MatrixBase& m) {
    ReductionValue out;
    out.kind = value_kind(m);
    out.i = 1, out.r = 1.0, out.c = 1.0;
    if (m.rows() == 0 || m.cols() == 0) return out;
    reduce_entry(m, out.kind, "reduce.prod", [&](const MatrixBase& a, auto c) {
        reduce::run<decltype(c)>(a, ProdOf<decltype(c)>{}).store(out);
    });
    if (out.kind == ReductionValue::Kind::Int) {
        const bool is_signed = m.get_data_type() == DataType::BIT || !is_unsigned_int_dtype(m.get_data_type());
        const bool fits = is_signed ? out.i >= std::numeric_limits<int64_t>::min() && out.i <= std::numeric_limits<int64_t>::max()
                                    : out.i >= 0 && out.i <= static_cast<int128>(std::numeric_limits<uint64_t>::max());
        if (!fits)
            throw std::overflow_error(std::string("prod: the product does not fit ") + (is_signed ? "int64" : "uint64") +
                                      " (PyCauset does not wrap; NumPy would)");
    }
    return out;
}

uint64_t count(const MatrixBase& m, bool not_nan) {
    if (m.rows() == 0 || m.cols() == 0) return 0;
    // Causal bits (any orientation, a nonzero factor): the nonzero elements are the relation's
    // pairs, the order layer's count (a relation held as lists answers without its bits:
    // count_nonzero(c.L) at n = 10^6 built the 62.5 GB link bits, catalog 854).
    if (const auto t = !not_nan && m.get_scalar() != std::complex<double>(0.0, 0.0) ? causal_counted(m) : nullptr) {
        const uint64_t c = static_cast<uint64_t>(count_ones(*t));
        debug_trace::set_last("reduce.count");
        return c;
    }
    uint64_t c = 0;
    reduce_entry(m, value_kind(m), "reduce.count", [&](const MatrixBase& a, auto ct) {
        using C = decltype(ct);
        c = not_nan ? reduce::run<C>(a, Count<C, true>{}).c : reduce::run<C>(a, Count<C>{}).c;
    });
    return c;
}

ReductionValue nansum(const MatrixBase& m) {
    const ReductionValue::Kind k = value_kind(m);
    if (k == ReductionValue::Kind::Int) return sum(m);  // (no nan)
    ReductionValue out;
    out.kind = k;
    if (m.rows() == 0 || m.cols() == 0) return out;
    reduce_entry(m, k, "reduce.nansum", [&](const MatrixBase& a, auto c) {
        reduce::run<decltype(c)>(a, SumOf<decltype(c), true>{}).store(out);
    });
    return out;
}

// nanmean's sum and count in one pass (Both: each value read once for the two; they were two
// calls, two reads of the operand). Integers have no nan: the sum and every element.
NanSumCount nansum_count(const MatrixBase& m) {
    const ReductionValue::Kind k = value_kind(m);
    if (k == ReductionValue::Kind::Int) return {sum(m), m.rows() * m.cols()};
    NanSumCount out;
    out.sum.kind = k;
    if (m.rows() == 0 || m.cols() == 0) return out;
    reduce_entry(m, k, "reduce.nanmean", [&](const MatrixBase& a, auto c) {
        using C = decltype(c);
        const auto r = reduce::run<C>(a, Both<SumOf<C, true>, Count<C, true>>{});
        r.a.store(out.sum);
        out.count = r.b.c;
    });
    return out;
}

Extremes nanextremes(const MatrixBase& m) {
    if (m.rows() == 0 || m.cols() == 0)
        throw std::invalid_argument("zero-size array to reduction operation fmax which has no identity");
    const ReductionValue::Kind k = value_kind(m);
    if (k == ReductionValue::Kind::Int) return extremes(m);  // (no nan)
    ReductionValue lo, hi;
    lo.kind = hi.kind = k;
    reduce_entry(m, k, "reduce.nanextremes", [&](const MatrixBase& a, auto c) {
        reduce::run<decltype(c)>(a, ExtremesOf<decltype(c), true>{}).store(lo, hi);
    });
    return {lo, hi};
}


double sq_deviations(const MatrixBase& m) {
    const uint64_t n = m.rows() * m.cols();
    if (n == 0) return 0.0;
    double s = 0.0;
    reduce_entry(m, value_kind(m), "reduce.var", [&](const MatrixBase& a, auto c) {
        s = reduce::run<decltype(c)>(a, SqDev<decltype(c)>{}).s;
    });
    return s;
}

uint64_t arg_extreme(const MatrixBase& m, bool max) {
    if (m.rows() == 0 || m.cols() == 0)
        throw std::invalid_argument(std::string("attempt to get ") + (max ? "argmax" : "argmin") + " of an empty sequence");
    uint64_t pos = 0;
    reduce_entry(m, value_kind(m), "reduce.arg", [&](const MatrixBase& a, auto c) {  // (the first position: as it is)
        using C = decltype(c);
        pos = max ? reduce::run<C>(a, ArgOf<C, true>{}).pos : reduce::run<C>(a, ArgOf<C, false>{}).pos;
    }, Read::as_is);
    return pos;
}

// A vector through its 1 x n row.
ReductionValue prod(const VectorBase& v) {
    return prod(*as_row_matrix(v));
}
Extremes nanextremes(const VectorBase& v) {
    return nanextremes(*as_row_matrix(v));
}
ReductionValue nansum(const VectorBase& v) {
    return nansum(*as_row_matrix(v));
}
NanSumCount nansum_count(const VectorBase& v) { return nansum_count(*as_row_matrix(v)); }
double sq_deviations(const VectorBase& v) { return sq_deviations(*as_row_matrix(v)); }
uint64_t count(const VectorBase& v, bool not_nan) {
    return count(*as_row_matrix(v), not_nan);
}
uint64_t arg_extreme(const VectorBase& v, bool max) { return arg_extreme(*as_row_matrix(v), max); }

}  // namespace pycauset
