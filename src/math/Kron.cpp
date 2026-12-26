// The Kronecker product (protocol: Adding Operations), NumPy's kron of two matrices.
//
//   entry:   kron(a, b): out[i p + k, j q + l] = a[i, j] * b[k, l] for a m x n, b p x q; every
//            dtype, structure and view of either operand (read through read_rows)
//   result:  dense (m p) x (n q), NumPy's multiply dtype; integers by their exact value bounds:
//            every pair of values is multiplied, so the products of the operands' extremes occur
//            and the bounds-chosen dtype is the one the values need (wider than NumPy's instead of
//            wrapping; a non-negative range past int64 is uint64; OverflowError past 64 bits);
//            uint64 with a signed integer: int64 or uint64 by the values; bool with bool: bool
//            (logical and)
//   kernel:  each value of a times a row of b is a span of the zip family's multiply (a constant
//            and a span, short rows of b joined into one: zip::zip_span_or_k, in its compute and stored types, zip::dispatch);
//            bool: b's packed row or-ed into place where a's value is set (or_bits). Operands
//            read in tiles of rows, the result written through the shared writer (io::Stored)
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>

#include "LinearAlgebraShared.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "Pattern.hpp"
#include "Values.hpp"
#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"

namespace pycauset {

namespace {

// The result dtype (see the header).
DataType kron_dtype(const MatrixBase& a, const MatrixBase& b) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!is_integer_or_bit(da) || !is_integer_or_bit(db) || (!is_int_dtype(da) && !is_int_dtype(db)))  // (bool with bool)
        return promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    const auto ra = int_range(a), rb = int_range(b);
    const char* past = "kron: a product does not fit int64 / uint64 (PyCauset does not wrap)";
    const DataType floor = promotion::resolve_exact(promotion::BinaryOp::ElementwiseMultiply, da, db);
    if (!ra || !rb) return floor;
    // Non-negative past int64: uint64, the operands read into it modulo 2^64 (a product of two
    // negative values too: exact, since the true product fits). Past the 64-bit type itself a
    // product would wrap.
    const IntRange r = range_mul(*ra, *rb);
    const DataType dt = uint64_with_signed(da, db) ? uint64_with_signed_dtype(*ra, *rb, r) : exact_int_dtype(r, floor);
    if (const IntRange held = dtype_range(dt); !is_int_dtype(dt) || r.lo < held.lo || r.hi > held.hi)
        throw std::overflow_error(past);
    return dt;
}

using Times = detail::ArithFn<detail::Arith::Mul>;

// The result's rows, computed in C and stored as Out (bool: packed from C's 0 / 1 bytes).
template <typename C, typename Out>
void kron_rows(const MatrixBase& a, const MatrixBase& b, io::Stored& out) {
    constexpr bool kBits = std::is_same_v<Out, bool>;
    const uint64_t m = a.rows(), n = a.cols(), p = b.rows(), q = b.cols(), width = n * q;
    const uint64_t stride = out.layout().stride;  // (a stored row's bytes)
    // Tiles of about 2^16 values of each operand: a's tile read once, b's once a tile of a (b's
    // reads are 1 / 2^16 of the result's writes). A tile of a makes rows [i0 p, i1 p) of the
    // result, each row once, through the shared writer, a tile of b's rows of each at a time: the
    // writer holds the tile's stripes until they are complete, spilling at its bound.
    constexpr uint64_t kTile = uint64_t{1} << 16;
    const uint64_t at = std::clamp<uint64_t>(kTile / n, 1, m), bt = std::clamp<uint64_t>(kTile / q, 1, p);
    core::PoolScratch<C> as(at * n), bs(bt * q);
    // Bits: b's rows packed once a tile (qw words each), each result row the or of b's row
    // shifted to every j where a[i, j] is set (a word a 64 values, not a byte).
    const uint64_t qw = (q + 63) / 64;
    std::optional<core::PoolScratch<uint64_t>> bp;
    if constexpr (kBits) bp.emplace(bt * qw);
    for (uint64_t i0 = 0; i0 < m; i0 += at) {
        const uint64_t i1 = std::min(m, i0 + at);
        read_rows(a, i0, i1, as.get());
        for (uint64_t k0 = 0; k0 < p; k0 += bt) {
            const uint64_t k1 = std::min(p, k0 + bt), kc = k1 - k0;
            read_rows(b, k0, k1, bs.get());
            if constexpr (kBits) {
                for (uint64_t k = 0; k < kc; ++k)
                    for (uint64_t t = 0; t < qw; ++t)
                        bp->get()[k * qw + t] =
                            pack_bytes(reinterpret_cast<const bool*>(bs.get() + k * q + 64 * t), std::min<uint64_t>(64, q - 64 * t));
            }
            // Work item r: a's row i0 + r / kc with b's row k0 + r % kc, the result's row
            // (i0 + r / kc) p + k0 + r % kc; a run of items with the same row of a is one piece of
            // contiguous rows.
            // A short row of b: the products of `reps` values of a are one span of about kSpan, each
            // value repeated q times against b's row repeated (a call for four values took 2 times as
            // long in int64 and 8 in half precision, whose narrowing works by the span: joined up to it).
            constexpr uint64_t kSpan = 512, kShort = zip::is_half_v<Out> ? kSpan : 64 / sizeof(C);
            const bool joined = q > 1 && q < kShort;
            const uint64_t reps = joined || q == 1 ? kSpan / q : 1;
            ParallelBlocks((i1 - i0) * kc, kBits ? width / 64 + n : width, [&](size_t r0, size_t r1) {
                [[maybe_unused]] C xs[kSpan], ys[kSpan];
                for (size_t ra = r0; ra < r1;) {
                    const uint64_t i = i0 + ra / kc, rb = std::min<uint64_t>(r1, (ra / kc + 1) * kc);
                    const uint64_t o0 = i * p + k0 + ra % kc;
                    const io::Span sp = out.write({o0, o0 + (rb - ra)});
                    const C* x = as.get() + (i - i0) * n;
                    if constexpr (kBits) {
                        for (uint64_t r = 0; r < rb - ra; ++r) {
                            uint64_t* w = reinterpret_cast<uint64_t*>(sp.p + r * stride);
                            std::fill(w, w + stride / 8, uint64_t{0});
                            for (uint64_t j = 0; j < n; ++j)
                                if (x[j] != C(0)) or_bits(w, j * q, bp->get() + (ra % kc + r) * qw, q);
                        }
                    } else {
                        for (uint64_t j = 0; j < n; j += reps) {
                            const uint64_t c = std::min(reps, n - j), len = c * q;
                            if (joined)
                                for (uint64_t e = 0; e < c; ++e) std::fill_n(xs + e * q, q, x[j + e]);
                            for (uint64_t r = 0; r < rb - ra; ++r) {
                                const C* y = bs.get() + (ra % kc + r) * q;
                                Out* z = reinterpret_cast<Out*>(sp.p + r * stride) + j * q;
                                if (joined) {
                                    std::copy_n(y, q, ys);
                                    for (uint64_t h = q; h < len; h *= 2) std::copy_n(ys, std::min(h, len - h), ys + h);
                                    zip::zip_span<C, Out>(xs, ys, z, len, Times{});
                                } else if (q == 1) {
                                    zip::zip_span_or_k<C, Out>(x + j, C{}, nullptr, y[0], z, len, Times{});
                                } else {
                                    zip::zip_span_or_k<C, Out>(nullptr, x[j], y, C{}, z, len, Times{});
                                }
                            }
                        }
                    }
                    out.done(sp);
                    ra = rb;
                }
            });
        }
    }
    out.finish();
}

}  // namespace

std::unique_ptr<MatrixBase> kron(const MatrixBase& a, const MatrixBase& b) {
    const uint64_t m = a.rows(), n = a.cols(), p = b.rows(), q = b.cols();
    if ((p && m > UINT64_MAX / p) || (q && n > UINT64_MAX / q)) throw std::length_error("kron: the result's shape does not fit 64 bits");
    const DataType r = kron_dtype(a, b);
    // The call's plan before its result (m p x n q: an outer product of two 10^5 vectors is 80 GB):
    // the result's place and disk room, the operands' residency, decided once.
    const MatrixBase* in[] = {&a, &b};
    const core::Plan plan = entry_plan("kron", in, result_bytes_of(m * p, n * q, r, Structure::DENSE));
    std::unique_ptr<MatrixBase> out;
    {
        UninitializedStorage u;  // every element (bool: every word of a row) is written below
        out = ObjectFactory::create_matrix(m * p, n * q, r, Structure::DENSE);
    }
    debug_trace::set_last("kron");
    if (m * p == 0 || n * q == 0) return out;
    io::Stored result_io(*out, /*whole=*/true);
    pattern::count_loop(*out, work::Route::zip);
    // bool: 0 / 1 bytes, and-ed as packed rows. Half precision: in single (a product of two halves
    // is exact there), rounded once.
    if (is_integer_or_bit(r) && !is_int_dtype(r)) kron_rows<uint8_t, bool>(a, b, result_io);
    else zip::dispatch<Times>(promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic), *out,
                              [&]<typename C, typename Out>() { kron_rows<C, Out>(a, b, result_io); }, "kron");
    return out;
}

// NumPy's outer: x as a column times y as a row, the zip family's broadcast product.
std::unique_ptr<MatrixBase> outer_product(const VectorBase& a, const VectorBase& b) {
    return elementwise_multiply(*as_row_matrix(a)->transpose(), *as_row_matrix(b));
}

}  // namespace pycauset
