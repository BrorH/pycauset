// The Kronecker product (protocol: Adding Operations), NumPy's kron of two matrices, and the outer
// product of two vectors as one of its cases (outer(x, y) = kron(x as a column, y as a row)).
//
//   entry:   kron(a, b): out[i p + k, j q + l] = a[i, j] * b[k, l] for a m x n, b p x q; every
//            dtype, structure and view of either operand (read through read_rows)
//   result:  dense (m p) x (n q), NumPy's multiply dtype; integers by their exact value bounds:
//            every pair of values is multiplied, so the products of the operands' extremes occur
//            and the bounds-chosen dtype is the one the values need (wider than NumPy's instead of
//            wrapping; a non-negative range past int64 is uint64; OverflowError past 64 bits);
//            uint64 with a signed integer: int64 or uint64 by the values; bool with bool: bool
//            (logical and)
//   kernel:  one loop over the result's rows in its compute dtype (the multiply of the dtype
//            rulebook, wrapping for integers: exact, the dtype holds every product), operands
//            read in tiles of rows, written through the shared writer (io::Stored); half precision
//            computed in single and narrowed once a row, bool as b's packed rows shifted into
//            place where a's value is set
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>

#include "LinearAlgebraShared.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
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
#include "Values.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // floats_to_halves

namespace pycauset {

namespace {

// The result dtype (see the header).
DataType kron_dtype(const MatrixBase& a, const MatrixBase& b) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!is_integer_or_bit(da) || !is_integer_or_bit(db) || (!is_int_dtype(da) && !is_int_dtype(db)))  // (bool with bool)
        return promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    const auto ra = int_range(a), rb = int_range(b);
    const char* past = "kron: a product does not fit int64 / uint64 (PyCauset does not wrap)";
    if (uint64_with_signed(da, db)) {
        if (!ra || !rb) return DataType::INT64;
        const IntRange r = range_mul(*ra, *rb);
        const DataType dt = uint64_with_signed_dtype(*ra, *rb, r);
        // (The rule's uint64 holds a non-negative bound only up to 2^64 - 1: a product past it
        // would wrap.)
        if (!is_int_dtype(dt) || r.hi > dtype_range(DataType::UINT64).hi)
            throw std::overflow_error(past);
        return dt;
    }
    const DataType floor = promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    if (!ra || !rb) return floor;
    const IntRange r = range_mul(*ra, *rb);
    if (const auto dt = bounded_int_dtype(r, floor)) return *dt;
    // Non-negative past int64: uint64, the operands read into it modulo 2^64 (a product of two
    // negative values too: exact, since the true product fits).
    if (r.lo >= 0 && r.hi <= dtype_range(DataType::UINT64).hi) return DataType::UINT64;
    throw std::overflow_error(past);
}

// How a row computed in C reaches the result's storage: as it is (C is the stored type), narrowed
// to half precision, or packed into bits (C is 0 / 1 bytes). Picked once a call.
enum class Store { Direct, Half, Bits };

template <typename C, Store S>
void kron_rows(const MatrixBase& a, const MatrixBase& b, io::Stored& out) {
    using R = rules::Rules<C>;
    const uint64_t m = a.rows(), n = a.cols(), p = b.rows(), q = b.cols(), width = n * q;
    const uint64_t stride = out.layout().stride, words = stride / 8;  // (a stored row's bytes; bits: its words)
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
    if constexpr (S == Store::Bits) bp.emplace(bt * qw);
    for (uint64_t i0 = 0; i0 < m; i0 += at) {
        const uint64_t i1 = std::min(m, i0 + at);
        read_rows(a, i0, i1, as.get());
        for (uint64_t k0 = 0; k0 < p; k0 += bt) {
            const uint64_t k1 = std::min(p, k0 + bt), kc = k1 - k0;
            read_rows(b, k0, k1, bs.get());
            if constexpr (S == Store::Bits) {
                for (uint64_t k = 0; k < kc; ++k)
                    for (uint64_t t = 0; t < qw; ++t)
                        bp->get()[k * qw + t] =
                            pack_bytes(reinterpret_cast<const bool*>(bs.get() + k * q + 64 * t), std::min<uint64_t>(64, q - 64 * t));
            }
            // Work item r: a's row i0 + r / kc with b's row k0 + r % kc, the result's row
            // (i0 + r / kc) p + k0 + r % kc; a run of items with the same row of a is one piece of
            // contiguous rows.
            ParallelBlocks((i1 - i0) * kc, S == Store::Bits ? width / 64 + n : width, [&](size_t r0, size_t r1) {
                std::optional<core::PoolScratch<C>> row;
                if constexpr (S == Store::Half) row.emplace(width);
                for (size_t ra = r0; ra < r1;) {
                    const uint64_t i = i0 + ra / kc, rb = std::min<uint64_t>(r1, (ra / kc + 1) * kc);
                    const uint64_t o0 = i * p + k0 + ra % kc;
                    const io::Span sp = out.write({o0, o0 + (rb - ra)});
                    const C* x = as.get() + (i - i0) * n;
                    for (uint64_t k = k0 + ra % kc, o = o0; o < o0 + (rb - ra); ++k, ++o) {
                        char* dst = sp.p + (o - o0) * stride;
                        if constexpr (S == Store::Bits) {
                            const uint64_t* y = bp->get() + (k - k0) * qw;
                            uint64_t* w = reinterpret_cast<uint64_t*>(dst);
                            std::fill(w, w + words, uint64_t{0});
                            for (uint64_t j = 0; j < n; ++j) {
                                if (x[j] == C(0)) continue;
                                const uint64_t off = j * q, d = off / 64, sh = off % 64;
                                for (uint64_t t = 0; t < qw; ++t) {
                                    w[d + t] |= y[t] << sh;
                                    // (b's padding bits are 0: a word past the row gets nothing)
                                    if (sh && d + t + 1 < words) w[d + t + 1] |= y[t] >> (64 - sh);
                                }
                            }
                        } else {
                            const C* __restrict y = bs.get() + (k - k0) * q;
                            C* z;
                            if constexpr (S == Store::Direct) z = reinterpret_cast<C*>(dst);
                            else z = row->get();
                            // (n and q as locals: read through the lambda's references, the loop's
                            // trip count could change with its stores, and it did not vectorize)
                            const uint64_t nn = n, qq = q;
                            for (uint64_t j = 0; j < nn; ++j) {
                                const C xj = x[j];
                                C* __restrict zj = z + j * qq;
                                for (uint64_t l = 0; l < qq; ++l) zj[l] = scalar::multiply(xj, y[l]);
                            }
                            if constexpr (S == Store::Half)
                                cpu_detail::floats_to_halves(reinterpret_cast<const float*>(z), reinterpret_cast<uint16_t*>(dst),
                                                             width * R::parts);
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
    // bool: 0 / 1 bytes, multiplied (and), packed. Half precision: in single (a product of two
    // halves is exact there), rounded once.
    const bool bits = is_integer_or_bit(r) && !is_int_dtype(r);
    const DataType c = bits ? DataType::UINT8 : promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    const Store store = bits ? Store::Bits : rules::float_part_bits(r) == 16 ? Store::Half : Store::Direct;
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
    visit_dtype(c, [&](auto tag) {
        using C = typename decltype(tag)::type;
        if constexpr (values::is_compute_v<C>) {
            if (store == Store::Direct) kron_rows<C, Store::Direct>(a, b, result_io);
            else if (store == Store::Half) kron_rows<C, Store::Half>(a, b, result_io);
            else kron_rows<C, Store::Bits>(a, b, result_io);
            return;
        }
        throw std::logic_error(std::string("kron: no kernel for ") + dtype_name(c));
    });
    return out;
}

// NumPy's outer: kron of x as a column (n x 1) and y as a row (1 x m), whatever their orientation.
std::unique_ptr<MatrixBase> outer_product(const VectorBase& a, const VectorBase& b) {
    return kron(*as_row_matrix(a)->transpose(), *as_row_matrix(b));
}

}  // namespace pycauset
