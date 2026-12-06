#include "pycauset/math/CausalMatrix.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <complex>
#include <stdexcept>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/core/RangeReader.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"

namespace pycauset {

// Link matrix (transitive reduction) of a TRANSITIVELY CLOSED causal matrix C, on the bits.
// Row i: walk future(i) in increasing order; j is a link iff it is not
// yet covered by the futures of the links found so far (transitivity makes that equivalent to
// "no k with i < k < j, C_ik and C_kj"). Cost per row ~ (#links) * n/64 word ORs instead of
// an n^3 product; no n^2 integer counts. Rows start on 64-bit boundaries, so rows are
// independent and processed in parallel.
// A matrix that is not transitive (passed with validate=False, or written into) raises: the
// walk gave neither the links nor C & ~(C @ C > 0) for it. The check is a by-product: the
// futures of row i's links must lie inside future(i), n/64 words a row.
std::unique_ptr<MatrixBase> transitive_reduction(const TriangularMatrix<bool>& c) {
    const uint64_t n = c.rows();
    auto out = std::make_unique<TriangularMatrix<bool>>(n, "");
    if (n < 2) return out;
    std::atomic<bool> not_transitive{false};
    const auto* base = static_cast<const char*>(c.require_mapper()->get_data());
    auto* obase = static_cast<char*>(out->require_mapper()->get_data());
    const uint64_t full_words = (n + 63) / 64 + 1;
    pycauset::ParallelFor(0, n - 1, [&](size_t i) {
        const auto* row = reinterpret_cast<const uint64_t*>(base + c.get_row_offset(i));
        auto* orow = reinterpret_cast<uint64_t*>(obase + out->get_row_offset(i));
        const uint64_t nbits = n - 1 - i;
        std::vector<uint64_t> covered(full_words, 0);  // absolute column bitset
        for (uint64_t q = 0; q * 64 < nbits; ++q) {
            uint64_t bits = row[q];
            const uint64_t rem = nbits - q * 64;
            if (rem < 64) bits &= (uint64_t{1} << rem) - 1;
            while (bits) {
                const uint64_t t = static_cast<uint64_t>(std::countr_zero(bits));
                bits &= bits - 1;
                const uint64_t j = i + 1 + q * 64 + t;
                if ((covered[j >> 6] >> (j & 63)) & 1ULL) continue;
                orow[q] |= uint64_t{1} << t;  // (i, j) is a link
                // covered |= future(j): row j bit b is column j + 1 + b.
                const uint64_t jb = n - 1 - j;
                if (jb == 0) continue;
                const auto* rj = reinterpret_cast<const uint64_t*>(base + c.get_row_offset(j));
                const uint64_t s = j + 1, sw = s >> 6, sh = s & 63;
                for (uint64_t p = 0; p * 64 < jb; ++p) {
                    uint64_t w = rj[p];
                    const uint64_t r2 = jb - p * 64;
                    if (r2 < 64) w &= (uint64_t{1} << r2) - 1;
                    covered[sw + p] |= w << sh;
                    if (sh != 0) covered[sw + p + 1] |= w >> (64 - sh);
                }
            }
        }
        // Transitivity: a column of `covered` outside future(i) is a path i -> l -> j without
        // i -> j. Every non-transitive order shows one in some row: of the violations
        // i -> k -> j (no i -> j) take one with k - i least; k is a link of i (so j is covered),
        // or is covered by a link l of i with l -> k, and then l -> j (else l -> k -> j were a
        // violation with k - l < k - i), so j is covered.
        for (uint64_t q = 0; q * 64 < nbits; ++q) {
            const uint64_t s = i + 1 + q * 64, sw = s >> 6, sh = s & 63;
            uint64_t w = covered[sw] >> sh;
            if (sh != 0) w |= covered[sw + 1] << (64 - sh);
            const uint64_t rem = nbits - q * 64;
            if (rem < 64) w &= (uint64_t{1} << rem) - 1;
            if (w & ~row[q]) {
                not_transitive.store(true, std::memory_order_relaxed);
                return;
            }
        }
    });
    if (not_transitive.load(std::memory_order_relaxed)) {
        throw std::invalid_argument(
            "links: the causal matrix is not transitive (a relation i -> k -> j without i -> j: it was passed "
            "with validate=False, or written into); CausalSet.validate() names one");
    }
    return out;
}

namespace {

// A plain causal matrix (strictly upper bit triangle, no view), or null.
const TriangularMatrix<bool>* plain_causal(const MatrixBase& c) {
    const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&c);
    if (!t || t->has_diagonal() || c.is_transposed() || c.is_subview() || c.get_scalar() != std::complex<double>(1.0, 0.0))
        return nullptr;
    return t;
}

// A plain causal matrix (time-labelled: every relation i < j): pushed in index order, so a rank
// is final before its element pushes. Blocks of 256 rows: within the block in order, then the
// block's rows push to the columns after it, column ranges in parallel (each range's ranks
// written by one task).
std::vector<uint32_t> ranks_triangle(const TriangularMatrix<bool>& t) {
    const uint64_t n = t.rows();
    std::vector<uint32_t> r(n, 1);
    // Each block of rows is one piece of a RangeReader (out of core: explicit reads,
    // core/RangeReader.hpp), the next block read while this one is pushed; the column tasks read
    // the piece, which stays valid until the next get() after them.
    const pycauset::core::ReadRoute route = pycauset::core::choose_read_route(*t.require_mapper());
    pycauset::core::RangeReader reader(route);
    const char* piece = nullptr;
    uint64_t origin = 0;
    auto row = [&](uint64_t i) { return reinterpret_cast<const uint64_t*>(piece + (t.get_row_offset(i) - origin)); };
    auto row_end = [&](uint64_t i) { return t.get_row_offset(i) + (t.row_bits(i) + 63) / 64 * 8; };
    // Push row i's relations in columns [c0, c1) (c0 > i).
    auto push = [&](uint64_t i, uint64_t c0, uint64_t c1) {
        const uint64_t* w = row(i);
        const uint64_t nw = (t.row_bits(i) + 63) / 64;
        const uint32_t ri = r[i] + 1;
        for (uint64_t c = c0; c < c1; c += 64) {
            uint64_t v = bits64_at(w, nw, c - i - 1);
            if (c1 - c < 64) v &= (uint64_t{1} << (c1 - c)) - 1;
            while (v) {
                const uint64_t j = c + static_cast<uint64_t>(std::countr_zero(v));
                if (r[j] < ri) r[j] = ri;
                v &= v - 1;
            }
        }
    };
    constexpr uint64_t kBlock = 256;
    for (uint64_t i0 = 0; i0 < n; i0 += kBlock) {
        const uint64_t i1 = std::min(n, i0 + kBlock);
        origin = t.get_row_offset(i0);
        piece = reader.get(origin, row_end(i1 - 1) - origin);  // (mapped: with read-ahead)
        if (i1 < n) {
            const uint64_t i2 = std::min(n, i1 + kBlock);
            reader.prefetch(t.get_row_offset(i1), row_end(i2 - 1) - t.get_row_offset(i1));
        }
        for (uint64_t i = i0; i + 1 < i1; ++i) push(i, i + 1, i1);
        if (i1 == n) break;
        // ~64 column ranges of whole words (ParallelFor runs fewer than 32 items serially).
        const uint64_t width = std::max<uint64_t>(64, ((n - i1) / 64 + 63) / 64 * 64);
        ParallelFor(0, (n - i1 + width - 1) / width, [&](size_t k) {
            const uint64_t c0 = i1 + k * width, c1 = std::min(n, c0 + width);
            for (uint64_t i = i0; i < i1; ++i) push(i, c0, c1);
        });
    }
    return r;
}

// Any labelling, on dense bits: R_1 = every element, R_{k+1} = the future of R_k (the OR of its
// rows); j is in R_k iff a chain of length k ends at j. Parallel over the output's words.
std::vector<uint32_t> ranks_dense(const DenseMatrix<bool>& d) {
    const uint64_t n = d.rows(), nw = (n + 63) / 64, stride = d.stride_bytes() / 8;
    const uint64_t* x = d.data();
    std::vector<uint32_t> r(n, 1);
    std::vector<uint64_t> cur(nw, ~uint64_t{0}), next(nw);
    if (n % 64) cur[nw - 1] = (uint64_t{1} << (n % 64)) - 1;
    std::vector<uint64_t> members;
    for (uint32_t k = 1;; ++k) {
        members.clear();
        for (uint64_t q = 0; q < nw; ++q)
            for (uint64_t v = cur[q]; v; v &= v - 1) members.push_back(64 * q + static_cast<uint64_t>(std::countr_zero(v)));
        const uint64_t width = std::max<uint64_t>(1, (nw + 63) / 64);
        std::atomic<bool> any{false};
        ParallelFor(0, (nw + width - 1) / width, [&](size_t b) {
            const uint64_t q0 = b * width, q1 = std::min(nw, q0 + width);
            bool hit = false;
            uint64_t* __restrict z = next.data();
            for (uint64_t q = q0; q < q1; ++q) z[q] = 0;
            for (const uint64_t i : members) {
                const uint64_t* __restrict xr = x + i * stride;
                for (uint64_t q = q0; q < q1; ++q) z[q] |= xr[q];
            }
            for (uint64_t q = q0; q < q1; ++q) {
                for (uint64_t u = z[q]; u; u &= u - 1) r[64 * q + static_cast<uint64_t>(std::countr_zero(u))] = k + 1;
                hit |= z[q] != 0;
            }
            if (hit) any = true;
        });
        if (!any) return r;
        if (k >= n) throw std::invalid_argument("causal matrix: the order has a cycle (not a strict partial order)");
        cur.swap(next);
    }
}

}  // namespace

// The causal matrix as something the kernels read: a plain causal triangle as it is, any other
// bool matrix as dense bits (written out).
std::vector<uint32_t> chain_ranks(const MatrixBase& c) {
    if (c.rows() != c.cols()) throw std::invalid_argument("chain ranks: the causal matrix must be square");
    if (c.get_data_type() != DataType::BIT) throw std::invalid_argument("chain ranks: the causal matrix must be bool");
    if (const auto* t = plain_causal(c)) return ranks_triangle(*t);
    const auto d = write_out(c);
    return ranks_dense(static_cast<const DenseMatrix<bool>&>(*d));
}

std::vector<uint64_t> longest_chain(const MatrixBase& c) {
    const std::vector<uint32_t> r = chain_ranks(c);
    if (r.empty()) return {};
    std::unique_ptr<MatrixBase> hold;
    const auto* t = plain_causal(c);
    if (!t && !(hold = write_out(c))) throw std::logic_error("longest_chain: write_out failed");
    const auto* d = static_cast<const DenseMatrix<bool>*>(hold.get());
    auto related = [&](uint64_t i, uint64_t j) { return t ? (i < j && t->get(i, j)) : d->get(i, j); };
    // The first element of the largest rank, then at each step the first (by index) of its
    // predecessors one rank below (the Python loop's choices, kept).
    uint64_t j = static_cast<uint64_t>(std::max_element(r.begin(), r.end()) - r.begin());
    std::vector<uint64_t> chain{j};
    while (r[j] > 1) {
        uint64_t i = 0;
        while (i < r.size() && !(r[i] + 1 == r[j] && related(i, j))) ++i;
        if (i == r.size()) throw std::logic_error("longest_chain: no predecessor one rank below");
        chain.push_back(j = i);
    }
    std::reverse(chain.begin(), chain.end());
    return chain;
}

}  // namespace pycauset
