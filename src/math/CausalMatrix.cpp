#include "pycauset/math/CausalMatrix.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <complex>
#include <stdexcept>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"

namespace pycauset {

// Link matrix (transitive reduction) of a TRANSITIVELY CLOSED causal matrix C: the order layer's
// reduction family over its relation (order/Families.hpp, links; RelationMatrix.hpp: stored
// bits, or the points of a causal matrix whose bits are not built).
std::unique_ptr<MatrixBase> transitive_reduction(const TriangularMatrix<bool>& c) {
    return order::links(*order::relation_of(c));
}

namespace {

// A plain causal matrix (strictly upper bit triangle, no view), or null.
const TriangularMatrix<bool>* plain_causal(const MatrixBase& c) {
    const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&c);
    if (!t || t->has_diagonal() || c.is_transposed() || c.is_subview() || c.get_scalar() != std::complex<double>(1.0, 0.0))
        return nullptr;
    return t;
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
    if (const auto* t = plain_causal(c)) return order::chain_ranks(*order::relation_of(*t));  // label order
    const auto d = write_out(c);
    return ranks_dense(static_cast<const DenseMatrix<bool>&>(*d));
}

std::vector<uint64_t> longest_chain(const MatrixBase& c) {
    const std::vector<uint32_t> r = chain_ranks(c);
    if (r.empty()) return {};
    std::unique_ptr<MatrixBase> hold;
    const auto* t = plain_causal(c);
    const auto rel = t ? order::relation_of(*t) : nullptr;  // (the relation's pair test: no bits built)
    if (!t && !(hold = write_out(c))) throw std::logic_error("longest_chain: write_out failed");
    const auto* d = static_cast<const DenseMatrix<bool>*>(hold.get());
    auto related = [&](uint64_t i, uint64_t j) { return rel ? (i < j && rel->pair(i, j)) : d->get(i, j); };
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
