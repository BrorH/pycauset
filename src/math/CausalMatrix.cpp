#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/CausalMatrix.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <complex>
#include <cstring>
#include <functional>
#include <string>
#include <stdexcept>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/order/Edges.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"

namespace pycauset {

// Link matrix (transitive reduction) of a TRANSITIVELY CLOSED causal matrix C: the order layer's
// reduction family over its relation (order/Families.hpp, links; RelationMatrix.hpp: stored
// bits, or the points of a causal matrix whose bits are not built), as an edges relation kept in
// C's derived-value cache (computed once per storage version), behind a read-only bool triangle
// with pending storage (relation_matrix): products, sums, ranks and the closures L +- L^T read the
// lists; anything else builds L's bits, announced as for C.
std::unique_ptr<MatrixBase> transitive_reduction(const TriangularMatrix<bool>& c) {
    using Held = std::shared_ptr<const order::Relation>;
    Held links = cached<Held>(c, "links", "", [&] {
        // Points: a dominance chart's sweep (2D) needs no rows. Otherwise the walk over bits built
        // first when they fit, or, from kProbeLinksFrom elements or when they do not fit, the walk
        // asking the pair test (no bits; Families.hpp has the measurements).
        if (order::route() == order::Route::Auto && order::pending_relation(c)) {
            const order::Relation& r = *order::relation_of(c);
            if (auto e = order::links_without_rows(r)) return Held(std::move(e));
            if (r.rows() >= order::kProbeLinksFrom)
                if (auto e = order::links_by_probe(r)) return Held(std::move(e));
        }
        order::build_for_rows_on_demand(c);
        return Held(order::links(*order::relation_of(c)));
    });
    return order::relation_matrix(std::move(links));
}

// The intervals family over C's relation (order/Families.hpp): abundances up to kmax and the first
// `layers` layer relations, kept in C's derived-value cache. Rows and columns on demand: rows from
// points are built into bits first when they fit (the planner's rule, as for the links).
std::pair<std::vector<uint64_t>, std::vector<std::unique_ptr<MatrixBase>>> interval_counts(
    const TriangularMatrix<bool>& c, uint64_t kmax, uint64_t layers) {
    const order::IntervalCounts r = cached<order::IntervalCounts>(
        c, "intervals", std::to_string(kmax) + "|" + std::to_string(layers), [&] {
            order::build_for_rows_on_demand(c);
            return order::intervals(*order::relation_of(c), kmax, layers);
        });
    std::vector<std::unique_ptr<MatrixBase>> mats;
    for (const auto& e : r.layers) mats.push_back(order::relation_matrix(e));
    return {r.abundances, std::move(mats)};
}

namespace {

// Any labelling, on dense bits: R_1 = every element, R_{k+1} = the future of R_k (the OR of its
// rows); j is in R_k iff a chain of length k ends at j. Parallel over the output's words.
std::vector<uint32_t> ranks_dense(const DenseMatrix<bool>& d) {
    const uint64_t n = d.rows(), nw = (n + 63) / 64, stride = d.stride_bytes() / 8;
    const uint64_t* x = d.data(PYCAUSET_READ);
    std::vector<uint32_t> r(n, 1);
    std::vector<uint64_t> cur(nw, ~uint64_t{0}), next(nw);
    if (n) cur[nw - 1] = last_word_mask(n);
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
    // A causal triangle's ranks are kept in its derived-value cache (computed once per storage
    // version: longest_chain, layers and the plots ask again).
    if (const auto* t = cls::causal(c))
        return cached<std::vector<uint32_t>>(*t, "ranks", "", [&] { return order::chain_ranks(*order::relation_of(*t)); });
    const auto d = write_out(c);
    return ranks_dense(static_cast<const DenseMatrix<bool>&>(*d));
}

std::vector<uint64_t> longest_chain(const MatrixBase& c) {
    const std::vector<uint32_t> r = chain_ranks(c);
    if (r.empty()) return {};
    std::unique_ptr<MatrixBase> hold;
    const auto* t = cls::causal(c);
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

NaturalLabelling natural_labelling(const MatrixBase& input) {
    // A view (C.T, a window) is written out first: the relation is read from stored bits.
    std::unique_ptr<MatrixBase> owned;
    if (!is_plain(input)) owned = write_out(input);
    const MatrixBase& b = owned ? *owned : input;
    const bool bits = cls::plain_bits(b);
    if (!bits || !is_plain(b) || b.rows() != b.cols())
        throw std::invalid_argument("natural_labelling: a square bool matrix");
    const auto r = order::relation_of(b);
    const order::BitRows& L = r->layout();
    const uint64_t n = b.rows();
    const auto cur = r->cursor();
    // Visits the successors of v (the set bits of row v): f(w).
    auto successors = [&](uint64_t v, auto&& f) {
        const uint64_t f0 = L.first(v), nb = L.nbits(v);
        const uint64_t* w = cur->words(v);
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            uint64_t x = w[q];
            if ((q + 1) * 64 > nb) x &= low_bits(nb - q * 64);
            while (x) {
                f(f0 + q * 64 + static_cast<uint64_t>(std::countr_zero(x)));
                x &= x - 1;
            }
        }
    };
    std::vector<uint64_t> indeg(n, 0);
    for (uint64_t v = 0; v < n; ++v)
        successors(v, [&](uint64_t w) {
            if (w == v) throw std::invalid_argument("natural_labelling: a set diagonal entry (the strict relation has none)");
            ++indeg[w];
        });
    // Kahn's algorithm, the smallest free element first (a min-heap).
    std::vector<uint64_t> heap;
    for (uint64_t v = 0; v < n; ++v)
        if (!indeg[v]) heap.push_back(v);
    std::make_heap(heap.begin(), heap.end(), std::greater<>());
    NaturalLabelling out;
    out.labels.reserve(n);
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), std::greater<>());
        const uint64_t v = heap.back();
        heap.pop_back();
        out.labels.push_back(v);
        successors(v, [&](uint64_t w) {
            if (--indeg[w] == 0) {
                heap.push_back(w);
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            }
        });
    }
    if (out.labels.size() < n) {
        // A cycle: every element left has a predecessor left; walk back until one repeats.
        uint64_t u = 0;
        while (!indeg[u]) ++u;
        std::vector<uint64_t> seen(n, UINT64_MAX), path;
        while (seen[u] == UINT64_MAX) {
            seen[u] = path.size();
            path.push_back(u);
            uint64_t p = 0;
            while (!(indeg[p] && r->pair(p, u))) ++p;  // a predecessor still left
            u = p;
        }
        std::string text;
        for (uint64_t k = path.size(); k-- > seen[u];) text += std::to_string(path[k]) + " < ";
        text += std::to_string(path.back());  // path[k + 1] precedes path[k]; u = path[seen[u]] precedes the last
        throw std::invalid_argument("natural_labelling: the relation has a cycle (" + text +
                                    "), so it is not an order and no labelling is natural");
    }
    std::vector<uint64_t> pos(n);
    for (uint64_t k = 0; k < n; ++k) pos[out.labels[k]] = k;
    out.matrix = std::make_unique<TriangularMatrix<bool>>(n, "");
    if (n < 2) return out;
    // Each row once, in order, through the result's sink (io::Bits; explicit past the memory).
    io::Stored res(*out.matrix, true);
    io::Bits words_out = res.bits();
    for (uint64_t a = 0; a < n; ++a) {
        const uint64_t words = words_out.words(a);  // (row n - 1: none, its padding only)
        uint64_t* row = words_out.get(a, 0, words);
        std::fill(row, row + words, uint64_t{0});
        successors(out.labels[a], [&](uint64_t w) {
            const uint64_t c = pos[w] - a - 1;  // pos[w] > a: a topological order
            row[c / 64] |= uint64_t{1} << (c % 64);
        });
        words_out.put(row, a, 0, words);
    }
    res.finish();
    return out;
}

}  // namespace pycauset
