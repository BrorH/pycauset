// Dominance sweeps: Sweeps.hpp. The chart's decided pairs are summed by sweeps in O(n L log n)
// (the rows would take n^2 / 2 pair tests); the pairs near the cone, few for points in general
// position, one pair test each.
#include "Sweeps.hpp"

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"

namespace pycauset::order {

void DominanceChart::build() {
    const uint64_t n = a.size();
    by_a.resize(n);
    by_b.resize(n);
    std::iota(by_a.begin(), by_a.end(), uint64_t{0});
    std::iota(by_b.begin(), by_b.end(), uint64_t{0});
    std::stable_sort(by_a.begin(), by_a.end(), [&](uint64_t p, uint64_t q) { return a[p] < a[q]; });
    std::stable_sort(by_b.begin(), by_b.end(), [&](uint64_t p, uint64_t q) { return b[p] < b[q]; });
    b_sorted.resize(n);
    bhi_sorted.resize(n);
    for (uint64_t k = 0; k < n; ++k) {
        b_sorted[k] = b[by_b[k]];
        bhi_sorted[k] = hi(b[by_b[k]]);  // hi is non-decreasing: still sorted
    }
}

namespace {

// A Fenwick tree of L-lane int64 rows over keys 1 .. R.
class Fenwick {
public:
    Fenwick(uint64_t R, uint64_t L) : R_(R), L_(L), t_((R + 1) * L, 0) {}
    void add(uint64_t k, const int64_t* v) {
        for (; k <= R_; k += k & (~k + 1)) {
            int64_t* node = t_.data() + k * L_;
            for (uint64_t c = 0; c < L_; ++c) node[c] += v[c];
        }
    }
    // acc = sum of keys 1 .. k.
    void prefix(uint64_t k, int64_t* acc) const {
        std::fill(acc, acc + L_, int64_t{0});
        for (; k > 0; k -= k & (~k + 1)) {
            const int64_t* node = t_.data() + k * L_;
            for (uint64_t c = 0; c < L_; ++c) acc[c] += node[c];
        }
    }

private:
    uint64_t R_, L_;
    std::vector<int64_t> t_;
};

uint64_t rank_below(const std::vector<double>& s, double v) {  // how many values are < v
    return static_cast<uint64_t>(std::lower_bound(s.begin(), s.end(), v) - s.begin());
}
uint64_t rank_upto(const std::vector<double>& s, double v) {  // how many values are <= v
    return static_cast<uint64_t>(std::upper_bound(s.begin(), s.end(), v) - s.begin());
}

// The pairs near the cone: for each i, the j with a_j in [lo(a_i), hi(a_i)], then those with b_j in
// [lo(b_i), hi(b_i)] outside that window, neither excluded by the other coordinate (a_j < lo(a_i)
// or b_j < lo(b_i): decided "not before"). Every ordered pair is decided by the chart or here, once.
class NearCone {
public:
    NearCone(const Relation& rel, const DominanceChart& ch) : rel_(rel), ch_(ch) {}

    // The windows' total size, an upper bound on the pairs to test (points in general position have
    // few; a lattice, points on null lines or magnitudes at the margin's floor can have most pairs).
    uint64_t windows() const {
        const uint64_t n = ch_.a.size();
        std::vector<uint64_t> sizes((n + 255) / 256, 0);
        ParallelForRange(0, n, [&](size_t i0, size_t i1) {
            uint64_t c = 0;
            for (size_t i = i0; i < i1; ++i) {
                const auto [a0, a1] = a_window(i);
                const auto [b0, b1] = b_window(i);
                c += static_cast<uint64_t>((a1 - a0) + (b1 - b0));
            }
            sizes[i0 / 256] = c;
        }, 256);
        uint64_t total = 0;
        for (const uint64_t c : sizes) total += c;
        return total;
    }

    // f(i, j) for every near-cone pair with i before j (the pair test), on this thread, in chunks of
    // 2^14 i (bounded memory; Ctrl-C between them), each chunk's tests in parallel.
    template <typename F>
    void each(F f) const {
        const uint64_t n = ch_.a.size();
        const std::vector<double>& a = ch_.a;
        const std::vector<double>& b = ch_.b;
        constexpr uint64_t kChunk = uint64_t{1} << 14;
        std::vector<std::vector<std::pair<uint64_t, uint64_t>>> found(kChunk / 256);
        for (uint64_t c0 = 0; c0 < n; c0 += kChunk) {
            core::long_run_check_interrupt();
            const uint64_t c1 = std::min(n, c0 + kChunk);
            ParallelForRange(c0, c1, [&](size_t i0, size_t i1) {
                std::vector<std::pair<uint64_t, uint64_t>>& out = found[(i0 - c0) / 256];
                out.clear();
                for (size_t i = i0; i < i1; ++i) {
                    const double alo = ch_.lo(a[i]), ahi = ch_.hi(a[i]), blo = ch_.lo(b[i]);
                    auto test = [&](uint64_t j) {
                        if (j != i && a[j] >= alo && b[j] >= blo && rel_.pair(i, j)) out.emplace_back(i, j);
                    };
                    const auto [a0, a1] = a_window(i);
                    for (auto it = a0; it != a1; ++it) test(*it);
                    const auto [b0, b1] = b_window(i);
                    for (auto it = b0; it != b1; ++it)
                        if (a[*it] > ahi) test(*it);  // (outside the a-window: found there otherwise)
                }
            }, 256);
            for (uint64_t r = 0; r < (c1 - c0 + 255) / 256; ++r)
                for (const auto& [i, j] : found[r]) f(i, j);
        }
    }

private:
    using It = std::vector<uint64_t>::const_iterator;
    std::pair<It, It> a_window(uint64_t i) const {
        const std::vector<double>& a = ch_.a;
        const double lo = ch_.lo(a[i]), hi = ch_.hi(a[i]);
        const It l = std::partition_point(ch_.by_a.begin(), ch_.by_a.end(), [&](uint64_t j) { return a[j] < lo; });
        return {l, std::partition_point(l, ch_.by_a.end(), [&](uint64_t j) { return a[j] <= hi; })};
    }
    std::pair<It, It> b_window(uint64_t i) const {
        const std::vector<double>& b = ch_.b;
        const double lo = ch_.lo(b[i]), hi = ch_.hi(b[i]);
        const It l = std::partition_point(ch_.by_b.begin(), ch_.by_b.end(), [&](uint64_t j) { return b[j] < lo; });
        return {l, std::partition_point(l, ch_.by_b.end(), [&](uint64_t j) { return b[j] <= hi; })};
    }
    const Relation& rel_;
    const DominanceChart& ch_;
};

// A near-cone pair costs a pair test through the relation (~50 row-test pairs): the chart pays
// below ~n^2 / 128 of them.
bool chart_pays(const NearCone& nc, uint64_t n) {
    if (nc.windows() <= (uint64_t{1} << 16) + n * n / 128) return true;
    debug_trace::log_only("order.rows: near-cone pairs");
    return false;
}

}  // namespace
bool dominance_sums(const Relation& rel, const DominanceChart& ch, const int64_t* x, uint64_t L, int64_t* up,
                    int64_t* down) {
    const uint64_t n = ch.a.size();
    const std::vector<double>& a = ch.a;
    const std::vector<double>& b = ch.b;
    const NearCone near(rel, ch);
    if (!chart_pays(near, n)) return false;  // the rows (the same values)
    std::vector<int64_t> acc(L);
    // Decided pairs, i before j: a_j > hi(a_i) and b_j > hi(b_i).
    if (up) {
        // i by a descending; the j with a_j > hi(a_i) inserted at b_j's rank, then the sum over those
        // with b_j > hi(b_i): all inserted minus the ranks <= hi(b_i).
        Fenwick f(n, L);
        std::vector<int64_t> total(L, 0);
        uint64_t p = n;  // by_a[p ..] inserted
        for (uint64_t s = n; s-- > 0;) {
            if ((s & 0xFFFF) == 0) core::long_run_check_interrupt();
            const uint64_t i = ch.by_a[s];
            const double ai = ch.hi(a[i]);
            while (p > 0 && a[ch.by_a[p - 1]] > ai) {
                const uint64_t k = ch.by_a[--p];
                f.add(rank_below(ch.b_sorted, b[k]) + 1, x + k * L);
                for (uint64_t c = 0; c < L; ++c) total[c] += x[k * L + c];
            }
            f.prefix(rank_upto(ch.b_sorted, ch.hi(b[i])), acc.data());
            for (uint64_t c = 0; c < L; ++c) up[i * L + c] = total[c] - acc[c];
        }
    }
    if (down) {
        // j by a ascending; the i with hi(a_i) < a_j inserted at hi(b_i)'s rank, then the sum over
        // those with hi(b_i) < b_j.
        Fenwick f(n, L);
        uint64_t p = 0;  // by_a[.. p) inserted
        for (uint64_t s = 0; s < n; ++s) {
            if ((s & 0xFFFF) == 0) core::long_run_check_interrupt();
            const uint64_t j = ch.by_a[s];
            while (p < n && ch.hi(a[ch.by_a[p]]) < a[j]) {
                const uint64_t k = ch.by_a[p++];
                f.add(rank_below(ch.bhi_sorted, ch.hi(b[k])) + 1, x + k * L);
            }
            f.prefix(rank_below(ch.bhi_sorted, b[j]), down + j * L);
        }
    }
    near.each([&](uint64_t i, uint64_t j) {
        for (uint64_t c = 0; c < L; ++c) {
            if (up) up[i * L + c] += x[j * L + c];
            if (down) down[j * L + c] += x[i * L + c];
        }
    });
    debug_trace::log_only("order.sweep");
    return true;
}

namespace {

// A Fenwick tree of maxima over keys 1 .. R.
class FenwickMax {
public:
    explicit FenwickMax(uint64_t R) : R_(R), t_(R + 1, 0) {}
    void raise(uint64_t k, uint32_t v) {
        for (; k <= R_; k += k & (~k + 1)) t_[k] = std::max(t_[k], v);
    }
    uint32_t prefix(uint64_t k) const {  // max over keys 1 .. k (0: none)
        uint32_t m = 0;
        for (; k > 0; k -= k & (~k + 1)) m = std::max(m, t_[k]);
        return m;
    }

private:
    uint64_t R_;
    std::vector<uint32_t> t_;
};

}  // namespace

bool dominance_ranks(const Relation& rel, const DominanceChart& ch, uint32_t* rank) {
    const uint64_t n = ch.a.size();
    const std::vector<double>& a = ch.a;
    const std::vector<double>& b = ch.b;
    const NearCone near(rel, ch);
    // The near-cone predecessors of every element are held at once (CSR by the later element):
    // bounded as well, at 2^24 pairs.
    if (!chart_pays(near, n) || near.windows() > (uint64_t{1} << 24)) return false;
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    near.each([&](uint64_t i, uint64_t j) { pairs.emplace_back(j, i); });
    std::sort(pairs.begin(), pairs.end());
    std::vector<uint64_t> start(n + 1, 0);
    for (const auto& pr : pairs) ++start[pr.first + 1];
    for (uint64_t k = 0; k < n; ++k) start[k + 1] += start[k];
    // best[j]: the largest rank among j's predecessors found so far (0: none). Divide and conquer in
    // label order (a topological order: every predecessor has a smaller label): the left half
    // finished, its decided pairs into the right half by a sweep over a with a Fenwick tree of maxima
    // over hi(b), then the right half. An element is finished, its near-cone predecessors added, at
    // its leaf, after every element before it: O(n log^2 n).
    std::vector<uint32_t> best(n, 0);
    std::vector<uint64_t> left, right;
    std::vector<double> keys;
    auto cross = [&](uint64_t l, uint64_t m, uint64_t r) {
        left.resize(m - l);
        right.resize(r - m);
        std::iota(left.begin(), left.end(), l);
        std::iota(right.begin(), right.end(), m);
        auto by_a = [&](uint64_t p, uint64_t q) { return a[p] < a[q]; };
        std::sort(left.begin(), left.end(), by_a);  // (hi is non-decreasing: also by hi(a))
        std::sort(right.begin(), right.end(), by_a);
        keys.resize(m - l);
        for (uint64_t k = 0; k < m - l; ++k) keys[k] = ch.hi(b[l + k]);
        std::sort(keys.begin(), keys.end());
        FenwickMax f(m - l);
        uint64_t p = 0;
        for (const uint64_t j : right) {
            while (p < left.size() && ch.hi(a[left[p]]) < a[j]) {
                const uint64_t i = left[p++];
                f.raise(static_cast<uint64_t>(std::lower_bound(keys.begin(), keys.end(), ch.hi(b[i])) - keys.begin()) + 1, rank[i]);
            }
            const uint64_t below = static_cast<uint64_t>(std::lower_bound(keys.begin(), keys.end(), b[j]) - keys.begin());
            best[j] = std::max(best[j], f.prefix(below));
        }
    };
    uint64_t done = 0;
    auto solve = [&](auto&& self, uint64_t l, uint64_t r) -> void {
        if (r - l == 1) {
            for (uint64_t k = start[l]; k < start[l + 1]; ++k) best[l] = std::max(best[l], rank[pairs[k].second]);
            rank[l] = best[l] + 1;
            if ((++done & 0xFFFF) == 0) core::long_run_check_interrupt();
            return;
        }
        const uint64_t m = l + (r - l) / 2;
        self(self, l, m);
        cross(l, m, r);
        self(self, m, r);
    };
    if (n > 0) solve(solve, 0, n);
    debug_trace::log_only("order.sweep");
    return true;
}

}  // namespace pycauset::order
