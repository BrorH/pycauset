// Dominance sweeps: Sweeps.hpp. The chart's decided pairs are summed by sweeps in O(n L log n)
// (the rows would take n^2 / 2 pair tests); the pairs near the cone, few for points in general
// position, one pair test each.
#include "Sweeps.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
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
    a_sorted.resize(n);
    b_sorted.resize(n);
    bhi_sorted.resize(n);
    for (uint64_t k = 0; k < n; ++k) {
        a_sorted[k] = a[by_a[k]];
        b_sorted[k] = b[by_b[k]];
        bhi_sorted[k] = hi(b[by_b[k]]);  // hi is non-decreasing: still sorted
    }
}

namespace {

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
    // The windows as ranges of by_a / by_b: binary searches over the sorted values (contiguous).
    std::pair<It, It> a_window(uint64_t i) const { return window(ch_.a_sorted, ch_.by_a, ch_.a[i]); }
    std::pair<It, It> b_window(uint64_t i) const { return window(ch_.b_sorted, ch_.by_b, ch_.b[i]); }
    std::pair<It, It> window(const std::vector<double>& sorted, const std::vector<uint64_t>& by, double v) const {
        const auto l = std::lower_bound(sorted.begin(), sorted.end(), ch_.lo(v));
        const auto h = std::upper_bound(l, sorted.end(), ch_.hi(v));
        return {by.begin() + (l - sorted.begin()), by.begin() + (h - sorted.begin())};
    }
    const Relation& rel_;
    const DominanceChart& ch_;
};

// Near-cone pairs kept in the plan up to this many windows (16 bytes each at most: 256 MB);
// past it each pass finds them again (degenerate point sets, where the chart barely pays).
constexpr uint64_t kKeptWindows = uint64_t{1} << 24;

}  // namespace

// Everything of a pass that does not depend on x, in the order the sweeps read it (step s of a
// sweep is element by_a[s]): 37% of a pass at n = 10^6 in 2D was these binary searches and the
// near-cone windows, found again on every pass (perf.md P3a).
struct DominanceChart::SweepPlan {
    // A near-cone pair costs a pair test through the relation (~50 row-test pairs): the chart pays
    // below ~n^2 / 128 of them.
    bool pays = false;
    uint64_t windows = 0;
    // up, s descending: the elements by_a[end_up[s] ..] inserted at key_up (rank of b) by then,
    // the sum over b above hi(b_i) read at q_up; down, s ascending: by_a[.. end_dn[s]] inserted at
    // key_dn (rank of hi(b)), read at q_dn.
    std::vector<uint64_t> key_up, q_up, end_up, key_dn, q_dn, end_dn;
    bool near_kept = false;
    std::vector<std::pair<uint64_t, uint64_t>> near;  // the related near-cone pairs (i before j)
};

namespace {

const DominanceChart::SweepPlan& sweep_plan(const Relation& rel, const DominanceChart& ch) {
    std::call_once(ch.plan_once, [&] {
        auto p = std::make_shared<DominanceChart::SweepPlan>();
        const uint64_t n = ch.a.size();
        const std::vector<double>& a = ch.a;
        const std::vector<double>& b = ch.b;
        const NearCone near(rel, ch);
        p->windows = near.windows();
        p->pays = p->windows <= (uint64_t{1} << 16) + n * n / 128;
        if (p->pays) {
            p->key_up.resize(n), p->q_up.resize(n), p->end_up.resize(n);
            p->key_dn.resize(n), p->q_dn.resize(n), p->end_dn.resize(n);
            ParallelBlocks(n, 64, [&](size_t s0, size_t s1) {
                for (size_t s = s0; s < s1; ++s) {
                    const double bk = b[ch.by_a[s]];
                    p->key_up[s] = rank_below(ch.b_sorted, bk) + 1;
                    p->q_up[s] = rank_upto(ch.b_sorted, ch.hi(bk));
                    p->key_dn[s] = rank_below(ch.bhi_sorted, ch.hi(bk)) + 1;
                    p->q_dn[s] = rank_below(ch.bhi_sorted, bk);
                }
            });
            for (uint64_t s = n, q = n; s-- > 0;) {
                const double ai = ch.hi(a[ch.by_a[s]]);
                while (q > 0 && a[ch.by_a[q - 1]] > ai) --q;
                p->end_up[s] = q;
            }
            for (uint64_t s = 0, q = 0; s < n; ++s) {
                const double aj = a[ch.by_a[s]];
                while (q < n && ch.hi(a[ch.by_a[q]]) < aj) ++q;
                p->end_dn[s] = q;
            }
            if (p->windows <= kKeptWindows) {
                near.each([&](uint64_t i, uint64_t j) { p->near.emplace_back(i, j); });
                p->near.shrink_to_fit();
                p->near_kept = true;
            }
        }
        ch.plan = std::move(p);
    });
    return *ch.plan;
}

// f(i, j) for every related near-cone pair, i before j: the plan's list, or found again.
template <typename F>
void each_near(const DominanceChart::SweepPlan& plan, const NearCone& near, F f) {
    if (plan.near_kept)
        for (const auto& [i, j] : plan.near) f(i, j);
    else
        near.each(f);
}

bool chart_pays(const DominanceChart::SweepPlan& plan) {
    if (plan.pays) return true;
    debug_trace::log_only("order.rows: near-cone pairs");
    return false;
}

}  // namespace
bool dominance_sums(const Relation& rel, const DominanceChart& ch, const int64_t* x, uint64_t L, int64_t* up,
                    int64_t* down) {
    const uint64_t n = ch.a.size();
    const NearCone near(rel, ch);
    const DominanceChart::SweepPlan& plan = sweep_plan(rel, ch);
    if (!chart_pays(plan)) return false;  // the rows (the same values)
    // Decided pairs, i before j: a_j > hi(a_i) and b_j > hi(b_i). Two sweeps over the elements by a:
    // up, i descending, the j with a_j > hi(a_i) inserted at b_j's rank, then the sum over those with
    // b_j > hi(b_i) (all inserted minus the ranks <= hi(b_i)); down, j ascending, the i with
    // hi(a_i) < a_j inserted at hi(b_i)'s rank, then the sum over those with hi(b_i) < b_j. The keys,
    // the queries and how far each step inserts are the same for every lane and every pass (the
    // chart's plan); one task per (sweep, lane group), each with a Fenwick tree of its own.
    const std::vector<uint64_t>&key_up = plan.key_up, &q_up = plan.q_up, &end_up = plan.end_up;
    const std::vector<uint64_t>&key_dn = plan.key_dn, &q_dn = plan.q_dn, &end_dn = plan.end_dn;
    core::long_run_check_interrupt();
    // Tasks: (sweep, group of lanes), about one per thread; a group's lanes share each tree node (a
    // node's G lanes in one cache line or two: the sweeps are bound by the tree's random accesses).
    const uint64_t sweeps = (up ? 1 : 0) + (down ? 1 : 0);
    const uint64_t threads = std::max<uint64_t>(1, ThreadPool::get_num_threads());
    // (no outputs: an empty relation's buffers are null)
    const uint64_t groups = sweeps ? std::min<uint64_t>(L, std::max<uint64_t>(1, (threads + sweeps - 1) / sweeps)) : 0;
    const uint64_t G = groups ? (L + groups - 1) / groups : 0;  // lanes per group (the last may have fewer)
    if (n > 0 && groups > 0) ParallelBlocks(sweeps * groups, n * 24 * G, [&](size_t t0, size_t t1) {
        std::vector<int64_t> tree((n + 1) * G), acc(G);
        for (size_t t = t0; t < t1; ++t) {
            const bool is_up = up && t < groups;
            const uint64_t c0 = (t % groups) * G, g = std::min(G, L - std::min(L, c0));
            if (g == 0) continue;
            std::fill(tree.begin(), tree.end(), int64_t{0});
            auto add = [&](uint64_t k, const int64_t* v) {
                for (; k <= n; k += k & (~k + 1))
                    for (uint64_t c = 0; c < g; ++c) tree[k * G + c] += v[c];
            };
            auto prefix = [&](uint64_t k) {
                std::fill(acc.begin(), acc.end(), int64_t{0});
                for (; k > 0; k -= k & (~k + 1))
                    for (uint64_t c = 0; c < g; ++c) acc[c] += tree[k * G + c];
            };
            if (is_up) {
                std::vector<int64_t> total(g, 0);
                for (uint64_t s = n, p = n; s-- > 0;) {
                    for (; p > end_up[s]; --p) {
                        const uint64_t k = ch.by_a[p - 1];
                        add(key_up[p - 1], x + k * L + c0);
                        for (uint64_t c = 0; c < g; ++c) total[c] += x[k * L + c0 + c];
                    }
                    const uint64_t i = ch.by_a[s];
                    prefix(q_up[s]);
                    for (uint64_t c = 0; c < g; ++c) up[i * L + c0 + c] = total[c] - acc[c];
                }
            } else {
                for (uint64_t s = 0, p = 0; s < n; ++s) {
                    for (; p < end_dn[s]; ++p) {
                        const uint64_t k = ch.by_a[p];
                        add(key_dn[p], x + k * L + c0);
                    }
                    const uint64_t j = ch.by_a[s];
                    prefix(q_dn[s]);
                    for (uint64_t c = 0; c < g; ++c) down[j * L + c0 + c] = acc[c];
                }
            }
        }
    });
    core::long_run_check_interrupt();
    each_near(plan, near, [&](uint64_t i, uint64_t j) {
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
    // The near-cone predecessors of every element are held at once (CSR by the later element): the
    // plan's list, which it keeps up to kKeptWindows windows.
    const DominanceChart::SweepPlan& plan = sweep_plan(rel, ch);
    if (!chart_pays(plan) || !plan.near_kept) return false;
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    pairs.reserve(plan.near.size());
    for (const auto& [i, j] : plan.near) pairs.emplace_back(j, i);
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
