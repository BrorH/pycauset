// Dominance sweeps: Sweeps.hpp. The chart's decided pairs are summed by sweeps in O(n L log n)
// (the rows would take n^2 / 2 pair tests); the pairs cone the cone, few for points in general
// position, one pair test each.
#include "Sweeps.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <atomic>
#include <bit>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/EntryPlan.hpp"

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

// The pairs cone the cone: for each i, the j with a_j in [lo(a_i), hi(a_i)], then those with b_j in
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
            core::check_interrupt();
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

    // Whether the chart's own order (a_j > a_i and b_j > b_i) is the relation on every pair cone
    // the cone, as the pair test says (both directions; pair(i, j) is false for i >= j). Outside
    // the windows the chart decides, and its decisions are that order's.
    bool order_is_relation() const {
        const uint64_t n = ch_.a.size();
        const std::vector<double>& a = ch_.a;
        const std::vector<double>& b = ch_.b;
        std::atomic<bool> differs{false};
        ParallelForRange(0, n, [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1 && !differs.load(std::memory_order_relaxed); ++i) {
                auto test = [&](uint64_t j) {
                    if (j != i && (a[j] > a[i] && b[j] > b[i]) != rel_.pair(i, j))
                        differs.store(true, std::memory_order_relaxed);
                };
                const auto [a0, a1] = a_window(i);
                for (auto it = a0; it != a1; ++it) test(*it);
                const auto [b0, b1] = b_window(i);
                for (auto it = b0; it != b1; ++it) test(*it);
            }
        }, 256);
        return !differs.load(std::memory_order_relaxed);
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
    std::vector<std::pair<uint64_t, uint64_t>> cone_pairs;  // the related near-cone pairs (i before j)
};

namespace {

const DominanceChart::SweepPlan& sweep_plan(const Relation& rel, const DominanceChart& ch) {
    std::call_once(ch.plan_once, [&] {
        auto p = std::make_shared<DominanceChart::SweepPlan>();
        const uint64_t n = ch.a.size();
        const std::vector<double>& a = ch.a;
        const std::vector<double>& b = ch.b;
        const NearCone cone(rel, ch);
        p->windows = cone.windows();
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
                cone.each([&](uint64_t i, uint64_t j) { p->cone_pairs.emplace_back(i, j); });
                p->cone_pairs.shrink_to_fit();
                p->near_kept = true;
            }
        }
        ch.plan = std::move(p);
    });
    return *ch.plan;
}

// f(i, j) for every related near-cone pair, i before j: the plan's list, or found again.
template <typename F>
void each_near(const DominanceChart::SweepPlan& plan, const NearCone& cone, F f) {
    if (plan.near_kept)
        for (const auto& [i, j] : plan.cone_pairs) f(i, j);
    else
        cone.each(f);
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
    const NearCone cone(rel, ch);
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
    core::check_interrupt();
    // Tasks: (sweep, group of lanes), about one per thread; a group's lanes share each tree node (a
    // node's G lanes in one cache line or two: the sweeps are bound by the tree's random accesses).
    const uint64_t sweeps = (up ? 1 : 0) + (down ? 1 : 0);
    const uint64_t threads = std::max<uint64_t>(1, ThreadPool::get_num_threads());
    // (no outputs: an empty relation's buffers are null)
    const uint64_t groups = sweeps ? std::min<uint64_t>(L, std::max<uint64_t>(1, (threads + sweeps - 1) / sweeps)) : 0;
    const uint64_t G = groups ? (L + groups - 1) / groups : 0;  // lanes per group (the last may have fewer)
    const core::Plan held = scratch_plan<int64_t>(std::min(threads, sweeps * groups) * (n + 2) * G);
    if (n > 0 && groups > 0) ParallelBlocks(sweeps * groups, n * 24 * G, [&](size_t t0, size_t t1) {
        const core::PoolScratch<int64_t> tree((n + 1) * G), acc(G);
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
    core::check_interrupt();
    each_near(plan, cone, [&](uint64_t i, uint64_t j) {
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
    pairs.reserve(plan.cone_pairs.size());
    for (const auto& [i, j] : plan.cone_pairs) pairs.emplace_back(j, i);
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
            if ((++done & 0xFFFF) == 0) core::check_interrupt();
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

namespace {

// The least and the greatest key (a's rank) over ranges of positions (b's ranks), for the links'
// sweep: a node's two keys side by side (one cache line), an empty position (kNone, 0).
class RangeTree {
public:
    explicit RangeTree(uint64_t n) : size_(leaves(n)), t_(2 * size_) {}  // then clear()
    static uint64_t leaves(uint64_t n) { return std::bit_ceil(std::max<uint64_t>(n, 1)); }
    static uint64_t bytes(uint64_t n) { return 2 * leaves(n) * sizeof(Node); }
    void clear() { std::fill(t_.begin(), t_.end(), Node{kNone, 0}); }
    void put(uint64_t pos, uint32_t v) { t_[size_ + pos] = {v, v}; }  // then build()
    void build() {
        for (uint64_t k = size_ - 1; k > 0; --k) pull(k);
    }
    void insert(uint64_t pos, uint32_t v) {
        put(pos, v);
        for (uint64_t k = (size_ + pos) >> 1; k > 0; k >>= 1) pull(k);
    }
    // The least key above A at the positions [l, r) (kNone: none), and its first position.
    std::pair<uint32_t, uint64_t> least_above(uint64_t l, uint64_t r, uint32_t A) const {
        return least(1, 0, size_, l, r, A);
    }
    // The least key at the positions [l, r) (kNone: none) and its position, for distinct keys:
    // bottom up, then down.
    std::pair<uint32_t, uint64_t> least(uint64_t l, uint64_t r) const {
        uint32_t best = kNone;
        uint64_t at = 0;
        for (uint64_t lo = l + size_, hi = r + size_; lo < hi; lo >>= 1, hi >>= 1) {
            if ((lo & 1) && t_[lo].lo < best) best = t_[lo].lo, at = lo;
            if ((hi & 1) && t_[hi - 1].lo < best) best = t_[hi - 1].lo, at = hi - 1;
            lo += lo & 1;
            hi -= hi & 1;
        }
        if (best == kNone) return {kNone, 0};
        while (at < size_) at = t_[2 * at].lo == best ? 2 * at : 2 * at + 1;
        return {best, at - size_};
    }
    // f(pos) for every position in [l, r) holding v, in increasing order.
    template <typename F>
    void each_equal(uint64_t l, uint64_t r, uint32_t v, F&& f) const {
        each(1, 0, size_, l, r, v, f);
    }
    static constexpr uint32_t kNone = ~uint32_t{0};

private:
    struct Node {
        uint32_t lo, hi;
    };
    void pull(uint64_t k) { t_[k] = {std::min(t_[2 * k].lo, t_[2 * k + 1].lo), std::max(t_[2 * k].hi, t_[2 * k + 1].hi)}; }
    std::pair<uint32_t, uint64_t> least(uint64_t k, uint64_t nl, uint64_t nr, uint64_t l, uint64_t r, uint32_t A) const {
        if (nr <= l || r <= nl || t_[k].hi <= A) return {kNone, 0};
        if (t_[k].lo > A && l <= nl && nr <= r) {  // the node's least: down to its first position
            while (k < size_) k = t_[2 * k].lo == t_[k].lo ? 2 * k : 2 * k + 1;
            return {t_[k].lo, k - size_};
        }
        const uint64_t m = (nl + nr) / 2;  // (a leaf is decided above: its two keys are equal)
        const auto x = least(2 * k, nl, m, l, r, A);
        const auto y = least(2 * k + 1, m, nr, l, r, A);
        return y.first < x.first ? y : x;
    }
    template <typename F>
    void each(uint64_t k, uint64_t nl, uint64_t nr, uint64_t l, uint64_t r, uint32_t v, F& f) const {
        if (nr <= l || r <= nl || t_[k].lo > v || t_[k].hi < v) return;
        if (nr - nl == 1) {
            f(nl);
            return;
        }
        const uint64_t m = (nl + nr) / 2;
        each(2 * k, nl, m, l, r, v, f);
        each(2 * k + 1, m, nr, l, r, v, f);
    }
    uint64_t size_;
    core::PoolScratch<Node> t_;
};

// A list of values whose length is known once it is made, out of the call's grant a block at a time: nothing is
// copied as it grows, and a plan that granted too few claims the next block or refuses the call (Plan::take_late).
class GrowingList {
public:
    static constexpr uint64_t kBlock = uint64_t{1} << 14;  // (128 KiB: a pooled size)
    void push_back(uint64_t v) {
        if (in_last_ == kBlock) blocks_.emplace_back(kBlock), in_last_ = 0;
        blocks_.back()[in_last_++] = v;
    }
    uint64_t held() const { return blocks_.size() * kBlock; }
    template <typename F>
    void each(F&& f) const {
        for (size_t b = 0; b < blocks_.size(); ++b)
            for (uint64_t k = 0, m = b + 1 < blocks_.size() ? kBlock : in_last_; k < m; ++k) f(blocks_[b][k]);
    }

private:
    std::vector<core::PoolScratch<uint64_t>> blocks_;
    uint64_t in_last_ = kBlock;
};

}  // namespace

std::shared_ptr<const Edges> dominance_links(const Relation& rel, const DominanceChart& ch) {
    const uint64_t n = ch.a.size();
    const std::vector<double>& a = ch.a;
    const std::vector<double>& b = ch.b;
    if (n >= (uint64_t{1} << 32)) return nullptr;  // (the lists hold 32-bit columns)
    const NearCone cone(rel, ch);
    if (!chart_pays(sweep_plan(rel, ch))) return nullptr;
    if (!cone.order_is_relation()) {
        debug_trace::log_only("order.rows: the chart's order differs near the cone");
        return nullptr;
    }
    core::check_interrupt();
    // The links of i: the minimal elements of its quadrant Q_i = {a > a_i, b > b_i} (strictly; ties
    // relate nothing). A sweep over a, descending, keeps the elements with a > a_i in a tree over b's
    // ranks holding their a. Then a staircase: the least a above A (first a_i) among b in (b_i, B]
    // (first unbounded) is the next step; every element there with that a is minimal (nothing in the
    // range has a smaller a, the earlier steps have b >= B), and B becomes their least b (an element
    // with b equal to it is not above them). Each step finds at least one link.
    // Without ties in a or b a step is one element, and the elements below it in b (a range of
    // positions) are all above it in a: a plain least over the range. With ties a step is every
    // element with the least a above the last step's, and an element with b equal to a step's stays.
    const bool ties = std::adjacent_find(ch.a_sorted.begin(), ch.a_sorted.end()) != ch.a_sorted.end() ||
                      std::adjacent_find(ch.b_sorted.begin(), ch.b_sorted.end()) != ch.b_sorted.end();
    // Keys: a's rank (equal values, equal ranks), so the tree compares 32-bit integers.
    const uint64_t threads = std::max<uint64_t>(1, ThreadPool::get_num_threads());
    const uint64_t slabs = std::min<uint64_t>(threads, std::max<uint64_t>(1, n >> 14));
    const core::Plan held = scratch_plan<char>(n * 12 + slabs * RangeTree::bytes(n));
    const core::PoolScratch<uint64_t> rank_b(n);
    const core::PoolScratch<uint32_t> key(n);
    ParallelBlocks(n, 64, [&](size_t k0, size_t k1) {
        for (size_t k = k0; k < k1; ++k) {
            rank_b[ch.by_b[k]] = k;
            key[k] = static_cast<uint32_t>(rank_below(ch.a_sorted, a[k]));
        }
    });
    // Slabs of the elements by a, one sweep each (a tree of its own, filled in O(n) with every
    // element above the slab): the sweeps run in parallel.
    // Their links, (i << 32 | j) per slab: how many is known once they are found. Granted n log2(n) while the sweeps run
    // (points spread over a diamond have about n ln(n)), and what the lists hold past that.
    std::vector<GrowingList> found(slabs);
    const uint64_t bound = n * std::bit_width(n) + slabs * GrowingList::kBlock;
    const core::Plan lists = scratch_plan<uint64_t>(bound);
    ParallelBlocks(slabs, n * 64, [&](size_t t0, size_t t1) {
        RangeTree tree(n);
        for (size_t t = t0; t < t1; ++t) {
            const uint64_t s0 = n * t / slabs, s1 = n * (t + 1) / slabs;
            if (s0 == s1) continue;
            tree.clear();
            uint64_t p = s1;  // by_a[p ..) are in the tree: every a above the slab's last
            while (p < n && !(a[ch.by_a[p]] > a[ch.by_a[s1 - 1]])) ++p;
            for (uint64_t q = p; q < n; ++q) tree.put(rank_b[ch.by_a[q]], key[ch.by_a[q]]);
            tree.build();
            GrowingList& out = found[t];
            for (uint64_t s = s1; s-- > s0;) {
                const uint64_t i = ch.by_a[s];
                while (p > s + 1 && a[ch.by_a[p - 1]] > a[i]) {
                    --p;
                    tree.insert(rank_b[ch.by_a[p]], key[ch.by_a[p]]);
                }
                const uint64_t l = rank_upto(ch.b_sorted, b[i]);
                uint64_t r = n;
                if (!ties) {  // the range below the last step holds only elements above it in a
                    for (auto [v, at] = tree.least(l, r); v != RangeTree::kNone; std::tie(v, at) = tree.least(l, r)) {
                        out.push_back(i << 32 | ch.by_b[at]);
                        r = at;
                    }
                    continue;
                }
                for (uint32_t A = key[i];;) {
                    const auto [v, first] = tree.least_above(l, r, A);
                    if (v == RangeTree::kNone) break;
                    tree.each_equal(l, r, v, [&](uint64_t pos) { out.push_back(i << 32 | ch.by_b[pos]); });
                    r = rank_upto(ch.b_sorted, ch.b_sorted[first]);
                    A = v;
                }
            }
        }
    });
    core::check_interrupt();
    uint64_t listed = 0;
    for (const GrowingList& f : found) listed += f.held();
    const core::Plan rest = scratch_plan<uint64_t>(listed > bound ? listed - bound : 0);
    // The lists, rows in label order, columns increasing.
    std::vector<uint64_t> ptr(n + 1, 0);
    for (const auto& f : found)
        f.each([&](uint64_t e) { ++ptr[(e >> 32) + 1]; });
    for (uint64_t k = 0; k < n; ++k) ptr[k + 1] += ptr[k];
    std::vector<uint32_t> cols(ptr[n]);
    {
        std::vector<uint64_t> at(ptr.begin(), ptr.end() - 1);
        for (auto& f : found) {
            f.each([&](uint64_t e) { cols[at[e >> 32]++] = static_cast<uint32_t>(e); });
            f = {};
        }
    }
    ParallelBlocks(n, 16, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) std::sort(cols.begin() + ptr[i], cols.begin() + ptr[i + 1]);
    });
    debug_trace::log_only("order.sweep");
    return std::make_shared<const Edges>(n, std::move(ptr), std::move(cols));
}

}  // namespace pycauset::order
