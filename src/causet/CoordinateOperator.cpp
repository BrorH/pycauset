// The causal matrix computed from points (CoordinateOperator.hpp): 2D by dominance sums, 3D and up
// by pair tests.
#include "pycauset/causet/CoordinateOperator.hpp"

#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"


#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace pycauset {

LightConeOrder2D::LightConeOrder2D(const double* t, const double* x, uint64_t n) : n_(n), u_(n), v_(n), by_u_(n), vrank_(n) {
    for (uint64_t i = 0; i < n; ++i) {
        if (!std::isfinite(t[i]) || !std::isfinite(x[i]))
            throw std::invalid_argument("coordinate operator: point " + std::to_string(i) + " has an inf or nan coordinate");
        // The rounding MinkowskiDiamond::causality() does for d = 2: the same per-point values.
        u_[i] = t[i] - x[i];
        v_[i] = t[i] + x[i];
    }
    std::iota(by_u_.begin(), by_u_.end(), uint64_t{0});
    std::sort(by_u_.begin(), by_u_.end(), [&](uint64_t a, uint64_t b) { return u_[a] < u_[b]; });
    std::vector<uint64_t> by_v(n);
    std::iota(by_v.begin(), by_v.end(), uint64_t{0});
    std::sort(by_v.begin(), by_v.end(), [&](uint64_t a, uint64_t b) { return v_[a] < v_[b]; });
    for (uint64_t r = 0; r < n; ++r) {
        if (r > 0 && v_[by_v[r]] != v_[by_v[r - 1]]) ++vranks_;
        vrank_[by_v[r]] = vranks_;
    }
    if (n > 0) ++vranks_;
}

// A Fenwick tree of w-wide rows over keys 1..R: the sums over the points inserted so far whose key
// is below a point's own. Points of equal u are all queried before any of them is inserted (none
// precedes another: u is strictly larger for every successor).
void LightConeOrder2D::sweep(bool future, double sign, const double* x, uint64_t w, double* y) const {
    const uint64_t R = vranks_;
    std::vector<double> tree((R + 1) * w, 0.0), acc(w);
    // future: the points of larger v, so the key counts down from the top rank; past: up.
    const auto key = [&](uint64_t p) { return future ? R - vrank_[p] : vrank_[p] + 1; };
    const auto at = [&](uint64_t s) { return by_u_[future ? n_ - 1 - s : s]; };
    for (uint64_t g0 = 0; g0 < n_;) {
        if ((g0 & 0xFFFF) == 0) core::long_run_check_interrupt();
        uint64_t g1 = g0 + 1;
        while (g1 < n_ && u_[at(g1)] == u_[at(g0)]) ++g1;
        for (uint64_t s = g0; s < g1; ++s) {
            const uint64_t p = at(s);
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint64_t k = key(p) - 1; k > 0; k -= k & (~k + 1)) {
                const double* node = tree.data() + k * w;
                for (uint64_t c = 0; c < w; ++c) acc[c] += node[c];
            }
            double* yp = y + p * w;
            for (uint64_t c = 0; c < w; ++c) yp[c] += sign * acc[c];
        }
        for (uint64_t s = g0; s < g1; ++s) {
            const uint64_t p = at(s);
            const double* xp = x + p * w;
            for (uint64_t k = key(p); k <= R; k += k & (~k + 1)) {
                double* node = tree.data() + k * w;
                for (uint64_t c = 0; c < w; ++c) node[c] += xp[c];
            }
        }
        g0 = g1;
    }
}

void LightConeOrder2D::multiply(OrderForm form, const double* x, uint64_t w, double* y) const {
    std::fill(y, y + n_ * w, 0.0);
    if (form != OrderForm::Transpose) sweep(true, 1.0, x, w, y);
    if (form != OrderForm::Causal) sweep(false, form == OrderForm::Antisymmetric ? -1.0 : 1.0, x, w, y);
}

void PointsOrder::row(OrderForm form, uint64_t i, double* out) const {
    const uint64_t n = size();
    for (uint64_t j = 0; j < n; ++j) {
        const double fut = precedes(i, j) ? 1.0 : 0.0, past = precedes(j, i) ? 1.0 : 0.0;
        out[j] = form == OrderForm::Causal      ? fut
                 : form == OrderForm::Transpose ? past
                 : form == OrderForm::Antisymmetric ? fut - past
                                                    : fut + past;
    }
}

// ---- 3D and up: every pair tested on the fly ----------------------------------------------------
// The points are kept in time order (a stable sort; `order_` maps back to the caller's labels), so
// the future of a point lies after it. A pass tests each row's pairs into bits with the
// sprinkler's own kernel (MinkowskiDiamond::causal_row: the same relations, bit for bit), then
// visits the set bits: the gather (C x) sums x over row i's bits, the scatter (C^T x) adds x_i to
// each bit's column. The rows of a round are cut into kParts parts of equal pair counts, each
// scattering into a buffer of its own, summed in part order at the end: the parts depend on n
// alone, so the values never depend on the thread count.

namespace {
constexpr uint64_t kParts = 16;

// f(k) for k in [0, count) on the pool, also for fewer than ParallelFor's 32 items.
template <typename Func>
void each_part(size_t count, const Func& f) {
    const size_t threads = std::max<size_t>(ThreadPool::get_num_threads(), 1);
    if (count >= 32 || count < 2 || threads == 1 || ThreadPool::on_worker_thread()) {
        ParallelFor(0, count, f);
        return;
    }
    detail::parallel_for_chunks(0, count, std::min(threads, count), &detail::run_chunk<Func>, &f);
}
}  // namespace

MinkowskiPointsOrder::MinkowskiPointsOrder(const double* points, uint64_t n, int d)
    : n_(n), d_(d), c_(n * static_cast<uint64_t>(d)), order_(n), rank_(n), spacetime_(d >= 2 ? d : 2) {
    if (d < 3) throw std::invalid_argument("MinkowskiPointsOrder: dimension must be >= 3 (2D: LightConeOrder2D)");
    for (uint64_t k = 0; k < n * static_cast<uint64_t>(d); ++k)
        if (!std::isfinite(points[k]))
            throw std::invalid_argument("coordinate operator: point " + std::to_string(k / static_cast<uint64_t>(d)) +
                                        " has an inf or nan coordinate");
    std::iota(order_.begin(), order_.end(), uint64_t{0});
    std::stable_sort(order_.begin(), order_.end(), [&](uint64_t a, uint64_t b) {
        return points[a * static_cast<uint64_t>(d)] < points[b * static_cast<uint64_t>(d)];
    });
    for (uint64_t k = 0; k < n; ++k) {
        rank_[order_[k]] = k;
        for (int q = 0; q < d; ++q)
            c_[static_cast<uint64_t>(q) * n + k] = points[order_[k] * static_cast<uint64_t>(d) + static_cast<uint64_t>(q)];
    }
}

bool MinkowskiPointsOrder::precedes(uint64_t i, uint64_t j) const {
    // In time order, as causal_row tests it (dt = t_b - t_a, the squares of x_b - x_a).
    const uint64_t a = rank_[i], b = rank_[j];
    if (a >= b) return false;
    const double dt = c_[b] - c_[a];
    double dx2 = 0.0;
    for (int q = 1; q < d_; ++q) {
        const double e = c_[static_cast<uint64_t>(q) * n_ + b] - c_[static_cast<uint64_t>(q) * n_ + a];
        dx2 += e * e;
    }
    return dt > 0.0 && dt * dt > dx2;
}

void MinkowskiPointsOrder::multiply(OrderForm form, const double* x, uint64_t w, double* y) const {
    const uint64_t n = n_;
    const bool gather = form != OrderForm::Transpose, scatter = form != OrderForm::Causal;
    const double a_p = form == OrderForm::Antisymmetric ? -1.0 : 1.0;
    // x in time order.
    std::vector<double> xs(n * w), up(gather ? n * w : 0);
    for (uint64_t k = 0; k < n; ++k)
        for (uint64_t c = 0; c < w; ++c) xs[k * w + c] = x[order_[k] * w + c];
    std::vector<double> parts(scatter ? kParts * n * w : 0, 0.0);
    // Rounds of about 2^28 pair tests (Ctrl-C between them), each cut into kParts row ranges of
    // equal pair counts (row i has n - i - 1 pairs).
    const double total = 0.5 * static_cast<double>(n) * static_cast<double>(n > 0 ? n - 1 : 0);
    const uint64_t rounds = std::max<uint64_t>(1, static_cast<uint64_t>(total / double(uint64_t{1} << 28)));
    std::vector<uint64_t> cut{0};  // kParts * rounds row ranges
    {
        const uint64_t ranges = rounds * kParts;
        double acc = 0.0;
        uint64_t next = 1;
        for (uint64_t i = 0; i < n; ++i) {
            acc += static_cast<double>(n - i - 1);
            while (next < ranges && acc >= total * static_cast<double>(next) / static_cast<double>(ranges)) {
                cut.push_back(i + 1);
                ++next;
            }
        }
        while (cut.size() < ranges + 1) cut.push_back(n);
        cut.back() = n;
    }
    const uint64_t words = (n + 63) / 64;
    for (uint64_t r = 0; r < rounds; ++r) {
        core::long_run_check_interrupt();
        each_part(kParts, [&](size_t p) {
            const uint64_t i0 = cut[r * kParts + p], i1 = cut[r * kParts + p + 1];
            // Blocks of kRB rows tested into bits, then visited by column tiles, so the slices of
            // x and of the buffer a tile touches stay in cache (as the stored pass does).
            constexpr uint64_t kRB = 64;
            const uint64_t tile = std::max<uint64_t>(64, 4096 / w) / 64 * 64;
            std::vector<uint64_t> bits(kRB * words);
            double* buf = scatter ? parts.data() + p * n * w : nullptr;
            for (uint64_t b0 = i0; b0 < i1; b0 += kRB) {
                const uint64_t b1 = std::min(i1, b0 + kRB);
                for (uint64_t i = b0; i < b1; ++i)
                    if (i + 1 < n) spacetime_.causal_row(c_.data(), n, i, bits.data() + (i - b0) * words);
                // Row i's bit k is column i + 1 + k; tiles of columns [c0, c0 + tile).
                for (uint64_t c0 = b0 + 1; c0 < n; c0 += tile) {
                    const uint64_t c1 = std::min(n, c0 + tile);
                    for (uint64_t i = b0; i < b1; ++i) {
                        if (i + 1 >= c1) continue;
                        const uint64_t* row = bits.data() + (i - b0) * words;
                        const uint64_t lo = std::max(c0, i + 1) - (i + 1), hi = c1 - (i + 1);  // bit range
                        const double* xi = xs.data() + i * w;
                        double* ui = gather ? up.data() + i * w : nullptr;
                        for (uint64_t q = lo / 64; q * 64 < hi; ++q) {
                            uint64_t bw = row[q];
                            if (lo > q * 64) bw &= ~uint64_t{0} << (lo - q * 64);
                            if (hi < q * 64 + 64) bw &= (uint64_t{1} << (hi - q * 64)) - 1;
                            while (bw) {
                                const uint64_t j = i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(bw));
                                bw &= bw - 1;
                                if (gather) {
                                    const double* xj = xs.data() + j * w;
                                    for (uint64_t c = 0; c < w; ++c) ui[c] += xj[c];
                                }
                                if (scatter) {
                                    double* bj = buf + j * w;
                                    for (uint64_t c = 0; c < w; ++c) bj[c] += xi[c];
                                }
                            }
                        }
                    }
                }
            }
        });
    }
    // Back to the caller's labels: y = up + a_p * (the parts' sums, in part order).
    ParallelForRange(0, n, [&](size_t k0, size_t k1) {
        for (uint64_t k = k0; k < k1; ++k) {
            double* yk = y + order_[k] * w;
            for (uint64_t c = 0; c < w; ++c) {
                double down = 0.0;
                if (scatter)
                    for (uint64_t p = 0; p < kParts; ++p) down += parts[(p * n + k) * w + c];
                yk[c] = (gather ? up[k * w + c] : 0.0) + (scatter ? a_p * down : 0.0);
            }
        }
    });
}

}  // namespace pycauset
