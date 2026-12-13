// The causal matrix computed from points (CoordinateOperator.hpp): 2D by dominance sums, 3D and up
// by pair tests.
#include "pycauset/causet/CoordinateOperator.hpp"

#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"

#include "../compute/cpu/CpuKernelsCommon.hpp"

#include <algorithm>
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

// ---- 3D and up: every pair tested on the fly --------------------------------------------------

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_PAIR_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define PYCAUSET_PAIR_INLINE __forceinline
#else
#define PYCAUSET_PAIR_INLINE inline
#endif

// acc[0 .. w) = sum over j in [j0, j1) of (a_f [i precedes j] + a_p [j precedes i]) x_j, the
// relation exactly MinkowskiDiamond::causal_row's: dt = t_j - t_i, dx2 summed over coordinates
// 1 .. d-1 in order of (x_j - x_i)^2 (the squares of j's past test, (x_i - x_j)^2, are the same
// numbers: a - b is exactly -(b - a)), i precedes j iff dt > 0 and dt^2 > dx2, j precedes i iff
// dt < 0 and dt^2 > dx2. 64 pairs at a time (loops the compiler vectorises). D: the dimension, or
// 0 for any (then `dim`).
template <int D>
PYCAUSET_PAIR_INLINE void pair_row(const double* __restrict c, uint64_t n, int dim, uint64_t i, uint64_t j0, uint64_t j1,
                                   double a_f, double a_p, const double* __restrict x, uint64_t w,
                                   double* __restrict acc) {
    const int d = D ? D : dim;
    const double ti = c[i];
    alignas(32) double dx2[64], coef[64];
    for (uint64_t k0 = j0; k0 < j1; k0 += 64) {
        const uint64_t m = j1 - k0 < 64 ? j1 - k0 : 64;
        for (uint64_t b = 0; b < m; ++b) dx2[b] = 0.0;
        for (int q = 1; q < d; ++q) {
            const double* __restrict xq = c + static_cast<uint64_t>(q) * n + k0;
            const double xi = c[static_cast<uint64_t>(q) * n + i];
            for (uint64_t b = 0; b < m; ++b) {
                const double e = xq[b] - xi;
                dx2[b] += e * e;
            }
        }
        const double* __restrict t = c + k0;
        bool any = false;
        for (uint64_t b = 0; b < m; ++b) {
            const double dt = t[b] - ti;
            const bool in = dt * dt > dx2[b];
            coef[b] = (in & (dt > 0.0)) ? a_f : (in & (dt < 0.0)) ? a_p : 0.0;
            any |= coef[b] != 0.0;
        }
        if (!any) continue;
        const double* __restrict xk = x + k0 * w;
        for (uint64_t b = 0; b < m; ++b) {
            if (coef[b] == 0.0) continue;
            for (uint64_t q = 0; q < w; ++q) acc[q] += coef[b] * xk[b * w + q];
        }
    }
}

using PairRow = void (*)(const double*, uint64_t, int, uint64_t, uint64_t, uint64_t, double, double, const double*,
                         uint64_t, double*);

template <int D>
void pair_row_plain(const double* c, uint64_t n, int dim, uint64_t i, uint64_t j0, uint64_t j1, double a_f, double a_p,
                    const double* x, uint64_t w, double* acc) {
    pair_row<D>(c, n, dim, i, j0, j1, a_f, a_p, x, w, acc);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
template <int D>
__attribute__((target("avx2"))) void pair_row_avx2(const double* c, uint64_t n, int dim, uint64_t i, uint64_t j0,
                                                   uint64_t j1, double a_f, double a_p, const double* x, uint64_t w,
                                                   double* acc) {
    pair_row<D>(c, n, dim, i, j0, j1, a_f, a_p, x, w, acc);
}
#define PYCAUSET_HAVE_AVX2_PAIRS 1
#endif
#undef PYCAUSET_PAIR_INLINE

template <int D>
PairRow pick_pairs() {
#ifdef PYCAUSET_HAVE_AVX2_PAIRS
    if (cpu_detail::cpu_has_avx2()) return pair_row_avx2<D>;
#endif
    return pair_row_plain<D>;
}

}  // namespace

MinkowskiPointsOrder::MinkowskiPointsOrder(const double* points, uint64_t n, int d)
    : n_(n), d_(d), c_(n * static_cast<uint64_t>(d)), time_sorted_(true) {
    if (d < 3) throw std::invalid_argument("MinkowskiPointsOrder: dimension must be >= 3 (2D: LightConeOrder2D)");
    for (uint64_t k = 0; k < n; ++k)
        for (int q = 0; q < d; ++q) {
            const double v = points[k * static_cast<uint64_t>(d) + static_cast<uint64_t>(q)];
            if (!std::isfinite(v))
                throw std::invalid_argument("coordinate operator: point " + std::to_string(k) + " has an inf or nan coordinate");
            c_[static_cast<uint64_t>(q) * n + k] = v;
        }
    for (uint64_t k = 1; k < n && time_sorted_; ++k) time_sorted_ = c_[k - 1] <= c_[k];
}

bool MinkowskiPointsOrder::precedes(uint64_t i, uint64_t j) const {
    const double dt = c_[j] - c_[i];
    double dx2 = 0.0;
    for (int q = 1; q < d_; ++q) {
        const double e = c_[static_cast<uint64_t>(q) * n_ + j] - c_[static_cast<uint64_t>(q) * n_ + i];
        dx2 += e * e;
    }
    return dt > 0.0 && dt * dt > dx2;
}

void MinkowskiPointsOrder::multiply(OrderForm form, const double* x, uint64_t w, double* y) const {
    static const PairRow k3 = pick_pairs<3>(), k4 = pick_pairs<4>(), kd = pick_pairs<0>();
    const PairRow kern = d_ == 3 ? k3 : d_ == 4 ? k4 : kd;
    const double a_f = form == OrderForm::Transpose ? 0.0 : 1.0;
    const double a_p = form == OrderForm::Causal ? 0.0 : form == OrderForm::Antisymmetric ? -1.0 : 1.0;
    const uint64_t n = n_;
    // In time order a row of C reaches only j > i (C^T: j < i): half the tests, and rows of
    // unequal length, visited i = 0, n-1, 1, n-2, ... so consecutive slots carry equal work.
    const bool half = time_sorted_ && (form == OrderForm::Causal || form == OrderForm::Transpose);
    const auto row_of = [n, half](uint64_t r) { return !half ? r : (r & 1) ? n - 1 - r / 2 : r / 2; };
    // Rounds of about 2^27 pair tests: Ctrl-C is checked between them.
    const uint64_t round = std::max<uint64_t>(256, (uint64_t{1} << 27) / std::max<uint64_t>(n, 1));
    for (uint64_t r0 = 0; r0 < n; r0 += round) {
        core::long_run_check_interrupt();
        const uint64_t r1 = std::min(n, r0 + round);
        ParallelFor(r0, r1, [&](size_t r) {
            const uint64_t i = row_of(r);
            double* yi = y + i * w;
            for (uint64_t q = 0; q < w; ++q) yi[q] = 0.0;
            uint64_t j0 = 0, j1 = n;
            if (half) {
                if (form == OrderForm::Causal) j0 = i + 1;
                else j1 = i;
            }
            if (j0 < j1) kern(c_.data(), n, d_, i, j0, j1, a_f, a_p, x, w, yi);
        });
    }
}

}  // namespace pycauset
