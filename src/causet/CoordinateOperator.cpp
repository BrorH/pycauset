// LightConeOrder2D: the 2D causal matrix as dominance sums over the points (CoordinateOperator.hpp).
#include "pycauset/causet/CoordinateOperator.hpp"

#include "pycauset/core/LongRun.hpp"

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

void LightConeOrder2D::multiply(Form form, const double* x, uint64_t w, double* y) const {
    std::fill(y, y + n_ * w, 0.0);
    if (form != Form::Transpose) sweep(true, 1.0, x, w, y);
    if (form != Form::Causal) sweep(false, form == Form::Antisymmetric ? -1.0 : 1.0, x, w, y);
}

void LightConeOrder2D::row(Form form, uint64_t i, double* out) const {
    for (uint64_t j = 0; j < n_; ++j) {
        const double fut = precedes(i, j) ? 1.0 : 0.0, past = precedes(j, i) ? 1.0 : 0.0;
        out[j] = form == Form::Causal ? fut : form == Form::Transpose ? past : form == Form::Antisymmetric ? fut - past : fut + past;
    }
}

}  // namespace pycauset
