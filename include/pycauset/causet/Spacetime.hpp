#pragma once
// Spacetimes the native sprinkler can sample (R1: the Minkowski causal diamond in any
// dimension; the rest of the spacetime library is parked in experimental/physics).

#include <algorithm>
#include "pycauset/core/BitWords.hpp"
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace pycauset {

// PyCauset's uniform numbers (the sampler, version in python/pycauset/spacetime.py
// _SAMPLER_VERSION): the top 53 bits of one mt19937_64 draw times 2^-53, in [0, 1). The
// engine and the standard fix every bit of it, so a seed gives the same points with every
// standard library (std::uniform_real_distribution's mapping is the library's own).
inline double uniform01(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * 0x1.0p-53; }
// a + (b - a) u: [a, b] (b only by rounding, which every region's strict inside test rejects).
inline double uniform(std::mt19937_64& rng, double a, double b) { return a + (b - a) * uniform01(rng); }

class CausalSpacetime {
public:
    virtual ~CausalSpacetime() = default;
    virtual int dimension() const = 0;
    // One point, uniformly distributed in the region. Coordinate 0 is time.
    virtual std::vector<double> generate_point(std::mt19937_64& rng) const = 0;
    // True when u is in the causal past of v (u < v).
    virtual bool causality(const std::vector<double>& u, const std::vector<double>& v) const = 0;
    virtual double volume() const = 0;

    // The row test (documentation/internals/Order Layer.md, "Spaces"): point i against points
    // [j0, j1) of n, as the earlier point (later = false: bit k is causality(point i, point j0 + k))
    // or as the later one (later = true: causality(point j0 + k, point i)). `coords` is
    // coordinate-major: coords[c * n + k] is coordinate c of point k. Writes ceil((j1 - j0) / 64)
    // words, the bits past j1 - j0 zero. Overrides must give exactly causality()'s answer, bit for
    // bit (the conformance suite: tests/engine/test_order_points.py).
    virtual void row_test(const double* coords, uint64_t n, uint64_t i, uint64_t j0, uint64_t j1, bool later,
                          uint64_t* bits) const {
        const int d = dimension();
        std::vector<double> p(d), q(d);
        for (int c = 0; c < d; ++c) p[c] = coords[c * n + i];
        const uint64_t len = j1 - j0;
        for (uint64_t w = 0; w < words_of(len); ++w) bits[w] = 0;
        for (uint64_t k = 0; k < len; ++k) {
            for (int c = 0; c < d; ++c) q[c] = coords[c * n + j0 + k];
            if (later ? causality(q, p) : causality(p, q)) set_bit(bits, k);
        }
    }

    // Whether some point of a list precedes point v: causality(list point k, v) for k in [p0, p1),
    // the list coordinate-major with stride `stride` (list[c * stride + k]), v as dimension()
    // coordinates. The reduction's walk over points asks it with short ranges (EmbeddedPoints'
    // probe), so overrides test a few points at a time and stop at the first hit. Overrides give
    // exactly causality()'s answer (the conformance suite).
    virtual bool any_precedes(const double* list, uint64_t stride, uint64_t p0, uint64_t p1, const double* v) const {
        const int d = dimension();
        std::vector<double> p(d), q(v, v + d);
        for (uint64_t k = p0; k < p1; ++k) {
            for (int c = 0; c < d; ++c) p[c] = list[c * stride + k];
            if (causality(p, q)) return true;
        }
        return false;
    }

    // An optional dominance chart (order/Relation.hpp, DominanceChart): a[k], b[k] for each of the
    // n points and the margin delta that makes the chart's decisions the pair test's, exactly
    // (the conformance suite checks them). False: none (the default).
    virtual bool dominance_chart(const double* coords, uint64_t n, double* a, double* b, double& delta) const {
        (void)coords, (void)n, (void)a, (void)b, (void)delta;
        return false;
    }
};

// The causal diamond I+(p) ∩ I-(q) in d-dimensional Minkowski space, p = (0, 0), q = (1, 0),
// in coordinates (t, x_1, ..., x_{d-1}), c = 1: the points with |x| < min(t, 1 - t).
// Sampling, exactly uniform either way: for d <= kRejectionMaxDim uniform in the bounding box
// t in [0, 1], x_i in [-1/2, 1/2], rejecting points outside the diamond (acceptance
// 2 V_{d-1} / (d 2^d): 1/2 in d = 2, ~0.13 in d = 4, 0.027 in d = 6; comparisons and products
// only, so the same bits on every platform); above, directly (Spacetime.cpp: the half-height
// h = min(t, 1 - t) from its density h^(d-1), then a point of the ball of radius h; O(d) a point
// in any dimension, where the box's acceptance was 4e-9 at d = 20, but through pow, log and
// cos, so the points can differ in the last bit between C libraries). Causality: u < v iff (t_v - t_u)^2 > |x_v - x_u|^2 and t_v > t_u.
class MinkowskiDiamond : public CausalSpacetime {
public:
    explicit MinkowskiDiamond(int dimension) : dim_(dimension) {
        if (dimension < 2) throw std::invalid_argument("MinkowskiDiamond: dimension must be >= 2");
    }
    int dimension() const override { return dim_; }

    static constexpr int kRejectionMaxDim = 6;

    // Volume of the diamond: 2 * V_{d-1} * (1/2)^d / d, V_k = pi^(k/2) / Gamma(k/2 + 1) the unit
    // k-ball (1/2 in d = 2); exp(log_volume()) where that formula leaves the double range
    // (Gamma overflows from d ~ 345; the true volume underflows from d ~ 400: then 0).
    double volume() const override {
        const double k = dim_ - 1;
        const double ball = std::pow(std::numbers::pi, k / 2.0) / std::tgamma(k / 2.0 + 1.0);
        const double v = 2.0 * ball * std::pow(0.5, dim_) / dim_;
        return std::isnormal(v) ? v : std::exp(log_volume());
    }
    // log of the volume, finite in every dimension: log 2 + (k/2) log pi - lgamma(k/2 + 1)
    // - d log 2 - log d.
    double log_volume() const {
        const double k = dim_ - 1;
        return std::log(2.0) + k / 2.0 * std::log(std::numbers::pi) - std::lgamma(k / 2.0 + 1.0) -
               dim_ * std::log(2.0) - std::log(static_cast<double>(dim_));
    }

    std::vector<double> generate_point(std::mt19937_64& rng) const override;

    bool causality(const std::vector<double>& u, const std::vector<double>& v) const override {
        const double dt = v[0] - u[0];
        if (dt <= 0.0) return false;
        double dx2 = 0.0;
        for (int i = 1; i < dim_; ++i) {
            const double d = v[i] - u[i];
            dx2 += d * d;
        }
        return dt * dt > dx2;
    }

    // causality() 64 pairs at a time, the same arithmetic in the same order per pair (so the
    // same bits). Spacetime.cpp: vectorised, AVX2 where the CPU has it.
    void row_test(const double* coords, uint64_t n, uint64_t i, uint64_t j0, uint64_t j1, bool later,
                  uint64_t* bits) const override;

    // causality() eight list points at a time (Spacetime.cpp), stopping at the first block with a hit.
    bool any_precedes(const double* list, uint64_t stride, uint64_t p0, uint64_t p1, const double* v) const override;

    // d = 2: the null coordinates a = t - x, b = t + x (rounded), delta = 64 u M with u = 2^-53 and
    // M the largest |t| or |x| (Spacetime.cpp: the error bound). Other dimensions: none.
    bool dominance_chart(const double* coords, uint64_t n, double* a, double* b, double& delta) const override;

private:
    int dim_;
};

// A conformally flat spacetime ds^2 = Omega(eta)^2 (-d eta^2 + dx^2) on the causal diamond of
// its conformal chart between (eta0, 0) and (eta1, 0) (the points with |x| < min(eta - eta0,
// eta1 - eta)), with Omega(eta) = c |eta|^q (eta never 0 in the region). The causal order is
// Minkowski's in (eta, x) (null curves are conformally invariant), so the pair test, the row test
// and the 2D dominance chart are MinkowskiDiamond's on the stored conformal coordinates; only the
// volume element Omega^d and so the sampling differ. de Sitter's flat (Poincare) patch: q = -1,
// c = ell, eta < 0. Flat FLRW with a(t) = t^p (0 <= p < 1): eta = t^(1-p) / (1-p) > 0,
// q = p / (1 - p), c = (1 - p)^q.
class ConformalDiamond : public MinkowskiDiamond {
public:
    ConformalDiamond(int dimension, double q, double c, double eta0, double eta1);
    double volume() const override { return volume_; }
    std::vector<double> generate_point(std::mt19937_64& rng) const override;
    // (MinkowskiDiamond's causality, row test and chart: on the stored (eta, x).)
    double omega(double eta) const { return c_ * std::pow(std::fabs(eta), q_); }

private:
    double q_, c_, eta0_, eta1_, volume_;
    // Sampling eta: kSlabs slabs (edges_, geometric in |eta|, so equally fine near eta = 0 where
    // Omega^d changes fastest), each with a bound of the eta density Omega^d r^(d-1) on it
    // (bound_) and the cumulative masses of those bounds (mass_, kSlabs + 1 entries).
    static constexpr int kSlabs = 1024;
    std::vector<double> edges_, bound_, mass_;
};

// The dominance order on the unit cube [0, 1)^k (k >= 1): u precedes v when every coordinate of
// v is larger. A sprinkle of n points is a random k-order (the intersection of k random linear
// orders); k = 2 the random 2-orders, k = 1 a chain. Volume 1, sampling uniform in the cube.
// Comparisons only, so every test is exact: the row test and the chart (k = 2: a, b the two
// coordinates, delta = 0; equal coordinates go to the pair test) agree with causality() trivially.
class DominanceCube : public CausalSpacetime {
public:
    explicit DominanceCube(int k) : k_(k) {
        if (k < 1) throw std::invalid_argument("DominanceCube: k must be >= 1");
    }
    int dimension() const override { return k_; }
    double volume() const override { return 1.0; }
    std::vector<double> generate_point(std::mt19937_64& rng) const override {
        std::vector<double> p(k_);
        for (int c = 0; c < k_; ++c) p[c] = uniform01(rng);
        return p;
    }
    bool causality(const std::vector<double>& u, const std::vector<double>& v) const override {
        for (int c = 0; c < k_; ++c)
            if (!(v[c] > u[c])) return false;
        return true;
    }
    void row_test(const double* coords, uint64_t n, uint64_t i, uint64_t j0, uint64_t j1, bool later,
                  uint64_t* bits) const override;
    bool dominance_chart(const double* coords, uint64_t n, double* a, double* b, double& delta) const override;

private:
    int k_;
};

}  // namespace pycauset
