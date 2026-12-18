// The sprinkler's bulk causality kernel for the Minkowski diamond (Spacetime.hpp).
#include "pycauset/causet/Spacetime.hpp"

#include "../compute/cpu/CpuKernelsCommon.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace pycauset {

namespace {

// One row test, per pair exactly MinkowskiDiamond::causality(u, v): dt = t_v - t_u, dx2 summed
// over (x_v - x_u)^2, x_1 .. x_{d-1} in that order (-ffp-contract=off: no fused multiply-add),
// u < v iff dt > 0 and dt^2 > dx2. Point i is u against the points [j0, j1) (L = false) or v
// (L = true). A full word: 64 results as 0 / 1 bytes (loops the compiler vectorises), packed
// eight bytes at a time by one multiply (byte k lands in bit 56 + k of v * 0x0102040810204080).
// D is the dimension, or 0 for any (then `dim`); L the direction, both picked once per call.
static_assert(std::endian::native == std::endian::little, "minkowski_row packs little-endian bytes");

#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_FORCE_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define PYCAUSET_FORCE_INLINE __forceinline
#else
#define PYCAUSET_FORCE_INLINE inline
#endif

// The one body; inlined into each entry below, so each is compiled for its own target.
template <int D, bool L>
PYCAUSET_FORCE_INLINE void row_body(const double* __restrict coords, uint64_t n, uint64_t i, uint64_t jb, uint64_t je,
                                    uint64_t* __restrict row, int dim) {
    const int d = D ? D : dim;
    const uint64_t len = je - jb;
    const double ti = coords[i];
    for (uint64_t w = 0, k0 = 0; k0 < len; ++w, k0 += 64) {
        const uint64_t j0 = jb + k0;
        const uint64_t m = len - k0 < 64 ? len - k0 : 64;
        alignas(32) double dx2[64];
        alignas(8) uint8_t hit[64];
        if (m == 64) {
            const double* __restrict t = coords + j0;
            for (int b = 0; b < 64; ++b) dx2[b] = 0.0;
            for (int c = 1; c < d; ++c) {
                const double* __restrict x = coords + c * n + j0;
                const double xi = coords[c * n + i];
                for (int b = 0; b < 64; ++b) {
                    const double e = L ? xi - x[b] : x[b] - xi;
                    dx2[b] += e * e;
                }
            }
            for (int b = 0; b < 64; ++b) {
                const double dt = L ? ti - t[b] : t[b] - ti;
                hit[b] = static_cast<uint8_t>((dt > 0.0) & (dt * dt > dx2[b]));
            }
            uint64_t word = 0;
            for (int k = 0; k < 8; ++k) {
                uint64_t v;
                std::memcpy(&v, hit + 8 * k, 8);
                word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * k);
            }
            row[w] = word;
        } else {
            uint64_t word = 0;
            for (uint64_t b = 0; b < m; ++b) {
                double s = 0.0;
                for (int c = 1; c < d; ++c) {
                    const double e = L ? coords[c * n + i] - coords[c * n + j0 + b] : coords[c * n + j0 + b] - coords[c * n + i];
                    s += e * e;
                }
                const double dt = L ? ti - coords[j0 + b] : coords[j0 + b] - ti;
                word |= static_cast<uint64_t>((dt > 0.0) & (dt * dt > s)) << b;
            }
            row[w] = word;
        }
    }
}

template <int D, bool L>
void minkowski_row(const double* __restrict coords, uint64_t n, uint64_t i, uint64_t j0, uint64_t j1,
                   uint64_t* __restrict row, int dim) {
    row_body<D, L>(coords, n, i, j0, j1, row, dim);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
// The same loops compiled for AVX2 (four doubles a lane), chosen at run time.
template <int D, bool L>
__attribute__((target("avx2"))) void minkowski_row_avx2(const double* __restrict coords, uint64_t n, uint64_t i,
                                                        uint64_t j0, uint64_t j1, uint64_t* __restrict row, int dim) {
    row_body<D, L>(coords, n, i, j0, j1, row, dim);
}
#define PYCAUSET_HAVE_AVX2_ROW 1
#endif

using RowKernel = void (*)(const double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t*, int);

template <int D, bool L>
RowKernel pick() {
#ifdef PYCAUSET_HAVE_AVX2_ROW
    if (cpu_detail::cpu_has_avx2()) return minkowski_row_avx2<D, L>;
#endif
    return minkowski_row<D, L>;
}

struct RowKernels {
    RowKernel k2, k3, k4, kd;
    RowKernel of(int dim) const { return dim == 2 ? k2 : dim == 3 ? k3 : dim == 4 ? k4 : kd; }
};
template <bool L>
RowKernels pick_all() {
    return {pick<2, L>(), pick<3, L>(), pick<4, L>(), pick<0, L>()};
}

// One block of eight list points [k0, k0 + 8) against v, per pair exactly causality(list k, v):
// dt = t_v - t_k, dx2 summed over (x_v - x_k)^2 in coordinate order, dt > 0 and dt^2 > dx2.
// List points [p0, p1) against v, per pair exactly causality(list k, v): dt = t_v - t_k, dx2
// summed over (x_v - x_k)^2 in coordinate order, dt > 0 and dt^2 > dx2. Eight at a time (one
// vectorised block), stopping after the first block with a hit.
template <int D>
PYCAUSET_FORCE_INLINE bool any_body(const double* __restrict list, uint64_t stride, uint64_t p0, uint64_t p1,
                                    const double* __restrict v, int dim) {
    const int d = D ? D : dim;
    const double vt = v[0];
    for (uint64_t k0 = p0; k0 < p1; k0 += 8) {
        const uint64_t k1 = k0 + 8 < p1 ? k0 + 8 : p1;
        int hit = 0;
#pragma omp simd reduction(| : hit)
        for (uint64_t k = k0; k < k1; ++k) {
            double dx2 = 0.0;
            for (int c = 1; c < d; ++c) {
                const double e = v[c] - list[c * stride + k];
                dx2 += e * e;
            }
            const double dt = vt - list[k];
            hit |= (dt > 0.0) & (dt * dt > dx2);
        }
        if (hit) return true;
    }
    return false;
}

template <int D>
bool any_generic(const double* list, uint64_t stride, uint64_t p0, uint64_t p1, const double* v, int dim) {
    return any_body<D>(list, stride, p0, p1, v, dim);
}
#ifdef PYCAUSET_HAVE_AVX2_ROW
template <int D>
__attribute__((target("avx2"))) bool any_avx2(const double* list, uint64_t stride, uint64_t p0, uint64_t p1,
                                              const double* v, int dim) {
    return any_body<D>(list, stride, p0, p1, v, dim);
}
#endif

using AnyKernel = bool (*)(const double*, uint64_t, uint64_t, uint64_t, const double*, int);
template <int D>
AnyKernel pick_any() {
#ifdef PYCAUSET_HAVE_AVX2_ROW
    if (cpu_detail::cpu_has_avx2()) return any_avx2<D>;
#endif
    return any_generic<D>;
}

#undef PYCAUSET_FORCE_INLINE

}  // namespace

bool MinkowskiDiamond::any_precedes(const double* list, uint64_t stride, uint64_t p0, uint64_t p1,
                                    const double* v) const {
    static const AnyKernel k2 = pick_any<2>(), k3 = pick_any<3>(), k4 = pick_any<4>(), kd = pick_any<0>();
    const AnyKernel k = dim_ == 2 ? k2 : dim_ == 3 ? k3 : dim_ == 4 ? k4 : kd;
    return k(list, stride, p0, p1, v, dim_);
}

void MinkowskiDiamond::row_test(const double* coords, uint64_t n, uint64_t i, uint64_t j0, uint64_t j1, bool later,
                                uint64_t* bits) const {
    // The common dimensions get their own loops (the coordinate loop unrolled).
    static const RowKernels earlier_k = pick_all<false>(), later_k = pick_all<true>();
    if (j1 <= j0) return;
    (later ? later_k : earlier_k).of(dim_)(coords, n, i, j0, j1, bits, dim_);
}

// The chart's decisions are the pair test's (causality(): dt = fl(t_j - t_i), dx = fl(x_j - x_i),
// related iff dt > 0 and fl(dt * dt) > fl(dx * dx)). With u = 2^-53 and every |t|, |x| <= M:
// a_k = fl(t_k - x_k) is within 2uM of t_k - x_k, so a decision a_j > fl(a_i + delta) means
// Du = Dt - Dx > delta - 6uM - (rounding of hi) >= 56uM (likewise Dv = Dt + Dx), so
// Dt - |Dx| > 56uM. Then dt - |dx| > 56uM - u (|Dt| + |Dx|) >= 52uM > 2u |dx| (|dx| <= 2M(1+u)),
// which puts fl(dt^2) > fl(dx^2) (each square within a relative u): related. The "not related"
// decision is the mirror image (dt <= 0, or |dx| > dt (1 + 2u) and fl(dx^2) >= fl(dt^2)).
// Underflow: a decided pair has Dt > 56uM; when M is so small that squares of that could leave
// the normal range, delta is raised to 2^-450 (squares >= 2^-900: normal). Overflow: no chart
// past M = 2^400.
bool MinkowskiDiamond::dominance_chart(const double* coords, uint64_t n, double* a, double* b, double& delta) const {
    if (dim_ != 2) return false;
    const double* t = coords;
    const double* x = coords + n;
    double m = 0.0;
    for (uint64_t k = 0; k < n; ++k) {
        if (!std::isfinite(t[k]) || !std::isfinite(x[k])) return false;  // (no chart: the pair test decides)
        m = std::max({m, std::fabs(t[k]), std::fabs(x[k])});
        a[k] = t[k] - x[k];
        b[k] = t[k] + x[k];
    }
    // Squares of differences of up to 2M must stay finite (an overflow to inf would tie them).
    if (m > std::ldexp(1.0, 400)) return false;
    delta = std::max(64.0 * std::ldexp(m, -53), std::ldexp(1.0, -450));
    return true;
}

// The dominance cube: v[c] > u[c] for every c, 64 points a word (bytes ANDed over the
// coordinates, packed as in row_body). Comparisons only: exact, the same bits as causality().
void DominanceCube::row_test(const double* coords, uint64_t n, uint64_t i, uint64_t j0, uint64_t j1, bool later,
                             uint64_t* bits) const {
    if (j1 <= j0) return;
    const uint64_t len = j1 - j0;
    for (uint64_t w = 0, k0 = 0; k0 < len; ++w, k0 += 64) {
        const uint64_t jb = j0 + k0, m = std::min<uint64_t>(64, len - k0);
        alignas(8) uint8_t hit[64];
        for (uint64_t b = 0; b < 64; ++b) hit[b] = b < m ? 1 : 0;
        for (int c = 0; c < k_; ++c) {
            const double* __restrict x = coords + static_cast<uint64_t>(c) * n + jb;
            const double xi = coords[static_cast<uint64_t>(c) * n + i];
            if (later)
                for (uint64_t b = 0; b < m; ++b) hit[b] &= static_cast<uint8_t>(xi > x[b]);
            else
                for (uint64_t b = 0; b < m; ++b) hit[b] &= static_cast<uint8_t>(x[b] > xi);
        }
        uint64_t word = 0;
        for (int k = 0; k < 8; ++k) {
            uint64_t v;
            std::memcpy(&v, hit + 8 * k, 8);
            word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * k);
        }
        bits[w] = word;
    }
}

bool DominanceCube::dominance_chart(const double* coords, uint64_t n, double* a, double* b, double& delta) const {
    if (k_ != 2) return false;
    for (uint64_t k = 0; k < n; ++k) {
        if (!std::isfinite(coords[k]) || !std::isfinite(coords[n + k])) return false;
        a[k] = coords[k];
        b[k] = coords[n + k];
    }
    delta = 0.0;  // the chart's comparisons are the pair test's own
    return true;
}

namespace {

// 20-point Gauss-Legendre on [a, b].
template <class F>
double gauss_legendre_20(const F& f, double a, double b) {
    static const double xg[10] = {0.0765265211334973, 0.2277858511416451, 0.3737060887154195, 0.5108670019508271,
                                  0.6360536807265150, 0.7463319064601508, 0.8391169718222188, 0.9122344282513259,
                                  0.9639719272779138, 0.9931285991850949};
    static const double wg[10] = {0.1527533871307258, 0.1491729864726037, 0.1420961093183820, 0.1316886384491766,
                                  0.1181945319615184, 0.1019301198172404, 0.0832767415767048, 0.0626720483341091,
                                  0.0406014298003869, 0.0176140071391521};
    const double c = 0.5 * (a + b), h = 0.5 * (b - a);
    double s = 0.0;
    for (int k = 0; k < 10; ++k) s += wg[k] * (f(c - h * xg[k]) + f(c + h * xg[k]));
    return s * h;
}

// The integral of a smooth, positive f over [a, b] to a relative 1e-13: panels are split until a
// panel's estimate and its halves' agree to 1e-13 of the integral times the panel's share of the
// interval. The integral's size is taken from a first pass and the pass repeated while it was
// off by more than a factor 2 (a sharply peaked f: the interval's one-panel estimate is not its
// size). Throws when a panel will not converge.
template <class F>
double adaptive_gauss_legendre(const F& f, double a, double b) {
    struct Panel {
        double a, b, est;
        int depth;
    };
    const double whole = gauss_legendre_20(f, a, b);
    double scale = std::fabs(whole) > 0.0 ? std::fabs(whole) : 1.0;
    for (int pass = 0;; ++pass) {
        std::vector<Panel> stack{{a, b, whole, 0}};
        double total = 0.0;
        while (!stack.empty()) {
            const Panel p = stack.back();
            stack.pop_back();
            const double m = 0.5 * (p.a + p.b);
            const double left = gauss_legendre_20(f, p.a, m), right = gauss_legendre_20(f, m, p.b);
            const double tol = 1e-13 * scale * std::max((p.b - p.a) / (b - a), 1e-9);
            if (std::fabs(left + right - p.est) <= tol) {
                total += left + right;
                continue;
            }
            if (p.depth >= 60)
                throw std::runtime_error("ConformalDiamond: the volume integral does not converge (adaptive quadrature)");
            stack.push_back({p.a, m, left, p.depth + 1});
            stack.push_back({m, p.b, right, p.depth + 1});
        }
        if (!(total > 0.0) || (total <= 2.0 * scale && scale <= 2.0 * total) || pass == 3) return total;
        scale = total;
    }
}

}  // namespace

std::vector<double> MinkowskiDiamond::generate_point(std::mt19937_64& rng) const {
    std::vector<double> p(dim_);
    if (dim_ <= kRejectionMaxDim) {  // the bounding box, rejecting points outside
        for (;;) {
            p[0] = uniform01(rng);
            double r2 = 0.0;
            for (int i = 1; i < dim_; ++i) {
                p[i] = uniform01(rng) - 0.5;  // exact: [-1/2, 1/2)
                r2 += p[i] * p[i];
            }
            const double h = std::min(p[0], 1.0 - p[0]);
            if (r2 < h * h) return p;
        }
    }
    // Directly: the slice at time t is a (d-1)-ball of radius h = min(t, 1 - t), so h has density
    // proportional to h^(d-1) on (0, 1/2]: h = u^(1/d) / 2, on either side of t = 1/2. Then
    // the radius h v^(1/(d-1)) and a direction from d - 1 normal numbers (Box-Muller). A point
    // that rounding put on the boundary is drawn again (the inside test is strict).
    const int k = dim_ - 1;
    for (;;) {
        const double h = 0.5 * std::pow(uniform01(rng), 1.0 / dim_);
        p[0] = uniform01(rng) < 0.5 ? h : 1.0 - h;
        const double r = h * std::pow(uniform01(rng), 1.0 / k);
        double g2 = 0.0;
        for (int i = 0; i < k; i += 2) {
            const double rho = std::sqrt(-2.0 * std::log(1.0 - uniform01(rng)));  // 1 - u in (0, 1]
            const double phi = 2.0 * std::numbers::pi * uniform01(rng);
            p[1 + i] = rho * std::cos(phi);
            g2 += p[1 + i] * p[1 + i];
            if (i + 1 < k) {
                p[2 + i] = rho * std::sin(phi);
                g2 += p[2 + i] * p[2 + i];
            }
        }
        if (!(g2 > 0.0)) continue;
        const double scale = r / std::sqrt(g2);
        double r2 = 0.0;
        for (int i = 1; i < dim_; ++i) {
            p[i] *= scale;
            r2 += p[i] * p[i];
        }
        const double hh = std::min(p[0], 1.0 - p[0]);
        if (r2 < hh * hh) return p;
    }
}

ConformalDiamond::ConformalDiamond(int dimension, double q, double c, double eta0, double eta1)
    : MinkowskiDiamond(dimension), q_(q), c_(c), eta0_(eta0), eta1_(eta1) {
    if (!(eta1 > eta0) || !std::isfinite(eta0) || !std::isfinite(eta1))
        throw std::invalid_argument("ConformalDiamond: needs finite eta0 < eta1");
    if (eta0 <= 0.0 && eta1 >= 0.0) throw std::invalid_argument("ConformalDiamond: the region must not reach eta = 0");
    if (!(c > 0.0) || !std::isfinite(q)) throw std::invalid_argument("ConformalDiamond: needs c > 0 and a finite q");
    const int d = dimension;
    // Omega^d is monotonic in eta on a side of 0: its largest value is at an end.
    if (!std::isfinite(std::max(std::pow(omega(eta0), d), std::pow(omega(eta1), d))))
        throw std::invalid_argument("ConformalDiamond: the volume element overflows");
    // V = V_{d-1} * integral of Omega(eta)^d r(eta)^(d-1), r = min(eta - eta0, eta1 - eta): two
    // halves (the integrand is smooth on each), each by adaptive 20-point Gauss-Legendre: a panel
    // is accepted when its own estimate and its two halves' agree to a relative 1e-13 of the
    // running total, otherwise it is split. A fixed rule was silently wrong when Omega^d is
    // sharply peaked (de Sitter with eta1 near 0); a panel that has not converged after 48
    // halvings is an error, never a guess.
    const double mid = 0.5 * (eta0 + eta1);
    auto integrand = [&](double eta) {
        const double r = std::min(eta - eta0, eta1 - eta);
        return std::pow(omega(eta), d) * std::pow(r, d - 1);
    };
    const double total = adaptive_gauss_legendre(integrand, eta0, mid) + adaptive_gauss_legendre(integrand, mid, eta1);
    if (!std::isfinite(total) || !(total > 0.0))
        throw std::invalid_argument("ConformalDiamond: the volume is not a positive finite number");
    const double kd = d - 1;
    const double ball = std::pow(std::numbers::pi, kd / 2.0) / std::tgamma(kd / 2.0 + 1.0);
    volume_ = ball * total;

    // The sampler's slabs: edges geometric in |eta| from |eta0| to |eta1| (one side of 0), the
    // ends exact. On a slab Omega^d is monotonic (its bound is at an end) and r is largest at an
    // end or, on the slab holding mid, at mid: bound_ >= Omega^d r^(d-1) everywhere on it.
    edges_.resize(kSlabs + 1);
    bound_.resize(kSlabs);
    mass_.assign(kSlabs + 1, 0.0);
    const double sign = eta0 < 0.0 ? -1.0 : 1.0, a0 = std::fabs(eta0), a1 = std::fabs(eta1);
    for (int k = 0; k <= kSlabs; ++k) edges_[k] = sign * a0 * std::pow(a1 / a0, double(k) / kSlabs);
    edges_.front() = eta0;
    edges_.back() = eta1;
    auto r_at = [&](double eta) { return std::max(0.0, std::min(eta - eta0, eta1 - eta)); };
    for (int k = 0; k < kSlabs; ++k) {
        const double lo = edges_[k], hi = edges_[k + 1];
        const double w = std::max(std::pow(omega(lo), d), std::pow(omega(hi), d));
        const double r = (lo <= mid && mid <= hi) ? 0.5 * (eta1 - eta0) : std::max(r_at(lo), r_at(hi));
        bound_[k] = w * std::pow(r, d - 1);
        mass_[k + 1] = mass_[k] + bound_[k] * (hi - lo);
    }
}

// Uniform in the spacetime volume Omega^d d eta d^(d-1) x: eta from its density Omega(eta)^d
// r(eta)^(d-1) (a slab by its bound's mass, eta uniform on it, kept with probability density /
// bound: exact), then x uniform in the ball of radius r(eta). One rejection over the whole
// diamond (kept with probability Omega^d / its maximum) accepted about one point in 10^5 for de
// Sitter from eta = -10 to -0.1 in 4D: 100 points took 46 s. (std::pow is the C library's: a
// last-bit difference between libraries can move a point accepted within one ulp of the bound;
// the uniforms themselves are exact.)
std::vector<double> ConformalDiamond::generate_point(std::mt19937_64& rng) const {
    const int d = dimension();
    std::vector<double> p(d);
    double r = 0.0;
    for (;;) {
        const double m = uniform01(rng) * mass_.back();
        const int k = std::clamp(static_cast<int>(std::upper_bound(mass_.begin() + 1, mass_.end(), m) - (mass_.begin() + 1)),
                                 0, kSlabs - 1);
        p[0] = uniform(rng, edges_[k], edges_[k + 1]);
        r = std::min(p[0] - eta0_, eta1_ - p[0]);
        if (!(r > 0.0)) continue;
        if (uniform01(rng) * bound_[k] < std::pow(omega(p[0]), d) * std::pow(r, d - 1)) break;
    }
    for (;;) {
        double r2 = 0.0;
        for (int i = 1; i < d; ++i) {
            p[i] = uniform(rng, -r, r);
            r2 += p[i] * p[i];
        }
        if (r2 < r * r) return p;
    }
}

}  // namespace pycauset
