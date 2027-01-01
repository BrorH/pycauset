// CPU kernels of the matrix functions (math/MatrixFunctions.cpp): e^A by Pade approximation with
// scaling and squaring, and the principal square root and logarithm through a Schur form. The
// algorithms are scipy.linalg's (expm: Al-Mohy & Higham 2009 as scipy's C code runs it; sqrtm:
// the recursive blocked Schur method of Deadman, Higham & Ralha 2013 with Higham's real 2 x 2
// blocks; logm: the inverse scaling and squaring of Al-Mohy & Higham 2012), on the engine's
// BLAS / LAPACK: products in panels (Ctrl-C between them), single LAPACK calls through
// cpu::blocking. One template per kernel over the four BLAS types.
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/compute/cpu/WorkEstimate.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"  // dense_rows
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ScalarOps.hpp"  // is_plain
#include "pycauset/matrix/DenseMatrix.hpp"

#include "CpuKernelsCommon.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pycauset::cpu {

namespace {

using cpu_detail::gemm_panels;

template <typename T>
inline constexpr bool kComplex = rules::Rules<T>::is_complex;

// f(i) for each row i of n, rows of n elements each, in parallel blocks.
template <typename F>
void each_row(int64_t n, F&& f) {
    ParallelBlocks(static_cast<size_t>(n), static_cast<size_t>(n), [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) f(static_cast<int64_t>(i));
    });
}

// The panels of a product of `flops`: from 2 x 10^10 flops (a tenth of a second here), as
// gemm_panels, 256 columns wide or more.
int64_t panel_count(double flops, int64_t n) {
    if (flops <= 2e10 || n < 512) return 1;
    return std::clamp<int64_t>(static_cast<int64_t>(flops / 2e10), 2, std::min<int64_t>(64, n / 256));
}

// Z = X Y for n x n row-major X, Y. `upper`: both upper triangular, and so is Z: Y copied into
// Z, then ?trmm from the left (a third of the flops), in panels of Z's columns.
template <typename T>
void product(const T* x, const T* y, T* z, int64_t n, bool upper) {
    if (!upper) {
        gemm_panels<T>(CblasNoTrans, CblasNoTrans, n, n, n, x, n, y, n, z, n);
        return;
    }
    each_row(n, [&](int64_t i) { std::copy(y + i * n, y + (i + 1) * n, z + i * n); });
    const int64_t panels = panel_count(double(n) * n * n / 3.0 * (kComplex<T> ? 4.0 : 1.0), n);
    const int64_t step = (n + panels - 1) / panels;
    for (int64_t c0 = 0; c0 < n; c0 += step) {
        if (c0 > 0) core::check_interrupt();
        blas::trmm(CblasRowMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, std::min(step, n - c0), T(1), x,
                   n, z + c0, n);
    }
}

// The 1-norm (largest column sum of |a_ij|) of an n x n row-major matrix.
template <typename T>
typename rules::Rules<T>::Real norm1(const T* a, int64_t n) {
    using R = typename rules::Rules<T>::Real;
    constexpr int64_t kCols = 256;
    const int64_t blocks = (n + kCols - 1) / kCols;
    std::vector<R> best(static_cast<size_t>(blocks), R(0));
    ParallelFor(0, static_cast<size_t>(blocks), [&](size_t b) {
        const int64_t j0 = static_cast<int64_t>(b) * kCols, j1 = std::min(n, j0 + kCols);
        std::vector<R> sums(static_cast<size_t>(j1 - j0), R(0));
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = j0; j < j1; ++j) sums[j - j0] += std::abs(a[i * n + j]);
        R m = 0;
        for (R s : sums) m = std::max(m, s);  // (nan, as scipy's loop, is passed over)
        best[b] = m;
    });
    R m = 0;
    for (R s : best) m = std::max(m, s);
    return m;
}

// An estimate of ||A^p||_1 (LAPACK's ?lacn2 on p products with A or A^H): scipy's d1normest.
template <typename T>
typename rules::Rules<T>::Real norm1_estimate(const T* a, int64_t n, int p) {
    using R = typename rules::Rules<T>::Real;
    std::vector<T> v(n), x(n), y(n);
    std::vector<lapack_int> isgn(n);
    R est = 0;
    lapack_int kase = 0, isave[3] = {0, 0, 0};
    blas::lacn2(n, v.data(), x.data(), isgn.data(), &est, &kase, isave);
    while (kase != 0) {
        const CBLAS_TRANSPOSE op = kase == 1 ? CblasNoTrans : CblasConjTrans;
        for (int k = 0; k < p; ++k) {
            blas::gemv(CblasRowMajor, op, n, n, T(1), a, n, x.data(), 1, T(0), y.data(), 1);
            std::swap(x, y);
        }
        blas::lacn2(n, v.data(), x.data(), isgn.data(), &est, &kase, isave);
    }
    return est;
}

// --- e^A ------------------------------------------------------------------------------------

// The powers of A the Pade approximants use (n x n row-major), A2 = A^2, A4, A6.
template <typename T>
struct Powers {
    int64_t n;
    core::PoolScratch<T> a, a2, a4, a6;
};

// Al-Mohy & Higham's choice of the Pade degree m and the squarings s, as scipy's
// pick_pade_structure: the 1-norms of A^4 and A^6 (exact), of A^8 and A^10 (exact below
// n = 400, estimated from there), and the ell bounds from the powers of |A| applied to a vector of
// ones. On return the powers are scaled by 2^-s (2^-2s, ...).
template <typename T>
void pick_pade(Powers<T>& p, bool upper, int& m, int& s) {
    using R = typename rules::Rules<T>::Real;
    const int64_t n = p.n;
    const double theta[5] = {1.495585217958292e-002, 2.539398330063230e-001, 9.504178996162932e-001,
                             2.097847961257068e+000, 4.250000000000000e+000};
    // The bounds of the truncation error over the unit roundoff u of R (scipy's coeff, its float
    // values 2^29 times the double ones).
    const double coeff_d[5] = {1.1191048088221578e-11, 1.1167770708198077e-06, 4.9826124310493469e-01,
                               6.5662862500000000e+05, 1.2573361865339437e+19};
    const double u_ratio = std::ldexp(1.0, -53) / (std::numeric_limits<R>::epsilon() / R(2));
    R coeff[5];
    for (int i = 0; i < 5; ++i) coeff[i] = static_cast<R>(coeff_d[i] * u_ratio);
    const R max_r = std::numeric_limits<R>::max();

    const core::PoolScratch<R> absA(static_cast<size_t>(n * n));
    each_row(n, [&](int64_t i) {
        for (int64_t j = 0; j < n; ++j) absA[i * n + j] = std::abs(p.a[i * n + j]);
    });
    // x <- |A|^T x, alternating between two vectors: after k spins y holds (|A|^T)^k 1.
    std::vector<R> x(n, R(1)), y(n);
    auto spin = [&](int times) {
        for (int k = 0; k < times; ++k) {
            blas::gemv(CblasRowMajor, CblasTrans, n, n, R(1), absA.data(), n, y.data(), 1, R(0), x.data(), 1);
            blas::gemv(CblasRowMajor, CblasTrans, n, n, R(1), absA.data(), n, x.data(), 1, R(0), y.data(), 1);
        }
    };
    auto largest = [&] {
        R t = 0;
        for (R v : y) if (v > t) t = v;
        return t;
    };
    blas::gemv(CblasRowMajor, CblasTrans, n, n, R(1), absA.data(), n, x.data(), 1, R(0), y.data(), 1);
    R normA = largest();

    for (auto* power : {&p.a2, &p.a4, &p.a6}) *power = core::PoolScratch<T>(static_cast<size_t>(n * n));
    product(p.a.data(), p.a.data(), p.a2.data(), n, upper);
    product(p.a2.data(), p.a2.data(), p.a4.data(), n, upper);
    product(p.a4.data(), p.a2.data(), p.a6.data(), n, upper);
    core::check_interrupt();
    const R d4 = std::pow(norm1(p.a4.data(), n), R(0.25));
    const R d6 = std::pow(norm1(p.a6.data(), n), R(1) / R(6));
    const R eta1 = std::max(d4, d6);

    // ell(m) of Al-Mohy and Higham is zero exactly when the ratio is at most 1; an overflowed |A|
    // spin (inf or nan) moves on to the next order.
    spin(3);  // |A|^7
    m = 0;
    s = 0;
    if (eta1 < theta[0] && largest() / normA / coeff[0] <= R(1)) { m = 3; return; }
    spin(2);  // |A|^11
    if (eta1 < theta[1] && largest() / normA / coeff[1] <= R(1)) { m = 5; return; }

    core::PoolScratch<T> scratch;
    R d8;
    if (n < 400) {
        scratch = core::PoolScratch<T>(static_cast<size_t>(n * n));
        product(p.a4.data(), p.a4.data(), scratch.data(), n, upper);
        d8 = std::pow(norm1(scratch.data(), n), R(0.125));
    } else {
        d8 = std::pow(norm1_estimate(p.a.data(), n, 8), R(0.125));
    }
    const R eta2 = std::max(d6, d8);
    spin(2);  // |A|^15
    if (eta2 < theta[2] && largest() / normA / coeff[2] <= R(1)) { m = 7; return; }
    spin(2);  // |A|^19
    if (eta2 < theta[3] && largest() / normA / coeff[3] <= R(1)) { m = 9; return; }

    R d10;
    if (n < 400) {
        product(p.a6.data(), p.a4.data(), scratch.data(), n, upper);
        d10 = std::pow(norm1(scratch.data(), n), R(0.1));
    } else {
        d10 = std::pow(norm1_estimate(p.a.data(), n, 10), R(0.1));
    }
    const R eta4 = std::min(eta2, std::max(d8, d10));
    // normA, the 1-norm of A, bounds every eta, so s_norm squarings always suffice.
    int s_norm = 0;
    if (normA <= theta[4]) s_norm = 0;
    else if (normA <= max_r) s_norm = static_cast<int>(std::ceil(std::log2(normA / R(theta[4]))));
    else if (std::all_of(absA.begin(), absA.end(), [&](R v) { return v <= max_r; }))
        // the column sums overflowed (an inf entry needs no scaling)
        s_norm = std::numeric_limits<R>::max_exponent + static_cast<int>(std::ceil(std::log2(double(n))));
    // eta4 is inf or nan when a power of A overflowed or A is not finite
    bool fallback = !(eta4 <= max_r);
    s = (fallback || eta4 <= theta[4]) ? 0 : static_cast<int>(std::ceil(std::log2(eta4 / R(theta[4]))));
    if (s != 0) {
        const R f = std::ldexp(R(1), -s);
        for (R& v : absA) v *= f;
        const R f19 = std::ldexp(R(1), -19 * s);  // y has spun 19 times
        for (R& v : y) v *= f19;
        normA *= f;
    }
    spin(4);  // |A|^27
    const R ell = std::ceil(std::log2(largest() / normA / coeff[4]) / R(26));
    if (fallback || !(ell <= max_r)) {
        // eta4 or ell is inf or nan: scale by the 1-norm instead
        fallback = true;
        s = std::max(s_norm, 0);
    } else if (ell > 0) {
        s += static_cast<int>(ell);
    }
    m = 13;
    if (s != 0) {
        const R s0 = std::ldexp(R(1), -s), s1 = std::ldexp(R(1), -2 * s), s2 = std::ldexp(R(1), -4 * s),
                s3 = std::ldexp(R(1), -6 * s);
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                p.a[j] *= s0;
                p.a2[j] *= s1;
                p.a4[j] *= s2;
                p.a6[j] *= s3;
            }
        });
    }
    if (fallback) {  // the stored powers may have overflowed: formed again from the scaled A
        product(p.a.data(), p.a.data(), p.a2.data(), n, upper);
        product(p.a2.data(), p.a2.data(), p.a4.data(), n, upper);
        product(p.a4.data(), p.a2.data(), p.a6.data(), n, upper);
    }
}

// (e^{d2} - e^{d1}) / (d2 - d1) without cancellation, anchored at the endpoint with the larger
// real part (scipy's exp_sinch; Al-Mohy & Higham 2009, Fragment 2.1).
std::complex<double> exp_sinch(std::complex<double> d1, std::complex<double> d2) {
    const bool second_larger = d2.real() >= d1.real();
    const std::complex<double> w = second_larger ? d1 - d2 : d2 - d1;
    if (std::abs(w) == 0.0) return std::exp(d1);
    const double hs = std::sin(0.5 * w.imag());
    const std::complex<double> expm1_w(std::expm1(w.real()) * std::cos(w.imag()) - 2.0 * hs * hs,
                                       std::exp(w.real()) * std::sin(w.imag()));
    return std::exp(second_larger ? d2 : d1) * expm1_w / w;
}

template <typename T>
void expm_typed(const MatrixBase& in, MatrixBase& out, bool upper, core::Plan& plan, const ExpmCost& stores) {
    using R = typename rules::Rules<T>::Real;
    const auto& A = cls::expect<DenseMatrix<T>>(in);
    const int64_t n = static_cast<int64_t>(in.rows());
    // (row(i): row i's n values)
    const auto write = [&](auto&& row) {
        io::write_each_row<T>(out, static_cast<uint64_t>(n), [&](uint64_t i, T* o) {
            std::copy(row(i) + (upper ? i : 0), row(i) + n, o);
        });
    };
    debug_trace::set_last(upper ? "cpu.expm.pade_triangular" : "cpu.expm.pade");
    if (n == 0) return;
    if (n == 1) {  // scipy's expm of a 1 x 1 matrix: exp of its value (inf, 0 for -inf; Pade gave nan)
        debug_trace::set_last("cpu.expm.scalar");
        const T e = std::exp(A.data(PYCAUSET_READ)[0]);
        return write([&](uint64_t) { return &e; });
    }
    Powers<T> p;
    p.n = n;
    p.a = core::PoolScratch<T>(static_cast<size_t>(n * n));
    io::dense_rows<T>(in, [&](uint64_t r0, uint64_t r1, const T* a) { std::copy(a, a + (r1 - r0) * n, p.a.data() + r0 * n); });
    // The original diagonal and superdiagonal (Fragment 2.1 for a triangle).
    std::vector<std::complex<double>> diag(n), super(n > 0 ? n - 1 : 0);
    for (int64_t i = 0; i < n; ++i) diag[i] = rules::Rules<T>::to_complex(p.a[i * n + i]);
    for (int64_t i = 0; i + 1 < n; ++i) super[i] = rules::Rules<T>::to_complex(p.a[i * n + i + 1]);

    int m = 0, s = 0;
    pick_pade(p, upper, m, s);
    core::check_interrupt();

    const auto um = plan.make(stores.u), vm = plan.make(stores.v);
    T* u = cls::expect<DenseMatrix<T>>(*um).data(PYCAUSET_RAW);
    T* v = cls::expect<DenseMatrix<T>>(*vm).data(PYCAUSET_RAW);
    const T* a = p.a.data();
    const T* a2 = p.a2.data();
    const T* a4 = p.a4.data();
    const T* a6 = p.a6.data();
    // U = A (sum of the odd coefficients' terms), V = sum of the even ones (scipy's pade_UV_calc).
    const core::PoolScratch<T> w(static_cast<size_t>(n * n));
    if (m == 3) {
        const double b[] = {120.0, 60.0, 12.0};
        product(a2, a, u, n, upper);
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                u[j] += R(b[1]) * a[j];
                v[j] = R(b[2]) * a2[j];
            }
            v[i * n + i] += R(b[0]);
        });
    } else if (m == 5) {
        const double b[] = {30240.0, 15120.0, 3360.0, 420.0, 30.0};
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                w[j] = a4[j] + R(b[3]) * a2[j];
                v[j] = R(b[4]) * a4[j] + R(b[2]) * a2[j];
            }
            w[i * n + i] += R(b[1]);
            v[i * n + i] += R(b[0]);
        });
        product(w.data(), a, u, n, upper);
    } else if (m == 7) {
        const double b[] = {17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0};
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                w[j] = a6[j] + R(b[5]) * a4[j] + R(b[3]) * a2[j];
                v[j] = R(b[6]) * a6[j] + R(b[4]) * a4[j] + R(b[2]) * a2[j];
            }
            w[i * n + i] += R(b[1]);
            v[i * n + i] += R(b[0]);
        });
        product(w.data(), a, u, n, upper);
    } else if (m == 9) {
        const double b[] = {17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0,
                            2162160.0,     110880.0,     3960.0,       90.0};
        const core::PoolScratch<T> a8(static_cast<size_t>(n * n));
        product(a4, a4, a8.data(), n, upper);
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                w[j] = a8[j] + R(b[7]) * a6[j] + R(b[5]) * a4[j] + R(b[3]) * a2[j];
                v[j] = R(b[8]) * a8[j] + R(b[6]) * a6[j] + R(b[4]) * a4[j] + R(b[2]) * a2[j];
            }
            w[i * n + i] += R(b[1]);
            v[i * n + i] += R(b[0]);
        });
        product(w.data(), a, u, n, upper);
    } else {
        const double b[] = {64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
                            129060195264000.0,   10559470521600.0,    670442572800.0,     33522128640.0,
                            1323241920.0,        40840800.0,          960960.0,           16380.0,
                            182.0};
        // U = A (A6 (A6 + b11 A4 + b9 A2) + b7 A6 + b5 A4 + b3 A2 + b1 I)
        // V = A6 (b12 A6 + b10 A4 + b8 A2) + b6 A6 + b4 A4 + b2 A2 + b0 I
        const core::PoolScratch<T> q(static_cast<size_t>(n * n));
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                const T t1 = a2[j], t2 = a4[j], t3 = a6[j];
                w[j] = R(b[7]) * t3 + R(b[5]) * t2 + R(b[3]) * t1;     // N
                q[j] = R(b[12]) * t3 + R(b[10]) * t2 + R(b[8]) * t1;   // Q
                v[j] = R(b[6]) * t3 + R(b[4]) * t2 + R(b[2]) * t1;     // V0
                u[j] = t3 + R(b[11]) * t2 + R(b[9]) * t1;              // M
            }
            w[i * n + i] += R(b[1]);
            v[i * n + i] += R(b[0]);
        });
        // (A2 and A4 are free now.)
        T* qa6 = p.a2.data();
        T* ma6 = p.a4.data();
        product(q.data(), a6, qa6, n, upper);
        core::check_interrupt();
        product(u, a6, ma6, n, upper);
        each_row(n, [&](int64_t i) {
            for (int64_t j = i * n; j < (i + 1) * n; ++j) {
                v[j] += qa6[j];
                ma6[j] += w[j];
            }
        });
        core::check_interrupt();
        product(ma6, a, u, n, upper);
    }
    core::check_interrupt();
    // r = (V - U)^-1 (V + U) = I + 2 (V - U)^-1 U.
    each_row(n, [&](int64_t i) {
        for (int64_t j = i * n; j < (i + 1) * n; ++j) v[j] -= u[j];
    });
    const auto xm = plan.make(stores.x);
    if (upper) solve_triangular(*vm, *um, *xm, true);
    else solve(*vm, *um, *xm, *plan.make(stores.f), *plan.make_vector(stores.piv));
    T* x = cls::expect<DenseMatrix<T>>(*xm).data(PYCAUSET_RAW);
    each_row(n, [&](int64_t i) {
        for (int64_t j = i * n; j < (i + 1) * n; ++j) x[j] = R(2) * x[j];
        x[i * n + i] += R(1);
    });
    // Squaring: r^(2^s). For a triangle, after each squaring the diagonal and the superdiagonal
    // are those of e^(2^-k A), computed directly (Fragment 2.1).
    T* cur = x;
    T* next = u;  // (U is free)
    for (int k = s - 1; k >= 0; --k) {
        core::check_interrupt();
        product(cur, cur, next, n, upper);
        std::swap(cur, next);
        if (!upper) continue;
        const double scale = std::ldexp(1.0, -k);
        for (int64_t i = 0; i < n; ++i) cur[i * n + i] = rules::Rules<T>::from_complex(std::exp(diag[i] * scale));
        for (int64_t i = 0; i + 1 < n; ++i)
            cur[i * n + i + 1] =
                rules::Rules<T>::from_complex(exp_sinch(diag[i] * scale, diag[i + 1] * scale) * super[i] * scale);
    }
    write([&](uint64_t i) { return cur + i * n; });
}

// --- Square roots and logarithms of (quasi-)triangular Schur factors -------------------------
// The factors are column-major (LAPACK's order): t[j * ld + i] is T(i, j).

// The square root of a 2 x 2 block of a real quasi-triangular matrix holding a pair of complex
// conjugate eigenvalues (a = d, b c < 0): Higham 1987, as scipy's sqrtm. A complex Schur form
// has no such block.
template <typename R>
void sqrt_pair_block(R* t, int64_t ld) {
    const R c = t[1], b = t[ld];
    const R theta = t[0];  // a == d
    const R mu = std::sqrt(-b * c);
    if (theta == R(0) && mu == R(0)) return;
    const R alpha = theta > R(0) ? std::sqrt((theta + std::hypot(theta, mu)) / R(2))
                                 : mu / std::sqrt(R(2) * (-theta + std::hypot(theta, mu)));
    t[0] = alpha;
    t[1] = t[1] / (R(2) * alpha);
    t[ld] = t[ld] / (R(2) * alpha);
    t[ld + 1] = alpha;
}
template <typename R>
void sqrt_pair_block(std::complex<R>*, int64_t) {
    throw std::logic_error("sqrtm: a 2 x 2 block in a complex Schur form");
}

// T (n x n, leading dimension ld) replaced by its principal square root, by recursion on halves
// that do not split a 2 x 2 block; the off-diagonal block solves the Sylvester equation
// T11 X + X T22 = T12 (?trsyl3). Returns true when a Sylvester solve was perturbed or found a
// zero pair (scipy's "ill-conditioned").
template <typename T>
bool sqrt_schur(T* t, int64_t ld, int64_t n) {
    using R = typename rules::Rules<T>::Real;
    const T inf = T(std::numeric_limits<R>::infinity());
    if (n == 1) {
        t[0] = std::sqrt(t[0]);
        return false;
    }
    if (n == 2) {
        if (t[1] != T(0)) {
            sqrt_pair_block(t, ld);
            return false;
        }
        const T a = t[0], d = t[ld + 1];
        if (a == T(0) && d == T(0)) {
            if (t[ld] != T(0)) t[ld] = inf;
            return false;
        }
        t[0] = std::sqrt(a);
        t[ld + 1] = std::sqrt(d);
        t[ld] = t[ld] / (t[0] + t[ld + 1]);
        return false;
    }
    int64_t half = n / 2;
    if (t[(half - 1) * ld + half] != T(0)) ++half;  // do not split a 2 x 2 block
    const int64_t rest = n - half;
    bool bad = sqrt_schur(t, ld, half);
    bad = sqrt_schur(t + half * (ld + 1), ld, rest) || bad;
    // With n = 3 the equation is 1 x 2 or 2 x 1; with zero diagonals on both sides ?trsyl gives
    // garbage instead of inf: inf is set so it propagates (scipy's rule).
    if (n == 3 && half == 1 && t[0] == T(0) && (t[ld + 1] == T(0) || t[2 * (ld + 1)] == T(0))) {
        t[ld] = inf;
        t[2 * ld] = inf;
        return true;
    }
    if (n == 3 && half == 2 && t[2 * (ld + 1)] == T(0) && (t[0] == T(0) || t[ld + 1] == T(0))) {
        t[2 * ld] = inf;
        t[2 * ld + 1] = inf;
        return true;
    }
    R scale = R(1);
    const lapack_int info = blocking(Work::Triangular, blas::units<T>(blas::cost::trsyl(half, rest)), [&] {
        return blas::trsyl3(LAPACK_COL_MAJOR, 1, half, rest, t, ld, t + half * (ld + 1), ld, t + half * ld, ld, &scale);
    });
    if (info < 0) throw std::logic_error("sqrtm: ?trsyl3 rejected argument " + std::to_string(-info));
    if (scale != R(1))
        for (int64_t j = 0; j < rest; ++j)
            for (int64_t i = 0; i < half; ++i) t[(half + j) * ld + i] /= scale;
    return bad || info != 0;
}

// A real Schur form (T, Z) made complex triangular: each 2 x 2 block of a complex conjugate pair
// rotated to upper triangular form, Z accumulating the rotations (scipy's sqrtm; rsf2csf). `ev`
// holds the eigenvalues ?gees gave, the pair's first with the positive imaginary part.
template <typename R>
void triangularize_pairs(std::complex<R>* t, std::complex<R>* z, const std::vector<std::complex<double>>& ev, int64_t n) {
    using C = std::complex<R>;
    for (int64_t col = 0; col + 1 < n; ++col) {
        const R sub = t[col * n + col + 1].real();
        if (sub == R(0)) continue;
        const R wr = static_cast<R>(ev[col].real()), wi = static_cast<R>(ev[col].imag());
        const R d = t[(col + 1) * n + col + 1].real();
        const R mag = std::hypot(std::hypot(wr - d, wi), sub);
        const C u1((wr - d) / mag, wi / mag);
        const R u2 = sub / mag;
        // rows col, col + 1 from column col on (real there: no rotation has reached them yet)
        for (int64_t i = col; i < n; ++i) {
            const C r0 = t[i * n + col], r1 = t[i * n + col + 1];
            t[i * n + col] = std::conj(u1) * r0 + u2 * r1;
            t[i * n + col + 1] = -u2 * r0 + u1 * r1;
        }
        // columns col, col + 1 down to row col + 1
        for (int64_t i = 0; i <= col + 1; ++i) {
            const C c0 = t[col * n + i], c1 = t[(col + 1) * n + i];
            t[col * n + i] = c0 * u1 + c1 * u2;
            t[(col + 1) * n + i] = -c0 * u2 + c1 * std::conj(u1);
        }
        t[col * n + col + 1] = C(0);
        for (int64_t i = 0; i < n; ++i) {
            const C c0 = z[col * n + i], c1 = z[(col + 1) * n + i];
            z[col * n + i] = c0 * u1 + c1 * u2;
            z[(col + 1) * n + i] = -c0 * u2 + c1 * std::conj(u1);
        }
        ++col;
    }
}

// An estimate of ||(T - I)^p||_1 for an upper triangular column-major T (scipy's
// _onenormest_m1_power, here LAPACK's ?lacn2).
template <typename C>
double norm1_estimate_m1(const C* t, int64_t n, int p) {
    using R = typename rules::Rules<C>::Real;
    std::vector<C> v(n), x(n), y(n);
    std::vector<lapack_int> isgn(n);
    R est = 0;
    lapack_int kase = 0, isave[3] = {0, 0, 0};
    blas::lacn2(n, v.data(), x.data(), isgn.data(), &est, &kase, isave);
    while (kase != 0) {
        const CBLAS_TRANSPOSE op = kase == 1 ? CblasNoTrans : CblasConjTrans;
        for (int k = 0; k < p; ++k) {
            blas::gemv(CblasColMajor, op, n, n, C(1), t, n, x.data(), 1, C(0), y.data(), 1);
            for (int64_t i = 0; i < n; ++i) y[i] -= x[i];
            std::swap(x, y);
        }
        blas::lacn2(n, v.data(), x.data(), isgn.data(), &est, &kase, isave);
    }
    return static_cast<double>(est);
}

using Cd = std::complex<double>;
const double kPi = 3.14159265358979323846;

// The unwinding number of z: (z - log(exp(z))) / (2 pi i) (Higham & Lin 2011, (5.3)).
int unwind(Cd z) { return static_cast<int>(std::ceil((z.imag() - kPi) / (2.0 * kPi))); }

// a^(1 / 2^k) - 1 with less cancellation (Al-Mohy 2012, Algorithm 2; scipy's
// _briggs_helper_function).
Cd briggs(Cd a, int k) {
    if (k == 0) return a - 1.0;
    if (k == 1) return std::sqrt(a) - 1.0;
    int k_hat = k;
    if (std::arg(a) >= kPi / 2) {
        a = std::sqrt(a);
        k_hat = k - 1;
    }
    const Cd z0 = a - 1.0;
    a = std::sqrt(a);
    Cd r = 1.0 + a;
    for (int j = 1; j < k_hat; ++j) {
        a = std::sqrt(a);
        r = r * (1.0 + a);
    }
    return z0 / r;
}

// A superdiagonal entry of T^p (Higham & Lin 2011, (5.6)).
Cd fractional_power_superdiag(Cd l1, Cd l2, Cd t12, double p) {
    if (l1 == l2) return t12 * p * std::pow(l1, p - 1.0);
    if (std::abs(l2 - l1) > std::abs(l1 + l2) / 2.0) return t12 * (std::pow(l2, p) - std::pow(l1, p)) / (l2 - l1);
    const Cd z = (l2 - l1) / (l2 + l1);
    const Cd log_l1 = std::log(l1), log_l2 = std::log(l2);
    const Cd tmp_a = t12 * std::exp((p / 2.0) * (log_l2 + log_l1));
    const int u = unwind(log_l2 - log_l1);
    const Cd tmp_b = u != 0 ? p * (std::atanh(z) + Cd(0.0, kPi * u)) : p * std::atanh(z);
    return tmp_a * (2.0 * std::sinh(tmp_b) / (l2 - l1));
}

// A superdiagonal entry of log(T) (Higham 2008, (11.28) with scipy's test of distance).
Cd log_superdiag(Cd l1, Cd l2, Cd t12) {
    if (l1 == l2) return t12 / l1;
    if (std::abs(l2 - l1) > std::abs(l1 + l2) / 2.0) return t12 * (std::log(l2) - std::log(l1)) / (l2 - l1);
    const Cd z = (l2 - l1) / (l2 + l1);
    const int u = unwind(std::log(l2) - std::log(l1));
    if (u != 0) return t12 * 2.0 * (std::atanh(z) + Cd(0.0, kPi * u)) / (l2 - l1);
    return t12 * 2.0 * std::atanh(z) / (l2 - l1);
}

// Gauss-Legendre nodes and weights on [-1, 1] of degree 1-7 (scipy.special.p_roots).
const double kNodes[7][7] = {
    {0.0},
    {-0.5773502691896257, 0.5773502691896257},
    {-0.7745966692414834, 0.0, 0.7745966692414834},
    {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526},
    {-0.906179845938664, -0.5384693101056831, 0.0, 0.5384693101056831, 0.906179845938664},
    {-0.932469514203152, -0.6612093864662645, -0.23861918608319693, 0.23861918608319693, 0.6612093864662645,
     0.932469514203152},
    {-0.9491079123427584, -0.7415311855993945, -0.4058451513773972, 0.0, 0.4058451513773972, 0.7415311855993945,
     0.9491079123427584},
};
const double kWeights[7][7] = {
    {2.0},
    {1.0, 1.0},
    {0.5555555555555558, 0.8888888888888883, 0.5555555555555558},
    {0.3478548451374538, 0.6521451548625462, 0.6521451548625462, 0.3478548451374538},
    {0.23692688505618897, 0.4786286704993665, 0.568888888888889, 0.4786286704993665, 0.23692688505618897},
    {0.17132449237917016, 0.36076157304813855, 0.4679139345726912, 0.4679139345726912, 0.36076157304813855,
     0.17132449237917016},
    {0.12948496616886992, 0.2797053914892766, 0.38183005050511876, 0.4179591836734691, 0.38183005050511876,
     0.2797053914892766, 0.12948496616886992},
};

// T (upper triangular, column-major, non-singular) replaced by its principal logarithm: inverse
// scaling and squaring with a Pade approximant in partial fractions (Al-Mohy & Higham 2012,
// Algorithm 4.1, as scipy's _logm_triu and _inverse_squaring_helper).
template <typename C>
void log_triangular(C* t, int64_t n) {
    const double theta[17] = {0.0,     1.59e-5, 2.31e-3, 1.94e-2, 6.21e-2, 1.28e-1, 2.06e-1, 2.88e-1, 3.67e-1,
                              4.39e-1, 5.03e-1, 5.60e-1, 6.09e-1, 6.52e-1, 6.89e-1, 7.21e-1, 7.49e-1};
    const size_t nn = static_cast<size_t>(n * n);
    const core::PoolScratch<C> t0(nn);
    std::copy(t, t + nn, t0.data());
    auto at = [&](const core::PoolScratch<C>& m, int64_t i, int64_t j) { return Cd(m[j * n + i]); };
    // s0: the square roots after which the diagonal is within theta[7] of 1.
    int s0 = 0;
    {
        std::vector<Cd> d(n);
        for (int64_t i = 0; i < n; ++i) d[i] = at(t0, i, i);
        auto spread = [&] {
            double m = 0;
            for (const Cd& x : d) m = std::max(m, std::abs(x - 1.0));
            return m;
        };
        while (spread() > theta[7]) {
            for (Cd& x : d) x = std::sqrt(x);
            ++s0;
        }
    }
    auto root = [&] {
        core::check_interrupt();
        sqrt_schur(t, n, n);
    };
    for (int i = 0; i < s0; ++i) root();
    int s = s0, k = 0, m = 0;
    double d3 = std::pow(norm1_estimate_m1(t, n, 3), 1.0 / 3.0);
    const double a2 = std::max(std::pow(norm1_estimate_m1(t, n, 2), 0.5), d3);
    for (int i : {1, 2})
        if (a2 <= theta[i]) {
            m = i;
            break;
        }
    while (m == 0) {
        if (s > s0) d3 = std::pow(norm1_estimate_m1(t, n, 3), 1.0 / 3.0);
        const double d4 = std::pow(norm1_estimate_m1(t, n, 4), 0.25);
        const double a3 = std::max(d3, d4);
        if (a3 <= theta[7]) {
            int j1 = 7;
            for (int i = 3; i <= 7; ++i)
                if (a3 <= theta[i]) {
                    j1 = i;
                    break;
                }
            if (j1 <= 6) {
                m = j1;
                break;
            }
            if (a3 / 2.0 <= theta[5] && k < 2) {
                ++k;
                root();
                ++s;
                continue;
            }
        }
        const double d5 = std::pow(norm1_estimate_m1(t, n, 5), 0.2);
        const double eta = std::min(a3, std::max(d4, d5));
        for (int i : {6, 7})
            if (eta <= theta[i]) {
                m = i;
                break;
            }
        if (m != 0) break;
        root();
        ++s;
    }
    // R = T^(1 / 2^s) - I, its diagonal and superdiagonal formed with less cancellation where
    // the principal branch exists at T0 (no diagonal entry on the closed negative real axis).
    const core::PoolScratch<C> r(nn);
    std::copy(t, t + nn, r.data());
    for (int64_t i = 0; i < n; ++i) r[i * n + i] -= C(1);
    bool principal = true;
    for (int64_t i = 0; i < n; ++i) {
        const Cd x = at(t0, i, i);
        if (!(x.real() > 0 || x.imag() != 0)) principal = false;
    }
    if (principal) {
        const double pw = std::ldexp(1.0, -s);
        for (int64_t j = 0; j < n; ++j) r[j * n + j] = C(briggs(at(t0, j, j), s));
        for (int64_t j = 0; j + 1 < n; ++j)
            r[(j + 1) * n + j] = C(fractional_power_superdiag(at(t0, j, j), at(t0, j + 1, j + 1), at(t0, j, j + 1), pw));
    }
    // U = 2^s sum_k alpha_k (I + beta_k R)^-1 R: the degree-m Gauss-Legendre rule on [0, 1].
    const core::PoolScratch<C> u(nn, /*zeroed=*/true), lhs(nn), rhs(nn);
    for (int q = 0; q < m; ++q) {
        core::check_interrupt();
        const double beta = 0.5 + 0.5 * kNodes[m - 1][q], alpha = 0.5 * kWeights[m - 1][q];
        for (size_t e = 0; e < nn; ++e) {
            lhs[e] = C(beta) * r[e];
            rhs[e] = C(alpha) * r[e];
        }
        for (int64_t i = 0; i < n; ++i) lhs[i * n + i] += C(1);
        blocking(Work::Triangular, blas::units<C>(blas::cost::trsm(true, n, n)), [&] {
            blas::trsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, n, C(1), lhs.data(), n,
                       rhs.data(), n);
        });
        for (size_t e = 0; e < nn; ++e) u[e] += rhs[e];
    }
    const double scale = std::ldexp(1.0, s);
    for (size_t e = 0; e < nn; ++e) u[e] *= C(scale);
    if (principal) {
        for (int64_t i = 0; i < n; ++i) u[i * n + i] = C(std::log(at(t0, i, i)));
        for (int64_t i = 0; i + 1 < n; ++i)
            u[(i + 1) * n + i] = C(log_superdiag(at(t0, i, i), at(t0, i + 1, i + 1), at(t0, i, i + 1)));
    }
    std::copy(u.begin(), u.end(), t);
}

// The eigenvalue ?gees gave: (w, wi) for a real form, w for a complex one.
template <typename R>
Cd eigenvalue(R w, R wi) { return Cd(w, wi); }
template <typename R>
Cd eigenvalue(std::complex<R> w, R) { return Cd(w); }

// out (row-major) = Z X Z^H for column-major Z, X (the result's dtype).
template <typename C>
void back_transform(const C* z, const C* x, C* out, int64_t n) {
    const core::PoolScratch<C> y(static_cast<size_t>(n * n));
    // Read as row-major, a column-major buffer is its matrix's transpose: Z X = op(z) op(x) with
    // both transposed, then (Z X) Z^H = y conj(z).
    gemm_panels<C>(CblasTrans, CblasTrans, n, n, n, z, n, x, n, y.data(), n);
    core::check_interrupt();
    gemm_panels<C>(CblasNoTrans, kComplex<C> ? CblasConjNoTrans : CblasNoTrans, n, n, n, y.data(), n, z, n, out, n);
}

template <typename T>
SchurFunction schur_function_typed(const MatrixBase& in, bool log, bool upper, core::Plan& plan, const SchurCost& stores) {
    using R = typename rules::Rules<T>::Real;
    using C = std::complex<R>;
    const char* op = log ? "logm" : "sqrtm";
    const int64_t n = static_cast<int64_t>(in.rows());
    const size_t nn = static_cast<size_t>(n * n);
    SchurFunction res;
    debug_trace::set_last(log ? (upper ? "cpu.logm.triangular" : "cpu.logm.schur")
                              : (upper ? "cpu.sqrtm.triangular" : "cpu.sqrtm.schur"));
    core::PoolScratch<T> t(nn), z;
    io::dense_rows<T>(in, [&](uint64_t r0, uint64_t r1, const T* a) {
        each_row(static_cast<int64_t>(r1 - r0), [&](int64_t i) {
            for (int64_t j = 0; j < n; ++j) t[j * n + static_cast<int64_t>(r0) + i] = a[i * n + j];
        });
    });
    std::vector<T> w(n);
    std::vector<R> wi(n, R(0));
    if (!upper) {
        z = core::PoolScratch<T>(nn);
        const lapack_int info =
            blocking(Work::Schur, blas::units<T>(blas::cost::gees(n)), [&] { return blas::gees(LAPACK_COL_MAJOR, n, t.data(), n, w.data(), wi.data(), z.data(), n); });
        if (info < 0) throw std::logic_error(std::string(op) + ": ?gees rejected argument " + std::to_string(-info));
        if (info > 0) throw linalg_error(std::string(op) + ": the Schur decomposition did not converge");
    } else {
        for (int64_t i = 0; i < n; ++i) w[i] = t[i * n + i];
    }
    bool negative_real = false;
    for (int64_t i = 0; i < n; ++i) {
        const Cd e = eigenvalue(w[i], wi[i]);
        if (e.imag() == 0.0 && e.real() < 0.0) negative_real = true;
        if (e == Cd(0.0, 0.0)) res.singular = true;
    }
    // A triangle's value: the packed rows of the column-major factor x, in the value's dtype.
    const auto packed = [&](const auto* x, core::StoreId id, auto zero) {
        using V = decltype(zero);
        auto value = plan.make(id);
        io::write_each_row<V>(*value, static_cast<uint64_t>(n), [&](uint64_t i, V* o) {
            for (uint64_t j = i; j < static_cast<uint64_t>(n); ++j) {
                if constexpr (rules::Rules<V>::is_complex || !rules::Rules<std::remove_cvref_t<decltype(*x)>>::is_complex)
                    o[j - i] = x[j * n + i];
                else
                    o[j - i] = x[j * n + i].real();
            }
        });
        return value;
    };
    if (log && res.singular)
        throw linalg_error("logm: the matrix is singular (an eigenvalue is exactly 0), so it has no logarithm");

    // A real input whose result is real (sqrtm without a negative real eigenvalue): the real
    // quasi-triangular recursion. Everything else in complex arithmetic.
    if (!kComplex<T> && !log && !negative_real) {
        res.ill_conditioned = sqrt_schur(t.data(), n, n);
        if (upper) {
            res.value = packed(t.data(), stores.real, T());
            return res;
        }
        res.value = plan.make(stores.real);
        back_transform(z.data(), t.data(), cls::expect<DenseMatrix<T>>(*res.value).data(PYCAUSET_RAW), n);
        return res;
    }
    core::PoolScratch<C> ct(nn), cz;
    for (size_t e = 0; e < nn; ++e) ct[e] = C(t[e]);
    if (!upper) {
        cz = core::PoolScratch<C>(nn);
        for (size_t e = 0; e < nn; ++e) cz[e] = C(z[e]);
        std::vector<Cd> ev(n);
        for (int64_t i = 0; i < n; ++i) ev[i] = eigenvalue(w[i], wi[i]);
        triangularize_pairs(ct.data(), cz.data(), ev, n);
    }
    t = {}, z = {};
    if (log) log_triangular(ct.data(), n);
    else res.ill_conditioned = sqrt_schur(ct.data(), n, n);
    // A real input without an eigenvalue on the closed negative real axis has a real principal
    // logarithm: the imaginary parts left are rounding.
    const bool real_out = !kComplex<T> && log && !negative_real;
    if (upper) {
        res.value = real_out ? packed(ct.data(), stores.real, R()) : packed(ct.data(), stores.complex, C());
        return res;
    }
    auto cm = plan.make(stores.complex);
    C* const rowmajor = cls::expect<DenseMatrix<C>>(*cm).data(PYCAUSET_RAW);
    back_transform(cz.data(), ct.data(), rowmajor, n);
    if (!real_out) {
        res.value = std::move(cm);
        return res;
    }
    res.value = plan.make(stores.real);
    io::write_rows<R>(*res.value, static_cast<uint64_t>(n), [&](uint64_t i0, uint64_t i1, R* o) {
        for (uint64_t j = i0 * n; j < i1 * n; ++j) o[j - i0 * n] = rowmajor[j].real();
    });
    return res;
}

template <typename F>
void with_blas_type(const MatrixBase& m, const char* op, F&& f) {
    if (m.get_structure() != Structure::DENSE || !is_plain(m) || m.rows() != m.cols() ||
        !visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(m.get_data_type(), f))
        throw std::logic_error(std::string(op) + ": the kernel's input is a plain square dense matrix of a LAPACK dtype");
}

}  // namespace

// Its scratch in memory: A and its powers (A2, A4, A6), two sums of them, and the square matrices the plan makes.
ExpmCost expm_cost(uint64_t n, DataType dt, bool upper) {
    const double nn = static_cast<double>(n) * static_cast<double>(n) * (rules::element_bits(dt) / 8);
    ExpmCost c{lapack_cost("expm", dt, (upper ? 7.0 : 6.0) * nn), {}};
    c.out = c.returned("result", {n, n, dt, upper ? Structure::TRIANGULAR : Structure::DENSE, upper}, core::How::Once);
    c.u = c.temp_in_ram("U", {n, n, dt}, core::How::Once);
    c.v = c.temp_in_ram("V", {n, n, dt}, core::How::Once);
    c.x = c.temp_in_ram("X", {n, n, dt}, core::How::Once);
    if (upper) return c;
    c.f = c.temp_in_ram("factor", {n, n, dt}, core::How::Once);
    c.piv = c.temp_in_ram("interchanges", core::Shape::vector<int32_t>(n), core::How::Once);
    return c;
}

std::unique_ptr<MatrixBase> expm(const MatrixBase& a, bool upper, core::Plan& plan, const ExpmCost& stores) {
    auto out = plan.make(stores.out);
    with_blas_type(a, "expm", [&](auto tag) { expm_typed<typename decltype(tag)::type>(a, *out, upper, plan, stores); });
    return out;
}

// The input, Z, their complex forms and the products' scratch, in complex (a real operand's Schur form is taken in
// complex: twice its width), and a complex operand's value; a real one's two are declared beside them.
// Its scratch in memory: at the eigenvalues T and Z beside their complex copies (and the back transform's product); the
// logarithm's own peak is complex, its T and Z with T0, R, U and the two sides of a solve.
SchurCost schur_cost(uint64_t n, DataType dt, bool log, bool upper) {
    const double nn = static_cast<double>(n) * static_cast<double>(n) * (rules::element_bits(dt) / 8);
    const bool real = !is_complex_dtype(dt);
    SchurCost c{lapack_cost(log ? "logm" : "sqrtm", dt, (log ? 7.0 : real ? 5.0 : 6.0) * (real ? 2.0 : 1.0) * nn), {}};
    const Structure st = upper ? Structure::TRIANGULAR : Structure::DENSE;
    c.complex = c.returned("result", {n, n, promotion::resolve_complex(dt), st, upper}, core::How::Once);
    if (real) c.real = c.returned("real result", {n, n, dt, st, upper}, core::How::Once);
    return c;
}

SchurFunction schur_function(const MatrixBase& a, bool log, bool upper, core::Plan& plan, const SchurCost& stores) {
    SchurFunction res;
    with_blas_type(a, log ? "logm" : "sqrtm",
                   [&](auto tag) { res = schur_function_typed<typename decltype(tag)::type>(a, log, upper, plan, stores); });
    return res;
}

}  // namespace pycauset::cpu
