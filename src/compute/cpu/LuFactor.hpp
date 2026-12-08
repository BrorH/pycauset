#pragma once
// LU with partial pivoting, A = P L U, for the dense solvers (solve / inv, det / slogdet, lu).
// Internal to src/compute/cpu. Everything here is static: the header is compiled into several
// units.
//
// The recursive algorithm of LAPACK's ?getrf2 on OpenBLAS's level-3 kernels, in place of
// OpenBLAS's own ?getrf: that one runs its threaded driver on every matrix above n = 100 with
// the whole thread budget, and the driver loses to the serial one on small matrices (float64
// on a 10-core CPU, ms on 1 / 4 / 10 threads: n = 384 1.4 / 1.7 / 4.4; n = 768 8.0 / 4.8 /
// 8.3; `solve` at n = 384 ran at 0.3x NumPy, whose OpenBLAS factors serially there). The
// thread count is process-wide and is not changed around a call (another Python thread may be
// inside OpenBLAS), so the factorization is split here instead: the triangular solves and the
// products of the two halves go to ?trsm and ?gemm, which choose their threads by size.
// The result is ?getrf's: the same pivots (the first largest |a|, |re| + |im| for complex),
// unit lower L and U in place, 1-based row interchanges, the 1-based index of the first zero
// pivot or 0; the last digits may differ from another LAPACK's, as between any two.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/compute/cpu/WorkEstimate.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ScalarUtils.hpp"

namespace pycauset::lu_detail {

template <typename T>
struct is_complex : std::false_type {};
template <typename R>
struct is_complex<std::complex<R>> : std::true_type {};

// The pivot measure of i?amax.
template <typename T>
static inline auto magnitude(const T& v) {
    if constexpr (is_complex<T>::value) return std::abs(v.real()) + std::abs(v.imag());
    else return std::abs(v);
}

// x * y by the plain formula (std::complex's operator may call a library routine per element).
template <typename T>
static inline T times(const T& x, const T& y) {
    if constexpr (is_complex<T>::value)
        return T(x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real());
    else return x * y;
}

// Triangles up to this order are solved by the loop below: OpenBLAS's ?trsm hands every
// triangle of order 8 or more to its threads, and waking them costs more than the solve (a
// 32 x 32 solve took tens of microseconds; `solve` at n = 64 ran at 0.4x NumPy). Complex
// values cost the loop more (four products an element, not vectorized by every compiler), so
// ?trsm takes over earlier (complex n = 128 with the real threshold: 0.5x NumPy).
template <typename T>
constexpr int64_t kSmallTriangle = is_complex<T>::value ? 32 : 64;

// Columns per panel of a BLAS call with m x n output and inner size k: the whole when it is
// small (under 2 x 10^10 flops: a tenth of a second here), else panels of 512 columns or more.
inline blas_int column_panel(blas_int m, blas_int n, blas_int k) {
    const double flops = 2.0 * double(m) * double(n) * double(k);
    if (flops < 2e10 || n < 1024) return std::max<blas_int>(n, 1);
    const blas_int panels = std::clamp<blas_int>(static_cast<blas_int>(flops / 2e10), 2, std::max<blas_int>(2, n / 512));
    return (n + panels - 1) / panels;
}

// B := inv(L) B for the unit lower triangle of the n1 x n1 block at `a` (column-major).
template <typename T>
static void solve_unit_lower(blas_int n1, blas_int n2, const T* a, blas_int lda, T* b) {
    if (n1 <= kSmallTriangle<T>) {
        for (int64_t c = 0; c < n2; ++c) {  // forward substitution, a column of B at a time
            T* __restrict x = b + c * lda;
            for (int64_t j = 0; j + 1 < n1; ++j) {
                const T f = x[j];
                if (f == T(0)) continue;
                const T* __restrict l = a + j * lda;
                for (int64_t i = j + 1; i < n1; ++i) x[i] -= times(l[i], f);
            }
        }
        return;
    }
    // B's columns are independent: large solves in column panels, Ctrl-C between them.
    const blas_int step = column_panel(n1, n2, n1);
    for (blas_int c0 = 0; c0 < n2; c0 += step) {
        if (c0) core::long_run_check_interrupt();
        const blas_int w = std::min(step, n2 - c0);
        T* bp = b + static_cast<size_t>(c0) * lda;
        if constexpr (std::is_same_v<T, double>) cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, n1, w, 1.0, a, lda, bp, lda);
        else if constexpr (std::is_same_v<T, float>) cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, n1, w, 1.0f, a, lda, bp, lda);
        else {
            const T one(1);
            if constexpr (std::is_same_v<T, std::complex<double>>) cblas_ztrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, n1, w, &one, a, lda, bp, lda);
            else cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, n1, w, &one, a, lda, bp, lda);
        }
    }
}

// C := C - A B (A m x k, B k x n, C m x n; column-major, one leading dimension).
template <typename T>
static void subtract_product(blas_int m, blas_int n, blas_int k, const T* a, const T* b, T* c, blas_int ld) {
    // C's columns are independent: large products in column panels, Ctrl-C between them (the top
    // level's product is about an eighth of the factorization: seconds at n = 16,000).
    const blas_int step = column_panel(m, n, k);
    for (blas_int c0 = 0; c0 < n; c0 += step) {
        if (c0) core::long_run_check_interrupt();
        const blas_int w = std::min(step, n - c0);
        const T* bp = b + static_cast<size_t>(c0) * ld;
        T* cp = c + static_cast<size_t>(c0) * ld;
        if constexpr (std::is_same_v<T, double>) cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, w, k, -1.0, a, ld, bp, ld, 1.0, cp, ld);
        else if constexpr (std::is_same_v<T, float>) cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, w, k, -1.0f, a, ld, bp, ld, 1.0f, cp, ld);
        else {
            const T minus(-1), one(1);
            if constexpr (std::is_same_v<T, std::complex<double>>) cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, w, k, &minus, a, ld, bp, ld, &one, cp, ld);
            else cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, w, k, &minus, a, ld, bp, ld, &one, cp, ld);
        }
    }
}

// Row exchanges of at least this many elements go to ?laswp: the sizes at which the level's
// triangular solve and product already run on OpenBLAS's threads (a 64 x 64 block).
constexpr int64_t kSmallSwap = 4096;

// Rows i and ipiv[i] - 1 of the `cols` columns at `a` exchanged for i = k0 .. k1 - 1, in that
// order (?laswp). Large exchanges are ?laswp's, which shares the columns among OpenBLAS's
// threads: after a threaded ?gemm the block's cache lines are in the worker cores' caches, and
// one thread exchanging the rows fetched every line from another core (a complex128 LU at
// n = 384 on 4 threads: 1.5 of its 3.5 ms; the same loop took a quarter of that with OpenBLAS
// on one thread). Small ones are exchanged here, a column at a time.
template <typename T>
static void swap_rows(T* a, int64_t lda, int64_t cols, const lapack_int* ipiv, int64_t k0, int64_t k1) {
    if (cols * (k1 - k0) >= kSmallSwap) {
        const lapack_int n = static_cast<lapack_int>(cols), ld = static_cast<lapack_int>(lda);
        const lapack_int first = static_cast<lapack_int>(k0 + 1), last = static_cast<lapack_int>(k1);  // 1-based, inclusive
        if constexpr (std::is_same_v<T, double>) LAPACKE_dlaswp_work(LAPACK_COL_MAJOR, n, a, ld, first, last, ipiv, 1);
        else if constexpr (std::is_same_v<T, float>) LAPACKE_slaswp_work(LAPACK_COL_MAJOR, n, a, ld, first, last, ipiv, 1);
        else if constexpr (std::is_same_v<T, std::complex<double>>) LAPACKE_zlaswp_work(LAPACK_COL_MAJOR, n, a, ld, first, last, ipiv, 1);
        else LAPACKE_claswp_work(LAPACK_COL_MAJOR, n, a, ld, first, last, ipiv, 1);
        return;
    }
    for (int64_t c = 0; c < cols; ++c) {
        T* col = a + c * lda;
        for (int64_t i = k0; i < k1; ++i) {
            const int64_t p = static_cast<int64_t>(ipiv[i]) - 1;
            if (p != i) std::swap(col[i], col[p]);
        }
    }
}

// Panels this narrow are factored column by column (the recursion's calls cost more than the
// arithmetic below it).
constexpr int64_t kPanel = 16;

template <typename T>
static lapack_int factor_panel(int64_t m, int64_t n, T* a, int64_t lda, lapack_int* ipiv) {
    lapack_int info = 0;
    const int64_t k = std::min(m, n);
    for (int64_t j = 0; j < k; ++j) {
        T* cj = a + j * lda;
        int64_t p = j;
        auto best = magnitude(cj[j]);
        for (int64_t i = j + 1; i < m; ++i) {
            const auto v = magnitude(cj[i]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        ipiv[j] = static_cast<lapack_int>(p + 1);
        if (cj[p] != T(0)) {
            if (p != j)
                for (int64_t c = 0; c < n; ++c) std::swap(a[c * lda + j], a[c * lda + p]);
            // The column below the pivot times its reciprocal, or divided where the reciprocal
            // would overflow (?getrf2's rule).
            using R = decltype(best);
            if (magnitude(cj[j]) >= std::numeric_limits<R>::min()) {
                const T inv = scalar::true_divide(T(1), cj[j]);
                for (int64_t i = j + 1; i < m; ++i) cj[i] = times(cj[i], inv);
            } else {
                const T piv = cj[j];
                for (int64_t i = j + 1; i < m; ++i) cj[i] = scalar::true_divide(cj[i], piv);
            }
        } else if (info == 0) {
            info = static_cast<lapack_int>(j + 1);
        }
        const T* __restrict l = cj;
        for (int64_t c = j + 1; c < n; ++c) {
            T* __restrict cc = a + c * lda;
            const T f = cc[j];
            if (f == T(0)) continue;
            for (int64_t i = j + 1; i < m; ++i) cc[i] -= times(l[i], f);
        }
    }
    return info;
}

template <typename T>
static lapack_int factor(int64_t m, int64_t n, T* a, int64_t lda, lapack_int* ipiv) {
    if (n <= kPanel || m <= kPanel) return factor_panel(m, n, a, lda, ipiv);
    core::long_run_check_interrupt();  // Ctrl-C between the recursion's BLAS calls
    const int64_t k = std::min(m, n), n1 = k / 2, n2 = n - n1;
    lapack_int info = factor(m, n1, a, lda, ipiv);  // the left n1 columns
    T* right = a + n1 * lda;
    swap_rows(right, lda, n2, ipiv, 0, n1);
    solve_unit_lower<T>(static_cast<blas_int>(n1), static_cast<blas_int>(n2), a, static_cast<blas_int>(lda), right);
    subtract_product<T>(static_cast<blas_int>(m - n1), static_cast<blas_int>(n2), static_cast<blas_int>(n1), a + n1, right,
                        right + n1, static_cast<blas_int>(lda));
    const lapack_int below = factor(m - n1, n2, right + n1, lda, ipiv + n1);
    if (info == 0 && below != 0) info = below + static_cast<lapack_int>(n1);
    for (int64_t i = n1; i < k; ++i) ipiv[i] += static_cast<lapack_int>(n1);
    swap_rows(a, lda, n1, ipiv, n1, k);
    return info;
}

}  // namespace pycauset::lu_detail

namespace pycauset {

// The LU factorization of the column-major m x n matrix at `a` (leading dimension lda), in
// place; ipiv holds min(m, n) 1-based row interchanges. Returns 0, or the 1-based index of the
// first exactly zero pivot (the factorization is complete either way).
template <typename T>
static lapack_int lu_factor(int64_t m, int64_t n, T* a, int64_t lda, lapack_int* ipiv) {
    if (m <= 0 || n <= 0) return 0;
    // The whole factorization as one step of the operation's progress line (its BLAS calls
    // check for Ctrl-C between them).
    constexpr bool cplx = std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>;
    const double work = double(m) * double(n) * double(std::min(m, n)) * (cplx ? 4.0 : 1.0);
    return cpu::blocking(cpu::Work::Lu, work, [&] { return lu_detail::factor<T>(m, n, a, lda, ipiv); });
}

}  // namespace pycauset
