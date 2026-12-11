// Factorisations, solvers, eigen problems, matrix norms and rank, pinv and compute_k: the LAPACK
// half of the linear algebra (declared in LinearAlgebra.hpp; products and element-wise
// operations are in LinearAlgebra.cpp).
#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include <cstdio>
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include <utility>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/math/Reductions.hpp"
#include "pycauset/compute/ComputeContext.hpp"
#include <stdexcept>
#include <bit>
#include <vector>
#include <functional>
#include <iostream>
#include <complex>
#include <limits>
#include <cstring>
#include <atomic>
#include <optional>
#include <cmath>
#include <algorithm>
#include <numeric>
#include "pycauset/core/Int128.hpp"

namespace pycauset {

// Result dtype of solve/svd (LAPACK dtypes), NumPy's rule: integers and bit solve in float64, float16/float32 in
// float32, complex stays complex (complex64 only when nothing needs double precision).
DataType lapack_dtype(DataType a, DataType b) {
    auto single = [](DataType d) {
        return d == DataType::FLOAT16 || d == DataType::FLOAT32 || d == DataType::COMPLEX_FLOAT16 ||
               d == DataType::COMPLEX_FLOAT32;
    };
    const bool sp = single(a) && single(b);
    if (is_complex_dtype(a) || is_complex_dtype(b)) return sp ? DataType::COMPLEX_FLOAT32 : DataType::COMPLEX_FLOAT64;
    return sp ? DataType::FLOAT32 : DataType::FLOAT64;
}

// The LAPACK kernels (compute/cpu/CpuLinalg.cpp) read a plain dense matrix in a LAPACK dtype;
// every other dtype, structure and view is written out with the shared typed reader first.
static std::unique_ptr<MatrixBase> lapack_input(const MatrixBase& a, DataType& dt) {
    dt = lapack_dtype(a.get_data_type(), a.get_data_type());
    if (a.get_structure() == Structure::DENSE && a.get_data_type() == dt && is_plain(a)) return nullptr;
    return convert(a, dt);
}

static DataType real_dtype(DataType d) {
    return d == DataType::COMPLEX_FLOAT32 ? DataType::FLOAT32 : d == DataType::COMPLEX_FLOAT64 ? DataType::FLOAT64 : d;
}

static DataType complex_dtype(DataType d) {
    return d == DataType::FLOAT32 ? DataType::COMPLEX_FLOAT32 : d == DataType::FLOAT64 ? DataType::COMPLEX_FLOAT64 : d;
}

// The structure rule for the factorizations, solves and eigen problems of a square diagonal or
// identity matrix (Linear Algebra Operations, "Size limits": answered from its diagonal, no work
// buffer). They wrote it out dense and ran LAPACK: svd at n = 3000 17.7 s, lstsq 6.4 s, eigh 2.3
// s, and solve of a diagonal at n = 100,000 sized an 80 GB file (VERIFY 363). The rule's values
// are LAPACK's on that diagonal; `diagonal_rule` declines (the dense route answers) for inf / nan
// on the diagonal, a window, and a largest entry where LAPACK rescales the matrix first.
struct DiagonalRule {
    std::vector<std::complex<double>> d;  // rounded to the LAPACK precision
    bool single = false;
    DataType dt = DataType::FLOAT64;  // the LAPACK dtype
};
static std::optional<DiagonalRule> diagonal_rule(const MatrixBase& a);
// LAPACK's ?lapy3(x, y, 0): sqrt(x^2 + y^2) scaled by the larger magnitude (its own rounding).
template <typename R>
static R lapy3(R x, R y) {
    const R w = std::max(std::abs(x), std::abs(y));
    if (w == R(0)) return std::abs(x) + std::abs(y);
    const R a = x / w, b = y / w;
    return w * std::sqrt(a * a + b * b);
}
static std::unique_ptr<MatrixBase> diagonal_solve(const DiagonalRule& r, const MatrixBase& b, bool least_squares);
static std::unique_ptr<MatrixBase> diagonal_matrix_of(DataType dt, const std::vector<std::complex<double>>& d);
static void set_complex(MatrixBase& m, uint64_t i, uint64_t j, std::complex<double> z);

// NumPy's LinAlgError and message for a non-square operand of a square-only function (it was a
// ValueError; LinAlgError is a ValueError subclass, so both still catch it).
static void require_square(const MatrixBase& a, const char* op) {
    (void)op;
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
}

// Cholesky, NumPy's cholesky: lower L with A = L L^H, reading the lower triangle; any dtype,
// structure and view in the LAPACK dtype. Not positive definite: std::domain_error.
std::unique_ptr<MatrixBase> cholesky(const MatrixBase& a, const std::string& result_file) {
    require_square(a, "cholesky");
    auto compute = [&]() -> std::unique_ptr<MatrixBase> {
    if (result_file.empty())
        if (const auto r = diagonal_rule(a)) {
            // ?potrf: the real part of each pivot, which must be positive; L = diag(sqrt(d)).
            std::vector<std::complex<double>> l(r->d.size());
            for (size_t i = 0; i < l.size(); ++i) {
                const double x = r->d[i].real();
                if (!(x > 0.0)) throw pycauset::linalg_error("cholesky: matrix is not positive definite");
                l[i] = r->single ? static_cast<double>(std::sqrt(static_cast<float>(x))) : std::sqrt(x);
            }
            debug_trace::set_last("cholesky.diagonal");
            return diagonal_matrix_of(r->dt, l);
        }
    DataType dt;
    auto h = lapack_input(a, dt);
    auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), dt, Structure::DENSE, result_file);
    ComputeContext::instance().get_device()->cholesky(h ? *h : a, *out);
    return out;
    };
    // A named result file is the caller's: computed into it, not kept.
    return result_file.empty() ? cached_matrix(a, "cholesky", compute) : compute();
}

// LU with partial pivoting, SciPy's lu (NumPy has none): A = P L U with P (m, m) real,
// L (m, k) unit lower, U (k, n); any dtype, structure and view in the LAPACK dtype.
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> lu(const MatrixBase& a)
{
    return cached_tuple<MatrixBase, MatrixBase, MatrixBase>(a, "lu", "", [&] {
    if (const auto r = diagonal_rule(a)) {
        // ?getrf pivots on the diagonal (each column's only nonzero; a zero column swaps nothing):
        // P = L = I, U = A.
        const uint64_t n = a.rows();
        debug_trace::set_last("lu.diagonal");
        return std::make_tuple(make_matrix(Structure::IDENTITY, real_dtype(r->dt), n, n),
                               make_matrix(Structure::IDENTITY, r->dt, n, n), diagonal_matrix_of(r->dt, r->d));
    }
    DataType dt;
    auto h = lapack_input(a, dt);
    const uint64_t m = a.rows(), n = a.cols(), k = std::min(m, n);
    auto p = ObjectFactory::create_matrix(m, m, real_dtype(dt), Structure::DENSE, "");
    auto l = ObjectFactory::create_matrix(m, k, dt, Structure::DENSE, "");
    auto u = ObjectFactory::create_matrix(k, n, dt, Structure::DENSE, "");
    ComputeContext::instance().get_device()->lu(h ? *h : a, *p, *l, *u);
    return std::make_tuple(std::move(p), std::move(l), std::move(u));
    });
}

// QR, NumPy's qr: reduced Q (m, k) and R (k, n), or complete Q (m, m) and R (m, n); any dtype,
// structure and view in the LAPACK dtype.
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> qr(const MatrixBase& a, bool complete) {
    return cached_tuple<MatrixBase, MatrixBase>(a, "qr", complete ? "complete" : "reduced", [&] {
    if (const auto r = diagonal_rule(a)) {
        // ?geqrf: each column's reflector has nothing below the diagonal. A real (or real-valued
        // complex) pivot keeps tau = 0: Q = I, R = A. A complex one (?larfg) gets
        // beta = -sign(re) |alpha| and tau = ((beta - re) - i im) / beta: Q_ii = 1 - tau, R_ii = beta.
        const uint64_t n = a.rows();
        std::vector<std::complex<double>> q(n, 1.0), rr = r->d;
        bool unit_q = true;
        for (uint64_t i = 0; i < n; ++i) {
            const std::complex<double> z = r->d[i];
            if (z.imag() == 0.0) continue;
            unit_q = false;
            if (r->single) {
                const float re = static_cast<float>(z.real()), im = static_cast<float>(z.imag());
                const float beta = -std::copysign(lapy3(re, im), re);
                q[i] = std::complex<double>(1.0f - (beta - re) / beta, -(-im / beta));
                rr[i] = beta;
            } else {
                const double beta = -std::copysign(lapy3(z.real(), z.imag()), z.real());
                q[i] = std::complex<double>(1.0 - (beta - z.real()) / beta, -(-z.imag() / beta));
                rr[i] = beta;
            }
        }
        debug_trace::set_last("qr.diagonal");
        return std::make_tuple(unit_q ? make_matrix(Structure::IDENTITY, r->dt, n, n) : diagonal_matrix_of(r->dt, q),
                               diagonal_matrix_of(r->dt, rr));
    }
    DataType dt;
    auto h = lapack_input(a, dt);
    const uint64_t m = a.rows(), n = a.cols(), k = complete ? m : std::min(m, n);
    auto q = ObjectFactory::create_matrix(m, k, dt, Structure::DENSE, "");
    auto r = ObjectFactory::create_matrix(k, n, dt, Structure::DENSE, "");
    ComputeContext::instance().get_device()->qr(h ? *h : a, *q, *r);
    return std::make_tuple(std::move(q), std::move(r));
    });
}

static std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd_compute(
    const MatrixBase& a, bool full_matrices, bool compute_uv);

// Singular values alone (compute_uv=False: svdvals, cond, ...) come from the derived-value cache
// (as eigvals): repeated calls on unchanged storage reuse them. Keyed on the
// caller's matrix, before the write-out below (a fresh copy each call).
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd(
    const MatrixBase& a, bool full_matrices, bool compute_uv)
{
    if (!compute_uv) {
        auto s = derived_algebra::vector(a, derived_algebra::Rule::Svdvals, "svdvals", [&] { return std::get<1>(svd_compute(a, full_matrices, false)); });
        const DataType dt = lapack_dtype(a.get_data_type(), a.get_data_type());
        auto u = ObjectFactory::create_matrix(a.rows(), 0, dt, Structure::DENSE, "");
        auto vt = ObjectFactory::create_matrix(0, a.cols(), dt, Structure::DENSE, "");
        return std::make_tuple(std::move(u), std::move(s), std::move(vt));
    }
    return cached_tuple<MatrixBase, VectorBase, MatrixBase>(a, "svd", full_matrices ? "full" : "reduced",
                                                            [&] { return svd_compute(a, full_matrices, true); });
}

// A float32 / float64 vector of the given values (the real results of the diagonal rules).
static std::unique_ptr<VectorBase> real_vector(const std::vector<double>& v, bool single) {
    auto out = ObjectFactory::create_vector(v.size(), single ? DataType::FLOAT32 : DataType::FLOAT64, Structure::VECTOR, "");
    if (auto* od = dynamic_cast<DenseVector<double>*>(out.get())) std::copy(v.begin(), v.end(), od->data());
    else if (auto* of = dynamic_cast<DenseVector<float>*>(out.get())) std::transform(v.begin(), v.end(), of->data(), [](double x) { return static_cast<float>(x); });
    else throw std::logic_error("real_vector: unexpected vector class");
    return out;
}

// Structure rule for the spectral functions of a diagonal or identity matrix (VERIFY 190: they
// ran the dense O(n^3) LAPACK solve, 0.8-3.1 s at n = 2049): its diagonal, read typed (no
// window: a window of a diagonal matrix need not be diagonal), each entry rounded to the
// precision LAPACK would compute in (single for float16 / float32 / complex64, as NumPy).
// Empty when the rule does not apply or an entry is inf / nan (the dense route raises or gives
// nan there, as NumPy).
static std::vector<std::complex<double>> lapack_diagonal(const MatrixBase& a, bool& single) {
    const Structure st = a.get_structure();
    if ((st != Structure::DIAGONAL && st != Structure::IDENTITY) || a.is_subview()) return {};
    const DataType dt = lapack_dtype(a.get_data_type(), a.get_data_type());
    single = dt == DataType::FLOAT32 || dt == DataType::COMPLEX_FLOAT32;
    std::vector<std::complex<double>> d(std::min(a.rows(), a.cols()));
    if (d.empty() || !read_diagonal(a, d.data())) return {};
    for (auto& z : d) {
        if (single) z = std::complex<double>(std::complex<float>(z));
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return {};
    }
    return d;
}

static std::optional<DiagonalRule> diagonal_rule(const MatrixBase& a) {
    if (a.rows() != a.cols() || a.rows() == 0) return std::nullopt;
    DiagonalRule r;
    r.d = lapack_diagonal(a, r.single);
    if (r.d.empty()) return std::nullopt;
    r.dt = lapack_dtype(a.get_data_type(), a.get_data_type());
    // ?syevd, ?gesdd, ?geev and ?gelsd scale a matrix whose largest entry is below
    // sqrt(safmin) / eps or above its inverse (2^-458 / 2^458 in double, 2^-39 / 2^39 in single):
    // such a matrix takes the dense route, which rescales as LAPACK does.
    double amax = 0.0;
    for (const auto& z : r.d) amax = std::max(amax, std::abs(z));
    const double lo = r.single ? std::ldexp(1.0, -35) : std::ldexp(1.0, -450);
    const double hi = r.single ? std::ldexp(1.0, 35) : std::ldexp(1.0, 450);
    if (amax != 0.0 && (amax < lo || amax > hi)) return std::nullopt;
    return r;
}

// A DiagonalMatrix of dtype dt holding d (rounded to dt).
static std::unique_ptr<MatrixBase> diagonal_matrix_of(DataType dt, const std::vector<std::complex<double>>& d) {
    const uint64_t n = d.size();
    auto out = make_matrix(Structure::DIAGONAL, dt, n, n);
    for (uint64_t i = 0; i < n; ++i) set_complex(*out, i, i, d[i]);
    return out;
}

// x = A^-1 b for the diagonal of `r` (solve: ?getrf / ?getrs divide each row by its pivot;
// lstsq: ?gelsd's minimum-norm solution, rows whose |d_i| is at or below NumPy's cutoff
// max(m, n) eps max|d| set to 0), in the LAPACK dtype of A and b. Null when b holds inf / nan
// (the dense routes spread those through 0 * inf; NumPy's values are theirs).
static std::unique_ptr<MatrixBase> diagonal_solve(const DiagonalRule& r, const MatrixBase& b, bool least_squares) {
    const uint64_t n = r.d.size(), k = b.cols();
    if (b.rows() != n) return nullptr;
    const DataType dt = lapack_dtype(r.dt, b.get_data_type());
    auto x = convert(b, dt);  // a dense copy in dt: divided in place below
    double amax = 0.0;
    for (const auto& z : r.d) amax = std::max(amax, std::abs(z));
    const bool single = dt == DataType::FLOAT32 || dt == DataType::COMPLEX_FLOAT32;
    const double cutoff = static_cast<double>(n) * (single ? std::numeric_limits<float>::epsilon() : std::numeric_limits<double>::epsilon()) * amax;
    for (uint64_t i = 0; i < n && !least_squares; ++i)
        if (r.d[i] == std::complex<double>(0.0, 0.0))
            throw pycauset::linalg_error("Singular matrix (zero pivot at " + std::to_string(i + 1) + ")");  // ?getrf's
    bool finite = true;
    auto run = [&](auto* p) {
        using E = std::remove_pointer_t<decltype(p)>;
        for (uint64_t i = 0; i < n * k && finite; ++i)
            if (!std::isfinite(std::abs(p[i]))) finite = false;
        if (!finite) return;
        for (uint64_t i = 0; i < n; ++i) {
            E* row = p + i * k;
            if (least_squares && !(std::abs(r.d[i]) > cutoff)) {
                std::fill(row, row + k, E(0));
                continue;
            }
            if constexpr (std::is_floating_point_v<E>) {
                const E di = static_cast<E>(r.d[i].real());
                for (uint64_t j = 0; j < k; ++j) row[j] = row[j] / di;  // NumPy's values exactly
            } else {
                // The complex triangular solve multiplies by the pivot's reciprocal, formed by
                // the ratio method (NumPy's values exactly; a complex division differed in the
                // last bit in 2 of 3 cases).
                using V = typename E::value_type;
                const E di(r.d[i]);
                const V ar = di.real(), ai = di.imag();
                V ir, ii;
                if (std::abs(ai) <= std::abs(ar)) {
                    const V ratio = ai / ar, den = V(1) / (ar * (V(1) + ratio * ratio));
                    ir = den;
                    ii = -ratio * den;
                } else {
                    const V ratio = ar / ai, den = V(1) / (ai * (V(1) + ratio * ratio));
                    ir = ratio * den;
                    ii = -den;
                }
                for (uint64_t j = 0; j < k; ++j) {
                    const V br = row[j].real(), bi = row[j].imag();
                    row[j] = E(br * ir - bi * ii, br * ii + bi * ir);
                }
            }
        }
    };
    if (auto* m = dynamic_cast<DenseMatrix<double>*>(x.get())) run(m->data());
    else if (auto* m = dynamic_cast<DenseMatrix<float>*>(x.get())) run(m->data());
    else if (auto* m = dynamic_cast<DenseMatrix<std::complex<double>>*>(x.get())) run(m->data());
    else if (auto* m = dynamic_cast<DenseMatrix<std::complex<float>>*>(x.get())) run(m->data());
    else return nullptr;
    if (!finite) return nullptr;
    debug_trace::set_last(least_squares ? "lstsq.diagonal" : "solve.diagonal");
    return x;
}

// The singular values of a diagonal or identity matrix: |d_i| by descending size (the svd
// kernel's s dtype); nullptr when the rule does not apply.
static std::unique_ptr<VectorBase> diagonal_singular_values(const MatrixBase& a) {
    bool single = false;
    const auto d = lapack_diagonal(a, single);
    if (d.empty()) return nullptr;
    std::vector<double> s(d.size());
    for (size_t i = 0; i < d.size(); ++i) s[i] = single ? static_cast<double>(static_cast<float>(std::abs(d[i]))) : std::abs(d[i]);
    std::sort(s.begin(), s.end(), std::greater<double>());
    auto out = real_vector(s, single);
    debug_trace::set_last("svdvals.diagonal");
    return out;
}

static std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd_compute(
    const MatrixBase& a, bool full_matrices, bool compute_uv)
{
    if (compute_uv)
        if (const auto r = diagonal_rule(a)) {
            // ?gesdd: |d| in descending order, sorted as LAPACK sorts them (a selection sort taking
            // the first largest, so equal values can change places; NumPy's order from n = 26);
            // U the matching unit vectors, V^H carrying each entry's sign or phase.
            const uint64_t n = a.rows();
            std::vector<double> sv(n);
            std::vector<uint64_t> idx(n);
            for (uint64_t i = 0; i < n; ++i) {
                sv[i] = r->single ? static_cast<double>(lapy3(static_cast<float>(r->d[i].real()), static_cast<float>(r->d[i].imag())))
                                  : lapy3(r->d[i].real(), r->d[i].imag());
                idx[i] = i;
            }
            for (uint64_t i = 0; i + 1 < n; ++i) {
                uint64_t k = i;
                for (uint64_t j = i + 1; j < n; ++j)
                    if (sv[j] > sv[k]) k = j;
                if (k != i) {
                    std::swap(sv[i], sv[k]);
                    std::swap(idx[i], idx[k]);
                }
            }
            auto u = ObjectFactory::create_matrix(n, n, r->dt, Structure::DENSE, "");
            auto vt = ObjectFactory::create_matrix(n, n, r->dt, Structure::DENSE, "");
            for (uint64_t j = 0; j < n; ++j) {
                const std::complex<double> z = r->d[idx[j]];
                std::complex<double> ph = 1.0;
                if (sv[j] != 0.0) {
                    if (r->single) ph = std::complex<double>(std::complex<float>(z) / static_cast<float>(sv[j]));
                    else ph = z / sv[j];
                }
                set_complex(*u, idx[j], j, 1.0);
                set_complex(*vt, j, idx[j], ph);
            }
            debug_trace::set_last("svd.diagonal");
            return std::make_tuple(std::move(u), real_vector(sv, r->single), std::move(vt));
        }
    if (!compute_uv) {
        if (auto s = diagonal_singular_values(a)) {
            const DataType dt = lapack_dtype(a.get_data_type(), a.get_data_type());
            auto u = ObjectFactory::create_matrix(a.rows(), 0, dt, Structure::DENSE, "");
            auto vt = ObjectFactory::create_matrix(0, a.cols(), dt, Structure::DENSE, "");
            return std::make_tuple(std::move(u), std::move(s), std::move(vt));
        }
    }
    // The LAPACK kernel reads dense storage in a LAPACK dtype: integers/bit in float64,
    // float16 in float32, complex32 in complex64 (NumPy's rule); any structure or view is
    // written out first (complex SVD used to fall back to NumPy).
    {
        const DataType in = a.get_data_type();
        const DataType want = lapack_dtype(in, in);
        if (a.get_structure() != Structure::DENSE || in != want || !is_plain(a)) {
            return svd_compute(*convert(a, want), full_matrices, compute_uv);
        }
    }
    const uint64_t m = a.rows(), n = a.cols(), k = std::min(m, n);
    const DataType dtype = a.get_data_type();
    const DataType s_dtype = dtype == DataType::COMPLEX_FLOAT32 ? DataType::FLOAT32
                           : dtype == DataType::COMPLEX_FLOAT64 ? DataType::FLOAT64 : dtype;
    // NumPy shapes: U (m, m) and VT (n, n) when full_matrices, else (m, k) and (k, n).
    // Values only: U m x 0 and VT 0 x n tell the kernel (?gesdd job 'N').
    auto u = ObjectFactory::create_matrix(m, !compute_uv ? 0 : full_matrices ? m : k, dtype, Structure::DENSE, "");
    auto s = ObjectFactory::create_vector(k, s_dtype, Structure::VECTOR, "");
    auto vt = ObjectFactory::create_matrix(!compute_uv ? 0 : full_matrices ? n : k, n, dtype, Structure::DENSE, "");
    ComputeContext::instance().get_device()->svd(a, *u, *s, *vt);
    return std::make_tuple(std::move(u), std::move(s), std::move(vt));
}

std::unique_ptr<MatrixBase> solve(const MatrixBase& a, const MatrixBase& b, const std::string& result_file)
{
    if (a.rows() != a.cols()) {
        throw linalg_error("Last 2 dimensions of the array must be square");  // NumPy's
    }
    if (a.rows() != b.rows()) {
        throw std::invalid_argument("solve: 'b' must have the same number of rows as 'a'");
    }
    // The LAPACK kernel reads dense storage of one dtype: any structure, view or other dtype
    // is written out first (O(n^2) in front of O(n^3); every input used to fall back to NumPy
    // or read packed storage as dense).
    const DataType dt = lapack_dtype(a.get_data_type(), b.get_data_type());
    if (result_file.empty())
        if (const auto r = diagonal_rule(a))
            if (auto x = diagonal_solve(*r, b, false)) return x;
    auto ready = [dt](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && m.get_data_type() == dt && is_plain(m);
    };
    std::unique_ptr<MatrixBase> pa = ready(a) ? nullptr : convert(a, dt);
    std::unique_ptr<MatrixBase> pb = ready(b) ? nullptr : convert(b, dt);
    const MatrixBase& A = pa ? *pa : a;
    const MatrixBase& B = pb ? *pb : b;

    auto x = ObjectFactory::create_matrix(B.rows(), B.cols(), dt, Structure::DENSE, result_file);
    // Structure rule: a triangular or diagonal A is one triangular solve on its dense form, not an
    // LU. A strictly triangular A (no diagonal) is singular.
    const Structure sa = a.get_structure();
    if (sa == Structure::TRIANGULAR || sa == Structure::DIAGONAL) {
        if (sa == Structure::TRIANGULAR && !dynamic_cast<const TriangularMatrixBase&>(a).has_diagonal() && a.rows() > 0) {
            throw pycauset::linalg_error("Singular matrix");
        }
        const bool upper = sa == Structure::DIAGONAL || !a.is_transposed();
        ComputeContext::instance().get_device()->solve_triangular(A, B, *x, upper);
        return x;
    }
    ComputeContext::instance().get_device()->solve(A, B, *x);
    return x;
}

std::unique_ptr<MatrixBase> lstsq(const MatrixBase& a, const MatrixBase& b)
{
    if (a.rows() != b.rows()) {
        throw std::invalid_argument("lstsq: 'b' must have the same number of rows as 'a'");
    }
    if (const auto r = diagonal_rule(a))
        if (auto x = diagonal_solve(*r, b, true)) return x;
    // As solve: the kernel reads dense storage of one LAPACK dtype; anything else is written out.
    const DataType dt = lapack_dtype(a.get_data_type(), b.get_data_type());
    auto ready = [dt](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && m.get_data_type() == dt && is_plain(m);
    };
    std::unique_ptr<MatrixBase> pa = ready(a) ? nullptr : convert(a, dt);
    std::unique_ptr<MatrixBase> pb = ready(b) ? nullptr : convert(b, dt);
    const MatrixBase& A = pa ? *pa : a;
    const MatrixBase& B = pb ? *pb : b;
    auto x = ObjectFactory::create_matrix(A.cols(), B.cols(), dt, Structure::DENSE, "");
    ComputeContext::instance().get_device()->lstsq(A, B, *x);
    return x;
}

// Matrix inverse, as NumPy's inv computes it: solve(A, I) by LU with partial pivoting (?gesv)
// in the LAPACK dtype (solve_dtype: integers and bit in float64, float16/32 in float32, complex
// stays complex). Singular input raises. Structure rules (review Adding Operations §3):
//   identity:            (s I)^-1 = I / s, O(1)
//   diagonal:            reciprocal diagonal, O(n)
//   strictly triangular: singular by structure (zero diagonal)
//   upper triangular:    the inverse is upper triangular (partial pivoting swaps no rows of an
//                        upper triangle, so the dense solve's lower part is exactly zero)
// Replaces the per-class inverse() methods (float32/float64 dense only, a triangular one that
// called every triangle singular) and the silent NumPy fallback in Python.
static std::unique_ptr<MatrixBase> inverse_compute(const MatrixBase& a);

// Entry (i, j) of a matrix in a LAPACK dtype from a complex value (its real part for a real one).
static void set_complex(MatrixBase& m, uint64_t i, uint64_t j, std::complex<double> z) {
    visit_matrix(m, [&](auto& typed) {
        using E = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (std::is_same_v<E, float> || std::is_same_v<E, double>) typed.set(i, j, static_cast<E>(z.real()));
        else if constexpr (std::is_same_v<E, std::complex<float>> || std::is_same_v<E, std::complex<double>>)
            typed.set(i, j, E(z));
        else throw std::logic_error("set_complex: the matrix is not in a LAPACK dtype");
    });
}

std::unique_ptr<MatrixBase> inverse(const MatrixBase& a) {
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");  // NumPy's
    return derived_algebra::inverse(a, "inv", [&] { return inverse_compute(a); });
}

static std::unique_ptr<MatrixBase> inverse_compute(const MatrixBase& a) {
    const uint64_t n = a.rows();
    const DataType in = a.get_data_type();
    const DataType dt = lapack_dtype(in, in);
    const Structure st = a.get_structure();
    auto singular = []() -> std::unique_ptr<MatrixBase> { throw linalg_error("inverse: matrix is singular"); };
    if (n == 0) return make_matrix(Structure::DENSE, dt, 0, 0);

    if (st == Structure::IDENTITY) {
        const std::complex<double> s = view_value(1.0, a.get_scalar(), a.is_conjugated());
        if (s == std::complex<double>(0.0, 0.0)) return singular();
        auto out = make_matrix(Structure::IDENTITY, dt, n, n);
        out->set_scalar(1.0 / s);
        return out;
    }
    if (st == Structure::TRIANGULAR && !static_cast<const TriangularMatrixBase&>(a).has_diagonal()) return singular();
    if (st == Structure::DIAGONAL) {
        std::vector<std::complex<double>> d(n);
        if (read_diagonal(a, d.data())) {  // typed (windows of a diagonal read the general path)
            auto out = make_matrix(Structure::DIAGONAL, dt, n, n);
            for (uint64_t i = 0; i < n; ++i) {
                if (d[i] == std::complex<double>(0.0, 0.0)) return singular();
                set_complex(*out, i, i, scalar::true_divide(std::complex<double>(1.0, 0.0), d[i]));
            }
            return out;
        }
    }

    // An upper triangle with its diagonal: LAPACK ?trtri on a dense copy of its logical values (in
    // the LAPACK dtype), the upper part packed. Through solve(A, I) (trsm on n right-hand sides)
    // n = 2000 took 92 ms, trtri ~28. The same singular cases: a zero on the diagonal.
    if (st == Structure::TRIANGULAR && !a.is_transposed() && !a.is_subview()) {
        auto d = convert(a, dt);
        ComputeContext::instance().get_device()->triangular_inverse(*d);
        return pack_as(*d, Structure::TRIANGULAR, /*has_diagonal=*/true);
    }
    auto eye = make_matrix(Structure::DENSE, dt, n, n);
    for (uint64_t i = 0; i < n; ++i) set_complex(*eye, i, i, 1.0);
    auto x = solve(a, *eye, "");

    if (st == Structure::TRIANGULAR && !a.is_transposed() && !a.is_subview()) {
        return pack_as(*x, Structure::TRIANGULAR, /*has_diagonal=*/true);  // upper part, typed
    }
    return x;
}

// Exact symmetry test for real matrices (no tolerance: a "nearly symmetric" matrix is
// treated as general, which is always correct, just slower).
static bool is_exactly_symmetric(const MatrixBase& a) {
    if (a.rows() != a.cols()) return false;
    const DataType dt = a.get_data_type();
    if (is_complex_dtype(dt)) {
        return false;
    }
    if (a.get_structure() == Structure::SYMMETRIC || a.get_structure() == Structure::IDENTITY ||
        a.get_structure() == Structure::DIAGONAL) {
        return true;
    }
    const uint64_t n = a.rows();
    for (uint64_t i = 0; i < n; ++i) {
        for (uint64_t j = i + 1; j < n; ++j) {
            if (a.get_element_as_double(i, j) != a.get_element_as_double(j, i)) return false;
        }
    }
    return true;
}

// Exact antisymmetry test for real matrices (A == -A^T, the diagonal 0): the class
// (AntiSymmetricMatrix, a lazy C - C^T), or every element of a dense one. No tolerance.
static bool is_exactly_antisymmetric(const MatrixBase& a) {
    if (a.rows() != a.cols() || is_complex_dtype(a.get_data_type())) return false;
    if (a.get_structure() == Structure::ANTISYMMETRIC && !a.is_subview()) return true;
    if (a.get_structure() != Structure::DENSE && !a.is_subview()) return false;
    const uint64_t n = a.rows();
    for (uint64_t i = 0; i < n; ++i) {
        if (a.get_element_as_double(i, i) != 0.0) return false;
        for (uint64_t j = i + 1; j < n; ++j)
            if (a.get_element_as_double(i, j) != -a.get_element_as_double(j, i)) return false;
    }
    // Integers past 2**53 compare equal as doubles (2**62 + 1 against -2**62): the exact check.
    return !is_signed_int_dtype(a.get_data_type()) || has_structure(a, Structure::ANTISYMMETRIC, 0.0, 0.0);
}

// The iterative eigen entries take real input only: their kernels read stored values as
// double (complex input lost its imaginary part or failed inside).
static void require_real(const MatrixBase& a, const char* op) {
    if (is_complex_dtype(a.get_data_type())) {
        throw dtype_error(std::string(op) + ": real matrices only (bool, integer, float); got " +
                                dtype_name(a.get_data_type()));
    }
}

// Exact skew-symmetry test (A == -A^T, element by element: a guess may not decide which
// algorithm's answer is returned). The skew kernels read one triangle, so a symmetric input
// gave imaginary eigenvalues for a real spectrum.
static void require_skew(const MatrixBase& a, const char* op) {
    const uint64_t n = a.rows();
    // nan is not a skew-symmetry failure (nan != -nan): say what it is (round 26).
    auto no_nan = [&](uint64_t i, uint64_t j, double x) {
        if (std::isnan(x))
            throw std::invalid_argument(std::string(op) + ": the matrix holds nan (A[" + std::to_string(i) + ", " +
                                        std::to_string(j) + "]); its eigenvalues are undefined");
    };
    for (uint64_t i = 0; i < n; ++i) {
        no_nan(i, i, a.get_element_as_double(i, i));
        for (uint64_t j = i + 1; j < n; ++j) {
            no_nan(i, j, a.get_element_as_double(i, j));
            no_nan(j, i, a.get_element_as_double(j, i));
        }
    }
    for (uint64_t i = 0; i < n; ++i) {
        if (a.get_element_as_double(i, i) != 0.0) {
            throw std::invalid_argument(std::string(op) + ": the matrix is not skew-symmetric (A[" +
                                        std::to_string(i) + ", " + std::to_string(i) + "] != 0)");
        }
        for (uint64_t j = i + 1; j < n; ++j) {
            if (a.get_element_as_double(i, j) != -a.get_element_as_double(j, i)) {
                throw std::invalid_argument(std::string(op) + ": the matrix is not skew-symmetric (A[" +
                                            std::to_string(i) + ", " + std::to_string(j) + "] != -A[" +
                                            std::to_string(j) + ", " + std::to_string(i) + "])");
            }
        }
    }
    // Integers past 2**53 compare equal as doubles (2**62 + 1 against -2**62): the exact check.
    if (is_signed_int_dtype(a.get_data_type()) && !has_structure(a, Structure::ANTISYMMETRIC, 0.0, 0.0))
        throw std::invalid_argument(std::string(op) +
                                    ": the matrix is not skew-symmetric (A[i, j] != -A[j, i] for integer values that "
                                    "differ past 2**53, where float64 rounds them equal)");
}

// The Pauli-Jordan operator iD = i a (C - C^T) is complex but i times a real matrix, which the
// iterative and skew solvers take (half the memory; their kernels read real values). For a
// complex closure whose every value is i times a real one (decided from its constants and view,
// exactly), the real closure B with the same bits and iD = i B; null otherwise. Its eigenpairs
// are B's with the eigenvalues times i (the maintainer: top-k must work on iD).
static std::unique_ptr<MatrixBase> imaginary_closure_as_real(const MatrixBase& a) {
    if (a.is_subview() || a.rows() != a.cols()) return nullptr;
    const auto* c = dynamic_cast<const BitClosure<std::complex<double>>*>(&a);
    if (!c || c->is_materialized()) {
        // A stored complex antisymmetric matrix (iD computed, or built from values) whose every
        // real part is exactly 0: its imaginary parts as a real antisymmetric matrix (read once).
        // Its storage placed as any result's (RAM, or a temporary file when large); read a row at a
        // time (an element at a time took 7 s at n = 20,000) and written straight into the packed
        // rows (row i holds columns i..n-1).
        if (a.get_structure() != Structure::ANTISYMMETRIC || !is_complex_dtype(a.get_data_type())) return nullptr;
        const uint64_t n = a.rows();
        auto b = std::make_unique<SymmetricMatrix<double>>(n, std::string(), Structure::ANTISYMMETRIC);
        char* base = reinterpret_cast<char*>(b->data());
        std::vector<std::complex<double>> row(n);
        for (uint64_t i = 0; i < n; ++i) {
            if (!read_rows(a, i, i + 1, row.data()))
                for (uint64_t j = i; j < n; ++j) row[j] = a.get_element_as_complex(i, j);
            double* dst = reinterpret_cast<double*>(base + b->get_row_offset(i));  // dst[j - i] is (i, j)
            dst[0] = 0.0;
            for (uint64_t j = i + 1; j < n; ++j) {
                const std::complex<double> z = row[j];
                if (z.real() != 0.0 || !std::isfinite(z.imag())) return nullptr;
                dst[j - i] = z.imag();
            }
        }
        return b;
    }
    const std::complex<double> one = view_value(c->one(), a.get_scalar(), a.is_conjugated());
    const std::complex<double> zero = view_value(c->zero(), a.get_scalar(), a.is_conjugated());
    if (one.real() != 0.0 || zero != std::complex<double>(0.0, 0.0) || !std::isfinite(one.imag())) return nullptr;
    // A transposed antisymmetric closure is its negative (C - C^T)^T = -(C - C^T).
    const double unit = (a.is_transposed() && c->sign() < 0) ? -one.imag() : one.imag();
    return std::make_unique<BitClosure<double>>(a.rows(), c->bits().shared_mapper(), c->sign(), unit, 0.0);
}

// i w as a complex128 vector (the eigenvalues of iD = i B from B's).
static std::unique_ptr<VectorBase> times_i(const VectorBase& w, const std::string& result_file) {
    const uint64_t k = w.size();
    std::vector<std::complex<double>> x(k);
    if (k && !read_rows(*as_row_matrix(w), 0, 1, x.data()))
        for (uint64_t i = 0; i < k; ++i) x[i] = w.get_element_as_complex(i);
    auto out = ObjectFactory::create_vector(k, DataType::COMPLEX_FLOAT64, Structure::VECTOR, result_file);
    auto& d = dynamic_cast<DenseVector<std::complex<double>>&>(*out);
    for (uint64_t i = 0; i < k; ++i) d.data()[i] = std::complex<double>(0.0, 1.0) * x[i];
    return out;
}

// The k eigenvalues of largest magnitude, through matrix-vector products only (CpuSolver::
// eigvals_arnoldi). Structure rule there, next to the result order it shares: a triangular,
// diagonal or identity matrix (no window, every element finite) gives its diagonal entries,
// exactly, with no iteration. The zero matrix gives zeros (its Krylov start is 0 / 0).
std::unique_ptr<VectorBase> eigvals_arnoldi(
    const MatrixBase& a,
    int k,
    int m,
    double tol,
    const std::string& result_file
) {
    // (m = 0 is the engine's default; the Python layer passes it for m=None and refuses m=0.)
    if (k <= 0) throw std::invalid_argument("eigvals_arnoldi: k must be positive, got " + std::to_string(k));
    if (m < 0) throw std::invalid_argument("eigvals_arnoldi: m must be positive, got " + std::to_string(m));
    // tol <= 0 or nan ran every restart and reported "did not converge".
    if (!(tol > 0.0) || !(tol < 1.0)) {  // (as eig_topk: tol >= 1 proves nothing)
        throw std::invalid_argument("eigvals_arnoldi: tol must be in (0, 1), got " + std::to_string(tol));
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eigvals_arnoldi: matrix must be square");
    }
    if (const auto b = imaginary_closure_as_real(a)) return times_i(*eigvals_arnoldi(*b, k, m, tol, ""), result_file);
    require_real(a, "eigvals_arnoldi");

    // Symmetric input -> real eigenvalues (float64 output); otherwise complex128. Symmetric and
    // antisymmetric input (Pauli-Jordan's D) take the block Krylov-Schur solver, everything else
    // Arnoldi. Both are decided exactly (the class, then an element check).
    const bool symmetric = is_exactly_symmetric(a);
    const bool skew = !symmetric && is_exactly_antisymmetric(a);
    auto out = ObjectFactory::create_vector(static_cast<uint64_t>(k),
                                            symmetric ? DataType::FLOAT64 : DataType::COMPLEX_FLOAT64,
                                            Structure::VECTOR, result_file);
    ComputeContext::instance().get_device()->eigvals_arnoldi(a, *out, k, m, tol, skew);
    return out;
}

// A complex matrix whose every value is real (`factor` 1) or i times a real one (`factor` i), not a
// closure: its real or imaginary parts as a new real matrix, read once (a dense iD built from
// values, 1j * K); null when it has both (or a non-finite part). The top-k solvers work in real
// arithmetic.
static std::unique_ptr<MatrixBase> complex_as_real(const MatrixBase& a, std::complex<double>& factor) {
    const uint64_t n = a.rows(), m = a.cols();
    auto out = ObjectFactory::create_matrix(n, m, DataType::FLOAT64, Structure::DENSE, "");
    auto& d = dynamic_cast<DenseMatrix<double>&>(*out);
    std::vector<std::complex<double>> row(m);
    bool real = true, imag = true;
    for (uint64_t i = 0; i < n && (real || imag); ++i) {
        if (!read_rows(a, i, i + 1, row.data()))
            for (uint64_t j = 0; j < m; ++j) row[j] = a.get_element_as_complex(i, j);
        double* r = d.data() + i * m;
        for (uint64_t j = 0; j < m; ++j) {
            const std::complex<double> z = row[j];
            if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return nullptr;
            real = real && z.imag() == 0.0;
            imag = imag && z.real() == 0.0;
            // (Values stored while both were possible are 0 either way.)
            r[j] = real ? z.real() : z.imag();
        }
    }
    if (real) {
        factor = std::complex<double>(1.0, 0.0);
        return out;
    }
    if (imag) {
        factor = std::complex<double>(0.0, 1.0);
        return out;
    }
    return nullptr;
}

// The k eigenpairs of largest magnitude through matrix-vector products only: eigh / eigvalsh
// (`hermitian`) and eig / eigvals with k. The same solvers as eigvals_arnoldi (CpuSolver::
// eig_topk): the matrix is never copied, so it can be file-backed or a lazy closure over the
// causal bits; the memory is the solver's basis (about 2k vectors of length n) and the n x k
// result. Hermitian: a real matrix that is exactly symmetric, or iD = i B with B real
// antisymmetric (the Pauli-Jordan operator); real values, float64 vectors for a real matrix and
// complex128 for iD. General: any real matrix, or iD / i(C + C^T); complex128 values and vectors.
// `vectors` false: the values only (the second result is null).
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_topk(
    const MatrixBase& a,
    int k,
    int m,
    double tol,
    bool vectors,
    bool hermitian,
    const std::string& result_file
) {
    const char* op = hermitian ? (vectors ? "eigh" : "eigvalsh") : (vectors ? "eig" : "eigvals");
    if (k <= 0) throw std::invalid_argument(std::string(op) + ": k must be positive, got " + std::to_string(k));
    if (m < 0) throw std::invalid_argument(std::string(op) + ": m must be positive, got " + std::to_string(m));
    // (tol >= 1 returned values that were not eigenvalues: a residual as large as |w| proves nothing.)
    if (!(tol > 0.0) || !(tol < 1.0)) throw std::invalid_argument(std::string(op) + ": tol must be in (0, 1), got " + std::to_string(tol));
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    const uint64_t n = a.rows();
    if (static_cast<uint64_t>(k) > n)
        throw std::invalid_argument(std::string(op) + ": k (" + std::to_string(k) + ") exceeds the matrix size (" +
                                    std::to_string(n) + ")");

    // iD = i B: B's eigenpairs, the values times i. Hermitian needs B antisymmetric. A complex
    // matrix held as values (not a closure) is i B or B when all its values are imaginary or real.
    std::complex<double> factor(1.0, 0.0);
    std::unique_ptr<MatrixBase> b = imaginary_closure_as_real(a);
    if (b) factor = std::complex<double>(0.0, 1.0);
    else if (is_complex_dtype(a.get_data_type())) {
        b = complex_as_real(a, factor);
        if (!b)
            throw dtype_error(std::string(op) + " with k: real matrices, or complex ones whose values are all real or "
                              "all imaginary (the Pauli-Jordan iD = i times a real antisymmetric matrix): the solver "
                              "works in real arithmetic; this " + dtype_name(a.get_data_type()) +
                              " matrix has both (or an inf or nan). Without k: all the eigenpairs");
    }
    const bool times_i = factor.imag() != 0.0;
    const MatrixBase& src = b ? *b : a;
    // (Decided separately: the zero matrix is both, and iD = 0, the Pauli-Jordan matrix of a set
    // with no relation, is Hermitian. It said "not Hermitian".)
    const bool symmetric = is_exactly_symmetric(src);
    const bool antisymmetric = is_exactly_antisymmetric(src);
    const bool skew = !symmetric && antisymmetric;
    if (hermitian && (times_i ? !antisymmetric : !symmetric))
        throw std::invalid_argument(
            std::string(op) + " with k: the matrix is not " +
            (times_i ? "Hermitian (it is i times a real matrix that is not antisymmetric)"
                     : b ? "Hermitian (its values are real, and it is not exactly symmetric)" : "exactly symmetric") +
            "; the top-k solver reads the whole matrix, not one triangle (eig / eigvals with k for a general one)");
    const auto kind = symmetric ? CpuSolver::TopkKind::Symmetric
                      : skew    ? CpuSolver::TopkKind::Antisymmetric
                                : CpuSolver::TopkKind::General;
    const DataType vdt = hermitian ? DataType::FLOAT64 : DataType::COMPLEX_FLOAT64;
    const DataType edt = hermitian && !times_i ? DataType::FLOAT64 : DataType::COMPLEX_FLOAT64;
    auto w = ObjectFactory::create_vector(static_cast<uint64_t>(k), vdt, Structure::VECTOR,
                                          result_file.empty() || !vectors ? result_file : result_file + "_vals");
    std::unique_ptr<MatrixBase> v;
    if (vectors)
        v = ObjectFactory::create_matrix(n, static_cast<uint64_t>(k), edt, Structure::DENSE,
                                         result_file.empty() ? "" : result_file + "_vecs");
    ComputeContext::instance().get_device()->eig_topk(src, *w, v.get(), k, m, tol, kind, factor, op);
    return std::make_pair(std::move(w), std::move(v));
}

std::unique_ptr<VectorBase> eigvals_skew(
    const MatrixBase& a,
    int k,
    const std::string& result_file
) {
    if (k <= 0) {
        throw std::invalid_argument("eigvals_skew: k must be positive");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eigvals_skew: matrix must be square");
    }
    if (const auto b = imaginary_closure_as_real(a); b && b->get_structure() == Structure::ANTISYMMETRIC)
        return times_i(*eigvals_skew(*b, k, ""), result_file);
    require_real(a, "eigvals_skew");
    require_skew(a, "eigvals_skew");

    const uint64_t n = a.rows();
    const int kk = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(k), n));
    auto out = ObjectFactory::create_vector(static_cast<uint64_t>(kk), DataType::COMPLEX_FLOAT64, Structure::VECTOR, result_file);
    if (kk > 0) ComputeContext::instance().get_device()->eigvals_skew(a, *out, kk);  // 0 x 0: empty
    return out;
}

std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_skew(
    const MatrixBase& a,
    int k,
    const std::string& result_file
) {
    if (k <= 0) {
        throw std::invalid_argument("eig_skew: k must be positive");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eig_skew: matrix must be square");
    }
    if (const auto b = imaginary_closure_as_real(a); b && b->get_structure() == Structure::ANTISYMMETRIC) {
        auto wv = eig_skew(*b, k, result_file);
        return std::make_pair(times_i(*wv.first, result_file.empty() ? "" : result_file + "_vals"), std::move(wv.second));
    }
    require_real(a, "eig_skew");
    require_skew(a, "eig_skew");

    const uint64_t n = a.rows();
    const int kk = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(k), n));
    auto w = ObjectFactory::create_vector(static_cast<uint64_t>(kk), DataType::COMPLEX_FLOAT64, Structure::VECTOR, result_file.empty() ? "" : result_file + "_vals");
    auto v = ObjectFactory::create_matrix(n, static_cast<uint64_t>(kk), DataType::COMPLEX_FLOAT64, Structure::DENSE, result_file.empty() ? "" : result_file + "_vecs");

    if (kk > 0) ComputeContext::instance().get_device()->eig_skew(a, *w, *v, kk);  // 0 x 0: empty
    return std::make_pair(std::move(w), std::move(v));
}

// |x| of every element of a (any dtype, structure, view) as a dense row-major float64 buffer,
// through the shared typed reader (convert in float64 or complex128).
static std::vector<double> abs_values(const MatrixBase& a) {
    const DataType dt = a.get_data_type();
    const bool cplx = is_complex_dtype(dt);
    auto d = convert(a, cplx ? DataType::COMPLEX_FLOAT64 : DataType::FLOAT64);
    const uint64_t total = a.rows() * a.cols();
    std::vector<double> out(total);
    // In parallel blocks: |z| of a complex value is a hypot, ~10 ns (one thread: the 1-norm of
    // 10^5 complex128 took 1.8 ms, NumPy 0.2).
    double* o = out.data();
    if (cplx) {
        const auto* p = static_cast<const DenseMatrix<std::complex<double>>&>(*d).data();
        ParallelBlocks(total, 16, [p, o](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) o[i] = std::abs(p[i]);
        });
    } else {
        const auto* p = static_cast<const DenseMatrix<double>&>(*d).data();
        for (uint64_t i = 0; i < total; ++i) o[i] = std::abs(p[i]);
    }
    return out;
}

static std::vector<double> singular_values(const MatrixBase& a) {
    auto s = std::get<1>(svd(a, false, false));
    std::vector<double> out(s->size());
    for (uint64_t i = 0; i < s->size(); ++i) out[i] = s->get_element_as_double(i);
    return out;
}

// Rows [i0, i1) of a's logical values into buf (cols wide): the row reader, else the element
// accessor (windows of structured classes, lazy closures).
template <typename V>
static void read_logical_rows(const MatrixBase& a, bool readable, uint64_t i0, uint64_t i1, V* buf) {
    if (readable && read_rows(a, i0, i1, buf)) return;
    const uint64_t n = a.cols();
    for (uint64_t i = i0; i < i1; ++i)
        for (uint64_t j = 0; j < n; ++j) {
            if constexpr (std::is_same_v<V, double>) buf[(i - i0) * n + j] = a.get_element_as_double(i, j);
            else buf[(i - i0) * n + j] = a.get_element_as_complex(i, j);
        }
}

// The sums of |a_ij| along each row (cols false: the inf norms) or each column (the 1 norms),
// in double precision, every sum taken in index order (row sums over j, column sums over i):
// the values of the serial loop over a dense float64 / complex128 copy it replaces (n = 4097:
// 120-320 ms, 3-12x NumPy; two copies of the matrix and one thread). Blocks of rows are read in
// parallel; row sums are per row, column sums per column range, both on the pool.
template <typename V>
static std::vector<double> abs_line_sums(const MatrixBase& a, bool cols) {
    const uint64_t m = a.rows(), n = a.cols();
    const bool readable = rows_readable(a);
    std::vector<double> sums(cols ? n : m, 0.0);
    // 2^19 values a block (8 MB complex): the rows of a block, read on the pool in tiles.
    const uint64_t block = std::clamp<uint64_t>((uint64_t{1} << 19) / n, 1, m);
    core::PoolScratch<V> buf(block * n);
    // At least 64 items a loop (ParallelFor runs fewer than 32 on the calling thread).
    const uint64_t tile_rows = std::max<uint64_t>(1, block / 64);
    const uint64_t col_chunk = std::max<uint64_t>(16, (n + 63) / 64);
    for (uint64_t b0 = 0; b0 < m; b0 += block) {
        const uint64_t b1 = std::min(m, b0 + block);
        const uint64_t tiles = (b1 - b0 + tile_rows - 1) / tile_rows;
        ParallelFor(0, tiles, [&](size_t t) {
            const uint64_t i0 = b0 + t * tile_rows, i1 = std::min(b1, i0 + tile_rows);
            V* rows = buf.get() + (i0 - b0) * n;
            read_logical_rows(a, readable, i0, i1, rows);
            if (cols) return;
            for (uint64_t i = i0; i < i1; ++i) {
                const V* row = rows + (i - i0) * n;
                double acc = 0.0;
                for (uint64_t j = 0; j < n; ++j) acc += std::abs(row[j]);
                sums[i] = acc;
            }
        });
        if (!cols) continue;
        // Each column's running sum gains this block's rows in order.
        ParallelFor(0, (n + col_chunk - 1) / col_chunk, [&](size_t c) {
            const uint64_t j0 = c * col_chunk, j1 = std::min(n, j0 + col_chunk);
            for (uint64_t i = b0; i < b1; ++i) {
                const V* row = buf.get() + (i - b0) * n;
                for (uint64_t j = j0; j < j1; ++j) sums[j] += std::abs(row[j]);
            }
        });
    }
    return sums;
}

// NumPy's matrix norms: 'fro', 'nuc', 2 / -2 (largest / smallest singular value), 1 / -1
// (max / min column sum of |a|), inf / -inf (max / min row sum). Computed in double precision.
static double matrix_norm_compute(const MatrixBase& a, const std::string& ord) {
    // A diagonal or identity (not a window) with finite values: its singular values are the
    // |d_i| (n reads; the SVD of the n x n matrix took 6 s at n = 4000, fro read n^2). Non-finite
    // values keep the general path (NumPy's SVD refuses them).
    if ((a.get_structure() == Structure::DIAGONAL || a.get_structure() == Structure::IDENTITY) && !a.is_subview() &&
        (ord == "fro" || ord == "nuc" || ord == "2" || ord == "-2")) {
        std::vector<std::complex<double>> d(std::min(a.rows(), a.cols()));
        if (!read_diagonal(a, d.data()))
            for (uint64_t i = 0; i < d.size(); ++i) d[i] = a.get_element_as_complex(i, i);
        // (Single-precision input is decomposed in single precision, as NumPy's: |d_i| rounded to
        // float32, as LAPACK's complex64 SVD gives it.)
        const DataType ddt = a.get_data_type();
        const bool single = ddt == DataType::FLOAT32 || ddt == DataType::FLOAT16 || ddt == DataType::COMPLEX_FLOAT32 ||
                            ddt == DataType::COMPLEX_FLOAT16;
        std::vector<double> s(d.size());
        for (size_t i = 0; i < d.size(); ++i) s[i] = single ? static_cast<double>(static_cast<float>(std::abs(d[i]))) : std::abs(d[i]);
        if (std::all_of(s.begin(), s.end(), [](double x) { return std::isfinite(x); })) {
            debug_trace::set_last("norm.diagonal");
            if (s.empty()) {
                if (ord == "-2") throw std::invalid_argument("norm: zero-size array to reduction operation minimum which has no identity");
                return 0.0;
            }
            if (ord == "fro") {
                double q = 0.0;
                for (double x : s) q += x * x;
                return std::sqrt(q);
            }
            if (ord == "nuc") return std::accumulate(s.begin(), s.end(), 0.0);
            return ord == "2" ? *std::max_element(s.begin(), s.end()) : *std::min_element(s.begin(), s.end());
        }
    }
    if (ord == "fro") return norm(a);
    if (ord == "nuc" || ord == "2" || ord == "-2") {
        const auto s = singular_values(a);
        // NumPy: the largest (and the sum) of no singular values is 0; the smallest raises
        // (every order raised).
        if (s.empty()) {
            if (ord == "-2") throw std::invalid_argument("norm: zero-size array to reduction operation minimum which has no identity");
            return 0.0;
        }
        if (ord == "nuc") return std::accumulate(s.begin(), s.end(), 0.0);
        return ord == "2" ? *std::max_element(s.begin(), s.end()) : *std::min_element(s.begin(), s.end());
    }
    const bool cols = ord == "1" || ord == "-1";
    if (!cols && ord != "inf" && ord != "-inf") throw std::invalid_argument("norm: invalid norm order '" + ord + "' for matrices");
    const uint64_t m = a.rows(), n = a.cols();
    if (m == 0 || n == 0) {
        // NumPy: the max of no sums is 0, the min raises; a sum over an empty axis is 0.
        const uint64_t reduced = cols ? n : m;  // the sums ord 1 / -1 (inf / -inf) take the max / min over
        if (ord[0] == '-' && reduced == 0)
            throw std::invalid_argument("norm: zero-size array to reduction operation minimum which has no identity");
        return 0.0;
    }
    // A diagonal or identity (not a window): each line's sum is |d_i| (the zeros add nothing),
    // 0 past the diagonal of a rectangular identity: n reads. The line sums read all n^2
    // elements: a 10^6 diagonal ran for half an hour.
    const Structure st = a.get_structure();
    std::vector<double> sums;
    if ((st == Structure::DIAGONAL || st == Structure::IDENTITY) && !a.is_subview()) {
        sums.assign(cols ? n : m, 0.0);
        std::vector<std::complex<double>> d(std::min(m, n));
        if (!read_diagonal(a, d.data()))
            for (uint64_t i = 0; i < d.size(); ++i) d[i] = a.get_element_as_complex(i, i);
        for (uint64_t i = 0; i < d.size(); ++i)
            sums[i] = is_complex_dtype(a.get_data_type()) ? std::abs(d[i]) : std::abs(d[i].real());
        debug_trace::set_last("norm.diagonal");
    } else {
        sums = is_complex_dtype(a.get_data_type()) ? abs_line_sums<std::complex<double>>(a, cols) : abs_line_sums<double>(a, cols);
    }
    const bool largest = ord == "1" || ord == "inf";
    // NumPy's max / min propagate nan (std::max_element skipped it unless it came first: the
    // 1-norm of a matrix with a nan column was finite; found by the composition sweep).
    if (std::any_of(sums.begin(), sums.end(), [](double x) { return std::isnan(x); })) return std::nan("");
    return largest ? *std::max_element(sums.begin(), sums.end()) : *std::min_element(sums.begin(), sums.end());
}

double matrix_norm(const MatrixBase& a, const std::string& ord) {
    return derived_algebra::scalar<double>(a, derived_algebra::Rule::Norm, "norm", ord, [&] {
        if (!view_rounds_values(a)) return matrix_norm_compute(a, ord);
        // The view's values rounded to its dtype: a diagonal or identity kept in its class (n
        // values; written out it was n x n, 1.1 GB at n = 12000 for a norm).
        const Structure st = a.get_structure();
        if ((st == Structure::DIAGONAL || st == Structure::IDENTITY) && !a.is_subview()) {
            auto kept = convert(a, a.get_data_type(), Keep::Structure);
            if (kept && is_plain(*kept) && (kept->get_structure() == Structure::DIAGONAL || kept->get_structure() == Structure::IDENTITY))
                return matrix_norm_compute(*kept, ord);
        }
        return matrix_norm_compute(*write_out(a), ord);
    });
}

// NumPy's vector norms: p = inf (max |x|), -inf (min |x|), 0 (count of non-zeros), otherwise
// (sum |x|^p)^(1/p). Computed in double precision.
double vector_norm(const VectorBase& v, double p) {
    // A half / single view's values are rounded (VERIFY 197: `float16 [2, 3] * 65504` reads inf,
    // its norm was 236178), as the matrix norms.
    std::shared_ptr<const MatrixBase> row(as_row_matrix(v));
    if (view_rounds_values(*row)) row = write_out(*row);
    const auto x = abs_values(*row);
    if (std::isinf(p)) {
        // NumPy 2.4: the largest |x| of nothing is 0, the smallest raises (it raised for both).
        if (x.empty()) {
            if (p < 0) throw std::invalid_argument("norm: zero-size array to reduction operation minimum which has no identity");
            return 0.0;
        }
        if (std::any_of(x.begin(), x.end(), [](double t) { return std::isnan(t); })) return std::nan("");  // as NumPy's max
        return p > 0 ? *std::max_element(x.begin(), x.end()) : *std::min_element(x.begin(), x.end());
    }
    if (p == 0) return static_cast<double>(std::count_if(x.begin(), x.end(), [](double t) { return t != 0.0; }));
    if (p == 2) return norm(v);
    // Blocks of 2^14 fixed by the length, in parallel, their sums added in order (deterministic,
    // whatever the thread count). One thread took 15-31 ms for 10^6 float32 / complex64 values
    // with ord -1, 0.5 or 3 (a pow each), NumPy 1-3.
    constexpr uint64_t kBlock = uint64_t{1} << 14;
    const uint64_t blocks = (x.size() + kBlock - 1) / kBlock;
    std::vector<double> part(blocks, 0.0);
    const double* xs = x.data();
    const uint64_t len = x.size();
    ParallelFor(0, blocks, [&part, xs, len, p](size_t b) {
        const uint64_t i0 = b * kBlock, i1 = std::min(len, i0 + kBlock);
        double a = 0;
        if (p == 1)
            for (uint64_t i = i0; i < i1; ++i) a += xs[i];
        else if (p == 0.5)  // NumPy's power takes sqrt for 0.5 and 1 / x for -1
            for (uint64_t i = i0; i < i1; ++i) a += std::sqrt(xs[i]);
        else if (p == -1)
            for (uint64_t i = i0; i < i1; ++i) a += 1.0 / xs[i];
        else
            for (uint64_t i = i0; i < i1; ++i) a += std::pow(xs[i], p);
        part[b] = a;
    });
    double acc = 0;
    for (const double t : part) acc += t;
    // The root as NumPy's power takes it: a square for p = 1/2, sqrt for 2, 1 / x for -1 (MSVC's
    // pow(1.34e154, 2) was inf where the square is 1.7976931348623155e308).
    const double q = 1.0 / p;
    if (p == 1) return acc;
    if (q == 2) return acc * acc;
    if (q == 0.5) return std::sqrt(acc);
    if (q == -1) return 1.0 / acc;
    return std::pow(acc, q);
}

// NumPy's matrix_rank: singular values above tol; tol < 0 means NumPy's default
// max(s) * max(m, n) * eps (eps of the SVD's precision).
static int64_t matrix_rank_compute(const MatrixBase& a, double tol) {
    if (a.rows() == 0 || a.cols() == 0) return 0;
    const auto s = singular_values(a);
    if (tol < 0) {
        const bool single = lapack_dtype(a.get_data_type(), a.get_data_type()) == DataType::FLOAT32 ||
                            lapack_dtype(a.get_data_type(), a.get_data_type()) == DataType::COMPLEX_FLOAT32;
        const double eps = single ? std::numeric_limits<float>::epsilon() : std::numeric_limits<double>::epsilon();
        tol = *std::max_element(s.begin(), s.end()) * static_cast<double>(std::max(a.rows(), a.cols())) * eps;
    }
    return std::count_if(s.begin(), s.end(), [tol](double t) { return t > tol; });
}

int64_t matrix_rank(const MatrixBase& a, double tol) {
    char p[32];
    std::snprintf(p, sizeof p, "%a", tol);
    return derived_algebra::scalar<int64_t>(a, derived_algebra::Rule::Rank, "rank", p, [&] { return matrix_rank_compute(a, tol); });
}

// Eigen decompositions, NumPy's eig / eigvals / eigh / eigvalsh: any dtype, structure and view
// in the LAPACK dtype (float16 and float32 in single precision, as NumPy). eig: complex
// eigenvalues and right eigenvectors (?geev); eigh: real ascending eigenvalues of the lower
// triangle (?syevd / ?heevd) and eigenvectors in the input's LAPACK dtype.
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_compute(const MatrixBase& in);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig(const MatrixBase& in) {
    require_square(in, "eig");
    return cached_pair(in, "eig", [&] { return eig_compute(in); });
}
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_compute(const MatrixBase& in) {
    if (const auto r = diagonal_rule(in)) {
        // ?geev: the diagonal in its order, unit eigenvectors (diagonal_rule).
        const uint64_t n = in.rows();
        const DataType cdt = complex_dtype(r->dt);
        auto w = ObjectFactory::create_vector(n, cdt, Structure::VECTOR, "");
        if (auto* wd = dynamic_cast<DenseVector<std::complex<double>>*>(w.get())) std::copy(r->d.begin(), r->d.end(), wd->data());
        else if (auto* wf = dynamic_cast<DenseVector<std::complex<float>>*>(w.get()))
            for (uint64_t i = 0; i < n; ++i) wf->data()[i] = std::complex<float>(r->d[i]);
        else throw std::logic_error("eig: unexpected eigenvalue vector");
        debug_trace::set_last("eig.diagonal");
        return std::make_pair(std::move(w), make_matrix(Structure::IDENTITY, cdt, n, n));
    }
    DataType dt;
    auto h = lapack_input(in, dt);
    const uint64_t n = in.rows();
    auto w = ObjectFactory::create_vector(n, complex_dtype(dt), Structure::VECTOR, "");
    auto v = ObjectFactory::create_matrix(n, n, complex_dtype(dt), Structure::DENSE, "");
    ComputeContext::instance().get_device()->eig(h ? *h : in, *w, *v);
    return std::make_pair(std::move(w), std::move(v));
}

static std::unique_ptr<VectorBase> eigvals_compute(const MatrixBase& in) {
    require_square(in, "eigvals");
    // Structure rule: a triangular (either orientation), diagonal or identity matrix's
    // eigenvalues are its diagonal entries, exactly (?geev returns them rounded, in its own order
    // for a lower triangle; NumPy does not order them either), in ?geev's result dtype: single
    // precision rounds them as the LAPACK input conversion would. The dense solve took 1.3-16 ms
    // at n = 384 (NumPy's 0.8-3).
    {
        const Structure st = in.get_structure();
        const std::complex<double> f = in.get_scalar();
        // (Any inf / nan element raises, as NumPy and the dense solve: an O(n^2) scan of the
        // logical elements of a float or complex triangle, which is still far below O(n^3).
        // A diagonal or identity matrix has no other elements than its diagonal's, which
        // `diagonal_finite` checks: the scan of its rows was the whole cost, 0.64-1.3 ms at
        // n = 384, NumPy 0.5-0.9.)
        const bool int_values = is_integer_or_bit(in.get_data_type());
        auto finite = [](std::complex<double> z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); };
        auto all_finite = [&]() {
            if (!finite(f)) return false;
            if (int_values || st != Structure::TRIANGULAR) return true;
            const uint64_t rows = in.rows(), cols = in.cols();
            std::vector<std::complex<double>> buf(cols);
            for (uint64_t i = 0; i < rows; ++i) {
                if (!read_rows(in, i, i + 1, buf.data())) return false;
                for (const auto& z : buf)
                    if (!finite(z)) return false;
            }
            return true;
        };
        auto diagonal_finite = [&](const std::vector<std::complex<double>>& d) {
            return int_values || std::all_of(d.begin(), d.end(), finite);
        };
        if ((st == Structure::TRIANGULAR || st == Structure::DIAGONAL || st == Structure::IDENTITY) && !in.is_subview() &&
            all_finite()) {
            const uint64_t n = in.rows();
            std::vector<std::complex<double>> d(n);
            if (n == 0 || (read_diagonal(in, d.data()) && diagonal_finite(d))) {
                const DataType cdt = complex_dtype(lapack_dtype(in.get_data_type(), in.get_data_type()));
                auto w = ObjectFactory::create_vector(n, cdt, Structure::VECTOR, "");
                if (auto* wd = dynamic_cast<DenseVector<std::complex<double>>*>(w.get())) {
                    std::copy(d.begin(), d.end(), wd->data());
                    debug_trace::set_last("eigvals.diagonal");
                    return w;
                }
                if (auto* wf = dynamic_cast<DenseVector<std::complex<float>>*>(w.get())) {
                    for (uint64_t i = 0; i < n; ++i) wf->data()[i] = std::complex<float>(d[i]);
                    debug_trace::set_last("eigvals.diagonal");
                    return w;
                }
            }
        }
    }
    DataType dt;
    auto h = lapack_input(in, dt);
    auto w = ObjectFactory::create_vector(in.rows(), complex_dtype(dt), Structure::VECTOR, "");
    ComputeContext::instance().get_device()->eigvals(h ? *h : in, *w);
    return w;
}

std::unique_ptr<VectorBase> eigvals(const MatrixBase& in) {
    return derived_algebra::vector(in, derived_algebra::Rule::Eigvals, "eigvals", [&] { return eigvals_compute(in); });
}

static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh_compute(const MatrixBase& in);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh(const MatrixBase& in) {
    require_square(in, "eigh");
    return cached_pair(in, "eigh", [&] { return eigh_compute(in); });
}
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh_compute(const MatrixBase& in) {
    if (const auto r = diagonal_rule(in)) {
        // ?syevd / ?heevd: the real parts in ascending order, sorted as LAPACK sorts them (a
        // selection sort that takes the first smallest and swaps it forward, so equal values
        // can change places: NumPy's order); the eigenvectors the matching unit vectors.
        const uint64_t n = in.rows();
        std::vector<double> w(n);
        std::vector<uint64_t> idx(n);
        for (uint64_t i = 0; i < n; ++i) {
            w[i] = r->d[i].real();
            idx[i] = i;
        }
        for (uint64_t i = 0; i + 1 < n; ++i) {
            uint64_t k = i;
            for (uint64_t j = i + 1; j < n; ++j)
                if (w[j] < w[k]) k = j;
            if (k != i) {
                std::swap(w[i], w[k]);
                std::swap(idx[i], idx[k]);
            }
        }
        auto wv = real_vector(w, r->single);
        auto v = ObjectFactory::create_matrix(n, n, r->dt, Structure::DENSE, "");
        for (uint64_t j = 0; j < n; ++j) set_complex(*v, idx[j], j, 1.0);
        debug_trace::set_last("eigh.diagonal");
        return std::make_pair(std::move(wv), std::move(v));
    }
    DataType dt;
    auto h = lapack_input(in, dt);
    const uint64_t n = in.rows();
    auto w = ObjectFactory::create_vector(n, real_dtype(dt), Structure::VECTOR, "");
    auto v = ObjectFactory::create_matrix(n, n, dt, Structure::DENSE, "");
    ComputeContext::instance().get_device()->eigh(h ? *h : in, *w, *v, 'L');
    return std::make_pair(std::move(w), std::move(v));
}

static std::unique_ptr<VectorBase> eigvalsh_compute(const MatrixBase& in) {
    require_square(in, "eigvalsh");
    {
        // Structure rule (lapack_diagonal): a diagonal matrix's eigenvalues by ascending value;
        // as ?syevd / ?heevd, the real parts (a Hermitian matrix's diagonal is real).
        bool single = false;
        const auto d = lapack_diagonal(in, single);
        if (!d.empty()) {
            std::vector<double> w(d.size());
            for (size_t i = 0; i < d.size(); ++i) w[i] = d[i].real();
            std::sort(w.begin(), w.end());
            auto out = real_vector(w, single);
            debug_trace::set_last("eigvalsh.diagonal");
            return out;
        }
    }
    DataType dt;
    auto h = lapack_input(in, dt);
    auto w = ObjectFactory::create_vector(in.rows(), real_dtype(dt), Structure::VECTOR, "");
    ComputeContext::instance().get_device()->eigvalsh(h ? *h : in, *w, 'L');
    return w;
}

std::unique_ptr<VectorBase> eigvalsh(const MatrixBase& in) {
    return derived_algebra::vector(in, derived_algebra::Rule::Eigvalsh, "eigvalsh", [&] { return eigvalsh_compute(in); });
}

// Moore-Penrose pseudoinverse, NumPy's pinv: A = U S V^H, A+ = V S+ U^H, singular values at or
// below max(m, n) * eps * max(s) treated as zero (NumPy's rtol=None; its default is rcond=1e-15).
// V S+ is formed in place (columns of V^H scaled) and multiplied by U^H through dispatch_matmul.
// Structure rule for a square diagonal or identity matrix (lapack_diagonal): the diagonal of
// 1 / d_i for |d_i| above the cutoff, else 0, as a DiagonalMatrix in the LAPACK dtype (inv's
// class); nullptr when the rule does not apply.
static std::unique_ptr<MatrixBase> diagonal_pinv(const MatrixBase& a) {
    if (a.rows() != a.cols()) return nullptr;
    bool single = false;
    const auto d = lapack_diagonal(a, single);
    if (d.empty()) return nullptr;
    const uint64_t n = a.rows();
    double smax = 0.0;
    for (const auto& z : d) smax = std::max(smax, single ? static_cast<double>(static_cast<float>(std::abs(z))) : std::abs(z));
    const double eps = single ? std::numeric_limits<float>::epsilon() : std::numeric_limits<double>::epsilon();
    const double cutoff = single ? static_cast<double>(static_cast<float>(n) * static_cast<float>(eps) * static_cast<float>(smax))
                                 : static_cast<double>(n) * eps * smax;
    const DataType dt = lapack_dtype(a.get_data_type(), a.get_data_type());
    auto out = make_matrix(Structure::DIAGONAL, dt, n, n);
    for (uint64_t i = 0; i < n; ++i) {
        const double mag = single ? static_cast<double>(static_cast<float>(std::abs(d[i]))) : std::abs(d[i]);
        const std::complex<double> r = mag > cutoff ? scalar::true_divide(std::complex<double>(1.0, 0.0), d[i]) : 0.0;
        set_complex(*out, i, i, r);
    }
    debug_trace::set_last("cpu.pinv.diagonal");
    return out;
}

std::unique_ptr<MatrixBase> pinv(const MatrixBase& a) {
    if (auto p = diagonal_pinv(a)) return p;
    auto [u, s, vt] = svd(a, false);
    const uint64_t m = a.rows(), n = a.cols(), k = s->size();
    const DataType dt = u->get_data_type();
    return visit_dtype(dt, [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, std::complex<float>> ||
                      std::is_same_v<T, std::complex<double>>) {
            using R = std::conditional_t<std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>, float, double>;
            const R* sp = static_cast<const DenseVector<R>&>(*s).data();
            R smax = 0;
            for (uint64_t l = 0; l < k; ++l) smax = std::max(smax, sp[l]);
            const R cutoff = static_cast<R>(std::max(m, n)) * std::numeric_limits<R>::epsilon() * smax;
            auto conj = [](T x) {
                if constexpr (std::is_same_v<T, R>) return x;
                else return std::conj(x);
            };
            // VS: n x k, VS[i][l] = conj(VT[l][i]) / s_l (0 for s_l <= cutoff). UH: k x m.
            const T* up = static_cast<const DenseMatrix<T>&>(*u).data();
            const T* vp = static_cast<const DenseMatrix<T>&>(*vt).data();
            auto vs = std::make_unique<DenseMatrix<T>>(n, k, std::string());
            auto uh = std::make_unique<DenseMatrix<T>>(k, m, std::string());
            T* vsp = vs->data();
            T* uhp = uh->data();
            for (uint64_t l = 0; l < k; ++l) {
                const R inv = sp[l] > cutoff ? R(1) / sp[l] : R(0);
                for (uint64_t i = 0; i < n; ++i) vsp[i * k + l] = conj(vp[l * n + i]) * inv;
                for (uint64_t j = 0; j < m; ++j) uhp[l * m + j] = conj(up[j * k + l]);
            }
            debug_trace::set_last("cpu.pinv.svd");
            if (k == 0) return make_matrix(Structure::DENSE, dt, n, m);
            return dispatch_matmul(*vs, *uh);
        } else {
            throw std::logic_error("pinv: SVD gave a non-LAPACK dtype");
        }
    });
}

}

// --- Special Solvers (Implementation from MatrixOperations.cpp) ---

std::unique_ptr<pycauset::MatrixBase> compute_k_matrix(const pycauset::MatrixBase& c, double a) {
    // The kernel reads the stored bits by rows: it ignored a transpose (compute_k(C.T) was K of
    // C) and divided by a = 0.
    const auto* C = dynamic_cast<const pycauset::TriangularMatrix<bool>*>(&c);
    if (C == nullptr) {
        // The class is named when the dtype is right: "expects ... dtype bool, got bool" for a
        // dense bool matrix or a window of C (round 28).
        if (c.get_data_type() == pycauset::DataType::BIT)
            throw pycauset::dtype_error("compute_k: expects a causal matrix (TriangularMatrix of dtype bool), got a bool "
                                        "matrix of another class (a dense matrix, or a window of C); "
                                        "pc.causal_matrix(...) makes one");
        throw pycauset::dtype_error("compute_k: expects a causal matrix (TriangularMatrix of dtype bool), got " +
                                    std::string(pycauset::dtype_name(c.get_data_type())));
    }
    if (C->has_diagonal()) {
        throw std::invalid_argument("compute_k: expects a causal (strictly upper triangular) matrix");
    }
    if (c.is_subview() || c.get_scalar() != std::complex<double>(1.0, 0.0)) {
        throw std::invalid_argument("compute_k: expects a whole causal matrix (not a window or scaled view)");
    }
    if (a == 0.0) throw pycauset::linalg_error("compute_k: aI + C is singular for a = 0");
    auto& device = *pycauset::ComputeContext::instance().get_device();
    if (c.is_transposed()) {
        const auto base = c.transpose();
        return device.compute_k_matrix(static_cast<const pycauset::TriangularMatrix<bool>&>(*base), a, "")->transpose();
    }
    return device.compute_k_matrix(*C, a, "");
}
