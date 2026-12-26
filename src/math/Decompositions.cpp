// Factorisations, solvers, eigen problems, matrix norms and rank, pinv and compute_k: the LAPACK
// half of the linear algebra (declared in LinearAlgebra.hpp; products and element-wise
// operations are in LinearAlgebra.cpp).
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include <cstdio>
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include <utility>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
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
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "../compute/ooc/SlabLu.hpp"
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
#include "Pattern.hpp"

namespace pycauset {

// The bytes of one element of a LAPACK dtype.
static uint64_t lapack_elem(DataType dt) {
    uint64_t e = 0;
    if (!visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(
            dt, [&](auto t) { e = sizeof(typename decltype(t)::type); }))
        throw std::logic_error("lapack_elem: not a LAPACK dtype");
    return e;
}

// The LAPACK kernels (compute/cpu/CpuLinalg.cpp) read a plain dense matrix in a LAPACK dtype;
// every other dtype, structure and view is written out with the shared typed reader first,
// after the plan of routine `w` (core/MemoryPlan.hpp: its RAM claimed for the call, held by
// `plan`; past RAM the call is refused before anything is written).
static std::unique_ptr<MatrixBase> lapack_input(const MatrixBase& a, DataType& dt, cpu::LapackWork w, core::Plan& plan) {
    dt = promotion::resolve_linalg(a.get_data_type());
    plan = core::Plan(cpu::lapack_cost(w, a.rows(), a.cols(), 0, dt, {&a}));
    if (cpu::lapack_reads_in_place(a, dt)) return nullptr;
    // A causal matrix of points (or a closure over one) builds its bits here as planned, on this
    // thread: the dense copy LAPACK reads takes 64 or 128 times their memory (RelationMatrix.hpp).
    order::build_planned(a);
    return convert(a, dt);
}

// The structure rule for the factorizations, solves and eigen problems of a square diagonal or
// identity matrix (Linear Algebra Operations, "Size limits": answered from its diagonal, no work
// buffer): writing such a matrix out dense and running LAPACK costs O(n^3) time and O(n^2)
// memory (solve of a diagonal at n = 100,000 would size an 80 GB file). The rule's values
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

// A row of b divided by a real pivot (NumPy's values exactly), or by a complex one as the complex
// triangular solve does: times the pivot's reciprocal, formed by the ratio method (NumPy's values
// exactly; a complex division differed in the last bit in 2 of 3 cases).
template <typename E>
static void divide_by_pivot(E* row, uint64_t k, std::complex<double> d) {
    const E di = static_cast<E>(d.real());
    for (uint64_t j = 0; j < k; ++j) row[j] = row[j] / di;
}
template <typename V>
static void divide_by_pivot(std::complex<V>* row, uint64_t k, std::complex<double> d) {
    const std::complex<V> di(d);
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
        row[j] = std::complex<V>(br * ir - bi * ii, br * ii + bi * ir);
    }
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

// ?potrf of a diagonal: the real part of each pivot, which must be positive; L = diag(sqrt(d)).
static std::unique_ptr<MatrixBase> diagonal_cholesky(const DiagonalRule& r) {
    std::vector<std::complex<double>> l(r.d.size());
    for (size_t i = 0; i < l.size(); ++i) {
        const double x = r.d[i].real();
        if (!(x > 0.0)) throw pycauset::linalg_error("cholesky: matrix is not positive definite");
        l[i] = r.single ? static_cast<double>(std::sqrt(static_cast<float>(x))) : std::sqrt(x);
    }
    debug_trace::set_last("cholesky.diagonal");
    return diagonal_matrix_of(r.dt, l);
}

// A square triangular factor stored as its class: an upper triangle, or a lower one as the
// transposed view of an upper triangle (its diagonal stored: L's unit diagonal too). A rectangular
// factor (lu's L of a wide matrix, qr's R of a tall one) stays dense.
static std::unique_ptr<MatrixBase> as_triangle(std::unique_ptr<MatrixBase> f, bool lower) {
    if (f->rows() != f->cols()) return f;
    if (!lower) return pack_as(*f, Structure::TRIANGULAR, true);
    return pack_as(*f->transpose(), Structure::TRIANGULAR, true)->transpose();
}

// The shared writer's sink for a result a slab kernel (ooc/SlabLu.hpp) writes into its file's
// mapping: its mapped route, so the write-behind and the I/O ledger see each piece it puts (the
// factor's slabs are read back by later slabs, and lu's fix-up writes L's rows twice: not the
// explicit route's write-once stripes). None in memory.
static std::unique_ptr<core::RangeWriter> slab_sink(MatrixBase& m) {
    if (!m.is_file_backed()) return nullptr;
    return std::make_unique<core::RangeWriter>(*m.require_mapper(), /*whole=*/false);
}

// Cholesky, NumPy's cholesky: lower L with A = L L^H, reading the lower triangle; any dtype,
// structure and view in the LAPACK dtype; L a lower triangle. Not positive definite: std::domain_error.
std::unique_ptr<MatrixBase> cholesky(const MatrixBase& a) {
    require_square(a, "cholesky");
    auto compute = [&]() -> std::unique_ptr<MatrixBase> {
        if (const auto r = diagonal_rule(a)) return diagonal_cholesky(*r);
        const uint64_t n = a.rows();
        const DataType ldt = promotion::resolve_linalg(a.get_data_type());
        // By slabs (ooc/SlabLu.hpp; one slab, ?potrf on the whole matrix, up to 256 MiB): A read
        // through the value reader, L^T packed in memory while it fits and a file past it.
        const core::Plan plan(ooc::slab_cholesky_cost(n, lapack_elem(ldt)));
        order::build_planned(a);
        auto lt = ObjectFactory::create_matrix(n, n, ldt, Structure::TRIANGULAR, "", MatrixOptions{true});
        const bool file = lt->is_file_backed();
        debug_trace::set_last(file ? "ooc.slab_cholesky" : "ram.slab_cholesky");
        visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(ldt, [&](auto tag) {
            using T = typename decltype(tag)::type;
            auto& o = cls::expect<TriangularMatrix<T>>(*lt);
            const access::Layout L = access::layout_of(o);
            const auto out = slab_sink(*lt);
            ooc::slab_cholesky<T>(a, L.writable_row(0, PYCAUSET_RAW) - L.offset(0), L.offsets, L.bytes, out.get(), *lt, n,
                                  plan.working());
            if (out) out->finish();
        });
        return lt->transpose();
    };
    return cached_matrix(a, "cholesky", compute);
}

// A matrix's storage as a plan's operand (its stored bytes), or none yet (made later in the call:
// `bytes`, what it will be).
static core::Operand operand_of(const MatrixBase* m, uint64_t bytes) {
    const auto mp = m ? m->shared_mapper() : nullptr;
    if (!mp || mp->is_pending()) return {nullptr, bytes};
    return {mp.get(), mp->get_data_size()};
}

// LU with partial pivoting, SciPy's lu_factor: (LU, piv). LU (m x n) holds L below the diagonal
// (its unit diagonal implied) and U on and above it; piv (int32) the 0-based row interchanges.
// LU is the transposed view of the factor's column-major storage (what ?getrf and the solves
// work on: no copy either way). A derived value, so solve / det / inv / lu / lu_solve of the same
// matrix factor it once.
// By slabs (ooc/SlabLu.hpp, a function of the shape; one slab, the whole kernel, up to 256 MiB): A
// (and rhs, solve's B: the LU of [A | B]) read through the value reader in ldt (no converted
// copy), the factor's column-major storage (rows: A's and B's columns) in memory while it fits and
// a file past it. Under the caller's plan (slab_lu_cost's of the m x n [A | rhs]): its claim sizes
// the groups. `want_l` false: L's rows not in LAPACK's order (ooc::slab_lu_factor).
static std::pair<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>> slab_factor(const MatrixBase& a,
                                                                                       const MatrixBase* rhs, DataType ldt,
                                                                                       const core::Plan& plan, bool want_l) {
    const uint64_t m = a.rows(), n = a.cols() + (rhs ? rhs->cols() : 0);
    order::build_planned(a);
    auto f = ObjectFactory::create_matrix(n, m, ldt, Structure::DENSE, "");
    auto piv = ObjectFactory::create_vector(std::min(m, a.cols()), DataType::INT32, Structure::VECTOR, "");
    int32_t* pv = cls::expect<DenseVector<int32_t>>(*piv).data(PYCAUSET_RAW);
    const bool f_file = f->is_file_backed();
    debug_trace::set_last(f_file ? "ooc.slab_lu" : "ram.slab_lu");
    visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(ldt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        // (working(): a nested plan covered by its caller's claim (an inverse's) has none of its
        // own; its groups are its route's want, not a slab at a time.)
        const auto out = slab_sink(*f);
        ooc::slab_lu_factor<T>(a, cls::expect<DenseMatrix<T>>(*f).data(PYCAUSET_RAW), out.get(), *f, m, n, pv, plan.working(), rhs, want_l);
        if (out) out->finish();
    });
    return {std::move(f), std::move(piv)};
}

std::pair<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>> lu_factor(const MatrixBase& a) {
    auto t = cached_tuple<MatrixBase, VectorBase>(a, "lu_factor", "", [&] {
        const DataType ldt = promotion::resolve_linalg(a.get_data_type());
        const core::Operand op_a = operand_of(&a, a.rows() * a.cols() * lapack_elem(ldt));
        const core::Plan plan(ooc::slab_lu_cost(a.rows(), a.cols(), lapack_elem(ldt), 0, {&op_a, 1}));
        auto [f, piv] = slab_factor(a, nullptr, ldt, plan, true);
        return std::make_tuple(f->transpose(), std::move(piv));
    });
    return {std::move(std::get<0>(t)), std::move(std::get<1>(t))};
}

std::pair<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>> lu_factor_u(const MatrixBase& a) {
    const DataType ldt = promotion::resolve_linalg(a.get_data_type());
    if (!ooc::slabbed(a.rows(), a.cols(), lapack_elem(ldt))) return lu_factor(a);
    const core::Operand op_a = operand_of(&a, a.rows() * a.cols() * lapack_elem(ldt));
    const core::Plan plan(ooc::slab_lu_cost(a.rows(), a.cols(), lapack_elem(ldt), 0, {&op_a, 1}, {}, false));
    auto [f, piv] = slab_factor(a, nullptr, ldt, plan, false);
    return {f->transpose(), std::move(piv)};
}

// LU with partial pivoting, SciPy's lu with p_indices=True (NumPy has none): A = L[p] @ U with p
// the m row indices (int64; a dense m x m permutation was 1.15 GB at m = 12,000), L (m, k) unit
// lower, U (k, n); any dtype, structure and view in the LAPACK dtype; a square L or U a triangle.
// Unpacked from lu_factor's (cached) factor.
std::tuple<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> lu(const MatrixBase& a)
{
    return cached_tuple<VectorBase, MatrixBase, MatrixBase>(a, "lu", "", [&] {
    const uint64_t m = a.rows();
    auto p = ObjectFactory::create_vector(m, DataType::INT64, Structure::VECTOR, "");
    if (const auto r = diagonal_rule(a)) {
        // ?getrf pivots on the diagonal (each column's only nonzero; a zero column swaps nothing):
        // p = 0..n-1, L = I, U = A.
        auto* pv = &cls::expect<DenseVector<int64_t>>(*p);
        for (uint64_t i = 0; i < m; ++i) pv->data(PYCAUSET_RAW)[i] = static_cast<int64_t>(i);
        debug_trace::set_last("lu.diagonal");
        return std::make_tuple(std::move(p), make_matrix(Structure::IDENTITY, r->dt, m, m),
                               diagonal_matrix_of(r->dt, r->d));
    }
    const uint64_t n = a.cols(), k = std::min(m, n);
    const DataType dt = promotion::resolve_linalg(a.get_data_type());
    // L and U written from the factor's slabs (ooc/SlabLu.hpp), placed by the room.
    const uint64_t e = lapack_elem(dt);
    // (The factor and its interchanges, and L and U dense before they are packed: temporaries the
    // call writes on every route, checked against the disk with the result before any work, catalog
    // 675. The result: L and U, a square one a packed triangle (its class's own size), and p.)
    const uint64_t temps = m * n * e + k * 4 + (m * k + k * n) * e;
    auto stored = [&](uint64_t r, uint64_t c) {
        return result_bytes_of(r, c, dt, r == c ? Structure::TRIANGULAR : Structure::DENSE);
    };
    const core::Operand op_a = operand_of(&a, m * n * e);
    core::Cost cost = ooc::slab_lu_cost(m, n, e, temps, {&op_a, 1});
    cost.op = "lu";
    cost.result_bytes = stored(m, k) + stored(k, n) + m * 8;
    cost.temps_written = temps;
    const core::Plan plan(cost);
    auto [f, piv] = lu_factor(a);
    const auto ft = f->transpose();
    auto l = ObjectFactory::create_matrix(m, k, dt, Structure::DENSE, "");
    auto u = ObjectFactory::create_matrix(k, n, dt, Structure::DENSE, "");
    int64_t* pv = cls::expect<DenseVector<int64_t>>(*p).data(PYCAUSET_RAW);
    visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto l_out = slab_sink(*l), u_out = slab_sink(*u);
        ooc::slab_lu_unpack<T>(cls::expect<DenseMatrix<T>>(*ft).data(PYCAUSET_READ), ft->is_file_backed(), *ft, m, n,
                               cls::expect<DenseVector<int32_t>>(*piv).data(PYCAUSET_RAW), pv, cls::expect<DenseMatrix<T>>(*l).data(PYCAUSET_RAW),
                               l_out.get(), cls::expect<DenseMatrix<T>>(*u).data(PYCAUSET_RAW), u_out.get());
        if (l_out) l_out->finish();
        if (u_out) u_out->finish();
    });
    return std::make_tuple(std::move(p), as_triangle(std::move(l), true), as_triangle(std::move(u), false));
    });
}

// QR, NumPy's qr: reduced Q (m, k) and R (k, n), or complete Q (m, m) and R (m, n); any dtype,
// structure and view in the LAPACK dtype; a square R an upper triangle.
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
    core::Plan plan;
    auto h = lapack_input(a, dt, complete ? cpu::LapackWork::QrComplete : cpu::LapackWork::Qr, plan);
    const uint64_t m = a.rows(), n = a.cols(), k = complete ? m : std::min(m, n);
    auto q = ObjectFactory::create_matrix(m, k, dt, Structure::DENSE, "");
    auto r = ObjectFactory::create_matrix(k, n, dt, Structure::DENSE, "");
    cpu::qr(h ? *h : a, *q, *r);
    return std::make_tuple(std::move(q), as_triangle(std::move(r), false));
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
        const DataType dt = promotion::resolve_linalg(a.get_data_type());
        auto u = ObjectFactory::create_matrix(a.rows(), 0, dt, Structure::DENSE, "");
        auto vt = ObjectFactory::create_matrix(0, a.cols(), dt, Structure::DENSE, "");
        return std::make_tuple(std::move(u), std::move(s), std::move(vt));
    }
    return cached_tuple<MatrixBase, VectorBase, MatrixBase>(a, "svd", full_matrices ? "full" : "reduced",
                                                            [&] { return svd_compute(a, full_matrices, true); });
}

// A float32 / float64 vector of the given values (the real results of the diagonal rules).
static std::unique_ptr<VectorBase> real_vector(const std::vector<double>& v, bool single) {
    return derived_algebra::make_vector(single ? DataType::FLOAT32 : DataType::FLOAT64, v);
}

// Structure rule for the spectral functions of a diagonal or identity matrix (the dense route is
// an O(n^3) LAPACK solve): its diagonal, read typed (no
// window: a window of a diagonal matrix need not be diagonal), each entry rounded to the
// precision LAPACK would compute in (single for float16 / float32 / complex64, as NumPy).
// Empty when the rule does not apply or an entry is inf / nan (the dense route raises or gives
// nan there, as NumPy).
static std::vector<std::complex<double>> lapack_diagonal(const MatrixBase& a, bool& single) {
    const Structure st = a.get_structure();
    if ((st != Structure::DIAGONAL && st != Structure::IDENTITY) || a.is_subview()) return {};
    const DataType dt = promotion::resolve_linalg(a.get_data_type());
    single = dt == DataType::FLOAT32 || dt == DataType::COMPLEX64;
    std::vector<std::complex<double>> d(std::min(a.rows(), a.cols()));
    if (d.empty()) return {};
    read_diagonal(a, d.data());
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
    r.dt = promotion::resolve_linalg(a.get_data_type());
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
    const DataType dt = promotion::resolve_linalg(r.dt, b.get_data_type());
    auto x = convert(b, dt);  // a dense copy in dt: divided in place below
    double amax = 0.0;
    for (const auto& z : r.d) amax = std::max(amax, std::abs(z));
    const bool single = dt == DataType::FLOAT32 || dt == DataType::COMPLEX64;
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
            divide_by_pivot(row, k, r.d[i]);
        }
    };
    if (!with_blas_data(*x, PYCAUSET_RAW, run)) return nullptr;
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
            const DataType dt = promotion::resolve_linalg(a.get_data_type());
            auto u = ObjectFactory::create_matrix(a.rows(), 0, dt, Structure::DENSE, "");
            auto vt = ObjectFactory::create_matrix(0, a.cols(), dt, Structure::DENSE, "");
            return std::make_tuple(std::move(u), std::move(s), std::move(vt));
        }
    }
    // The LAPACK kernel reads dense storage in a LAPACK dtype: integers/bit in float64,
    // float16 in float32 (NumPy's rule); any structure or view is
    // written out first.
    const DataType want = promotion::resolve_linalg(a.get_data_type());
    const core::Plan plan(cpu::lapack_cost(!compute_uv ? cpu::LapackWork::Svdvals : full_matrices ? cpu::LapackWork::SvdFull : cpu::LapackWork::Svd, a.rows(),
                                           a.cols(), 0, want, {&a}));
    if (!cpu::lapack_reads_in_place(a, want))
        return svd_compute(*convert(a, want), full_matrices, compute_uv);
    const uint64_t m = a.rows(), n = a.cols(), k = std::min(m, n);
    const DataType dtype = a.get_data_type();
    const DataType s_dtype = dtype == DataType::COMPLEX64 ? DataType::FLOAT32
                           : dtype == DataType::COMPLEX128 ? DataType::FLOAT64 : dtype;
    // NumPy shapes: U (m, m) and VT (n, n) when full_matrices, else (m, k) and (k, n).
    // Values only: U m x 0 and VT 0 x n tell the kernel (?gesdd job 'N').
    auto u = ObjectFactory::create_matrix(m, !compute_uv ? 0 : full_matrices ? m : k, dtype, Structure::DENSE, "");
    auto s = ObjectFactory::create_vector(k, s_dtype, Structure::VECTOR, "");
    auto vt = ObjectFactory::create_matrix(!compute_uv ? 0 : full_matrices ? n : k, n, dtype, Structure::DENSE, "");
    cpu::svd(a, *u, *s, *vt);
    return std::make_tuple(std::move(u), std::move(s), std::move(vt));
}

// The widest right-hand side a triangular solve takes by substitution over the stored rows.
constexpr uint64_t kThinRhs = 64;

// The LAPACK kernels read dense storage of one dtype: any structure, view or other dtype is
// written out first (O(n^2) in front of O(n^3)); nullptr when m is ready as it is.
static bool reads_in_place(const MatrixBase& m, DataType dt) { return cpu::lapack_reads_in_place(m, dt); }
static std::unique_ptr<MatrixBase> ready_input(const MatrixBase& m, DataType dt) {
    if (reads_in_place(m, dt)) return nullptr;
    return convert(m, dt);
}

// X = op(A)^-1 B from an LU factor (lu_factor's or SciPy's (lu, piv)): the factor's column-major
// storage is lu's transpose, read in place when lu is lu_factor's view, else written out.
// With a slabbed factor (lu_factor's of a matrix past one slab) by its slabs (ooc/SlabLu.hpp), b
// read through the value reader; b null: the inverse, the transposed view of X^T's storage (its
// columns written whole: ooc::slab_lu_solve). No interchanges
// (piv empty): lu is a Cholesky factor L, A = L L^H (cho_solve).
// `own_order`: lu's L in its slabs' order (lu_factor_u's; slab_lu_solve).
static std::unique_ptr<MatrixBase> slab_solve_with(const MatrixBase& lu, const std::vector<int64_t>& piv,
                                                   const MatrixBase* b, DataType dt, int trans, bool singular_raises,
                                                   const core::Plan& plan, bool own_order = false) {
    const uint64_t n = lu.rows(), nrhs = b ? b->cols() : n;
    const auto lt = lu.transpose();
    const auto pf = ready_input(*lt, dt);
    const MatrixBase& F = pf ? *pf : *lt;
    auto x = ObjectFactory::create_matrix(n, nrhs, dt, Structure::DENSE);
    const bool f_file = F.is_file_backed();
    // (The groups of X's blocks from the plan's work: one block on its route that keeps the factor
    // in memory, as many as the plan weighed worth their room past it.)
    const uint64_t work = plan.working();
    debug_trace::set_last(f_file ? "ooc.slab_solve" : "ram.slab_solve");
    visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto out = slab_sink(*x);
        ooc::slab_lu_solve<T>(cls::expect<DenseMatrix<T>>(F).data(PYCAUSET_READ), f_file, F, n, piv.empty() ? nullptr : piv.data(), b, nrhs,
                              cls::expect<DenseMatrix<T>>(*x).data(PYCAUSET_RAW), out.get(), trans, singular_raises, work,
                              own_order);
        if (out) out->finish();
    });
    return b ? std::move(x) : x->transpose();  // (the inverse: X^T's rows written, X its transpose)
}


// The plan of a solve with an n x n factor (`factor`, null when the call makes it) and nrhs
// right-hand sides (`temps`: what the call writes out beside X): the slab solve's for a slabbed
// factor, else LAPACK's in memory.
static core::Plan solve_plan(uint64_t n, uint64_t nrhs, DataType dt, const char* op, uint64_t temps,
                             const MatrixBase* factor, bool inverse = false) {
    if (ooc::slabbed(n, n, lapack_elem(dt))) {
        const core::Operand f = operand_of(factor, n * n * lapack_elem(dt));
        return core::Plan(ooc::slab_solve_cost(n, nrhs, lapack_elem(dt), op, temps, f, inverse));
    }
    return core::Plan(cpu::lapack_cost(cpu::LapackWork::Solve, n, n, nrhs, dt));
}

static std::unique_ptr<MatrixBase> lu_solve_with(const MatrixBase& lu, const std::vector<int64_t>& piv,
                                                 const MatrixBase& b, int trans, bool singular_raises,
                                                 const core::Plan& plan) {
    const DataType dt = promotion::resolve_linalg(lu.get_data_type(), b.get_data_type());
    if (ooc::slabbed(lu.rows(), lu.cols(), lapack_elem(dt)))
        return slab_solve_with(lu, piv, &b, dt, trans, singular_raises, plan);
    const auto lt = lu.transpose();
    const auto pf = ready_input(*lt, dt), pb = ready_input(b, dt);
    auto x = ObjectFactory::create_matrix(b.rows(), b.cols(), dt, Structure::DENSE);
    cpu::lu_solve(pf ? *pf : *lt, piv, pb ? *pb : b, *x, trans, singular_raises);
    return x;
}

std::unique_ptr<MatrixBase> lu_solve(const MatrixBase& lu, const VectorBase& piv, const MatrixBase& b, int trans) {
    const uint64_t n = lu.rows();
    if (lu.cols() != n) throw std::invalid_argument("lu_solve: the LU factor must be square");
    if (piv.size() != n) throw std::invalid_argument("lu_solve: piv must have one entry per row of the factor");
    if (b.rows() != n) throw std::invalid_argument("lu_solve: 'b' must have the same number of rows as the factor");
    if (trans < 0 || trans > 2) throw std::invalid_argument("lu_solve: trans must be 0, 1 or 2");
    if (!is_integer_or_bit(piv.get_data_type()))
        throw std::invalid_argument("lu_solve: piv must hold integers (lu_factor's row interchanges)");
    const DataType dt = promotion::resolve_linalg(lu.get_data_type(), b.get_data_type());
    // (Before anything is written: the positions, and the factor written out in dt when it is not
    // lu_factor's view in dt.)
    const uint64_t copy = reads_in_place(*lu.transpose(), dt) ? 0 : n * n * lapack_elem(dt);
    const core::Plan plan = solve_plan(n, b.cols(), dt, "lu_solve", n * 8 + copy, &lu);
    // The positions through the shared reader (any integer dtype and view), as int64.
    const auto row = convert(*as_row_matrix(piv), DataType::INT64);
    const int64_t* pv = cls::expect<DenseMatrix<int64_t>>(*row).data(PYCAUSET_READ);
    std::vector<int64_t> p(pv, pv + n);
    for (uint64_t i = 0; i < n; ++i)
        if (p[i] < static_cast<int64_t>(i) || p[i] >= static_cast<int64_t>(n))
            throw std::invalid_argument("lu_solve: piv[" + std::to_string(i) + "] = " + std::to_string(p[i]) +
                                        " is not a row interchange of lu_factor's (an integer from " + std::to_string(i) +
                                        " to n - 1)");
    return lu_solve_with(lu, p, b, trans, false, plan);
}

std::unique_ptr<MatrixBase> cho_solve(const MatrixBase& c, bool lower, const MatrixBase& b) {
    const uint64_t n = c.rows();
    if (c.cols() != n) throw std::invalid_argument("cho_solve: the Cholesky factor must be square");
    if (b.rows() != n) throw std::invalid_argument("cho_solve: 'b' must have the same number of rows as the factor");
    const DataType dt = promotion::resolve_linalg(c.get_data_type(), b.get_data_type());
    if (ooc::slabbed(n, n, lapack_elem(dt))) {
        // A factor past one slab (cholesky's of a matrix past one slab): by its chunks, as the LU's
        // solves (no interchanges), from L's columns: L's transpose is c^T (lower) or conj(c)
        // (upper: L = U^H), written out dense in dt (only L's triangle is read).
        const core::Plan plan = solve_plan(n, b.cols(), dt, "cho_solve", n * n * lapack_elem(dt), &c);
        std::unique_ptr<MatrixBase> l = c.view_clone();
        if (!lower) {
            l = c.transpose();
            l->set_conjugated(!l->is_conjugated());
        }
        return slab_solve_with(*l, {}, &b, dt, 0, false, plan);
    }
    const core::Plan plan(cpu::lapack_cost(cpu::LapackWork::Solve, n, n, b.cols(), dt));  // (before anything is written)
    const auto pc = ready_input(c, dt), pb = ready_input(b, dt);
    auto x = ObjectFactory::create_matrix(n, b.cols(), dt, Structure::DENSE);
    cpu::cho_solve(pc ? *pc : c, lower, pb ? *pb : b, *x);
    return x;
}

// NumPy's solve: LU with partial pivoting, then the two triangular solves. Within one slab the
// factor is lu_factor's (a derived value: a second solve with the same matrix, or one after lu /
// lu_factor / det, reuses it); past one slab solve factors [A | B] itself (the forward pass folded
// in) and nothing is reused, since the cache keeps no factor that large (at most 64 MB).
std::unique_ptr<MatrixBase> solve(const MatrixBase& a, const MatrixBase& b)
{
    if (a.rows() != a.cols()) {
        throw linalg_error("Last 2 dimensions of the array must be square");  // NumPy's
    }
    if (a.rows() != b.rows()) {
        throw std::invalid_argument("solve: 'b' must have the same number of rows as 'a'");
    }
    const DataType dt = promotion::resolve_linalg(a.get_data_type(), b.get_data_type());
    if (const auto r = diagonal_rule(a))
        if (auto x = diagonal_solve(*r, b, false)) return x;
    // Structure rule: a triangular or diagonal A is one triangular solve on its dense form, not an
    // LU (?trsm on the mapped storage: no RAM check). A strictly triangular A (no diagonal) is singular.
    const Structure sa = a.get_structure();
    const bool triangular = sa == Structure::TRIANGULAR || sa == Structure::DIAGONAL;
    if (!triangular) {
        const uint64_t n = a.rows(), e = lapack_elem(dt);
        if (ooc::slabbed(n, n, e)) {
            // Past one slab: the LU of [A | B] (B's columns L^-1 P B, the forward pass done while
            // the factor's slabs are in memory, a pass over the factor fewer), then U backwards. A
            // function of the shape, so the same values on every route. One plan, the factor's:
            // its claim sizes the groups (a solve's plan around it had taken a block of X's
            // columns from it), and the backward pass, after the factor's buffers are given back,
            // needs less. The factor of A and B is placed as the result is (in memory while
            // both fit: the factor's in-memory route), so both count as the result.
            // A and B its operands, each read once a slab's columns at a time (B's: its columns).
            const uint64_t nrhs = b.cols();
            const core::Operand ops[] = {operand_of(&a, n * n * e), operand_of(&b, n * nrhs * e)};
            const uint64_t cols[] = {n, nrhs};
            core::Cost cost = ooc::slab_lu_cost(n, n + nrhs, e, 0, ops, cols, false);  // (U backwards: no L)
            cost.op = "solve";
            cost.result_bytes += n * nrhs * e;
            const core::Plan plan(cost);
            const auto [f, piv] = slab_factor(a, &b, dt, plan, false);  // (U backwards: no L)
            auto x = ObjectFactory::create_matrix(n, b.cols(), dt, Structure::DENSE);
            const bool f_file = f->is_file_backed();
            // (U backwards a group of X's blocks at a time, in the factor's claim: its groups'
            // buffers are given back by now; one block on the route that keeps F in memory.)
            const uint64_t work = plan.working();
            debug_trace::set_last(f_file ? "ooc.slab_solve" : "ram.slab_solve");
            visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto tag) {
                using T = typename decltype(tag)::type;
                const auto out = slab_sink(*x);
                ooc::slab_lu_back<T>(cls::expect<DenseMatrix<T>>(*f).data(PYCAUSET_READ), f_file, *f, n, b.cols(),
                                     cls::expect<DenseMatrix<T>>(*x).data(PYCAUSET_RAW), out.get(), work);
                if (out) out->finish();
            });
            return x;
        }
        // (The factor and a complex copy of a real A are the call's own storage beside X.)
        const bool copy = promotion::resolve_linalg(a.get_data_type()) != dt;
        const uint64_t nn = a.rows() * a.cols() * lapack_elem(dt);
        const core::Plan plan = solve_plan(a.rows(), b.cols(), dt, "solve", (copy ? 2 * nn : nn) + a.rows() * 4, nullptr);
        // A complex B with a real A: A's factor in the complex dtype (NumPy's), of a copy (not kept).
        const auto pa = copy ? convert(a, dt) : nullptr;
        const auto [f, piv] = lu_factor(pa ? *pa : a);
        std::vector<int64_t> p(piv->size());
        const int32_t* ip = cls::expect<DenseVector<int32_t>>(*piv).data(PYCAUSET_READ);
        std::copy(ip, ip + p.size(), p.begin());
        return lu_solve_with(*f, p, b, 0, true, plan);
    }
    if (sa == Structure::TRIANGULAR && !cls::stored_diagonal(a) && a.rows() > 0) {
        throw pycauset::linalg_error("Singular matrix");
    }
    const auto pb = ready_input(b, dt);
    const MatrixBase& B = pb ? *pb : b;
    auto x = ObjectFactory::create_matrix(B.rows(), B.cols(), dt, Structure::DENSE);
    // A thin right-hand side (a vector, a few columns): substitution over the triangle's stored
    // rows, read once (catalog 593); another dtype or a view of it first as a packed triangle in dt.
    // A wide one is ?trsm's (compute-bound) on the dense form.
    if (sa == Structure::TRIANGULAR && !a.is_subview() && a.rows() > 0 && B.cols() <= kThinRhs) {
        if (cpu::solve_triangular_packed(a, B, *x)) return x;
        if (cpu::solve_triangular_packed(*convert(a, dt, Keep::Structure), B, *x)) return x;
    }
    const auto pa = ready_input(a, dt);
    const bool upper = sa == Structure::DIAGONAL || !a.is_transposed();
    cpu::solve_triangular(pa ? *pa : a, B, *x, upper);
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
    const DataType dt = promotion::resolve_linalg(a.get_data_type(), b.get_data_type());
    const core::Plan plan(cpu::lapack_cost(cpu::LapackWork::Lstsq, a.rows(), a.cols(), b.cols(), dt, {&a, &b}));
    const auto pa = ready_input(a, dt), pb = ready_input(b, dt);
    const MatrixBase& A = pa ? *pa : a;
    const MatrixBase& B = pb ? *pb : b;
    auto x = ObjectFactory::create_matrix(A.cols(), B.cols(), dt, Structure::DENSE, "");
    cpu::lstsq(A, B, *x);
    return x;
}

// Matrix inverse, as NumPy's inv computes it: solve(A, I) by LU with partial pivoting (?gesv)
// in the LAPACK dtype (promotion::resolve_linalg: integers and bit in float64, float16/32 in float32, complex
// stays complex). Singular input raises. Structure rules (Adding Operations.md):
//   identity:            (s I)^-1 = I / s, O(1)
//   diagonal:            reciprocal diagonal, O(n)
//   strictly triangular: singular by structure (zero diagonal)
//   upper triangular:    LAPACK ?trtri on a dense copy; the result is upper triangular and packed
//                        as such (?trtri is about three times faster than solving against I);
//                        a lower one through its transpose
//   symmetric family:    ?sytri / ?hetri, stored as A's class (S^-1 symmetric, H^-1 Hermitian, ...);
//                        antisymmetric: solve(A, I)'s antisymmetric part
static std::unique_ptr<MatrixBase> inverse_compute(const MatrixBase& a);

// Entry (i, j) of a matrix in a LAPACK dtype from a complex value (its real part for a real one).
static void set_complex(MatrixBase& m, uint64_t i, uint64_t j, std::complex<double> z) {
    visit_matrix(m, [&](auto& typed) {
        using E = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (rules::is_blas_v<E>) typed.set(i, j, rules::Rules<E>::from_complex(z));
        else throw std::logic_error("set_complex: the matrix is not in a LAPACK dtype");
    });
}

// X := (X + s op(X)^T) / 2 in place (op = conj for a Hermitian kind, s = -1 for a skew one): the
// nearest matrix of the class to the LU inverse, whose residual is small on one side only (keeping
// one half lost that). The antisymmetric class's inverse, and any class's with an inf or nan
// element (the LU solve gives NumPy's values there).
template <typename T>
static void class_mean(T* x, uint64_t n, bool negate, bool conjugate) {
    auto op = [&](const T& v) { return conjugate ? rules::Rules<T>::conj(v) : v; };
    ParallelFor(0, n, [&](size_t i) {
        for (uint64_t j = i; j < n; ++j) {
            const T u = x[i * n + j], l = op(x[j * n + i]);
            const T m = (negate ? u - l : u + l) * T(0.5);
            x[i * n + j] = m;
            x[j * n + i] = negate ? T(-op(m)) : op(m);
        }
    });
}

std::unique_ptr<MatrixBase> inverse(const MatrixBase& a) {
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");  // NumPy's
    return derived_algebra::inverse(a, "inv", [&] { return inverse_compute(a); });
}

static std::unique_ptr<MatrixBase> inverse_compute(const MatrixBase& a) {
    const uint64_t n = a.rows();
    const DataType in = a.get_data_type();
    const DataType dt = promotion::resolve_linalg(in);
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
    if (st == Structure::TRIANGULAR && !cls::stored_diagonal(a)) return singular();
    if (st == Structure::DIAGONAL && !a.is_subview()) {  // (a window of a diagonal need not be diagonal)
        std::vector<std::complex<double>> d(n);
        read_diagonal(a, d.data());
        auto out = make_matrix(Structure::DIAGONAL, dt, n, n);
        for (uint64_t i = 0; i < n; ++i) {
            if (d[i] == std::complex<double>(0.0, 0.0)) return singular();
            set_complex(*out, i, i, scalar::true_divide(std::complex<double>(1.0, 0.0), d[i]));
        }
        return out;
    }

    // An upper triangle with its diagonal: LAPACK ?trtri on a dense copy of its logical values (in
    // the LAPACK dtype), the upper part packed. Singular when a diagonal entry is zero.
    if (st == Structure::TRIANGULAR && !a.is_transposed() && !a.is_subview()) {
        // The call's plan before the copy (its RAM, the result's place), as the other inverses'.
        const core::Plan plan(cpu::lapack_cost(cpu::LapackWork::Solve, n, n, 0, dt, {&a}));
        auto d = convert(a, dt);
        cpu::triangular_inverse(*d);
        return pack_as(*d, Structure::TRIANGULAR, /*has_diagonal=*/true);
    }
    // A lower triangle: the transpose of its transpose's inverse.
    if (st == Structure::TRIANGULAR && a.is_transposed() && !a.is_subview()) return inverse_compute(*a.transpose())->transpose();
    // The symmetric family keeps its class (the class an odd matrix function gives a's, Pattern.hpp).
    // Symmetric, Hermitian and skew-Hermitian: LAPACK's Bunch-Kaufman inverse (?sytri / ?hetri) on a
    // dense copy, symmetric by construction, half the work of an LU inverse and its residual small on
    // both sides (keeping one half of the LU inverse, or their mean, was kappa eps at condition 1e10 to
    // 1e19: the linear algebra proof's hilbert and structured rows). Antisymmetric (no LAPACK routine):
    // singular at odd n by its class (det A = det A^T = -det A), else the mean of the solve's halves.
    const Structure rs = pattern::unary_result(a, pattern::Algebra{true, 1, 1, false}, dt);
    const bool bunch_kaufman = rs == Structure::SYMMETRIC || rs == Structure::HERMITIAN || rs == Structure::SKEW_HERMITIAN;
    if (rs == Structure::ANTISYMMETRIC && n % 2 == 1) throw linalg_error("Singular matrix");
    std::unique_ptr<MatrixBase> x;
    if (!bunch_kaufman && ooc::slabbed(n, n, lapack_elem(dt))) {
        // A factor past one slab (ooc/SlabLu.hpp): the identity's columns solved by blocks (none
        // written out), each block's forward pass from its first row, X the transposed view of the
        // rows written (slab_lu_solve's inverse). One plan of two parts, the factor (lu_factor's) then the solve, sharing F:
        // it places A, F and X together by what each costs past the memory (F, read once a group
        // of X's blocks, stays before X, written once: an inverse at n = 54,000 kept X in RAM and
        // read its 23 GB factor from a file 7 times, catalog 852). Each part's own plan, made
        // inside, takes its part's route and work.
        const uint64_t e = lapack_elem(dt), nn = n * n * e;
        const core::Operand op_a = operand_of(&a, nn), op_f{nullptr, nn};
        // (L left in its slabs' order, lu_factor_u's: the solve's forward pass applies each slab's
        // interchanges as it reaches it, so the factor makes no fix-up pass over L, a read and a
        // write of F fewer.)
        const core::Cost factor = ooc::slab_lu_cost(n, n, e, 0, {&op_a, 1}, {}, false);
        const core::Cost solving = ooc::slab_solve_cost(n, n, e, "inv", nn + n * 4, op_f, true);  // (a copy of F, if not in dt)
        const core::Temp f_temp{"factor", nn};
        const int factor_map[] = {0, 1}, solve_map[] = {1, 2};  // (A, F; F, X: the composed cost's operand, temporary, result)
        const core::Part parts[] = {{&factor, factor_map}, {&solving, solve_map}};
        core::Cost cost;
        cost.op = "inv";
        cost.result_bytes = nn;
        cost.operands = &op_a;
        cost.n_operands = 1;
        cost.temps = &f_temp;
        cost.n_temps = 1;
        cost.parts = parts;
        cost.n_parts = 2;
        cost.why = solving.why;
        const core::Plan plan(cost);
        const auto [f, piv] = lu_factor_u(a);
        const int32_t* ip = cls::expect<DenseVector<int32_t>>(*piv).data(PYCAUSET_READ);
        const std::vector<int64_t> p(ip, ip + n);
        const core::Plan solve_part = solve_plan(n, n, dt, "inv", nn + n * 4, f.get(), true);
        x = slab_solve_with(*f, p, nullptr, dt, 0, true, solve_part, true);
    } else {
        const core::Plan plan(cpu::lapack_cost(cpu::LapackWork::Solve, n, n, n, dt));  // (before anything is written)
        if (bunch_kaufman) {
            auto y = convert(a, dt);
            // (An inf or nan element: the LU solve below, NumPy's values.)
            if (cpu::symmetric_inverse(*y, rs == Structure::SYMMETRIC ? 0 : rs == Structure::HERMITIAN ? 1 : 2))
                return pack_as(*y, rs, false);
        }
        // (B the identity class: written out in dt by the solve's input, through the shared writer.)
        x = solve(a, *make_matrix(Structure::IDENTITY, dt, n, n));
    }
    if (rs == Structure::DENSE) return x;
    const bool skew = rs == Structure::ANTISYMMETRIC || rs == Structure::SKEW_HERMITIAN;
    const bool herm = rs == Structure::HERMITIAN || rs == Structure::SKEW_HERMITIAN;
    visit_matrix(*x, [&](auto& typed) {
        using E = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (requires { typed.data(PYCAUSET_RAW); } && rules::is_blas_v<E>) class_mean<E>(typed.data(PYCAUSET_RAW), n, skew, herm);
        else throw std::logic_error("inv: the solve is not a dense matrix in a LAPACK dtype");
    });
    return pack_as(*x, rs, false);
}

// Exact symmetry test for real matrices (no tolerance: a "nearly symmetric" matrix is
// treated as general, which is always correct, just slower): has_exact_structure (the class,
// else every element in tiles, a grid from its tiles).
static bool is_exactly_symmetric(const MatrixBase& a) {
    if (a.rows() != a.cols() || is_complex_dtype(a.get_data_type())) return false;
    return has_exact_structure(a, Structure::SYMMETRIC, /*by_class=*/true);
}

// Exact antisymmetry test for real matrices (A == -A^T, the diagonal 0): has_exact_structure
// (the class: AntiSymmetricMatrix, a lazy C - C^T; or every element of a dense matrix, a grid or
// a window). Another class without a window is not antisymmetric. No tolerance.
static bool is_exactly_antisymmetric(const MatrixBase& a) {
    if (a.rows() != a.cols() || is_complex_dtype(a.get_data_type())) return false;
    const Structure st = a.get_structure();
    if (st != Structure::DENSE && st != Structure::BLOCK && st != Structure::ANTISYMMETRIC && !a.is_subview()) return false;
    return has_exact_structure(a, Structure::ANTISYMMETRIC, /*by_class=*/true);
}

// Exact skew-symmetry test (A == -A^T, element by element, or from the class where its values
// are known finite: has_exact_structure; a guess may not decide which algorithm's answer is
// returned). The skew kernels read one triangle, so a symmetric input gave imaginary eigenvalues
// for a real spectrum.
static void require_skew(const MatrixBase& a, const char* op) {
    if (has_exact_structure(a, Structure::ANTISYMMETRIC)) return;
    // nan is not a skew-symmetry failure (nan != -nan): said as what it is where the pairs match
    // once nan is taken to match nan (has_structure's isclose, equal_nan).
    const DataType dt = a.get_data_type();
    if (!is_int_dtype(dt) && dt != DataType::BIT && has_structure(a, Structure::ANTISYMMETRIC, 0.0, 0.0))
        throw std::invalid_argument(std::string(op) + ": the matrix holds nan; its eigenvalues are undefined");
    throw std::invalid_argument(std::string(op) + ": the matrix is not skew-symmetric (A != -A.T, exactly)");
}

// The Pauli-Jordan operator iD = i a (C - C^T) is complex but i times a real matrix, which the
// iterative and skew solvers take (half the memory; their kernels read real values). For a
// complex closure whose every value is i times a real one (decided from its constants and view,
// exactly), the real closure B with the same bits and iD = i B; null otherwise. Its eigenpairs
// are B's with the eigenvalues times i (so top-k works on iD).
static std::unique_ptr<MatrixBase> imaginary_closure_as_real(const MatrixBase& a) {
    if (a.is_subview() || a.rows() != a.cols()) return nullptr;
    const BitClosureMatrix* c = a.get_data_type() == DataType::COMPLEX128 ? cls::lazy_closure(a) : nullptr;
    if (!c) {
        // A stored complex antisymmetric matrix (iD computed, or built from values) whose every
        // real part is exactly 0: its imaginary parts as a real antisymmetric matrix (read once).
        // Its storage placed as any result's (RAM, or a temporary file when large); read a row at a
        // time (an element at a time took 7 s at n = 20,000) and written straight into the packed
        // rows (row i holds columns i..n-1).
        if (a.get_structure() != Structure::ANTISYMMETRIC || !is_complex_dtype(a.get_data_type())) return nullptr;
        const uint64_t n = a.rows();
        const MatrixBase* in[] = {&a};  // (the plan places the real form: a read of a, a result)
        const core::Plan plan = entry_plan("real_form", in, result_bytes_of(n, n, DataType::FLOAT64, Structure::ANTISYMMETRIC));
        auto b = std::make_unique<SymmetricMatrix<double>>(n, std::string(), Structure::ANTISYMMETRIC);
        const access::Layout L = access::layout_of(*b);
        std::vector<std::complex<double>> row(n);
        for (uint64_t i = 0; i < n; ++i) {
            read_rows(a, i, i + 1, row.data());
            double* dst = reinterpret_cast<double*>(L.writable_row(i, PYCAUSET_RAW));  // dst[j - i] is (i, j)
            dst[0] = 0.0;
            for (uint64_t j = i + 1; j < n; ++j) {
                const std::complex<double> z = row[j];
                if (z.real() != 0.0 || !std::isfinite(z.imag())) return nullptr;
                dst[j - i] = z.imag();
            }
        }
        return b;
    }
    const BitView::Cells cells = c->cells();  // complex128 cells: the stored values
    const std::complex<double> one = view_value(cells.one, a.get_scalar(), a.is_conjugated());
    const std::complex<double> zero = view_value(cells.zero, a.get_scalar(), a.is_conjugated());
    if (one.real() != 0.0 || zero != std::complex<double>(0.0, 0.0) || !std::isfinite(one.imag())) return nullptr;
    // A transposed antisymmetric closure is its negative (C - C^T)^T = -(C - C^T).
    const double unit = (a.is_transposed() && c->sign() < 0) ? -one.imag() : one.imag();
    return std::make_unique<BitClosure<double>>(c->bits(), c->sign(), unit, 0.0);
}

// factor w as a complex128 vector (the eigenvalues of a = factor B from B's: real_form).
static std::unique_ptr<VectorBase> scaled(const VectorBase& w, std::complex<double> factor) {
    const uint64_t k = w.size();
    std::vector<std::complex<double>> x(k);
    if (k) read_rows(*as_row_matrix(w), 0, 1, x.data());
    auto out = ObjectFactory::create_vector(k, DataType::COMPLEX128, Structure::VECTOR);
    auto& d = cls::expect<DenseVector<std::complex<double>>>(*out);
    for (uint64_t i = 0; i < k; ++i) d.data(PYCAUSET_RAW)[i] = factor * x[i];
    return out;
}

static std::unique_ptr<MatrixBase> complex_as_real(const MatrixBase& a, std::complex<double>& factor);

// The iterative and skew solvers work in real arithmetic (their kernels read stored values as
// double). A complex `a` as a real B with a = factor B (factor 1 or i), each eigenpair B's with the
// value times factor: a closure iD (imaginary_closure_as_real), else one whose every value is
// real or every value imaginary (complex_as_real: the Pauli-Jordan iD stored dense, 1j * K). Null
// for real input; a complex matrix with both (or an inf or nan) is refused.
static std::unique_ptr<MatrixBase> real_form(const MatrixBase& a, std::complex<double>& factor, const std::string& op,
                                             const char* otherwise = "") {
    factor = std::complex<double>(1.0, 0.0);
    if (!is_complex_dtype(a.get_data_type())) return nullptr;
    if (auto b = imaginary_closure_as_real(a)) {
        factor = std::complex<double>(0.0, 1.0);
        return b;
    }
    if (auto b = complex_as_real(a, factor)) return b;
    throw dtype_error(op + ": real matrices, or complex ones whose values are all real or all imaginary (the "
                      "Pauli-Jordan iD = i times a real antisymmetric matrix): the solver works in real arithmetic; "
                      "this " + dtype_name(a.get_data_type()) + " matrix has both (or an inf or nan)" + otherwise);
}

// The k eigenvalues of largest magnitude, through matrix-vector products only (cpu::
// eigvals_arnoldi). Structure rule there, next to the result order it shares: a triangular,
// diagonal or identity matrix (no window, every element finite) gives its diagonal entries,
// exactly, with no iteration. The zero matrix gives zeros (its Krylov start is 0 / 0).
static std::unique_ptr<VectorBase> eigvals_arnoldi_compute(const MatrixBase& a, int k, int m, double tol);

std::unique_ptr<VectorBase> eigvals_arnoldi(
    const MatrixBase& a,
    int k,
    int m,
    double tol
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
    // Through the derived-value cache, as eig_topk's values.
    char params[64];
    std::snprintf(params, sizeof params, "%d|%d|%a", k, m, tol);
    return cached_vector(a, "arnoldi", params, [&] { return eigvals_arnoldi_compute(a, k, m, tol); });
}

static std::unique_ptr<VectorBase> eigvals_arnoldi_compute(const MatrixBase& a, int k, int m, double tol) {
    std::complex<double> factor;
    if (const auto b = real_form(a, factor, "eigvals_arnoldi")) return scaled(*eigvals_arnoldi(*b, k, m, tol), factor);

    // Symmetric input -> real eigenvalues (float64 output); otherwise complex128. Symmetric and
    // antisymmetric input (Pauli-Jordan's D) take the block Krylov-Schur solver, everything else
    // Arnoldi. Both are decided exactly (the class, then an element check).
    const bool symmetric = is_exactly_symmetric(a);
    const bool skew = !symmetric && is_exactly_antisymmetric(a);
    const int bits = rules::float_part_bits(promotion::resolve_linalg(a.get_data_type()));  // (as eig_topk)
    auto out = ObjectFactory::create_vector(static_cast<uint64_t>(k), rules::float_dtype(bits, !symmetric), Structure::VECTOR);
    cpu::eigvals_arnoldi(a, *out, k, m, tol, skew);
    return out;
}

// A complex matrix whose every value is real (`factor` 1) or i times a real one (`factor` i) as
// that real matrix, for the top-k solvers, which work in real arithmetic; null when it has both
// (or a non-finite part). A closure or a stored antisymmetric matrix of imaginary values as
// imaginary_closure_as_real; a grid leaf by leaf (block::tilewise: a joined set keeps its blocks and
// each block its class, where one dense copy of the whole grid was 7.2 GB at 30,000 and its
// iterations 20x the parts'), one factor for all the leaves; any other matrix as dense values,
// read once. `real` / `imag`: whether every value read so far is real / imaginary.
namespace {
struct MixedParts {};
}  // namespace

static std::unique_ptr<MatrixBase> real_parts(const MatrixBase& a, bool& real, bool& imag) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& t) {
            auto r = real_parts(t, real, imag);
            if (!r) throw MixedParts{};
            return r;
        }))
        return g;
    if (const auto v = cls::identity_value(a)) {  // (a zero block of a joined set: 0 I) its one value
        if (!std::isfinite(v->real()) || !std::isfinite(v->imag())) return nullptr;
        real = real && v->imag() == 0.0;
        imag = imag && v->real() == 0.0;
        if (!(real || imag)) return nullptr;
        auto id = std::make_unique<IdentityMatrix<double>>(a.rows(), a.cols(), std::string());
        id->set_scalar(real ? v->real() : v->imag());
        return id;
    }
    if (auto b = imaginary_closure_as_real(a)) {
        real = false;  // (all-zero imaginary values too: a grid's other leaves then must be imaginary)
        return imag ? std::move(b) : nullptr;
    }
    const uint64_t n = a.rows(), m = a.cols();
    const MatrixBase* in[] = {&a};  // (as imaginary_closure_as_real's stored form)
    const core::Plan plan = entry_plan("real_form", in, result_bytes_of(n, m, DataType::FLOAT64, Structure::DENSE));
    auto out = ObjectFactory::create_matrix(n, m, DataType::FLOAT64, Structure::DENSE, "");
    auto& d = cls::expect<DenseMatrix<double>>(*out);
    std::vector<std::complex<double>> row(m);
    bool zero = true;
    for (uint64_t i = 0; i < n && (real || imag); ++i) {
        read_rows(a, i, i + 1, row.data());
        double* r = d.data(PYCAUSET_RAW) + i * m;
        for (uint64_t j = 0; j < m; ++j) {
            const std::complex<double> z = row[j];
            if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return nullptr;
            real = real && z.imag() == 0.0;
            imag = imag && z.real() == 0.0;
            // (Values stored while both were possible are 0 either way.) The new storage is zero:
            // a +0 is not written, so a block of zeros leaves its pages untouched (no RAM, a hole
            // in a file) and its products read no memory.
            const double v = real ? z.real() : z.imag();
            if (v != 0.0 || std::signbit(v)) {
                r[j] = v;
                zero = false;
            }
        }
    }
    if (!(real || imag)) return nullptr;
    if (!zero) return out;
    // Every value +0 (a pc.zeros block of a joined set): the zero matrix, held as an identity
    // scaled by 0 (no storage), so the solver's products and symmetry questions read nothing.
    return ObjectFactory::create_zero(n, m, DataType::FLOAT64);
}

static std::unique_ptr<MatrixBase> complex_as_real(const MatrixBase& a, std::complex<double>& factor) {
    bool real = true, imag = true;
    std::unique_ptr<MatrixBase> out;
    try {
        out = real_parts(a, real, imag);
    } catch (const MixedParts&) {
        return nullptr;
    }
    if (!out || !(real || imag)) return nullptr;
    factor = real ? std::complex<double>(1.0, 0.0) : std::complex<double>(0.0, 1.0);
    return out;
}

// The k eigenpairs of largest magnitude through matrix-vector products only: eigh / eigvalsh
// (`hermitian`) and eig / eigvals with k. The same solvers as eigvals_arnoldi (cpu::
// eig_topk): the matrix is never copied, so it can be file-backed or a lazy closure over the
// causal bits; the memory is the solver's basis (about 2k vectors of length n) and the n x k
// result. Hermitian: a real matrix that is exactly symmetric, or iD = i B with B real
// antisymmetric (the Pauli-Jordan operator); real values, float64 vectors for a real matrix and
// complex128 for iD. General: any real matrix, or iD / i(C + C^T); complex128 values and vectors.
// `vectors` false: the values only (the second result is null).
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_topk_compute(
    const MatrixBase& a, int k, int m, double tol, bool vectors, bool hermitian, const char* op);

// Through the derived-value cache (DERIVED_CACHE.md): the hours-long top-k solves of a large set
// are computed once per storage version and question (k, m, the tolerance, values or vectors).
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_topk(
    const MatrixBase& a,
    int k,
    int m,
    double tol,
    bool vectors,
    bool hermitian,
    const char* name
) {
    const char* op = name ? name : hermitian ? (vectors ? "eigh" : "eigvalsh") : (vectors ? "eig" : "eigvals");
    char params[96];
    std::snprintf(params, sizeof params, "%d|%d|%a|%d", k, m, tol, int(hermitian));
    // (The values alone are a vector entry, the pair another: each saved with the file as it is.)
    if (vectors)
        return cached_pair(a, "topk", params, [&] { return eig_topk_compute(a, k, m, tol, true, hermitian, op); });
    return {cached_vector(a, "topk_values", params, [&] { return eig_topk_compute(a, k, m, tol, false, hermitian, op).first; }),
            nullptr};
}

static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_topk_compute(
    const MatrixBase& a, int k, int m, double tol, bool vectors, bool hermitian, const char* op) {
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
    std::complex<double> factor;
    const std::unique_ptr<MatrixBase> b = real_form(a, factor, std::string(op) + " with k", ". Without k: all the eigenpairs");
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
    const auto kind = symmetric ? cpu::TopkKind::Symmetric
                      : skew    ? cpu::TopkKind::Antisymmetric
                                : cpu::TopkKind::General;
    // The answer in the work's precision, as the full solve's (promotion::resolve_linalg): single-precision
    // input is multiplied in single precision, so its values and vectors are float32 / complex64.
    const int bits = rules::float_part_bits(promotion::resolve_linalg(a.get_data_type()));
    const DataType vdt = rules::float_dtype(bits, !hermitian);
    const DataType edt = rules::float_dtype(bits, !(hermitian && !times_i));
    auto w = ObjectFactory::create_vector(static_cast<uint64_t>(k), vdt, Structure::VECTOR);
    std::unique_ptr<MatrixBase> v;
    if (vectors)
        v = ObjectFactory::create_matrix(n, static_cast<uint64_t>(k), edt, Structure::DENSE);
    cpu::eig_topk(src, *w, v.get(), k, m, tol, kind, factor, op);
    return std::make_pair(std::move(w), std::move(v));
}

// eigvals_skew / eig_skew: the k eigenpairs of largest magnitude of a real, exactly
// skew-symmetric matrix, through the one top-k solver (eig_topk): the block solver's matrix-vector
// products (file-backed or a lazy closure, never copied), or its dense LAPACK route where that is
// faster or the basis reaches n (k about n / 2). Catalog 642: the dense solve of the whole n x n
// -iA ran whatever k was (n = 3,000, k = 4: 3.0 s), and past the memory limit it was refused with
// "use k". The residual tolerance is the skew entries' own (they take none): 1e-10 of |w|, the
// values to about 1e-14 of the largest (measured, a random n = 3,000), the vectors to 1e-10 /
// gap. A single-precision matrix is read in double precision (the Python layer), as before.
constexpr double kSkewTol = 1e-10;

static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> skew_topk(const MatrixBase& a, int k,
                                                                                    bool vectors, const char* op) {
    if (k <= 0) throw std::invalid_argument(std::string(op) + ": k must be positive");
    if (a.rows() != a.cols()) throw std::invalid_argument(std::string(op) + ": matrix must be square");
    std::complex<double> factor;
    if (const auto b = real_form(a, factor, op)) {
        auto wv = skew_topk(*b, k, vectors, op);
        return std::make_pair(scaled(*wv.first, factor), std::move(wv.second));
    }
    require_skew(a, op);
    const uint64_t n = a.rows();
    const int kk = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(k), n));
    if (kk == 0)  // 0 x 0: empty
        return std::make_pair(ObjectFactory::create_vector(0, DataType::COMPLEX128, Structure::VECTOR),
                              vectors ? ObjectFactory::create_matrix(0, 0, DataType::COMPLEX128, Structure::DENSE)
                                      : nullptr);
    return eig_topk(a, kk, 0, kSkewTol, vectors, false, op);
}

std::unique_ptr<VectorBase> eigvals_skew(const MatrixBase& a, int k) {
    return skew_topk(a, k, false, "eigvals_skew").first;
}

std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_skew(const MatrixBase& a, int k) {
    return skew_topk(a, k, true, "eig_skew");
}

static std::vector<double> singular_values(const MatrixBase& a) {
    auto s = std::get<1>(svd(a, false, false));
    std::vector<double> out(s->size());
    for (uint64_t i = 0; i < s->size(); ++i) out[i] = s->get_element_as_double(i);
    return out;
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
        read_diagonal(a, d.data());
        // (Single-precision input is decomposed in single precision, as NumPy's: |d_i| rounded to
        // float32, as LAPACK's complex64 SVD gives it.)
        const DataType ddt = a.get_data_type();
        const bool single = ddt == DataType::FLOAT32 || ddt == DataType::FLOAT16 || ddt == DataType::COMPLEX64;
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
    // The 1-norms of the columns (ord 1 / -1) or rows (inf / -inf): the reduce family's line sums
    // (a diagonal's lines its n values, a triangle's zeros counted, not read).
    const std::vector<double> sums = vector_norms(a, 1.0, cols ? 0 : 1);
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

// NumPy's vector norms: the reduce family's vector_norms of the vector's 1 x n row.
double vector_norm(const VectorBase& v, double p) {
    return vector_norms(*as_row_matrix(v), p, -1)[0];
}

// NumPy's matrix_rank: singular values above tol; tol < 0 means NumPy's default
// max(s) * max(m, n) * eps (eps of the SVD's precision).
static int64_t matrix_rank_compute(const MatrixBase& a, double tol) {
    if (a.rows() == 0 || a.cols() == 0) return 0;
    const auto s = singular_values(a);
    if (tol < 0) {
        const bool single = rules::float_part_bits(promotion::resolve_linalg(a.get_data_type())) == 32;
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
        const DataType cdt = promotion::resolve_complex(r->dt);
        auto w = derived_algebra::make_vector(cdt, r->d);
        if (!w) throw std::logic_error("eig: unexpected eigenvalue vector");
        debug_trace::set_last("eig.diagonal");
        return std::make_pair(std::move(w), make_matrix(Structure::IDENTITY, cdt, n, n));
    }
    DataType dt;
    core::Plan plan;
    auto h = lapack_input(in, dt, cpu::LapackWork::Eig, plan);
    const uint64_t n = in.rows();
    auto w = ObjectFactory::create_vector(n, promotion::resolve_complex(dt), Structure::VECTOR, "");
    auto v = ObjectFactory::create_matrix(n, n, promotion::resolve_complex(dt), Structure::DENSE, "");
    cpu::eig(h ? *h : in, *w, *v);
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
                read_rows(in, i, i + 1, buf.data());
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
            read_diagonal(in, d.data());
            if (diagonal_finite(d)) {
                const DataType cdt = promotion::resolve_complex(promotion::resolve_linalg(in.get_data_type()));
                if (auto w = derived_algebra::make_vector(cdt, d)) {
                    debug_trace::set_last("eigvals.diagonal");
                    return w;
                }
            }
        }
    }
    DataType dt;
    core::Plan plan;
    auto h = lapack_input(in, dt, cpu::LapackWork::Eigvals, plan);
    auto w = ObjectFactory::create_vector(in.rows(), promotion::resolve_complex(dt), Structure::VECTOR, "");
    cpu::eigvals(h ? *h : in, *w);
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
    core::Plan plan;
    auto h = lapack_input(in, dt, cpu::LapackWork::Eigh, plan);
    const uint64_t n = in.rows();
    auto w = ObjectFactory::create_vector(n, promotion::resolve_real(dt), Structure::VECTOR, "");
    auto v = ObjectFactory::create_matrix(n, n, dt, Structure::DENSE, "");
    cpu::eigh(h ? *h : in, *w, *v);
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
    core::Plan plan;
    auto h = lapack_input(in, dt, cpu::LapackWork::Eigvalsh, plan);
    auto w = ObjectFactory::create_vector(in.rows(), promotion::resolve_real(dt), Structure::VECTOR, "");
    cpu::eigvalsh(h ? *h : in, *w);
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
    const DataType dt = promotion::resolve_linalg(a.get_data_type());
    auto out = make_matrix(Structure::DIAGONAL, dt, n, n);
    for (uint64_t i = 0; i < n; ++i) {
        const double mag = single ? static_cast<double>(static_cast<float>(std::abs(d[i]))) : std::abs(d[i]);
        const std::complex<double> r = mag > cutoff ? scalar::true_divide(std::complex<double>(1.0, 0.0), d[i]) : 0.0;
        set_complex(*out, i, i, r);
    }
    debug_trace::set_last("cpu.pinv.diagonal");
    return out;
}

static std::unique_ptr<MatrixBase> pinv_compute(const MatrixBase& a);

// Through the derived-value cache and its algebra, as inv: pinv(r op(A)) = (1 / r) op'(pinv(A)).
std::unique_ptr<MatrixBase> pinv(const MatrixBase& a) {
    return derived_algebra::inverse(a, "pinv", [&] { return pinv_compute(a); });
}

static std::unique_ptr<MatrixBase> pinv_compute(const MatrixBase& a) {
    if (auto p = diagonal_pinv(a)) return p;
    // The call's plan: the SVD's (nested in it) and the factors and product after it. Without
    // it they were placed on the room after the SVD's plan had ended: pinv of a bool 3,000 in a
    // 400 MB container was OOM-killed (catalog 810).
    const core::Plan plan(cpu::lapack_cost(cpu::LapackWork::Pinv, a.rows(), a.cols(), 0,
                                           promotion::resolve_linalg(a.get_data_type()), {&a}));
    auto [u, s, vt] = svd(a, false);
    const uint64_t m = a.rows(), n = a.cols(), k = s->size();
    const DataType dt = u->get_data_type();
    return visit_dtype(dt, [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            using R = typename rules::Rules<T>::Real;
            const R* sp = static_cast<const DenseVector<R>&>(*s).data(PYCAUSET_READ);
            R smax = 0;
            for (uint64_t l = 0; l < k; ++l) smax = std::max(smax, sp[l]);
            const R cutoff = static_cast<R>(std::max(m, n)) * std::numeric_limits<R>::epsilon() * smax;
            auto conj = [](auto x) { return rules::Rules<decltype(x)>::conj(x); };
            // VS: n x k, VS[i][l] = conj(VT[l][i]) / s_l (0 for s_l <= cutoff). UH: k x m.
            const T* up = static_cast<const DenseMatrix<T>&>(*u).data(PYCAUSET_READ);
            const T* vp = static_cast<const DenseMatrix<T>&>(*vt).data(PYCAUSET_READ);
            auto vs = std::make_unique<DenseMatrix<T>>(n, k, std::string());
            auto uh = std::make_unique<DenseMatrix<T>>(k, m, std::string());
            T* vsp = vs->data(PYCAUSET_RAW);
            T* uhp = uh->data(PYCAUSET_RAW);
            for (uint64_t l = 0; l < k; ++l) {
                const R inv = sp[l] > cutoff ? R(1) / sp[l] : R(0);
                for (uint64_t i = 0; i < n; ++i) vsp[i * k + l] = conj(vp[l * n + i]) * inv;
                for (uint64_t j = 0; j < m; ++j) uhp[l * m + j] = conj(up[j * k + l]);
            }
            u.reset(), vt.reset();  // (V S^+ and U^H hold what the product needs)
            debug_trace::set_last("cpu.pinv.svd");
            if (k == 0) return make_matrix(Structure::DENSE, dt, n, m);
            return dispatch_matmul(*vs, *uh);
        } else {
            throw std::logic_error("pinv: SVD gave a non-LAPACK dtype");
        }
    });
}

}

std::unique_ptr<pycauset::MatrixBase> compute_k_matrix(const pycauset::MatrixBase& c, double a) {
    // The kernel reads the stored bits by rows, so a transposed C is passed as its base and the
    // result transposed (K of C.T is K of C, transposed); a = 0 makes aI + C singular.
    const auto* C = pycauset::cls::bit_triangle(c);
    if (C == nullptr) {
        // The class is named when the dtype is right: "expects ... dtype bool, got bool" for a
        // dense bool matrix or a window of C.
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
    if (c.is_transposed()) {
        const auto base = c.transpose();
        return pycauset::cpu::compute_k_matrix(static_cast<const pycauset::TriangularMatrix<bool>&>(*base), a, "")->transpose();
    }
    return pycauset::cpu::compute_k_matrix(*C, a, "");
}
