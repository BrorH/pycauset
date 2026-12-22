// Matrix functions: scipy.linalg's expm, sqrtm and logm (MatrixFunctions.hpp). The entry decides
// the result dtype and class from the operand's class; the work is the map family (a diagonal),
// eigh (the symmetric family), the engine's products (a strictly triangular expm) or the
// kernels of compute/cpu/CpuMatrixFunctions.cpp (a triangle, everything else).
#include "pycauset/math/MatrixFunctions.hpp"

#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/math/ElementwiseMath.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <cmath>
#include <complex>
#include <vector>

namespace pycauset {

namespace {

enum class Fn { Exp, Sqrt, Log };

MathFn map_of(Fn f) { return f == Fn::Exp ? MathFn::Exp : f == Fn::Sqrt ? MathFn::Sqrt : MathFn::Log; }

DataType complex_of(DataType d) {
    return d == DataType::FLOAT32 ? DataType::COMPLEX_FLOAT32 : d == DataType::FLOAT64 ? DataType::COMPLEX_FLOAT64 : d;
}

// The dtype f computes in: NumPy's LAPACK dtype (scipy's rule for expm and sqrtm), double
// precision for logm (scipy's logm returns float64 / complex128 for every input).
DataType compute_dtype(Fn f, DataType in) {
    const DataType d = lapack_dtype(in, in);
    if (f != Fn::Log) return d;
    return is_complex_dtype(d) ? DataType::COMPLEX_FLOAT64 : DataType::FLOAT64;
}

// What the eigenvalues `ev` of a real (`real`) operand ask of f: a complex result (a negative
// real eigenvalue under sqrt or log: the principal branch), or an error (log of 0).
bool needs_complex(Fn f, bool real, const std::vector<std::complex<double>>& ev) {
    bool negative = false;
    for (const auto& e : ev) {
        if (f == Fn::Log && e == std::complex<double>(0.0, 0.0))
            throw linalg_error("logm: the matrix is singular (an eigenvalue is exactly 0), so it has no logarithm");
        if (e.imag() == 0.0 && e.real() < 0.0) negative = true;
    }
    return real && f != Fn::Exp && negative;
}

std::complex<double> scalar_fn(Fn f, std::complex<double> z, bool complex_result) {
    if (complex_result) return f == Fn::Exp ? std::exp(z) : f == Fn::Sqrt ? std::sqrt(z) : std::log(z);
    const double x = z.real();
    return f == Fn::Exp ? std::exp(x) : f == Fn::Sqrt ? std::sqrt(x) : std::log(x);
}

// A diagonal or identity matrix: f of its diagonal. An identity s I gives f(s) I (O(1)); a
// diagonal the map family's f on its diagonal (pc.exp / pc.sqrt / pc.log's values), as a diagonal.
std::unique_ptr<MatrixBase> diagonal_fn(const MatrixBase& a, Fn f) {
    const uint64_t n = a.rows();
    const DataType cd = compute_dtype(f, a.get_data_type());
    const bool real = !is_complex_dtype(cd);
    if (a.get_structure() == Structure::IDENTITY) {
        const std::complex<double> s = view_value(1.0, a.get_scalar(), a.is_conjugated());
        const bool cplx = needs_complex(f, real, {s});
        auto out = make_matrix(Structure::IDENTITY, cplx ? complex_of(cd) : cd, n, n);
        out->set_scalar(scalar_fn(f, s, cplx || !real));
        debug_trace::set_last("matfn.identity");
        return out;
    }
    std::vector<std::complex<double>> d(n);
    read_diagonal(a, d.data());
    const bool cplx = needs_complex(f, real, d);
    auto row = convert(*as_row_matrix(*diagonal_of(a, 0)), cplx ? complex_of(cd) : cd);
    auto out = diagonal_from_vector(*as_vector(unary_math(*row, map_of(f)), false));
    debug_trace::set_last("matfn.diagonal");
    return out;
}

// A real symmetric or Hermitian matrix (its values under the view: a real factor keeps a
// Hermitian matrix Hermitian): V f(L) V^H by eigh.
bool symmetric_family(const MatrixBase& a) {
    if (a.is_subview()) return false;
    const Structure st = a.get_structure();
    const bool cplx = is_complex_dtype(a.get_data_type());
    if (st == Structure::SYMMETRIC) return !cplx;
    return st == Structure::HERMITIAN && cplx && a.get_scalar().imag() == 0.0;
}

std::unique_ptr<MatrixBase> symmetric_fn(const MatrixBase& a, Fn f) {
    const DataType cd = compute_dtype(f, a.get_data_type());
    // (eigh computes in the LAPACK dtype; logm's double precision is asked for first.)
    std::unique_ptr<MatrixBase> widened;
    if (lapack_dtype(a.get_data_type(), a.get_data_type()) != cd) widened = convert(a, cd, Keep::Structure);
    auto [w, v] = eigh(widened ? *widened : a);
    const uint64_t n = a.rows();
    std::vector<std::complex<double>> ev(n);
    if (n > 0) read_rows(*as_row_matrix(*w), 0, 1, ev.data());
    const bool cplx = needs_complex(f, true, ev);
    auto row = as_row_matrix(*w);
    if (cplx) row = convert(*row, complex_of(w->get_data_type()));
    auto d = diagonal_from_vector(*as_vector(unary_math(*row, map_of(f)), false));
    auto vd = dispatch_matmul(*v, *d);
    auto vh = v->transposed_clone();
    if (is_complex_dtype(vh->get_data_type())) vh->set_conjugated(!vh->is_conjugated());
    auto r = dispatch_matmul(*vd, *vh);
    debug_trace::set_last("matfn.eigh");
    // V f(L) V^H: Hermitian for a real f(L) (symmetric when real); with complex f(L) a real V
    // gives a complex symmetric matrix and a complex V neither.
    const bool hermitian_input = is_complex_dtype(a.get_data_type());
    if (cplx && hermitian_input) return r;
    return pack_as(*r, cplx || !hermitian_input ? Structure::SYMMETRIC : Structure::HERMITIAN);
}

// e^C of a strictly upper triangular C (nilpotent: C^n = 0), such as a causal matrix: the finite
// series I + C + C^2 / 2! + ..., ending at the first power that is exactly zero, through the
// engine's triangular products. Every term of a non-negative C (a causal matrix's paths) adds, so
// no term cancels another.
std::unique_ptr<MatrixBase> nilpotent_exp(const MatrixBase& a, DataType cd) {
    const uint64_t n = a.rows();
    const auto cf = convert(a, cd, Keep::Structure);
    auto sum = add(*make_matrix(Structure::IDENTITY, cd, n, n), *cf);
    std::unique_ptr<MatrixBase> term = cf->view_clone();
    for (uint64_t k = 2; k <= n; ++k) {
        term = scalar_op(*dispatch_matmul(*term, *cf), ScalarOpKind::TrueDiv, ScalarArg::from_int64(static_cast<int64_t>(k)));
        if (norm(*term) == 0.0) break;
        sum = add(*sum, *term);
    }
    debug_trace::set_last("matfn.nilpotent_series");
    return sum->get_structure() == Structure::TRIANGULAR ? std::move(sum) : pack_as(*sum, Structure::TRIANGULAR, true);
}

// The operand as the kernels read it: plain dense in `dt`, after the plan of the dense kernel
// that will run on it (its RAM claimed for the call, held by `plan`; before anything is written:
// CpuSolver.hpp).
std::unique_ptr<MatrixBase> kernel_input(const MatrixBase& a, DataType dt, Fn f, core::Plan& plan) {
    plan = core::Plan(cpu::lapack_cost(
        f == Fn::Exp ? cpu::LapackWork::Expm : f == Fn::Sqrt ? cpu::LapackWork::Sqrtm : cpu::LapackWork::Logm, a.rows(),
        a.cols(), 0, dt));
    order::build_planned(a);  // a causal matrix of points builds its bits here (RelationMatrix.hpp)
    return convert(a, dt);
}

MatrixFunctionResult apply(const MatrixBase& a, Fn f) {
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");  // scipy's
    const uint64_t n = a.rows();
    const DataType cd = compute_dtype(f, a.get_data_type());
    MatrixFunctionResult res;
    if (n == 0) {
        res.value = make_matrix(Structure::DENSE, cd, 0, 0);
        return res;
    }
    const Structure st = a.get_structure();
    if ((st == Structure::DIAGONAL || st == Structure::IDENTITY) && !a.is_subview()) {
        res.value = diagonal_fn(a, f);
        return res;
    }
    if (symmetric_family(a)) {
        res.value = symmetric_fn(a, f);
        return res;
    }
    if (st == Structure::TRIANGULAR && !a.is_subview()) {
        if (a.is_transposed()) {  // a lower triangle: f(A) = f(A^T)^T
            res = apply(*a.transposed_clone(), f);
            res.value = res.value->transpose();
            return res;
        }
        if (f == Fn::Exp && !cls::stored_diagonal(a)) {
            res.value = nilpotent_exp(a, cd);
            return res;
        }
        core::Plan plan;
        auto d = kernel_input(a, cd, f, plan);
        if (f == Fn::Exp) {
            auto out = make_matrix(Structure::DENSE, cd, n, n);
            cpu::expm(*d, *out, true);
            res.value = pack_as(*out, Structure::TRIANGULAR, true);
            return res;
        }
        auto r = cpu::schur_function(*d, f == Fn::Log, true);
        res.value = pack_as(*r.value, Structure::TRIANGULAR, true);
        res.singular = r.singular;
        res.ill_conditioned = r.ill_conditioned;
        return res;
    }
    core::Plan plan;
    auto d = kernel_input(a, cd, f, plan);
    if (f == Fn::Exp) {
        res.value = make_matrix(Structure::DENSE, cd, n, n);
        cpu::expm(*d, *res.value, false);
        return res;
    }
    auto r = cpu::schur_function(*d, f == Fn::Log, false);
    res.value = std::move(r.value);
    res.singular = r.singular;
    res.ill_conditioned = r.ill_conditioned;
    return res;
}

}  // namespace

std::unique_ptr<MatrixBase> expm(const MatrixBase& a) { return apply(a, Fn::Exp).value; }

MatrixFunctionResult sqrtm(const MatrixBase& a) { return apply(a, Fn::Sqrt); }

std::unique_ptr<MatrixBase> logm(const MatrixBase& a) { return apply(a, Fn::Log).value; }

}  // namespace pycauset
