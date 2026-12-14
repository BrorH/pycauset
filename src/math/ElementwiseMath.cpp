#include "pycauset/math/ElementwiseMath.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

namespace {

struct FnInfo {
    MathFn fn;
    const char* name;
    bool zero;   // f(0) = 0: a triangle, a diagonal keeps its class
    int parity;  // 1 odd (f(-x) = -f(x)), 2 even (f(-x) = f(x)), 0 neither
    bool conj;   // f(conj z) = conj f(z) and f maps reals to reals: a Hermitian matrix stays one
};

constexpr FnInfo kFns[] = {
    {MathFn::Abs, "absolute", true, 2, true},    {MathFn::Sign, "sign", true, 1, true},
    {MathFn::Sqrt, "sqrt", true, 0, false},      {MathFn::Cbrt, "cbrt", true, 1, false},
    {MathFn::Square, "square", true, 2, true},   {MathFn::Exp, "exp", false, 0, true},
    {MathFn::Exp2, "exp2", false, 0, true},      {MathFn::Expm1, "expm1", true, 0, true},
    {MathFn::Log, "log", false, 0, false},       {MathFn::Log2, "log2", false, 0, false},
    {MathFn::Log10, "log10", false, 0, false},   {MathFn::Log1p, "log1p", true, 0, false},
    {MathFn::Sin, "sin", true, 1, true},         {MathFn::Cos, "cos", false, 2, true},
    {MathFn::Tan, "tan", true, 1, true},         {MathFn::Arcsin, "arcsin", true, 1, false},
    {MathFn::Arccos, "arccos", false, 0, false}, {MathFn::Arctan, "arctan", true, 1, false},
    {MathFn::Sinh, "sinh", true, 1, true},       {MathFn::Cosh, "cosh", false, 2, true},
    {MathFn::Tanh, "tanh", true, 1, true},       {MathFn::Arcsinh, "arcsinh", true, 1, false},
    {MathFn::Arccosh, "arccosh", false, 0, false}, {MathFn::Arctanh, "arctanh", true, 1, false},
    {MathFn::Floor, "floor", true, 0, false},    {MathFn::Ceil, "ceil", true, 0, false},
    {MathFn::Trunc, "trunc", true, 1, false},    {MathFn::Rint, "rint", true, 1, true},
    {MathFn::Isnan, "isnan", true, 2, true},     {MathFn::Isinf, "isinf", true, 2, true},
    {MathFn::Isfinite, "isfinite", false, 2, true},
};

const FnInfo& info(MathFn f) {
    for (const auto& x : kFns)
        if (x.fn == f) return x;
    throw std::logic_error("unary_math: unknown function");
}

// ---- the functions, per compute type (NumPy's formulas where NumPy has its own) -------------

template <typename T>
inline constexpr bool is_cplx_v = std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

template <MathFn F, typename T>
inline T real_fn(T x) {
    if constexpr (F == MathFn::Abs) return std::fabs(x);
    else if constexpr (F == MathFn::Sign) return x > T(0) ? T(1) : x < T(0) ? T(-1) : x == T(0) ? T(0) : x;
    else if constexpr (F == MathFn::Sqrt) return std::sqrt(x);
    else if constexpr (F == MathFn::Cbrt) return std::cbrt(x);
    else if constexpr (F == MathFn::Exp) return std::exp(x);
    else if constexpr (F == MathFn::Exp2) return std::exp2(x);
    else if constexpr (F == MathFn::Expm1) return std::expm1(x);
    else if constexpr (F == MathFn::Log) return std::log(x);
    else if constexpr (F == MathFn::Log2) return std::log2(x);
    else if constexpr (F == MathFn::Log10) return std::log10(x);
    else if constexpr (F == MathFn::Log1p) return std::log1p(x);
    else if constexpr (F == MathFn::Sin) return std::sin(x);
    else if constexpr (F == MathFn::Cos) return std::cos(x);
    else if constexpr (F == MathFn::Tan) return std::tan(x);
    else if constexpr (F == MathFn::Arcsin) return std::asin(x);
    else if constexpr (F == MathFn::Arccos) return std::acos(x);
    else if constexpr (F == MathFn::Arctan) return std::atan(x);
    else if constexpr (F == MathFn::Sinh) return std::sinh(x);
    else if constexpr (F == MathFn::Cosh) return std::cosh(x);
    else if constexpr (F == MathFn::Tanh) return std::tanh(x);
    else if constexpr (F == MathFn::Arcsinh) return std::asinh(x);
    else if constexpr (F == MathFn::Arccosh) return std::acosh(x);
    else if constexpr (F == MathFn::Arctanh) return std::atanh(x);
    else if constexpr (F == MathFn::Floor) return std::floor(x);
    else if constexpr (F == MathFn::Ceil) return std::ceil(x);
    else if constexpr (F == MathFn::Trunc) return std::trunc(x);
    else if constexpr (F == MathFn::Rint) return std::nearbyint(x);
    else static_assert(F == MathFn::Abs, "not a real map");
}

template <MathFn F, typename C>
inline C complex_fn(C z) {
    using P = typename C::value_type;
    constexpr P kLog2E = P(1.442695040888963407359924681001892137);
    constexpr P kLog10E = P(0.434294481903251827651128918916605082);
    constexpr P kLn2 = P(0.693147180559945309417232121458176568);
    if constexpr (F == MathFn::Sign) {
        const P r = std::abs(z);
        return r == P(0) ? C(P(0), P(0)) : C(z.real() / r, z.imag() / r);
    } else if constexpr (F == MathFn::Sqrt) return std::sqrt(z);
    else if constexpr (F == MathFn::Exp) return std::exp(z);
    else if constexpr (F == MathFn::Exp2) return std::exp(C(z.real() * kLn2, z.imag() * kLn2));
    else if constexpr (F == MathFn::Expm1) {
        const P a = std::sin(z.imag() / P(2));
        return C(std::expm1(z.real()) * std::cos(z.imag()) - P(2) * a * a, std::exp(z.real()) * std::sin(z.imag()));
    } else if constexpr (F == MathFn::Log) return std::log(z);
    else if constexpr (F == MathFn::Log2) { const C l = std::log(z); return C(l.real() * kLog2E, l.imag() * kLog2E); }
    else if constexpr (F == MathFn::Log10) { const C l = std::log(z); return C(l.real() * kLog10E, l.imag() * kLog10E); }
    else if constexpr (F == MathFn::Log1p) {
        const P l = std::hypot(z.real() + P(1), z.imag());
        return C(std::log(l), std::atan2(z.imag(), z.real() + P(1)));
    } else if constexpr (F == MathFn::Sin) return std::sin(z);
    else if constexpr (F == MathFn::Cos) return std::cos(z);
    else if constexpr (F == MathFn::Tan) return std::tan(z);
    else if constexpr (F == MathFn::Arcsin) return std::asin(z);
    else if constexpr (F == MathFn::Arccos) return std::acos(z);
    else if constexpr (F == MathFn::Arctan) return std::atan(z);
    else if constexpr (F == MathFn::Sinh) return std::sinh(z);
    else if constexpr (F == MathFn::Cosh) return std::cosh(z);
    else if constexpr (F == MathFn::Tanh) return std::tanh(z);
    else if constexpr (F == MathFn::Arcsinh) return std::asinh(z);
    else if constexpr (F == MathFn::Arccosh) return std::acosh(z);
    else if constexpr (F == MathFn::Arctanh) return std::atanh(z);
    else if constexpr (F == MathFn::Rint) return C(std::nearbyint(z.real()), std::nearbyint(z.imag()));
    else static_assert(F == MathFn::Sign, "not a complex map");
}

// Integer maps (abs, sign) in a type that holds the result.
template <MathFn F, typename T>
inline T int_fn(T x) {
    if constexpr (F == MathFn::Sign) {
        if constexpr (std::is_unsigned_v<T>) return x > 0 ? T(1) : T(0);
        else return static_cast<T>((x > 0) - (x < 0));
    } else if constexpr (F == MathFn::Abs) {
        // uint64 holds |int64| (the int64 values cast modulo 2^64: a "negative" one is 0 - it).
        if constexpr (std::is_same_v<T, uint64_t>) return x >= (uint64_t{1} << 63) ? uint64_t{0} - x : x;
        else if constexpr (std::is_unsigned_v<T>) return x;
        else return x < 0 ? static_cast<T>(-x) : x;
    } else static_assert(F == MathFn::Sign, "not an integer map");
}

// ---- storage rows ------------------------------------------------------------------------------

// Row i of a plain packed / dense / diagonal object stored in T: pointer and length. A diagonal
// is one row of n.
template <typename T>
T* row_of(MatrixBase& m, uint64_t i, uint64_t& len) {
    const uint64_t n = m.cols();
    switch (m.get_structure()) {
        case Structure::DENSE:
            len = n;
            return static_cast<DenseMatrix<T>&>(m).data() + i * n;
        case Structure::DIAGONAL:
            len = n;
            return static_cast<DiagonalMatrix<T>&>(m).data();
        case Structure::TRIANGULAR: {
            auto& t = static_cast<TriangularMatrix<T>&>(m);
            len = n - i - (t.has_diagonal() ? 0 : 1);
            return reinterpret_cast<T*>(static_cast<char*>(t.require_mapper()->get_data()) + t.get_row_offset(i));
        }
        default: {
            auto& s = static_cast<SymmetricMatrix<T>&>(m);
            len = n - i;
            return reinterpret_cast<T*>(static_cast<char*>(s.require_mapper()->get_data()) + s.get_row_offset(i));
        }
    }
}
uint64_t row_count(const MatrixBase& m) { return m.get_structure() == Structure::DIAGONAL ? (m.rows() > 0 ? 1 : 0) : m.rows(); }

// out = f(in) row by row (the same layout: same class and element size, or the same class with
// rows found per type). `in` and `out` may be the same object; `in` is only read.
template <typename In, typename Out, typename F>
void map_rows(MatrixBase& in, MatrixBase& out, F f) {
    ParallelFor(0, row_count(in), [&](size_t i) {
        uint64_t la = 0, lb = 0;
        const In* __restrict x = row_of<In>(in, i, la);
        Out* o = row_of<Out>(out, i, lb);
        for (uint64_t k = 0; k < la; ++k) o[k] = f(x[k]);
    });
}

// An object a kernel may write through: fresh storage of its own, no view metadata.
bool writable_plain(const MatrixBase& m, Structure want) {
    if (m.get_structure() != want || m.is_subview() || m.is_conjugated() ||
        m.get_scalar() != std::complex<double>(1.0, 0.0))
        return false;
    // (A transposed symmetric or diagonal matrix is itself; any other transposed class is not.)
    if (m.is_transposed() && want != Structure::SYMMETRIC && want != Structure::DIAGONAL) return false;
    return want == Structure::DENSE || want == Structure::DIAGONAL || want == Structure::TRIANGULAR ||
           is_symmetric_family(want);
}

// Complex functions with branch cuts (sqrt, the logarithms, the inverse trigonometric and
// hyperbolic functions): on a cut the value depends on the sign of a zero part, which a mirrored
// element (-z of an antisymmetric matrix) does not carry as the stored one does, so their
// parity is not used for complex operands.
bool has_branch_cut(MathFn f) {
    switch (f) {
        case MathFn::Sqrt: case MathFn::Log: case MathFn::Log2: case MathFn::Log10: case MathFn::Log1p:
        case MathFn::Arcsin: case MathFn::Arccos: case MathFn::Arctan: case MathFn::Arcsinh:
        case MathFn::Arccosh: case MathFn::Arctanh: return true;
        default: return false;
    }
}

// A map's declared algebra: what the result's class follows from.
struct Algebra {
    bool zero;        // f(0) = 0
    int parity;       // 1 odd, 2 even, 0 neither
    bool conj;        // f(conj z) = conj f(z), reals to reals
    bool branch_cut;  // complex f with a branch cut: its parity is not used for complex operands
};
Algebra algebra_of(MathFn f) {
    const FnInfo& fi = info(f);
    return {fi.zero, fi.parity, fi.conj, has_branch_cut(f)};
}

// The class of f(a) (OPERATOR_LAYER.md §3.2).
Structure result_structure(const MatrixBase& a, Algebra fi) {
    if (a.is_subview() || a.rows() != a.cols()) return Structure::DENSE;
    if (is_complex_dtype(a.get_data_type()) && fi.branch_cut) fi.parity = 0;
    switch (a.get_structure()) {
        case Structure::TRIANGULAR:
        case Structure::DIAGONAL: return fi.zero ? a.get_structure() : Structure::DENSE;
        case Structure::IDENTITY: return fi.zero ? Structure::DIAGONAL : Structure::DENSE;
        case Structure::SYMMETRIC: return Structure::SYMMETRIC;
        case Structure::ANTISYMMETRIC:
            if (fi.parity == 2) return Structure::SYMMETRIC;
            return fi.parity == 1 && fi.zero ? Structure::ANTISYMMETRIC : Structure::DENSE;
        case Structure::HERMITIAN: return fi.conj ? Structure::HERMITIAN : Structure::DENSE;
        case Structure::SKEW_HERMITIAN:
            if (!fi.conj) return Structure::DENSE;
            return fi.parity == 1 ? Structure::SKEW_HERMITIAN : fi.parity == 2 ? Structure::HERMITIAN : Structure::DENSE;
        default: return Structure::DENSE;
    }
}

// a's logical values in dtype c, in class `st` (or dense), as fresh writable storage.
std::unique_ptr<MatrixBase> operand_as(const MatrixBase& a, DataType c, Structure& st) {
    const Structure src = a.get_structure();
    // The class the values come in: the source's own when the result keeps the class family
    // (antisymmetric into symmetric: the stored triangle is read in its own class).
    if (st != Structure::DENSE) {
        std::unique_ptr<MatrixBase> r;
        if (src == Structure::IDENTITY) {
            r = ObjectFactory::create_matrix(a.rows(), a.cols(), c, Structure::DIAGONAL, "");
            std::vector<std::complex<double>> d(a.rows());
            if (a.rows() == 0 || read_diagonal(a, d.data())) {
                auto fill = [&](auto tag) {
                    using T = decltype(tag);
                    T* p = static_cast<DiagonalMatrix<T>&>(*r).data();
                    for (uint64_t i = 0; i < a.rows(); ++i) {
                        if constexpr (is_cplx_v<T>) p[i] = T(d[i]);
                        else p[i] = static_cast<T>(d[i].real());
                    }
                };
                switch (c) {
                    case DataType::FLOAT32: fill(float{}); return r;
                    case DataType::FLOAT64: fill(double{}); return r;
                    case DataType::COMPLEX_FLOAT32: fill(std::complex<float>{}); return r;
                    case DataType::COMPLEX_FLOAT64: fill(std::complex<double>{}); return r;
                    case DataType::INT8: fill(int8_t{}); return r;
                    case DataType::INT16: fill(int16_t{}); return r;
                    case DataType::INT32: fill(int32_t{}); return r;
                    case DataType::INT64: fill(int64_t{}); return r;
                    case DataType::UINT64: fill(uint64_t{}); return r;
                    default: break;
                }
            }
        } else {
            r = convert(a, c, Keep::Structure);
            if (r && writable_plain(*r, src)) return r;
        }
    }
    st = Structure::DENSE;
    auto r = convert(a, c, Keep::Dense);
    if (!writable_plain(*r, Structure::DENSE))
        throw std::logic_error(std::string("unary_math: no plain dense copy of the operand"));
    return r;
}

// The stored diagonal of the symmetric family holds more than its logical value: an
// antisymmetric one reads 0, a Hermitian (skew-Hermitian) one its real (imaginary) part only.
// Set to that before a map reads it.
template <typename C>
void clean_diagonal(MatrixBase& m, Structure src) {
    for (uint64_t i = 0; i < m.rows(); ++i) {
        uint64_t len = 0;
        C* r = row_of<C>(m, i, len);
        if (src == Structure::ANTISYMMETRIC) r[0] = C(0);
        else if constexpr (is_cplx_v<C>) {
            r[0] = src == Structure::SKEW_HERMITIAN ? C(0, r[0].imag()) : C(r[0].real(), 0);
        }
    }
}
// The same for an operand read in its own class (`in`), by its compute dtype.
void clean_diagonal(MatrixBase& in, Structure src, DataType c) {
    if (!is_symmetric_family(src) || src == Structure::SYMMETRIC || !is_symmetric_family(in.get_structure())) return;
    switch (c) {
        case DataType::FLOAT32: clean_diagonal<float>(in, src); break;
        case DataType::FLOAT64: clean_diagonal<double>(in, src); break;
        case DataType::COMPLEX_FLOAT32: clean_diagonal<std::complex<float>>(in, src); break;
        case DataType::COMPLEX_FLOAT64: clean_diagonal<std::complex<double>>(in, src); break;
        case DataType::INT8: clean_diagonal<int8_t>(in, src); break;
        case DataType::INT16: clean_diagonal<int16_t>(in, src); break;
        case DataType::INT32: clean_diagonal<int32_t>(in, src); break;
        case DataType::INT64: clean_diagonal<int64_t>(in, src); break;
        case DataType::UINT64: clean_diagonal<uint64_t>(in, src); break;
        default: break;
    }
}

template <MathFn F, typename C>
void map_in_place_typed(MatrixBase& in, MatrixBase& out) {
    if constexpr (is_cplx_v<C>) map_rows<C, C>(in, out, [](C z) { return complex_fn<F>(z); });
    else map_rows<C, C>(in, out, [](C x) { return real_fn<F>(x); });
}

template <typename C>
void map_dispatch(MathFn f, MatrixBase& in, MatrixBase& out) {
    switch (f) {
#define PYC_MAP_CASE(NAME) case MathFn::NAME: map_in_place_typed<MathFn::NAME, C>(in, out); return;
        PYC_MAP_CASE(Sqrt) PYC_MAP_CASE(Exp) PYC_MAP_CASE(Exp2) PYC_MAP_CASE(Expm1)
        PYC_MAP_CASE(Log) PYC_MAP_CASE(Log2) PYC_MAP_CASE(Log10) PYC_MAP_CASE(Log1p) PYC_MAP_CASE(Sin) PYC_MAP_CASE(Cos)
        PYC_MAP_CASE(Tan) PYC_MAP_CASE(Arcsin) PYC_MAP_CASE(Arccos) PYC_MAP_CASE(Arctan) PYC_MAP_CASE(Sinh)
        PYC_MAP_CASE(Cosh) PYC_MAP_CASE(Tanh) PYC_MAP_CASE(Arcsinh) PYC_MAP_CASE(Arccosh) PYC_MAP_CASE(Arctanh)
        PYC_MAP_CASE(Sign) PYC_MAP_CASE(Rint)
        default:
            if constexpr (!is_cplx_v<C>) {
                switch (f) {
                    PYC_MAP_CASE(Abs) PYC_MAP_CASE(Cbrt) PYC_MAP_CASE(Floor) PYC_MAP_CASE(Ceil) PYC_MAP_CASE(Trunc)
                    default: break;
                }
            }
#undef PYC_MAP_CASE
    }
    throw std::logic_error(std::string("unary_math: no map for ") + math_fn_name(f));
}

// NumPy's float result dtype for an integer or bool operand (bool, int8, uint8: float16; int16,
// uint16: float32; wider: float64); a float or complex dtype is its own.
DataType float_result_dtype(DataType d) {
    switch (d) {
        case DataType::BIT: case DataType::INT8: case DataType::UINT8: return DataType::FLOAT16;
        case DataType::INT16: case DataType::UINT16: return DataType::FLOAT32;
        case DataType::INT32: case DataType::INT64: case DataType::UINT32: case DataType::UINT64: return DataType::FLOAT64;
        default: return d;
    }
}

DataType real_of_complex(DataType d) {
    return d == DataType::COMPLEX_FLOAT16 ? DataType::FLOAT16 : d == DataType::COMPLEX_FLOAT32 ? DataType::FLOAT32 : DataType::FLOAT64;
}

[[noreturn]] void no_loop(MathFn f, DataType d) {
    throw dtype_error(std::string("ufunc '") + math_fn_name(f) + "' not supported for the input dtype '" +
                      dtype_name(d) + "'");
}

// Narrowed to the result dtype once (float16 / complex32 results are computed in float32 /
// complex64, as NumPy computes float16).
std::unique_ptr<MatrixBase> narrowed(std::unique_ptr<MatrixBase> r, DataType want) {
    if (r->get_data_type() == want) return r;
    return convert(*r, want, Keep::Structure);
}

// ---- the routes --------------------------------------------------------------------------------

// Whether m is one of the classes row_of<T> reads (a closure or a lazy sum reporting the same
// structure is not).
template <typename T>
bool stored_rows_typed(const MatrixBase& m) {
    switch (m.get_structure()) {
        case Structure::DENSE: return dynamic_cast<const DenseMatrix<T>*>(&m) != nullptr;
        case Structure::DIAGONAL: return dynamic_cast<const DiagonalMatrix<T>*>(&m) != nullptr;
        case Structure::TRIANGULAR: return dynamic_cast<const TriangularMatrix<T>*>(&m) != nullptr;
        default: return is_symmetric_family(m.get_structure()) && dynamic_cast<const SymmetricMatrix<T>*>(&m) != nullptr;
    }
}
bool stored_rows(const MatrixBase& m, DataType c) {
    switch (c) {
        case DataType::FLOAT32: return stored_rows_typed<float>(m);
        case DataType::FLOAT64: return stored_rows_typed<double>(m);
        case DataType::COMPLEX_FLOAT32: return stored_rows_typed<std::complex<float>>(m);
        case DataType::COMPLEX_FLOAT64: return stored_rows_typed<std::complex<double>>(m);
        case DataType::INT8: return stored_rows_typed<int8_t>(m);
        case DataType::INT16: return stored_rows_typed<int16_t>(m);
        case DataType::INT32: return stored_rows_typed<int32_t>(m);
        case DataType::INT64: return stored_rows_typed<int64_t>(m);
        case DataType::UINT64: return stored_rows_typed<uint64_t>(m);
        default: return false;
    }
}

// The one map route: a's values in compute dtype c, in the class the algebra keeps (or dense),
// `run(in, out)` over its stored rows, narrowed to `result`. `out` is `in` (computed in place)
// or a fresh sibling of the symmetric family (antisymmetric into symmetric, skew-Hermitian into
// Hermitian) of the same layout.
template <class Run>
std::unique_ptr<MatrixBase> map_route(const MatrixBase& a, Algebra alg, DataType c, DataType result, const char* trace,
                                      Run run) {
    Structure st = result_structure(a, alg);
    const Structure src = a.get_structure();
    // A plain operand already stored in c and in the result's class is read where it lies (one
    // pass, as NumPy's; the copy first made a 4096^2 float64 power 1.7x NumPy's time). Not for the
    // classes whose stored diagonal holds more than its value (clean_diagonal).
    if (a.get_data_type() == c && st == src && writable_plain(a, src) && stored_rows(a, c) &&
        src != Structure::ANTISYMMETRIC && src != Structure::HERMITIAN && src != Structure::SKEW_HERMITIAN) {
        MatrixOptions opts;
        if (const auto* t = dynamic_cast<const TriangularMatrixBase*>(&a)) opts.has_diagonal = t->has_diagonal();
        auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), c, st, "", opts);
        run(const_cast<MatrixBase&>(a), *out);  // read only: map_rows writes `out`
        debug_trace::set_last(trace);
        return narrowed(std::move(out), result);
    }
    auto in = operand_as(a, c, st);
    clean_diagonal(*in, src, c);
    std::unique_ptr<MatrixBase> fresh;
    if (st != Structure::DENSE && st != in->get_structure())
        fresh = ObjectFactory::create_matrix(a.rows(), a.cols(), c, st, "");
    run(*in, fresh ? *fresh : *in);
    debug_trace::set_last(trace);
    return narrowed(fresh ? std::move(fresh) : std::move(in), result);
}

// f(compute type tag) for a compute dtype.
template <class F>
void by_compute_dtype(DataType c, F&& f) {
    switch (c) {
        case DataType::FLOAT32: f(float{}); return;
        case DataType::FLOAT64: f(double{}); return;
        case DataType::COMPLEX_FLOAT32: f(std::complex<float>{}); return;
        case DataType::COMPLEX_FLOAT64: f(std::complex<double>{}); return;
        case DataType::INT8: f(int8_t{}); return;
        case DataType::INT16: f(int16_t{}); return;
        case DataType::INT32: f(int32_t{}); return;
        case DataType::INT64: f(int64_t{}); return;
        case DataType::UINT64: f(uint64_t{}); return;
        default: throw std::logic_error(std::string("map: no compute type for ") + dtype_name(c));
    }
}

std::unique_ptr<MatrixBase> float_map(const MatrixBase& a, MathFn f, DataType result) {
    const DataType c = compute_dtype(result);
    return map_route(a, algebra_of(f), c, result, "map.float", [&](MatrixBase& in, MatrixBase& out) {
        switch (c) {
            case DataType::FLOAT32: map_dispatch<float>(f, in, out); break;
            case DataType::FLOAT64: map_dispatch<double>(f, in, out); break;
            case DataType::COMPLEX_FLOAT32: map_dispatch<std::complex<float>>(f, in, out); break;
            case DataType::COMPLEX_FLOAT64: map_dispatch<std::complex<double>>(f, in, out); break;
            default: throw std::logic_error("unary_math: compute dtype");
        }
    });
}

// |z| of a complex operand: a real result (a Hermitian or skew-Hermitian matrix's is symmetric).
std::unique_ptr<MatrixBase> complex_abs(const MatrixBase& a) {
    const DataType result = real_of_complex(a.get_data_type());
    const DataType c = compute_dtype(a.get_data_type());
    const DataType rc = real_of_complex(c);
    Structure st = result_structure(a, algebra_of(MathFn::Abs));
    const Structure src = a.get_structure();
    auto in = operand_as(a, c, st);
    clean_diagonal(*in, src, c);
    // |z| is real: a Hermitian result class is a symmetric one.
    const Structure out_st = st == Structure::HERMITIAN ? Structure::SYMMETRIC : st;
    MatrixOptions opts;
    if (const auto* t = dynamic_cast<const TriangularMatrixBase*>(in.get()); t && out_st == Structure::TRIANGULAR)
        opts.has_diagonal = t->has_diagonal();
    auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), rc, out_st, "", opts);
    if (c == DataType::COMPLEX_FLOAT32) map_rows<std::complex<float>, float>(*in, *out, [](std::complex<float> z) { return std::abs(z); });
    else map_rows<std::complex<double>, double>(*in, *out, [](std::complex<double> z) { return std::abs(z); });
    debug_trace::set_last("map.complex_abs");
    return narrowed(std::move(out), result);
}

template <MathFn F, typename T>
void int_rows(MatrixBase& in, MatrixBase& out) {
    map_rows<T, T>(in, out, [](T x) { return int_fn<F>(x); });
}

template <MathFn F>
std::unique_ptr<MatrixBase> int_map_typed(const MatrixBase& a, DataType c, DataType result) {
    return map_route(a, algebra_of(F), c, result, "map.int", [&](MatrixBase& in, MatrixBase& out) {
        switch (c) {
            case DataType::INT8: int_rows<F, int8_t>(in, out); break;
            case DataType::INT16: int_rows<F, int16_t>(in, out); break;
            case DataType::INT32: int_rows<F, int32_t>(in, out); break;
            case DataType::INT64: int_rows<F, int64_t>(in, out); break;
            case DataType::UINT64: int_rows<F, uint64_t>(in, out); break;
            default: throw std::logic_error("unary_math: integer compute dtype");
        }
    });
}

// abs and sign of integers; floor, ceil, trunc of integers and bool are their values.
std::unique_ptr<MatrixBase> int_route(const MatrixBase& a, MathFn f) {
    const DataType d = a.get_data_type();
    if (f == MathFn::Floor || f == MathFn::Ceil || f == MathFn::Trunc || (f == MathFn::Abs && (d == DataType::BIT || is_unsigned_int_dtype(d)))) {
        debug_trace::set_last("map.copy");
        return convert(a, d, Keep::Structure);
    }
    if (f == MathFn::Sign) {
        if (d == DataType::BIT) no_loop(f, d);
        return int_map_typed<MathFn::Sign>(a, compute_dtype(d), d);
    }
    // abs of a signed integer: value bounds (|min| needs the next wider dtype; NumPy wraps).
    const auto r = int_range(a);
    if (!r) throw std::logic_error("unary_math: integer range");
    const int128 hi = std::max(r->hi < 0 ? -r->hi : r->hi, r->lo < 0 ? -r->lo : r->lo);
    const auto dt = bounded_int_dtype(IntRange{0, hi}, d);
    if (!dt) throw std::overflow_error("absolute: integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    const DataType c = *dt == DataType::UINT64 ? DataType::UINT64 : compute_dtype(*dt);
    return int_map_typed<MathFn::Abs>(a, c, *dt);
}

// isnan, isinf, isfinite from comparisons (their classes and bit results come with them):
// x != x is nan; x - x == x - x is finite (inf - inf and nan - nan are nan).
std::unique_ptr<MatrixBase> predicate(const MatrixBase& a, MathFn f) {
    const DataType d = a.get_data_type();
    const bool exact = d == DataType::BIT || is_int_dtype(d);
    debug_trace::set_last("map.predicate");
    if (f == MathFn::Isnan) return compare(a, a, CompareOp::Ne);
    if (exact) return compare(a, a, f == MathFn::Isinf ? CompareOp::Ne : CompareOp::Eq);
    const auto diff = subtract(a, a);
    auto finite = compare(*diff, *diff, CompareOp::Eq);
    if (f == MathFn::Isfinite) return finite;
    const auto not_nan = compare(a, a, CompareOp::Eq);
    const auto not_finite = bitwise_not(*finite);
    return bitwise(*not_nan, *not_finite, BitwiseOp::And);
}

// ---- power: a ** s, s ** a (OPERATOR_LAYER.md §3.5) -----------------------------------------

// b^k in 64-bit modular arithmetic: the exact value whenever it fits 64 bits (the callers' value
// bounds make it fit the result dtype).
inline uint64_t ipow_u64(uint64_t b, uint64_t k) {
    uint64_t r = 1;
    while (k) {
        if (k & 1) r *= b;
        k >>= 1;
        if (k) b *= b;
    }
    return r;
}
template <typename T>
inline uint64_t bits64(T x) {
    if constexpr (std::is_signed_v<T>) return static_cast<uint64_t>(static_cast<int64_t>(x));
    else return static_cast<uint64_t>(x);
}

// NumPy's complex power (npy_cpow): 1 for a zero exponent; 0 or nan for a zero base; an integer
// exponent below 100 in magnitude by repeated products (then 1 / r for a negative one, Smith's
// division); the C library's cpow otherwise.
template <typename C>
inline C cmul(C a, C b) {
    return C(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}
template <typename C>
inline C cdiv(C a, C b) {
    using P = typename C::value_type;
    const P ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    if (std::fabs(br) >= std::fabs(bi)) {
        if (br == P(0) && bi == P(0)) return C(ar / std::fabs(br), ai / std::fabs(bi));
        const P rat = bi / br, scl = P(1) / (br + bi * rat);
        return C((ar + ai * rat) * scl, (ai - ar * rat) * scl);
    }
    const P rat = br / bi, scl = P(1) / (bi + br * rat);
    return C((ar * rat + ai) * scl, (ai * rat - ar) * scl);
}
template <typename C>
inline C npy_cpow(C a, C b) {
    using P = typename C::value_type;
    const P br = b.real(), bi = b.imag();
    if (br == P(0) && bi == P(0)) return C(1, 0);
    if (a.real() == P(0) && a.imag() == P(0))
        return br > P(0) ? C(0, 0) : C(std::numeric_limits<P>::quiet_NaN(), std::numeric_limits<P>::quiet_NaN());
    if (bi == P(0) && std::fabs(br) < P(100) && br == std::trunc(br)) {
        int n = static_cast<int>(br);
        if (n == 1) return a;
        if (n == 2) return cmul(a, a);
        if (n == 3) return cmul(a, cmul(a, a));
        if (n < 0) n = -n;
        C aa(1, 0), p = a;
        for (int mask = 1;; mask <<= 1) {
            if (n & mask) aa = cmul(aa, p);
            if (n < (mask << 1)) break;
            p = cmul(p, p);
        }
        return br < P(0) ? cdiv(C(1, 0), aa) : aa;
    }
    // exp(b log a), as glibc's cpow (NumPy's on Linux) and NumPy's own fallback compute it;
    // MSVC's std::pow(complex) takes another route, far past 4 ulp of NumPy's for 1.5-0.5j. A
    // complex64 power goes through complex128 (exp(b log a) in single precision loses the bits of
    // b log a; the result is rounded once).
    if constexpr (std::is_same_v<P, float>) {
        const std::complex<double> ad(a), bd(b);
        return C(std::exp(cmul(bd, std::log(ad))));
    } else {
        return std::exp(cmul(b, std::log(a)));
    }
}

template <typename T>
inline T pow_value(T x, T e) {
    if constexpr (is_cplx_v<T>) return npy_cpow(x, e);
    else return std::pow(x, e);
}

// The exponents NumPy's `**` gives their own loops (ndarray.__pow__): x * x, sqrt; pow otherwise.
enum class PowKind { General, Square, Sqrt };

template <PowKind K, typename T>
void pow_rows(MatrixBase& in, MatrixBase& out, T e) {
    if constexpr (K == PowKind::Square) {
        if constexpr (is_cplx_v<T>) map_rows<T, T>(in, out, [](T x) { return cmul(x, x); });
        else map_rows<T, T>(in, out, [](T x) { return x * x; });
    } else if constexpr (K == PowKind::Sqrt) {
        map_rows<T, T>(in, out, [](T x) { return std::sqrt(x); });
    } else {
        map_rows<T, T>(in, out, [e](T x) { return pow_value(x, e); });
    }
}
template <typename T>
void rpow_rows(MatrixBase& in, MatrixBase& out, T b) {
    map_rows<T, T>(in, out, [b](T x) { return pow_value(b, x); });
}
template <typename T>
void int_pow_rows(MatrixBase& in, MatrixBase& out, uint64_t s, bool reflected) {
    if (reflected) map_rows<T, T>(in, out, [s](T x) { return static_cast<T>(ipow_u64(s, bits64(x))); });
    else if (s == 2) map_rows<T, T>(in, out, [](T x) { return static_cast<T>(x * x); });  // exact: value bounds
    else map_rows<T, T>(in, out, [s](T x) { return static_cast<T>(ipow_u64(bits64(x), s)); });
}

// The scalar as the result's precision holds it (NumPy converts a Python scalar to the array's
// dtype first: float16 M ** 0.1 raises to float16(0.1)).
double held_as(double x, DataType result) {
    switch (result) {
        case DataType::FLOAT16: case DataType::COMPLEX_FLOAT16: return static_cast<float>(float16_t(x));
        case DataType::FLOAT32: case DataType::COMPLEX_FLOAT32: return static_cast<double>(static_cast<float>(x));
        default: return x;
    }
}

int128 ipow_sat(int128 b, uint64_t k) {
    int128 r = 1;
    while (k) {
        if (k & 1) r = range_mul({r, r}, {b, b}).lo;
        k >>= 1;
        if (k) b = range_mul({b, b}, {b, b}).lo;
    }
    return r;
}

// The exact range of x^k for x in r (k >= 0), saturated.
IntRange pow_range(IntRange r, uint64_t k) {
    if (k == 0) return {1, 1};
    if (k & 1) return {ipow_sat(r.lo, k), ipow_sat(r.hi, k)};
    const int128 alo = r.lo < 0 ? -r.lo : r.lo, ahi = r.hi < 0 ? -r.hi : r.hi;
    const int128 small_mag = (r.lo <= 0 && r.hi >= 0) ? int128(0) : std::min(alo, ahi);
    return {ipow_sat(small_mag, k), ipow_sat(std::max(alo, ahi), k)};
}

// The exact range of s^e for e in r (0 <= r.lo): its extremes are at the two ends of r and next
// to them (|s| >= 2 grows with e, a negative s alternates sign; s in -1..1 takes at most 2 values).
IntRange rpow_range(int128 s, IntRange r) {
    int128 lo = 0, hi = 0;
    bool first = true;
    const int128 es[4] = {r.lo, r.lo + 1, r.hi - 1, r.hi};
    for (const int128 e : es) {
        if (e < r.lo || e > r.hi) continue;
        const int128 v = ipow_sat(s, static_cast<uint64_t>(e));
        if (first || v < lo) lo = v;
        if (first || v > hi) hi = v;
        first = false;
    }
    return {lo, hi};
}

[[noreturn]] void negative_int_power() {
    throw std::invalid_argument("Integers to negative integer powers are not allowed.");
}

// An integer result: exact under value bounds (the dtype widens where a value needs it; NumPy
// wraps), computed in 64-bit modular arithmetic.
std::unique_ptr<MatrixBase> int_power(const MatrixBase& a, const ScalarArg& s, bool reflected, DataType floor) {
    const auto ar = int_range(a);
    const auto sr = int_range(s);
    if (!ar || !sr) throw std::logic_error("power: integer range");
    const int128 sv = sr->lo;
    IntRange r{};
    Algebra alg{false, 0, true, false};
    if (!reflected) {
        if (sv < 0) negative_int_power();
        const uint64_t k = static_cast<uint64_t>(sv);
        r = pow_range(*ar, k);
        alg = {k > 0, k == 0 || (k & 1) == 0 ? 2 : 1, true, false};
    } else {
        if (a.rows() * a.cols() > 0 && ar->lo < 0) negative_int_power();
        r = a.rows() * a.cols() > 0 ? rpow_range(sv, *ar) : IntRange{1, 1};
    }
    const auto dt = bounded_int_dtype(r, floor);
    if (!dt) throw std::overflow_error("power: integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    const DataType c = *dt == DataType::UINT64 ? DataType::UINT64 : compute_dtype(*dt);
    const uint64_t sbits = static_cast<uint64_t>(sv);  // modulo 2^64
    return map_route(a, alg, c, *dt, "map.power.int", [&](MatrixBase& in, MatrixBase& out) {
        by_compute_dtype(c, [&](auto tag) {
            if constexpr (std::is_integral_v<decltype(tag)>) int_pow_rows<decltype(tag)>(in, out, sbits, reflected);
            else throw std::logic_error("power: integer compute dtype");
        });
    });
}

// A float or complex result, in its compute dtype (float16 in float32, as NumPy).
std::unique_ptr<MatrixBase> float_power(const MatrixBase& a, const ScalarArg& s, bool reflected, DataType result) {
    const DataType c = compute_dtype(result);
    const bool cplx = is_complex_dtype(result);
    const std::complex<double> v0 = s.as_complex();
    const std::complex<double> v(held_as(v0.real(), result), held_as(v0.imag(), result));
    Algebra alg{false, 0, false, cplx};
    if (!reflected) {
        const double e = v.real();
        const bool integral = v.imag() == 0.0 && std::isfinite(e) && e == std::trunc(e);
        // Complex: an integer exponent below 100 is repeated products (odd / even, conjugation
        // compatible); others are the C library's cpow with its branch cut.
        const bool products = integral && (!cplx || std::fabs(e) < 100.0);
        const int parity = !integral ? 0 : std::fmod(e, 2.0) == 0.0 ? 2 : 1;
        alg = {e > 0.0, products ? parity : 0, products || !cplx, cplx && !products};
    } else {
        // s ** x = exp(x log s): conjugation compatible for a positive real s.
        alg.conj = v.imag() == 0.0 && v.real() > 0.0;
    }
    return map_route(a, alg, c, result, "map.power", [&](MatrixBase& in, MatrixBase& out) {
        by_compute_dtype(c, [&](auto tag) {
            using T = decltype(tag);
            if constexpr (is_cplx_v<T> || std::is_floating_point_v<T>) {
                T e;
                if constexpr (is_cplx_v<T>) e = T(static_cast<typename T::value_type>(v.real()), static_cast<typename T::value_type>(v.imag()));
                else e = static_cast<T>(v.real());
                if (reflected) rpow_rows<T>(in, out, e);
                else if (v == std::complex<double>(2.0, 0.0)) pow_rows<PowKind::Square, T>(in, out, e);
                else if (v == std::complex<double>(0.5, 0.0)) pow_rows<PowKind::Sqrt, T>(in, out, e);
                else pow_rows<PowKind::General, T>(in, out, e);
            } else {
                throw std::logic_error("power: float compute dtype");
            }
        });
    });
}

}  // namespace

std::optional<MathFn> math_fn_by_name(std::string_view name) {
    if (name == "abs") return MathFn::Abs;
    for (const auto& x : kFns)
        if (name == x.name) return x.fn;
    return std::nullopt;
}

const char* math_fn_name(MathFn f) { return info(f).name; }

DataType power_result_dtype(DataType a, const ScalarArg& s) {
    // NumPy has no bool power loop: bool ** bool and bool ** a Python int are int8.
    if (a == DataType::BIT && s.kind == ScalarArg::Kind::Int && (!s.strong || s.strong_dtype == DataType::BIT))
        return DataType::INT8;
    const DataType r = scalar_result_dtype(a, ScalarOpKind::Mul, s);
    return r == DataType::BIT ? DataType::INT8 : r;
}

std::unique_ptr<MatrixBase> scalar_power(const MatrixBase& a, const ScalarArg& s, bool reflected) {
    // A lower triangle: the power of its transpose, transposed (element-wise).
    if (a.get_structure() == Structure::TRIANGULAR && a.is_transposed() && !a.is_subview())
        return scalar_power(*a.transpose(), s, reflected)->transpose();
    const DataType d = a.get_data_type();
    if (s.beyond_64_bits && (d == DataType::BIT || is_int_dtype(d)))
        throw std::overflow_error("Python integer out of bounds for " + std::string(dtype_name(d)));
    const DataType result = power_result_dtype(d, s);
    if (result == DataType::BIT || is_int_dtype(result)) return int_power(a, s, reflected, result);
    return float_power(a, s, reflected, result);
}

std::unique_ptr<MatrixBase> unary_math(const MatrixBase& a, MathFn f) {
    const DataType d = a.get_data_type();
    // A lower triangle (a transposed upper one): f of its transpose, transposed (element-wise).
    if (a.get_structure() == Structure::TRIANGULAR && a.is_transposed() && !a.is_subview())
        return unary_math(*a.transpose(), f)->transpose();
    const bool cplx = is_complex_dtype(d);
    switch (f) {
        case MathFn::Isnan: case MathFn::Isinf: case MathFn::Isfinite: return predicate(a, f);
        case MathFn::Square: {
            // NumPy's square of bool is int8 (bool * bool is bool).
            if (d == DataType::BIT) {
                const auto w = convert(a, DataType::INT8, Keep::Structure);
                return elementwise_multiply(*w, *w);
            }
            return elementwise_multiply(a, a);
        }
        case MathFn::Abs: case MathFn::Sign: case MathFn::Floor: case MathFn::Ceil: case MathFn::Trunc:
            if (d == DataType::BIT || is_int_dtype(d)) return int_route(a, f);
            if (cplx && f == MathFn::Abs) return complex_abs(a);
            if (cplx && f != MathFn::Sign) no_loop(f, d);
            return float_map(a, f, d);
        case MathFn::Cbrt:
            if (cplx) no_loop(f, d);
            return float_map(a, f, float_result_dtype(d));
        default: return float_map(a, f, float_result_dtype(d));
    }
}

}  // namespace pycauset
