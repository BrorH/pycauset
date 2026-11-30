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

// --- Helpers ---

namespace {

    inline std::pair<uint64_t, uint64_t> broadcast_shape_2d(const MatrixBase& a, const MatrixBase& b, const char* opname) {
        const uint64_t ar = a.rows();
        const uint64_t ac = a.cols();
        const uint64_t br = b.rows();
        const uint64_t bc = b.cols();
        if (ar == br && ac == bc) return {ar, ac};
        // NumPy's 2D broadcasting: equal axes, or one of them 1 (then the other, 0 included). A
        // flag, not 0, marks failure: (0, 3) + (1, 3) is (0, 3) (review 3.6 C-7).
        bool ok = true;
        auto dim = [&ok](uint64_t x, uint64_t y) -> uint64_t {
            if (x == y || y == 1) return x;
            if (x == 1) return y;
            ok = false;
            return 0;
        };
        const uint64_t rr = dim(ar, br);
        const uint64_t rc = dim(ac, bc);
        if (!ok) {
            std::string msg = std::string(opname) + ": operands could not be broadcast together with shapes (" +
                              std::to_string(ar) + "," + std::to_string(ac) + ") and (" +
                              std::to_string(br) + "," + std::to_string(bc) + ")";
            throw std::invalid_argument(msg);
        }
        return {rr, rc};
    }
}

bool is_identity(const MatrixBase& m) {
    return m.get_structure() == Structure::IDENTITY;
}

// --- Matrix Operations ---

// Structure rule: identity (+ - *) identity of one dtype is a scaled identity, O(1), for every
// dtype whose result dtype is the operands' (bool + bool counts in int32: the general path).
// The factor is the combined value of the two views: conj?(s_a) op conj?(s_b).
static std::unique_ptr<MatrixBase> identity_pair(const MatrixBase& a, const MatrixBase& b, promotion::BinaryOp op,
                                          const char* name, const std::string& result_file) {
    if (!is_identity(a) || !is_identity(b)) return nullptr;
    // Unequal shapes broadcast (a 1 x 1 identity) or raise: the general path decides (it threw
    // where NumPy broadcasts, review 3.3 C-1).
    if (a.rows() != b.rows() || a.cols() != b.cols()) return nullptr;
    (void)name;
    const DataType dt = a.get_data_type();
    if (!result_file.empty() || b.get_data_type() != dt || a.is_subview() || b.is_subview()) return nullptr;
    if (promotion::resolve(op, dt, dt).result_dtype != dt) return nullptr;
    const auto value = [](const MatrixBase& m) {
        return m.is_conjugated() ? std::conj(m.get_scalar()) : m.get_scalar();
    };
    std::complex<double> f;
    switch (op) {
        case promotion::BinaryOp::Add: f = value(a) + value(b); break;
        case promotion::BinaryOp::Subtract: f = value(a) - value(b); break;
        default: f = value(a) * value(b); break;
    }
    auto out = std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(a.clone().release()));
    out->set_conjugated(false);
    out->set_scalar(f);
    return out;
}

// C + C^T / C - C^T for a causal (bit, strictly upper triangular) C: a closure view over C's
// bits (LAZY.md L2b). sign_op = +1 for add, -1 for subtract.
static std::unique_ptr<MatrixBase> try_bit_closure(const MatrixBase& a, const MatrixBase& b, int sign_op,
                                                   const std::string& result_file) {
    if (!lazy_enabled().load() || !result_file.empty()) return nullptr;
    if (a.get_data_type() != DataType::BIT || b.get_data_type() != DataType::BIT) return nullptr;
    if (a.get_structure() != Structure::TRIANGULAR || b.get_structure() != Structure::TRIANGULAR) return nullptr;
    if (!a.shared_mapper() || a.shared_mapper() != b.shared_mapper()) return nullptr;
    if (a.is_transposed() == b.is_transposed()) return nullptr;
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    if (a.is_subview() || b.is_subview()) return nullptr;
    // The closure reads the bits of a strictly upper C (C ± C^T); a diagonal goes the dense way.
    if (static_cast<const TriangularMatrixBase&>(a).has_diagonal()) return nullptr;
    if (promotion::resolve(sign_op > 0 ? promotion::BinaryOp::Add : promotion::BinaryOp::Subtract,
                           DataType::BIT, DataType::BIT).result_dtype != DataType::INT32) return nullptr;
    auto out = std::make_unique<BitClosure<int32_t>>(a.rows(), a.shared_mapper(), sign_op);
    if (sign_op < 0 && a.is_transposed()) out->set_scalar(-1.0);  // C^T - C = -(C - C^T)
    return out;
}

// K - K^T (or K^T - K) for a cast view K = k * C (LAZY.md L2; K_R - K_A, the Pauli-Jordan
// function of a causal set from its retarded propagator 0.5 * C): a closure over C's bits. Its
// cells are the eager antisymmetric result's, A(i, j) - B(i, j) above the diagonal, where an
// operand reads its cell value through its factor when it is the untransposed one and its
// empty triangle (0 through the factor) when transposed. The symmetric K + K^T is left to the
// eager path (its diagonal, 0 + 0 through the factor, can be a signed zero no closure holds).
template <typename T>
static std::unique_ptr<MatrixBase> try_view_closure_t(const MatrixBase& a, const MatrixBase& b) {
    const auto* ka = dynamic_cast<const BitScaledMatrix<T>*>(&a);
    const auto* kb = dynamic_cast<const BitScaledMatrix<T>*>(&b);
    if (!ka || !kb || ka->is_materialized() || kb->is_materialized() || ka->has_diagonal() || kb->has_diagonal()) return nullptr;
    if (a.shared_mapper() != b.shared_mapper() || a.is_transposed() == b.is_transposed()) return nullptr;
    if (a.view_origin() != b.view_origin()) return nullptr;  // one evaluation: K and K.T (PersistentObject)
    if (a.get_scalar() != b.get_scalar() || a.get_scalar().imag() != 0.0 || a.is_subview() || b.is_subview()) return nullptr;
    auto same = [](T x, T y) {
        if constexpr (std::is_same_v<T, double>) return std::memcmp(&x, &y, sizeof x) == 0;
        else return x == y;
    };
    if (!same(ka->one(), kb->one()) || !same(ka->zero(), kb->zero())) return nullptr;
    const std::complex<double> f = a.get_scalar();
    auto read = [&](T c) -> T {  // the element-wise kernel's logical read
        if constexpr (std::is_same_v<T, double>) return view_value(c, f, false).real();
        else return static_cast<int32_t>(view_value(c, f, false).real());
    };
    const T empty = read(T(0));
    auto at = [&](const MatrixBase& x, T c) { return x.is_transposed() ? empty : read(c); };
    auto minus = [](T x, T y) -> T {
        if constexpr (std::is_same_v<T, double>) return x - y;
        else return static_cast<int32_t>(scalar::WrapMinus{}(x, y));
    };
    const T one = minus(at(a, ka->one()), at(b, ka->one()));
    const T zero = minus(at(a, ka->zero()), at(b, ka->zero()));
    return std::make_unique<BitClosure<T>>(a.rows(), a.shared_mapper(), -1, one, zero);
}

static std::unique_ptr<MatrixBase> try_view_closure(const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    if (!lazy_enabled().load() || !result_file.empty() || a.get_data_type() != b.get_data_type()) return nullptr;
    if (a.get_data_type() == DataType::INT32) return try_view_closure_t<int32_t>(a, b);
    if (a.get_data_type() == DataType::FLOAT64) return try_view_closure_t<double>(a, b);
    return nullptr;
}

// Normaliser rule: A^T op B^T for dense A, B of one shape is (A op B)^T. The kernel then reads
// both operands contiguously and the result is returned viewed transposed, as NumPy keeps
// column order (strided reads made dense.T + dense.T 0.27x NumPy). Bit and complex32 storage
// are their own classes and go the general way.
template <typename Op>
static std::unique_ptr<MatrixBase> transposed_pair(const MatrixBase& a, const MatrixBase& b,
                                                   const std::string& result_file, Op op) {
    if (!result_file.empty()) return nullptr;
    if (a.get_structure() != Structure::DENSE || b.get_structure() != Structure::DENSE) return nullptr;
    if (!a.is_transposed() || !b.is_transposed() || a.is_subview() || b.is_subview()) return nullptr;
    if (a.rows() != b.rows() || a.cols() != b.cols()) return nullptr;
    for (DataType dt : {a.get_data_type(), b.get_data_type()}) {
        if (dt == DataType::BIT || dt == DataType::COMPLEX_FLOAT16) return nullptr;
    }
    const auto at = a.transpose();
    const auto bt = b.transpose();
    return op(*at, *bt)->transpose();
}

// Normaliser rule: an operand lower triangular (a transposed triangle: T.T, C.T * 2) and none
// upper: A op B = (A^T op B^T)^T, so the structure rules (which know the upper triangle) keep
// the lower one: lower + diagonal, lower + lower and lower * anything are lower triangular.
// They came out dense (review session 10, area 3.6 item 13). Division keeps no structure.
template <typename Op>
static std::unique_ptr<MatrixBase> lower_pair(const MatrixBase& a, const MatrixBase& b, bool multiply,
                                              const std::string& result_file, Op op) {
    if (!result_file.empty() || a.is_subview() || b.is_subview()) return nullptr;
    if (a.rows() != a.cols() || b.rows() != b.cols() || a.rows() != b.rows()) return nullptr;
    auto tri = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR; };
    auto lower = [&](const MatrixBase& m) { return tri(m) && m.is_transposed(); };
    auto upper = [&](const MatrixBase& m) { return tri(m) && !m.is_transposed(); };
    auto diag = [](const MatrixBase& m) {
        return m.get_structure() == Structure::DIAGONAL || m.get_structure() == Structure::IDENTITY;
    };
    if (!(lower(a) || lower(b)) || upper(a) || upper(b)) return nullptr;
    // + and -: the other operand must have no upper part either (lower or diagonal).
    if (!multiply && !((lower(a) || diag(a)) && (lower(b) || diag(b)))) return nullptr;
    for (DataType dt : {a.get_data_type(), b.get_data_type()}) {
        if (dt == DataType::COMPLEX_FLOAT16) return nullptr;
    }
    const auto at = a.transpose();
    const auto bt = b.transpose();
    return op(*at, *bt)->transpose();
}

// C + cI, C - cI, cI +- C for a strict causal C (LAZY.md L2, the diagonal shift; I - C is the
// matrix whose inverse counts chains): a BitScaledMatrix over C's bits with a diagonal value,
// when the result is int32 / float64 triangular. Its three stored values (bit set, bit clear,
// diagonal) are the eager result's, read off the same operation on a 3 x 3 probe through the
// same code path (`op`), so they are the eager values by construction (signed zeros of -0.0 * I
// included). It was a full packed copy (n = 6000: 0.19 s, 144 MB).
template <typename Op>
static std::unique_ptr<MatrixBase> bit_shift(const MatrixBase& a, const MatrixBase& b, promotion::BinaryOp bop,
                                             const std::string& result_file, Op op) {
    static thread_local bool probing = false;
    if (probing || !lazy_enabled().load() || !result_file.empty()) return nullptr;
    const bool c_first = a.get_data_type() == DataType::BIT;
    const MatrixBase& c = c_first ? a : b;
    const MatrixBase& id = c_first ? b : a;
    const auto* bits = dynamic_cast<const TriangularMatrix<bool>*>(&c);
    if (!bits || c.is_subview() || c.is_transposed() || bits->has_diagonal() ||
        c.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    if (id.get_structure() != Structure::IDENTITY || id.is_subview() || c.rows() != c.cols() || id.rows() != c.rows() ||
        id.cols() != c.cols() || c.rows() < 1) return nullptr;
    const DataType r = promotion::resolve(bop, a.get_data_type(), b.get_data_type()).result_dtype;
    if (r != DataType::INT32 && r != DataType::FLOAT64) return nullptr;
    auto pc3 = std::make_unique<TriangularMatrix<bool>>(3);
    pc3->set(0, 1, true);
    auto pid = ObjectFactory::create_matrix(3, 3, id.get_data_type(), Structure::IDENTITY, std::string());
    pid->set_scalar(id.get_scalar());
    pid->set_conjugated(id.is_conjugated());
    std::unique_ptr<MatrixBase> p;
    probing = true;
    try {
        p = c_first ? op(*pc3, *pid) : op(*pid, *pc3);
    } catch (...) {
        probing = false;
        throw;
    }
    probing = false;
    if (!p || p->get_structure() != Structure::TRIANGULAR || p->get_data_type() != r || p->is_transposed() ||
        p->get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    if (const auto* t = dynamic_cast<const TriangularMatrixBase*>(p.get()); !t || !t->has_diagonal()) return nullptr;
    auto at = [&](uint64_t i, uint64_t j) { return p->get_element_as_complex(i, j).real(); };
    if (std::signbit(at(0, 0)) != std::signbit(at(2, 2)) || !(at(0, 0) == at(2, 2) || std::isnan(at(0, 0)))) return nullptr;
    if (r == DataType::INT32) {
        return std::make_unique<BitScaledMatrix<int32_t>>(c.rows(), c.shared_mapper(), false, static_cast<int32_t>(at(0, 1)),
                                                          static_cast<int32_t>(at(0, 2)), static_cast<int32_t>(at(0, 0)));
    }
    return std::make_unique<BitScaledMatrix<double>>(c.rows(), c.shared_mapper(), false, at(0, 1), at(0, 2), at(0, 0));
}

namespace {
enum class Ew { Add, Sub, Mul, Div };

// The one entry of the four element-wise operations (review 3.6 C-16: four copies of this body).
// Shortcuts by structure first (a transposed pair, an identity operand, a causal closure
// C +- C^T, bool counts / AND on the packed words); then the result's dtype and structure from
// the resolvers, and the kernel. Division is not structure-preserving (0 / 0 off a triangle):
// its result is dense.
// Value bounds (PLAN F1.4a, maintainer decision: integer arithmetic never wraps silently). For
// integer operands the result's exact range (the operands' extremes, interval arithmetic)
// chooses the dtype: NumPy's when it holds the range (the usual path, nullptr here), otherwise
// the smallest wider one (ValueBounds.hpp), the operands converted to it first (their extremes
// carry over). Past 64 bits: computed exactly per element in int64 / uint64, OverflowError on an
// actual overflow. bool + bool counting keeps its int32 (F1.4b).
std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, const std::string& result_file);

static std::unique_ptr<MatrixBase> checked_int64_elementwise(Ew op, const MatrixBase& a, const MatrixBase& b, bool to_signed,
                                                             const std::pair<uint64_t, uint64_t>& shape) {
    const auto [rows, cols] = shape;
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    std::unique_ptr<MatrixBase> ha, hb;
    std::vector<int64_t> x(a.rows() * a.cols()), y(b.rows() * b.cols());
    if (!x.empty() && !read_rows(a, 0, a.rows(), x.data())) { ha = write_out(a); read_rows(*ha, 0, a.rows(), x.data()); }
    if (!y.empty() && !read_rows(b, 0, b.rows(), y.data())) { hb = write_out(b); read_rows(*hb, 0, b.rows(), y.data()); }
    auto out = ObjectFactory::create_matrix(rows, cols, to_signed ? DataType::INT64 : DataType::UINT64, Structure::DENSE, "");
    const int128 lo = to_signed ? std::numeric_limits<int64_t>::min() : 0;
    const int128 hi = to_signed ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                  : static_cast<int128>(std::numeric_limits<uint64_t>::max());
    debug_trace::set_last("elementwise.checked_int64");
    std::atomic<bool> overflow{false};
    auto val = [](const std::vector<int64_t>& v, bool u, uint64_t k) -> int128 {
        return u ? static_cast<int128>(static_cast<uint64_t>(v[k])) : static_cast<int128>(v[k]);
    };
    ParallelFor(0, rows, [&](size_t i) {
        for (uint64_t j = 0; j < cols; ++j) {
            const uint64_t ka = (a.rows() == 1 ? 0 : i) * a.cols() + (a.cols() == 1 ? 0 : j);
            const uint64_t kb = (b.rows() == 1 ? 0 : i) * b.cols() + (b.cols() == 1 ? 0 : j);
            const int128 p = val(x, ua, ka), q = val(y, ub, kb);
            const int128 r = op == Ew::Add ? p + q : op == Ew::Sub ? p - q : p * q;  // |p|, |q| < 2^64: exact
            if (r < lo || r > hi) { overflow = true; return; }
            if (to_signed) static_cast<DenseMatrix<int64_t>&>(*out).data()[i * cols + j] = static_cast<int64_t>(r);
            else static_cast<DenseMatrix<uint64_t>&>(*out).data()[i * cols + j] = static_cast<uint64_t>(r);
        }
    });
    if (overflow) throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    return out;
}

static std::unique_ptr<MatrixBase> bounded_elementwise(Ew op, promotion::BinaryOp bop, const MatrixBase& a, const MatrixBase& b,
                                                       const char* name, const std::string& result_file) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool ia = is_int_dtype(da), ib = is_int_dtype(db);
    if (!(ia || ib) || !(ia || da == DataType::BIT) || !(ib || db == DataType::BIT)) return nullptr;
    // uint64 with a signed integer (F-035b): no integer dtype holds both ranges, so NumPy computes
    // in float64 (inexact) and PyCauset raised. The exact result's range picks int64 or uint64.
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da))) {
        const auto ra = int_range(a), rb = int_range(b);
        if (!ra || !rb) return nullptr;
        const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
        // Exact per element from the operands themselves (converting one operand to the other's
        // type could wrap it): int64 when the result's range fits it, otherwise uint64 when it is
        // non-negative; an element past the chosen type raises OverflowError.
        const bool to_signed = bounded_int_dtype(r, DataType::INT64).has_value() || r.lo < 0;
        return checked_int64_elementwise(op, a, b, to_signed, broadcast_shape_2d(a, b, name));
    }
    const DataType floor = promotion::resolve(bop, da, db).result_dtype;
    if (!is_int_dtype(floor)) return nullptr;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
    const auto dt = bounded_int_dtype(r, floor);
    if (dt && *dt == floor) return nullptr;
    if (dt) {
        const auto wa = widen(a, *dt), wb = widen(b, *dt);
        return elementwise_entry(op, *wa, *wb, result_file);
    }
    const bool to_signed = r.lo < 0 || !is_unsigned_int_dtype(floor);
    return checked_int64_elementwise(op, a, b, to_signed, broadcast_shape_2d(a, b, name));
}

std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    static constexpr const char* names[] = {"add", "subtract", "elementwise_multiply", "elementwise_divide"};
    static constexpr promotion::BinaryOp bops[] = {promotion::BinaryOp::Add, promotion::BinaryOp::Subtract,
                                                   promotion::BinaryOp::ElementwiseMultiply, promotion::BinaryOp::Divide};
    const char* name = names[static_cast<int>(op)];
    const promotion::BinaryOp bop = bops[static_cast<int>(op)];
    if (op != Ew::Div)
        if (auto r = bounded_elementwise(op, bop, a, b, name, result_file)) return r;

    if (auto r = transposed_pair(a, b, result_file, [op](const MatrixBase& x, const MatrixBase& y) {
            return elementwise_entry(op, x, y, "");
        })) return r;
    if (op != Ew::Div) {
        if (auto r = lower_pair(a, b, op == Ew::Mul, result_file, [op](const MatrixBase& x, const MatrixBase& y) {
                return elementwise_entry(op, x, y, "");
            })) return r;
        if (auto r = identity_pair(a, b, bop, name, result_file)) return r;
    }
    if (op == Ew::Add || op == Ew::Sub) {
        if (auto closure = try_bit_closure(a, b, op == Ew::Add ? +1 : -1, result_file)) return closure;
        if (op == Ew::Sub)
            if (auto closure = try_view_closure(a, b, result_file)) return closure;
        if (auto shift = bit_shift(a, b, bop, result_file, [op](const MatrixBase& x, const MatrixBase& y) {
                return elementwise_entry(op, x, y, "");
            })) return shift;
    }
    const auto [out_rows, out_cols] = broadcast_shape_2d(a, b, name);

    const DataType type_a = a.get_data_type(), type_b = b.get_data_type();
    const DataType res_dtype = promotion::resolve(bop, type_a, type_b).result_dtype;
    Structure res_mtype = Structure::DENSE;
    bool has_diagonal = false;
    if (op != Ew::Div) {
        const auto res_shape = structure::resolve_result_structure(bop, a, b, res_dtype);
        res_mtype = res_shape.structure;
        has_diagonal = res_shape.has_diagonal;
    }
    // Structure rules on the packed words for two bool operands of one shape: + and - count,
    // * is an AND.
    if (type_a == DataType::BIT && type_b == DataType::BIT && res_mtype == Structure::DENSE && result_file.empty() &&
        a.rows() == b.rows() && a.cols() == b.cols()) {
        if ((op == Ew::Add || op == Ew::Sub) && res_dtype == DataType::INT32) return bit_counts(a, b, op == Ew::Add ? 1 : -1);
        if (op == Ew::Mul && res_dtype == DataType::BIT) return bitwise(a, b, BitwiseOp::And);
    }

    std::unique_ptr<MatrixBase> result;
    {
        // A dense result is written completely by the kernel: no zeroing (F-096).
        std::optional<UninitializedStorage> u;
        if (res_mtype == Structure::DENSE && res_dtype != DataType::BIT && result_file.empty()) u.emplace();
        result = ObjectFactory::create_matrix(out_rows, out_cols, res_dtype, res_mtype, result_file, MatrixOptions{has_diagonal});
    }
    auto* device = ComputeContext::instance().get_device();
    switch (op) {
        case Ew::Add: device->add(a, b, *result); break;
        case Ew::Sub: device->subtract(a, b, *result); break;
        case Ew::Mul: device->elementwise_multiply(a, b, *result); break;
        case Ew::Div: device->elementwise_divide(a, b, *result); break;
    }
    return result;
}
}  // namespace

std::unique_ptr<MatrixBase> add(const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    return elementwise_entry(Ew::Add, a, b, result_file);
}

std::unique_ptr<MatrixBase> subtract(const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    return elementwise_entry(Ew::Sub, a, b, result_file);
}

std::unique_ptr<MatrixBase> elementwise_multiply(const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    return elementwise_entry(Ew::Mul, a, b, result_file);
}

std::unique_ptr<MatrixBase> elementwise_divide(const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    return elementwise_entry(Ew::Div, a, b, result_file);
}

// --- Vector Operations ---



// a . b in float64 for two real vectors whose dot is float64 (dot() below): the dense kernel
// (fixed blocks, thread-count independent), the unit-vector rule, the typed reader.
static double dot_real(const VectorBase& a, const VectorBase& b) {
    const auto dt_a = a.get_data_type();
    const auto dt_b = b.get_data_type();
    auto plain = [](const VectorBase& v) {
        return v.get_structure() == Structure::VECTOR && v.get_scalar() == std::complex<double>(1.0, 0.0);
    };
    if (plain(a) && plain(b) && dt_a == dt_b && (dt_a == DataType::FLOAT64 || dt_a == DataType::FLOAT32)) {
        return ComputeContext::instance().get_device()->dot(a, b);
    }
    // A unit vector (finite factor): sum_i u_i y_i is u_k y_k plus terms 0 * y_i, which are 0
    // unless y_i is inf or NaN (then NaN, as NumPy computes them). Same value as the full loop
    // below (it accumulates from +0.0, so a -0.0 product gives +0.0 there too); O(n) reads of y
    // instead of per-element virtual reads of both (dot with a unit vector was 0.05x NumPy).
    const auto* ua = dynamic_cast<const UnitVector*>(&a);
    const auto* ub = dynamic_cast<const UnitVector*>(&b);
    if (ua && ub) {  // two unit vectors: one product or none (exact)
        const std::complex<double> x = ua->active_value(), y = ub->active_value();
        if (std::isfinite(x.real()) && std::isfinite(y.real())) {
            debug_trace::set_last("cpu.dot.unit");
            return ua->get_active_index() == ub->get_active_index() ? 0.0 + x.real() * y.real() : 0.0;
        }
    }
    if (const UnitVector* u = ua ? ua : ub) {
        const VectorBase& o = ua ? b : a;
        const std::complex<double> uk = u->active_value();
        const std::complex<double> so = o.get_scalar();
        auto in_place = [&](auto tag) -> std::optional<double> {
            using T = typename decltype(tag)::type;
            const auto* v = dynamic_cast<const DenseVector<T>*>(&o);
            if (!v || so.imag() != 0.0 || o.is_conjugated()) return std::nullopt;
            const T* __restrict p = v->data();
            const double f = so.real();
            const uint64_t k = u->get_active_index(), n = o.size();
            const double yk = static_cast<double>(p[k]) * f;
            // Are all y_i, i != k, finite? One vectorizable pass; a second only when some value
            // is not finite and it may be y_k itself.
            // y * 0 is 0 for finite y and NaN otherwise: a sum of those is NaN iff some y is not
            // finite, and the sum vectorizes (an isfinite test per element did not).
            std::atomic<bool> all{true};
            ParallelForRange(0, n, [&](size_t i0, size_t i1) {
                const T* __restrict q = p;
                if (f == 1.0) {
                    // Unscaled: y is not finite iff its exponent bits are all set (integer
                    // compares vectorize; the floating-point sum below does not).
                    // The exponent is in the high 32-bit word (little-endian); 32-bit compares
                    // vectorize on every x86-64, 64-bit ones need SSE4.1.
                    static_assert(std::endian::native == std::endian::little);
                    constexpr uint32_t E = sizeof(T) == 8 ? 0x7ff00000u : 0x7f800000u;
                    constexpr size_t W = sizeof(T) / 4, HI = W - 1;
                    const uint32_t* __restrict w = reinterpret_cast<const uint32_t*>(q);
                    uint32_t hit = 0;
                    for (size_t i = i0; i < i1; ++i) hit |= static_cast<uint32_t>((w[i * W + HI] & E) == E);
                    if (hit) all = false;
                    return;
                }
                double z0 = 0, z1 = 0, z2 = 0, z3 = 0;
                size_t i = i0;
                for (; i + 4 <= i1; i += 4) {
                    z0 += static_cast<double>(q[i]) * f * 0.0; z1 += static_cast<double>(q[i + 1]) * f * 0.0;
                    z2 += static_cast<double>(q[i + 2]) * f * 0.0; z3 += static_cast<double>(q[i + 3]) * f * 0.0;
                }
                for (; i < i1; ++i) z0 += static_cast<double>(q[i]) * f * 0.0;
                if (std::isnan((z0 + z1) + (z2 + z3))) all = false;
            });
            bool finite = all;
            if (!all && !std::isfinite(yk)) {
                finite = true;
                for (uint64_t i = 0; i < n; ++i)
                    if (i != k && !std::isfinite(static_cast<double>(p[i]) * f)) { finite = false; break; }
            }
            debug_trace::set_last("cpu.dot.unit");
            return finite ? 0.0 + uk.real() * yk : std::numeric_limits<double>::quiet_NaN();
        };
        if (std::isfinite(uk.real())) {
            if (o.get_data_type() == DataType::FLOAT64)
                if (auto r = in_place(type_tag<double>{})) return *r;
            if (o.get_data_type() == DataType::FLOAT32)
                if (auto r = in_place(type_tag<float>{})) return *r;
        }
        if (std::isfinite(uk.real()) && dynamic_cast<const UnitVector*>(&o) == nullptr) {
            std::vector<double> y(o.size());
            if (read_rows(*as_row_matrix(o), 0, 1, y.data())) {
                const uint64_t k = u->get_active_index();
                bool finite = true;
                for (uint64_t i = 0; i < y.size(); ++i) finite &= i == k || std::isfinite(y[i]);
                debug_trace::set_last("cpu.dot.unit");
                return finite ? 0.0 + uk.real() * y[k] : std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    // Every other dtype and view: the typed row reader over the 1 x n bridge.
    std::vector<double> x(a.size()), y(b.size());
    if (read_rows(*as_row_matrix(a), 0, 1, x.data()) && read_rows(*as_row_matrix(b), 0, 1, y.data())) {
        debug_trace::set_last("cpu.dot.typed");
        double acc = 0.0;
        for (uint64_t i = 0; i < x.size(); ++i) acc += x[i] * y[i];
        return acc;
    }
    throw std::logic_error("dot: the typed reader could not read a real vector");
}

// The value-bounds dtype of an integer product with inner dimension k (PLAN F1.4c): NumPy's r
// when k x the corner products fit it, the smallest wider integer dtype otherwise, past 64 bits
// int64 / uint64 (where the exact accumulation raises on an actual overflow). One rule for
// matmul and dot.
static DataType product_int_dtype(const IntRange& ra, const IntRange& rb, uint64_t k, DataType r) {
    const IntRange sum = range_scale(range_mul(ra, rb), k);
    if (const auto dt = bounded_int_dtype(sum, r)) return *dt;
    return (sum.lo < 0 || !is_unsigned_int_dtype(r)) ? DataType::INT64 : DataType::UINT64;
}

// Integer dot (the 1-D case of matmul, same dtype rule): the exact sum of products, blocks in
// parallel, read in place for two plain dense vectors of one dtype and through the typed reader
// otherwise; int64 accumulation where the bound fits int64, 128 bits elsewhere. As a 1 x n @
// n x 1 product it wrote the transposed column out and ran the general integer kernel: 0.04x
// NumPy at n = 2^20 (session 11).
static std::unique_ptr<MatrixBase> int_dot(const VectorBase& a, const VectorBase& b, DataType r) {
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const uint64_t n = a.size();
    const DataType target = product_int_dtype(*ra, *rb, n, r);
    const bool fits64 = bounded_int_dtype(range_scale(range_mul(*ra, *rb), n), DataType::INT64).has_value();
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    constexpr uint64_t kBlock = uint64_t{1} << 14;
    const uint64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<int128> part(std::max<uint64_t>(blocks, 1), int128{0});
    auto run = [&](auto xp, auto yp) {  // element readers: i -> int128
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            if (fits64) {
                int64_t acc = 0;  // the bound fits int64: no partial sum can leave it
                for (uint64_t i = i0; i < i1; ++i) acc += static_cast<int64_t>(xp(i)) * static_cast<int64_t>(yp(i));
                part[blk] = int128{acc};
            } else {
                int128 acc{0};
                for (uint64_t i = i0; i < i1; ++i) acc += xp(i) * yp(i);
                part[blk] = acc;
            }
        });
    };
    bool done = false;
    const bool plain = a.get_scalar() == std::complex<double>(1.0, 0.0) && b.get_scalar() == std::complex<double>(1.0, 0.0) &&
                       a.get_data_type() == b.get_data_type() && a.get_data_type() != DataType::BIT;
    if (plain) {
        visit_dtype(a.get_data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                const auto* da = dynamic_cast<const DenseVector<T>*>(&a);
                const auto* db = dynamic_cast<const DenseVector<T>*>(&b);
                if (!da || !db) return;
                const T* x = da->data();
                const T* y = db->data();
                run([x](uint64_t i) { return int128{x[i]}; }, [y](uint64_t i) { return int128{y[i]}; });
                done = true;
            }
        });
    }
    if (!done) {
        std::vector<int64_t> x(n), y(n);
        if (!read_rows(*as_row_matrix(a), 0, 1, x.data()) || !read_rows(*as_row_matrix(b), 0, 1, y.data())) return nullptr;
        auto rd = [](const std::vector<int64_t>& v, bool u) {
            return [&v, u](uint64_t i) { return u ? int128{static_cast<uint64_t>(v[i])} : int128{v[i]}; };
        };
        run(rd(x, ua), rd(y, ub));
    }
    int128 total{0};
    for (const auto& p : part) total += p;  // block order: deterministic
    IntRange tr{total, total};
    if (bounded_int_dtype(tr, target) != target)
        throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    debug_trace::set_last("cpu.dot.int");
    auto out = ObjectFactory::create_matrix(1, 1, target, Structure::DENSE, std::string());
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) static_cast<DenseMatrix<T>&>(*out).data()[0] = static_cast<T>(total);
    });
    return out;
}

// Complex dot of two plain dense vectors of one complex dtype (complex64 / complex128; no factor,
// no conjugation): fixed blocks summed in double in block order (deterministic, as the real
// dot), each product NumPy's plain formula. Through the 1 x n @ n x 1 product the column was
// written out first: 0.05x NumPy at n = 2^20 (session 11).
static std::unique_ptr<MatrixBase> complex_dot(const VectorBase& a, const VectorBase& b, DataType r) {
    if (a.get_data_type() != b.get_data_type() || a.get_data_type() != r) return nullptr;
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0) ||
        a.is_conjugated() || b.is_conjugated())
        return nullptr;
    std::unique_ptr<MatrixBase> out;
    auto run = [&](auto tag) {
        using C = typename decltype(tag)::type;
        const auto* da = dynamic_cast<const DenseVector<C>*>(&a);
        const auto* db = dynamic_cast<const DenseVector<C>*>(&b);
        if (!da || !db) return;
        const C* x = da->data();
        const C* y = db->data();
        const uint64_t n = a.size();
        constexpr uint64_t kBlock = 8192;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> re(std::max<uint64_t>(blocks, 1), 0.0), im(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            if constexpr (std::is_same_v<C, std::complex<double>>) {
                // complex128: BLAS zdotu per block (its AVX kernel; the plain loop ran at 0.35x NumPy).
                std::complex<double> d;
                cblas_zdotu_sub(static_cast<blas_int>(i1 - i0), x + i0, 1, y + i0, 1, &d);
                re[blk] = d.real();
                im[blk] = d.imag();
                return;
            }
            double sr = 0.0, si = 0.0;
            for (uint64_t i = i0; i < i1; ++i) {
                const double xr = x[i].real(), xi = x[i].imag(), yr = y[i].real(), yi = y[i].imag();
                sr += xr * yr - xi * yi;
                si += xr * yi + xi * yr;
            }
            re[blk] = sr;
            im[blk] = si;
        });
        double sr = 0.0, si = 0.0;
        for (uint64_t k = 0; k < blocks; ++k) { sr += re[k]; si += im[k]; }
        auto res = std::make_unique<DenseMatrix<C>>(1, 1, std::string());
        res->data()[0] = C(static_cast<typename C::value_type>(sr), static_cast<typename C::value_type>(si));
        out = std::move(res);
    };
    if (r == DataType::COMPLEX_FLOAT64) run(type_tag<std::complex<double>>{});
    else if (r == DataType::COMPLEX_FLOAT32) run(type_tag<std::complex<float>>{});
    if (out) debug_trace::set_last("cpu.dot.complex");
    return out;
}

std::unique_ptr<MatrixBase> dot(const VectorBase& a, const VectorBase& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dot: vector sizes differ");
    // One rule with matmul (review 3.6 C-9: three implementations; the integer one in the
    // binding returned exact Python ints past int64 where matmul raises, and bool . bool was
    // computed apart): the result dtype is matmul's, and every dtype but float64 is the 1-D
    // case of matmul, 1 x n @ n x 1.
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
    if (r == DataType::FLOAT64 && a.get_scalar().imag() == 0.0 && b.get_scalar().imag() == 0.0) {
        auto out = std::make_unique<DenseMatrix<double>>(1, 1, std::string());
        out->set(0, 0, dot_real(a, b));
        return out;
    }
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (is_int_dtype(r) && !(da == DataType::BIT && db == DataType::BIT) && a.size() > 0)
        if (auto out = int_dot(a, b, r)) return out;
    if (r == DataType::COMPLEX_FLOAT64 || r == DataType::COMPLEX_FLOAT32)
        if (auto out = complex_dot(a, b, r)) return out;
    auto row = as_row_matrix(a);
    auto col = as_row_matrix(b);
    col->set_transposed(true);  // n x 1
    return dispatch_matmul(*row, *col);
}

double norm(const VectorBase& v) {
    return ComputeContext::instance().get_device()->l2_norm(v);
}

double norm(const MatrixBase& m) {
    return ComputeContext::instance().get_device()->frobenius_norm(m);
}



// Cross product of two 3-vectors, NumPy's cross: NumPy's multiply dtype (bool raises, as
// NumPy's subtract does); integers wrap. float16 / complex32: each product is rounded to the
// dtype, then the difference (NumPy computes every step in the dtype).
// Value bounds for integer outer and cross products (PLAN F1.3): the result interval chooses the
// dtype (NumPy's when it holds it, else the smallest wider one; uint64 with a signed integer:
// int64 / uint64 by the values, F-035b). `exact` when the operands can be converted to that dtype
// without wrapping and the result cannot overflow it (the fast kernels are then exact);
// otherwise the caller computes each element in 128 bits and raises past the dtype.
struct IntPlan {
    DataType dt;
    bool fast;
};
static std::optional<IntPlan> int_plan(const VectorBase& a, const VectorBase& b, DataType numpy_r,
                                       IntRange (*interval)(IntRange, IntRange)) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool ia = is_int_dtype(da) || da == DataType::BIT, ib = is_int_dtype(db) || db == DataType::BIT;
    if (!ia || !ib || (da == DataType::BIT && db == DataType::BIT)) return std::nullopt;
    const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
    if (!mixed && !is_int_dtype(numpy_r)) return std::nullopt;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return std::nullopt;
    const IntRange r = interval(*ra, *rb);
    std::optional<DataType> dt;
    if (mixed) dt = bounded_int_dtype(r, DataType::INT64) ? DataType::INT64 : (r.lo >= 0 ? bounded_int_dtype(r, DataType::UINT64) : std::nullopt);
    else dt = bounded_int_dtype(r, numpy_r);
    if (!dt) return IntPlan{(r.lo < 0 || (!mixed && !is_unsigned_int_dtype(numpy_r))) ? DataType::INT64 : DataType::UINT64, false};
    auto holds = [&](const IntRange& x) { return bounded_int_dtype(x, *dt) == *dt; };
    return IntPlan{*dt, holds(*ra) && holds(*rb)};
}

// The int64 buffer of a vector's values (uint64 values mod 2^64) and whether they are uint64.
static std::vector<int64_t> int_values(const VectorBase& v) {
    std::vector<int64_t> x(v.size());
    if (!x.empty() && !read_rows(*as_row_matrix(v), 0, 1, x.data())) throw std::logic_error("int_values: unreadable vector");
    return x;
}
static int128 int_at(const std::vector<int64_t>& x, bool u, uint64_t i) {
    return u ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
}
static void store_checked(MatrixBase& out, uint64_t idx, int128 v) {
    visit_dtype(out.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            if (bounded_int_dtype(IntRange{v, v}, out.get_data_type()) != out.get_data_type())
                throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
            static_cast<DenseMatrix<T>&>(out).data()[idx] = static_cast<T>(v);
        }
    });
}

std::unique_ptr<VectorBase> cross_product(const VectorBase& a, const VectorBase& b) {
    if (a.size() != 3 || b.size() != 3) throw std::invalid_argument("cross: vectors must have 3 elements");
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
    const DataType r = mixed ? DataType::INT64 : promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    if (r == DataType::BIT) throw dtype_error("cross: not defined for bool vectors (NumPy's subtract rejects bool)");
    if (const auto plan = int_plan(a, b, r, [](IntRange x, IntRange y) { return range_sub(range_mul(x, y), range_mul(x, y)); })) {
        // Integers: three elements, each exactly in 128 bits (value bounds; it wrapped).
        const auto x = int_values(a), y = int_values(b);
        const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
        auto out = ObjectFactory::create_matrix(1, 3, plan->dt, Structure::DENSE, "");
        debug_trace::set_last("cpu.cross.int");
        for (int k = 0; k < 3; ++k) {
            const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
            store_checked(*out, k, int_at(x, ua, i1) * int_at(y, ub, i2) - int_at(x, ua, i2) * int_at(y, ub, i1));
        }
        return as_vector(std::move(out), false);
    }
    const DataType c = r == DataType::FLOAT16 ? DataType::FLOAT32 : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32 : r;
    auto ra = convert(*as_row_matrix(a), c);
    auto rb = convert(*as_row_matrix(b), c);
    auto out = ObjectFactory::create_matrix(1, 3, c, Structure::DENSE, "");
    debug_trace::set_last("cpu.cross");
    visit_dtype(c, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
            const T* x = static_cast<const DenseMatrix<T>&>(*ra).data();
            const T* y = static_cast<const DenseMatrix<T>&>(*rb).data();
            T* z = static_cast<DenseMatrix<T>&>(*out).data();
            auto mul = [&](T p, T q) -> T {
                if constexpr (std::is_integral_v<T>) return static_cast<T>(scalar::WrapMultiplies{}(p, q));
                else if (r == DataType::FLOAT16) return static_cast<T>(static_cast<float>(float16_t(p * q)));
                else return p * q;
            };
            auto sub = [](T p, T q) -> T {
                if constexpr (std::is_integral_v<T>) return static_cast<T>(scalar::WrapMinus{}(p, q));
                else return p - q;
            };
            for (int k = 0; k < 3; ++k) {
                const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
                z[k] = sub(mul(x[i1], y[i2]), mul(x[i2], y[i1]));
            }
        } else if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
            const T* x = static_cast<const DenseMatrix<T>&>(*ra).data();
            const T* y = static_cast<const DenseMatrix<T>&>(*rb).data();
            T* z = static_cast<DenseMatrix<T>&>(*out).data();
            auto mul = [&](T p, T q) -> T {
                if (r != DataType::COMPLEX_FLOAT16) return p * q;
                const T v = p * q;
                return T(static_cast<float>(float16_t(v.real())), static_cast<float>(float16_t(v.imag())));
            };
            for (int k = 0; k < 3; ++k) {
                const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
                z[k] = mul(x[i1], y[i2]) - mul(x[i2], y[i1]);
            }
        } else {
            throw std::logic_error(std::string("cross: no kernel for ") + dtype_name(c));
        }
    });
    std::unique_ptr<MatrixBase> res = c != r ? convert(*out, r, Keep::Structure) : std::move(out);
    return as_vector(std::move(res), false);
}

// --- Matrix-Vector Operations ---

// Outer product, NumPy's outer: out[i, j] = a[i] * b[j] for vectors of any lengths n and m, in
// NumPy's multiply dtype (integers wrap; bool is logical and). Normaliser: each vector as a
// dense 1 x len row in the computation dtype (as_row_matrix + convert: every dtype and view).
// Kernel: one loop per element type; bool copies b's packed row into each row where a[i] is
// set. float16 / complex32 are computed in float32 / complex64 (a product of two float16 is
// exact there) and rounded once. Replaces a square-only, per-dtype, virtual-call kernel that
// read integers through double (CpuSolver::outer_product).
std::unique_ptr<MatrixBase> outer_product(const VectorBase& a, const VectorBase& b, const std::string& result_file) {
    const uint64_t n = a.size(), m = b.size();
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
    DataType r = mixed ? DataType::INT64 : promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    // Value bounds (PLAN F1.3): the interval of a[i] * b[j] chooses an integer result's dtype; the
    // kernel below is exact when the operands convert to it without wrapping, otherwise each
    // element is computed in 128 bits and checked (it wrapped: int8 100 * 100 was 16).
    if (const auto plan = n && m ? int_plan(a, b, r, range_mul) : std::nullopt) {
        r = plan->dt;
        if (!plan->fast) {
            const auto x = int_values(a), y = int_values(b);
            const bool ua = da == DataType::UINT64, ub = db == DataType::UINT64;
            auto out = ObjectFactory::create_matrix(n, m, r, Structure::DENSE, result_file);
            debug_trace::set_last("cpu.outer.int_checked");
            for (uint64_t i = 0; i < n; ++i)
                for (uint64_t j = 0; j < m; ++j) store_checked(*out, i * m + j, int_at(x, ua, i) * int_at(y, ub, j));
            return out;
        }
    }
    const DataType c = r == DataType::FLOAT16 ? DataType::FLOAT32 : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32 : r;
    // A bool result has bool operands: convert keeps their packed bits.
    auto row = [c](const VectorBase& v) { return convert(*as_row_matrix(v), c); };
    auto ra = row(a);
    auto rb = row(b);
    auto out = ObjectFactory::create_matrix(n, m, c, Structure::DENSE, c == r ? result_file : std::string());
    debug_trace::set_last("cpu.outer");
    if (c == DataType::BIT) {
        auto& o = static_cast<DenseMatrix<bool>&>(*out);
        const auto& x = static_cast<const DenseMatrix<bool>&>(*ra);
        const auto& y = static_cast<const DenseMatrix<bool>&>(*rb);
        const uint64_t words = o.stride_bytes() / 8;  // same column count: same row stride as y
        uint64_t* dst = o.data();
        const uint64_t* src = y.data();
        ParallelFor(0, n, [&](size_t i) {
            if (x.get(0, i)) std::copy(src, src + words, dst + i * words);
        });
        return out;
    }
    visit_dtype(c, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_arithmetic_v<T> || std::is_same_v<T, std::complex<float>> ||
                      std::is_same_v<T, std::complex<double>>) {
            if constexpr (!std::is_same_v<T, bool>) {
                const T* x = static_cast<const DenseMatrix<T>&>(*ra).data();
                const T* y = static_cast<const DenseMatrix<T>&>(*rb).data();
                T* z = static_cast<DenseMatrix<T>&>(*out).data();
                ParallelFor(0, n, [&](size_t i) {
                    for (uint64_t j = 0; j < m; ++j) {
                        if constexpr (std::is_integral_v<T>) z[i * m + j] = static_cast<T>(scalar::WrapMultiplies{}(x[i], y[j]));
                        else z[i * m + j] = x[i] * y[j];
                    }
                });
                return;
            }
        }
        throw std::logic_error(std::string("outer: no kernel for ") + dtype_name(c));
    });
    if (c != r) return convert(*out, r, Keep::Structure);
    return out;
}

namespace {
// Structure rule for matrix-vector products: a bit matrix (dense or causal triangular, not a
// window, no scale) times a real vector whose result is int8..int64, uint8..uint32, float32 or
// float64 is summed over the packed bits (CpuSolver's bit kernel). It converted the n x n
// bits to the result dtype first (0.27 ms at n = 256; NumPy's float32 gemv 0.004 ms, review
// 3.15 C-15 / PLAN 6.5). nullptr when the rule does not apply.
std::unique_ptr<VectorBase> bit_matvec_rule(const MatrixBase& m, const VectorBase& v, DataType rd) {
    const bool bit_m = dynamic_cast<const TriangularMatrix<bool>*>(&m) || dynamic_cast<const DenseMatrix<bool>*>(&m);
    if (!bit_m || m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0) || m.rows() == 0) return nullptr;
    switch (rd) {
        case DataType::INT8: case DataType::INT16: case DataType::INT32: case DataType::INT64:
        case DataType::UINT8: case DataType::UINT16: case DataType::UINT32:
        case DataType::FLOAT32: case DataType::FLOAT64: break;
        default: return nullptr;
    }
    auto out = ObjectFactory::create_vector(m.rows(), rd, Structure::VECTOR, "");
    ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *out);
    return out;
}
}  // namespace

// Matrix-vector products, NumPy's matmul with a 1-D operand: one path with matmul. The vector
// is an n x 1 column (M @ v) or a 1 x n row (v @ M) over its own storage (as_row_matrix, its
// view kept), so every structure, dtype, view and matmul rule (identity, bit-packed,
// triangular, diagonal, dense; integer overflow raises, F-055) applies. Structure rule: a lazy
// closure C +- C^T over causal bits keeps its two-pass bit kernel (no materialisation) when
// the result is float64. Replaces ~900 lines of hand-written per-dtype matvec / vecmat kernels
// whose structured and complex paths read every element through the virtual accessor.
// A complex128 closure L (C +- C^T) with zero cells (the Pauli-Jordan operator) times x: L times
// the real unit closure's bit matvec of x, the real and imaginary parts of x a pass each (PLAN L2,
// session 11). The closure is never materialized (16 n^2 / 2 bytes). Null: not this case.
static std::unique_ptr<VectorBase> complex_closure_matvec(const MatrixBase& m, const VectorBase& v) {
    using Z = std::complex<double>;
    const auto* cc = dynamic_cast<const BitClosure<Z>*>(&m);
    if (!cc || cc->is_materialized() || cc->zero() != Z(0.0, 0.0) || m.is_subview()) return nullptr;
    const Z L = view_value(cc->one(), cc->get_scalar(), cc->is_conjugated());  // the logical upper cell
    if (!std::isfinite(L.real()) || !std::isfinite(L.imag())) return nullptr;
    const uint64_t n = m.rows();
    std::vector<Z> x(n);
    if (n && !read_rows(*as_row_matrix(v), 0, 1, x.data())) return nullptr;
    BitClosure<double> unit(n, cc->shared_mapper(), cc->sign(), 1.0, 0.0);
    auto pass = [&](auto part) {
        auto xv = std::make_unique<DenseVector<double>>(n, std::string());
        double* p = xv->data();
        for (uint64_t i = 0; i < n; ++i) p[i] = part(x[i]);
        auto y = matrix_vector_multiply(unit, *xv);  // the bit kernel (bit_unit 1)
        return std::vector<double>(static_cast<DenseVector<double>&>(*y).data(), static_cast<DenseVector<double>&>(*y).data() + n);
    };
    const auto yr = pass([](Z z) { return z.real(); });
    bool imag = false;
    for (const Z& z : x) imag |= z.imag() != 0.0;
    const auto yi = imag ? pass([](Z z) { return z.imag(); }) : std::vector<double>();
    auto out = std::make_unique<DenseVector<Z>>(n, std::string());
    Z* o = out->data();
    for (uint64_t i = 0; i < n; ++i) o[i] = scalar::multiply(L, Z(yr[i], imag ? yi[i] : 0.0));
    debug_trace::set_last("cpu.matvec.complex_closure");
    return out;
}

std::unique_ptr<VectorBase> matrix_vector_multiply(const MatrixBase& m, const VectorBase& v) {
    if (m.cols() != v.size()) throw std::invalid_argument("Matrix columns must match vector size");
    if (auto out = complex_closure_matvec(m, v)) return out;
    if (auto* cl = dynamic_cast<const BitClosureMatrix*>(&m); cl && !cl->is_materialized()) {
        const DataType vt = v.get_data_type();
        const std::optional<double> k = cl->bit_unit();
        const bool real_v = vt != DataType::COMPLEX_FLOAT16 && vt != DataType::COMPLEX_FLOAT32 && vt != DataType::COMPLEX_FLOAT64;
        if (real_v && k && std::abs(*k) < 1073741824.0 &&
            promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(), vt).result_dtype == DataType::FLOAT64) {
            auto out = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *out);
            return out;
        }
    }
    // Structure rule: a structured matrix (not dense, not identity: that is a scaling) with a
    // float64 / complex128 result is read a block of rows at a time and multiplied by the
    // vector there (CpuSolver), without writing the n x n matrix out.
    {
        const Structure st = m.get_structure();
        const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(),
                                               v.get_data_type()).result_dtype;
        if (auto out = bit_matvec_rule(m, v, rd)) return out;
        if (st != Structure::DENSE && st != Structure::IDENTITY && m.rows() > 0 &&
            (rd == DataType::FLOAT64 || rd == DataType::COMPLEX_FLOAT64) &&
            dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) {
            std::unique_ptr<VectorBase> out;
            if (rd == DataType::FLOAT64) out = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            else out = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *out);
            return out;
        }
    }
    auto col = as_row_matrix(v);
    col->set_transposed(true);  // n x 1
    return as_vector(dispatch_matmul(m, *col), /*transposed=*/false);
}

std::unique_ptr<VectorBase> vector_matrix_multiply(const VectorBase& v, const MatrixBase& m) {
    if (v.size() != m.rows()) throw std::invalid_argument("Vector size must match matrix rows");
    // A closure C +- C^T is its own transpose up to sign (M^T = M, or -M for C - C^T, whatever
    // its view flags): v @ M = +-(M v), the closure's bit kernel. It was written out as an
    // n x n float64 matrix (review 3.6 C-17).
    if (auto* cl = dynamic_cast<const BitClosureMatrix*>(&m); cl && !cl->is_materialized()) {
        std::unique_ptr<VectorBase> out = matrix_vector_multiply(m, v);
        if (m.get_structure() == Structure::ANTISYMMETRIC) out = negate(*out);
        out->set_transposed(v.is_transposed());
        return out;
    }
    // v @ M = (M^T v)^T: the bit and structured matrix-vector rules above on the transposed view.
    {
        const Structure st = m.get_structure();
        const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(),
                                               v.get_data_type()).result_dtype;
        if (auto out = bit_matvec_rule(*m.transpose(), v, rd)) {
            out->set_transposed(v.is_transposed());
            return out;
        }
        if (st != Structure::DENSE && st != Structure::IDENTITY && m.rows() > 0 &&
            (rd == DataType::FLOAT64 || rd == DataType::COMPLEX_FLOAT64) &&
            dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) {
            auto out = matrix_vector_multiply(*m.transpose(), v);
            out->set_transposed(v.is_transposed());
            return out;
        }
    }
    auto row = as_row_matrix(v);  // 1 x n
    // NumPy's shapes: (k,) @ (k, n) is 1-D (n,); a transposed (1, k) vector gives the (1, n) row.
    // It was always the row, while ndarray @ M and pc.dot gave (n,) (review 3.6 C-8).
    return as_vector(dispatch_matmul(*row, m), v.is_transposed());
}


namespace {
bool mm_int(DataType d) { return is_integer_or_bit(d) && d != DataType::BIT; }

// The kernels' own scalar handling: the factor of a float operand is folded into the result
// scalar; integer kernels take factor 1 (an integer view factor is written out, so overflow
// and wrapping are decided on the values NumPy sees).
bool mm_factor_ok(const MatrixBase& m) {
    const std::complex<double> s = m.get_scalar();
    const DataType d = m.get_data_type();
    if (is_complex_dtype(d)) return !m.is_conjugated();
    if (mm_int(d) || d == DataType::BIT) return s == std::complex<double>(1.0, 0.0);
    return s.imag() == 0.0;
}

// Dense kernel contract (CpuSolver::matmul): DenseMatrix<c>, no window, factor as above.
bool mm_dense_ready(const MatrixBase& m, DataType c) {
    return m.get_structure() == Structure::DENSE && m.get_data_type() == c && !m.is_subview() && mm_factor_ok(m);
}

// Triangular kernel contract: upper TriangularMatrix<r>, no window, factor as above.
bool mm_triangular_ready(const MatrixBase& m, DataType r) {
    // A cast view k * C is triangular but not the kernels' TriangularMatrix<r>: converted first.
    return m.get_structure() == Structure::TRIANGULAR && m.get_data_type() == r && !m.is_subview() &&
           !m.is_transposed() && mm_factor_ok(m) && dynamic_cast<const BitView*>(&m) == nullptr;
}

bool mm_has_triangular_kernel(DataType r) {
    return r == DataType::FLOAT64 || r == DataType::FLOAT32 || (mm_int(r));
}

std::pair<double, double> mm_int_range(DataType r) {
    switch (r) {
        case DataType::INT8: return {-128.0, 127.0};
        case DataType::INT16: return {-32768.0, 32767.0};
        case DataType::INT32: return {-2147483648.0, 2147483647.0};
        case DataType::INT64: return {-9223372036854775808.0, 9223372036854775807.0};
        case DataType::UINT8: return {0.0, 255.0};
        case DataType::UINT16: return {0.0, 65535.0};
        case DataType::UINT32: return {0.0, 4294967295.0};
        case DataType::UINT64: return {0.0, 18446744073709551615.0};
        default: throw std::logic_error("mm_int_range: not an integer dtype");
    }
}

// The triangular kernels' result: TriangularMatrix<r> from the catalogue (review 3.3 C-12: a
// per-dtype switch repeated it).
std::unique_ptr<MatrixBase> mm_make_triangular(DataType r, uint64_t n, const std::string& saveas, bool diag) {
    return ObjectFactory::create_matrix(n, n, r, Structure::TRIANGULAR, saveas, MatrixOptions{diag});
}

bool mm_has_diagonal(const MatrixBase& m) {
    auto* t = dynamic_cast<const TriangularMatrixBase*>(&m);
    return t != nullptr && t->has_diagonal();
}
}  // namespace

// Matrix product. One normaliser in front of a few kernels with declared contracts
// (CpuSolver::matmul); review/PLAN.md Phase N.1. The result dtype is the resolver's. Rules:
//   R1 identity:   I @ X and X @ I are scalar operations on X.
//   R2 bit-packed: bit @ bit counts paths (int32; strictly upper x strictly upper stays
//                  triangular); bit @ dense float64/float32/int32/int16 keeps the bit operand packed.
//   R3 triangular: upper @ upper stays upper triangular (every real dtype with a kernel).
//   R4 diagonal:   diag @ diag stays diagonal (O(n)).
//   R5 dense:      everything else; operands become DenseMatrix<c> (c = r, or float32 /
//                  complex64 for the float16 dtypes, which have no arithmetic) and the result
//                  is cast to r.
// Structured rules skip structural zeros, so they differ from NumPy only where a skipped
// 0 * inf or 0 * nan would have produced nan.
// A product value as the element type E of a diagonal result (every offered dtype).
template <typename E>
static E diag_elem(std::complex<double> z) {
    if constexpr (std::is_same_v<E, std::complex<float>> || std::is_same_v<E, std::complex<double>> ||
                  std::is_same_v<E, complex_half>) {
        return E(z);
    } else if constexpr (std::is_same_v<E, float16_t>) {
        return float16_t(z.real());
    } else if constexpr (std::is_same_v<E, bool>) {
        return z.real() != 0.0;
    } else {
        return static_cast<E>(z.real());
    }
}

template <typename E>
static E diag_elem_from_int(int128 v) {
    if constexpr (std::is_integral_v<E> && !std::is_same_v<E, bool>) return static_cast<E>(v);
    else return diag_elem<E>(std::complex<double>(static_cast<double>(v), 0.0));
}

// Value bounds (PLAN F1.4c): an integer product's entries lie in k x the operands' corner
// products (k the inner dimension). When NumPy's dtype cannot hold that range, the integer
// operands are widened to the bounds-chosen dtype (bool operands stay packed bits: their
// kernels take any integer result), and past 64 bits to int64 / uint64, where the kernels'
// exact accumulation raises OverflowError on an actual overflow (it raised for any result
// outside NumPy's dtype, F-055: int8 @ int8 with entries past 127). bool @ bool keeps its int32
// count (F1.4b).
std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b, std::string saveas);

static std::unique_ptr<MatrixBase> bounded_matmul(const MatrixBase& a, const MatrixBase& b, DataType r, const std::string& saveas) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!is_int_dtype(r) || (da == DataType::BIT && db == DataType::BIT)) return nullptr;
    if (!(is_int_dtype(da) || da == DataType::BIT) || !(is_int_dtype(db) || db == DataType::BIT)) return nullptr;
    if (a.cols() == 0) return nullptr;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, a.cols(), r);
    if (target == r) return nullptr;  // NumPy's dtype holds it, or already 64-bit: the kernels' check decides
    auto keep = [](const MatrixBase& m) {
        auto c = m.clone();
        return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
    };
    const auto wa = da == DataType::BIT ? keep(a) : widen(a, target);
    const auto wb = db == DataType::BIT ? keep(b) : widen(b, target);
    return dispatch_matmul(*wa, *wb, saveas);
}

std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b, std::string saveas) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da))) {
        // F-035b (see bounded_elementwise): int64 when the bound fits it, else uint64 when the
        // bound is non-negative, else int64, where the exact accumulation raises past 64 bits.
        // Only when both operands' values fit the chosen type (a conversion must not wrap them);
        // otherwise the TypeError below (NumPy computes in float64).
        const auto ra = int_range(a), rb = int_range(b);
        if (ra && rb && a.cols() > 0) {
            const IntRange sum = range_scale(range_mul(*ra, *rb), a.cols());
            const DataType t = bounded_int_dtype(sum, DataType::INT64) ? DataType::INT64
                             : sum.lo >= 0 ? DataType::UINT64 : DataType::INT64;
            auto fits = [&](const IntRange& x) { return bounded_int_dtype(x, t).has_value(); };
            if (fits(*ra) && fits(*rb)) return dispatch_matmul(*widen(a, t), *widen(b, t), saveas);
        }
    }
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
    if (auto w = bounded_matmul(a, b, r, saveas)) return w;
    const Structure sa = a.get_structure(), sb = b.get_structure();
    CpuSolver* device = ComputeContext::instance().get_device();
    const uint64_t m = a.rows(), n = b.cols();

    // R1 identity.
    // I(m, k) @ I(k, n) is I(m, n) only when k >= min(m, n); with a narrower k the product has
    // k ones (IdentityMatrix(3, 2) @ IdentityMatrix(2, 3) is diag(1, 1, 0); review 3.6 C-3).
    if (sa == Structure::IDENTITY && sb == Structure::IDENTITY && a.cols() >= std::min(m, n)) {
        // An identity entry's value is conj?(1 * s) (math/ViewValue.hpp).
        auto res = ObjectFactory::create_matrix(m, n, r, Structure::IDENTITY, saveas);
        res->set_scalar(compose_factors(view_value(1.0, a.get_scalar(), a.is_conjugated()),
                                        view_value(1.0, b.get_scalar(), b.is_conjugated())));
        return res;
    }
    auto identity_times = [&](const MatrixBase& id, const MatrixBase& other) {
        const std::complex<double> s = view_value(1.0, id.get_scalar(), id.is_conjugated());
        // An integer result multiplies by an exact integer: a Python float 1.0 promoted int64 /
        // uint64 to float64 and back, rounding above 2^53 (review 3.3 C-2).
        const bool int_factor = is_integer_or_bit(r) && scalar::is_exact_int_factor(s);
        const ScalarArg arg = int_factor ? ScalarArg::from_int64(static_cast<int64_t>(s.real()))
                            : s.imag() == 0.0 ? ScalarArg::from_double(s.real()) : ScalarArg::from_complex(s);
        auto out = scalar_op(other, ScalarOpKind::Mul, arg);  // integer-safe (F-001), promotes
        if (out->get_data_type() != r) out = convert(*out, r, Keep::Structure);
        return out;
    };
    if (sa == Structure::IDENTITY && a.rows() == a.cols()) return identity_times(a, b);
    if (sb == Structure::IDENTITY && b.rows() == b.cols()) return identity_times(b, a);

    // R2 bit-packed.
    auto bit_ready = [](const MatrixBase& x) {
        return x.get_data_type() == DataType::BIT && !x.is_subview() && mm_factor_ok(x) &&
               (x.get_structure() == Structure::DENSE || x.get_structure() == Structure::TRIANGULAR);
    };
    if (r == DataType::INT32 && bit_ready(a) && bit_ready(b)) {
        if (sa == Structure::TRIANGULAR && sb == Structure::TRIANGULAR && !a.is_transposed() && !b.is_transposed() &&
            !mm_has_diagonal(a) && !mm_has_diagonal(b)) {  // the path-count kernel: strict operands
            // Value bounds (PLAN F1.4b): a path count of strict n x n triangles is at most n - 2
            // (the elements strictly between i and j), so C @ C is int8 / int16 / int32 by n: half
            // the memory of int32 up to n = 32,769 (VALUE_BOUNDS.md's example).
            const int128 hi = m >= 2 ? static_cast<int128>(m) - 2 : 0;
            const DataType dt = bounded_int_dtype(IntRange{0, hi}, DataType::INT8).value_or(DataType::INT32);
            std::unique_ptr<MatrixBase> res;
            if (dt == DataType::INT8) res = std::make_unique<TriangularMatrix<int8_t>>(m, saveas);
            else if (dt == DataType::INT16) res = std::make_unique<TriangularMatrix<int16_t>>(m, saveas);
            else res = std::make_unique<TriangularMatrix<int32_t>>(m, saveas);
            device->matmul(a, b, *res);
            return res;
        }
        std::unique_ptr<MatrixBase> ha = sa == Structure::DENSE ? nullptr : write_out(a);
        std::unique_ptr<MatrixBase> hb = sb == Structure::DENSE ? nullptr : write_out(b);
        auto res = std::make_unique<DenseMatrix<int32_t>>(m, n, saveas);
        device->matmul(ha ? *ha : a, hb ? *hb : b, *res);
        return res;
    }
    if (bit_ready(a) && sa == Structure::DENSE && mm_dense_ready(b, r) &&
        (r == DataType::FLOAT64 || r == DataType::FLOAT32 || r == DataType::INT32 || r == DataType::INT16)) {
        auto res = ObjectFactory::create_matrix(m, n, r, Structure::DENSE, saveas);
        device->matmul(a, b, *res);
        return res;
    }

    // R3 triangular. Operands are brought to TriangularMatrix<r> (cast keeps the structure);
    // a lower or windowed triangular operand is not upper triangular and goes dense.
    if (sa == Structure::TRIANGULAR && sb == Structure::TRIANGULAR && mm_has_triangular_kernel(r) &&
        !a.is_transposed() && !b.is_transposed() && !a.is_subview() && !b.is_subview()) {
        std::unique_ptr<MatrixBase> ha = mm_triangular_ready(a, r) ? nullptr : convert(a, r, Keep::Structure);
        std::unique_ptr<MatrixBase> hb = mm_triangular_ready(b, r) ? nullptr : convert(b, r, Keep::Structure);
        const MatrixBase& A = ha ? *ha : a;
        const MatrixBase& B = hb ? *hb : b;
        if (mm_triangular_ready(A, r) && mm_triangular_ready(B, r)) {
            // Upper x upper; the diagonal is a(i,i) b(i,i), stored only if both have one.
            auto res = mm_make_triangular(r, m, saveas, mm_has_diagonal(A) && mm_has_diagonal(B));
            device->matmul(A, B, *res);
            return res;
        }
    }

    // R3c complex upper x upper: the product is upper triangular, computed by the dense complex
    // GEMM (a packed complex kernel without SIMD ran at 0.6x NumPy) and packed into the triangle
    // (NumPy's values; it was returned dense, twice the memory of the result).
    if (sa == Structure::TRIANGULAR && sb == Structure::TRIANGULAR && is_complex_dtype(r) && r != DataType::COMPLEX_FLOAT16 &&
        !a.is_transposed() && !b.is_transposed() && !a.is_subview() && !b.is_subview() && m == n) {
        auto ha = convert(a, r);
        auto hb = convert(b, r);
        auto dense = ObjectFactory::create_matrix(m, n, r, Structure::DENSE, std::string());
        device->matmul(*ha, *hb, *dense);
        auto res = pack_as(*dense, Structure::TRIANGULAR, mm_has_diagonal(a) && mm_has_diagonal(b));
        debug_trace::set_last("cpu.matmul.complex_triangular");
        return res;
    }

    // R4 diagonal: the typed diagonal reader (any dtype); integer products are exact (128 bits)
    // and raise when they leave the result dtype (F-055).
    if (sa == Structure::DIAGONAL && sb == Structure::DIAGONAL && m == n && r != DataType::BIT &&
        !a.is_subview() && !b.is_subview()) {
        auto res = ObjectFactory::create_matrix(m, n, r, Structure::DIAGONAL, saveas);
        auto write = [&](auto&& value_at) {
            visit_matrix(*res, [&](auto& typed) {
                using E = std::decay_t<decltype(typed.get(0, 0))>;
                if constexpr (requires { typed.set_diagonal(uint64_t{0}, E{}); }) {
                    for (uint64_t i = 0; i < m; ++i) typed.set_diagonal(i, value_at.template operator()<E>(i));
                } else {
                    throw std::logic_error("matmul: diagonal result has no typed setter");
                }
            });
        };
        if (mm_int(r)) {
            std::vector<int64_t> x(m), y(m);
            if (read_diagonal(a, x.data()) && read_diagonal(b, y.data())) {
                const bool u64 = r == DataType::UINT64;
                const auto [lo_d, hi_d] = mm_int_range(r);
                // Compared exactly: as doubles, 2**63 (one past INT64_MAX) passed the check and
                // wrapped (review 3.6 C-1). The range ends are exact integers in double, except
                // the 64-bit maxima, which are 2**63 - 1 / 2**64 - 1.
                const int128 lo = static_cast<int128>(lo_d);
                const int128 hi = r == DataType::INT64 ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                  : u64 ? static_cast<int128>(std::numeric_limits<uint64_t>::max())
                                        : static_cast<int128>(hi_d);
                std::vector<int128> p(m);
                for (uint64_t i = 0; i < m; ++i) {
                    p[i] = u64 ? static_cast<int128>(static_cast<uint64_t>(x[i])) * static_cast<uint64_t>(y[i])
                               : static_cast<int128>(x[i]) * y[i];
                    if (p[i] < lo || p[i] > hi) {
                        throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                    }
                }
                debug_trace::set_last("cpu.matmul.diagonal");
                write([&]<typename E>(uint64_t i) { return diag_elem_from_int<E>(p[i]); });
                return res;
            }
        } else if (is_complex_dtype(r)) {
            std::vector<std::complex<double>> x(m), y(m);
            if (read_diagonal(a, x.data()) && read_diagonal(b, y.data())) {
                debug_trace::set_last("cpu.matmul.diagonal");
                write([&]<typename E>(uint64_t i) { return diag_elem<E>(x[i] * y[i]); });
                return res;
            }
        } else {
            std::vector<double> x(m), y(m);
            if (read_diagonal(a, x.data()) && read_diagonal(b, y.data())) {
                debug_trace::set_last("cpu.matmul.diagonal");
                write([&]<typename E>(uint64_t i) { return diag_elem<E>(std::complex<double>(x[i] * y[i], 0.0)); });
                return res;
            }
        }
    }

    // R4b diagonal x triangular: D @ T scales row i of T by d_i, T @ D column j by d_j, so the
    // result is a triangle of T's orientation and diagonal flag (it was a dense n x n product).
    // Integer products are exact (128 bits) and raise when they leave the result dtype (F-055);
    // as in R4, structural zeros are skipped (0 * inf would have been nan).
    {
        const bool d_tri = sa == Structure::DIAGONAL && sb == Structure::TRIANGULAR;
        const bool tri_d = sa == Structure::TRIANGULAR && sb == Structure::DIAGONAL;
        if ((d_tri || tri_d) && m == n && a.rows() == a.cols() && r != DataType::BIT && !a.is_subview() && !b.is_subview()) {
            const MatrixBase& D = d_tri ? a : b;
            const MatrixBase& T = d_tri ? b : a;
            const auto* tb = dynamic_cast<const TriangularMatrixBase*>(&T);
            const bool hd = tb && tb->has_diagonal();
            const bool lower = T.is_transposed();
            MatrixOptions opts;
            opts.has_diagonal = hd;
            auto res = make_matrix(Structure::TRIANGULAR, r, m, n, saveas, opts);
            res->set_transposed(lower);
            auto stored = [&](uint64_t i, uint64_t j) { return lower ? (hd ? j <= i : j < i) : (hd ? j >= i : j > i); };
            auto run = [&](auto wtag) -> bool {
                using W = typename decltype(wtag)::type;
                std::vector<W> d(m);
                if (!read_diagonal(D, d.data())) return false;
                const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 16) / std::max<uint64_t>(n, 1));
                std::vector<W> rows(std::min(block, m) * n);
                const auto [lo_d, hi_d] = mm_int(r) ? mm_int_range(r) : std::pair<double, double>{0.0, 0.0};
                const bool u64 = r == DataType::UINT64;
                const int128 lo = static_cast<int128>(lo_d);
                const int128 hi = r == DataType::INT64 ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                  : u64 ? static_cast<int128>(std::numeric_limits<uint64_t>::max())
                                        : static_cast<int128>(hi_d);
                bool ok = true;
                visit_matrix(*res, [&](auto& typed) {
                    using E = std::decay_t<decltype(typed.get(0, 0))>;
                    if constexpr (requires { typed.set(uint64_t{0}, uint64_t{0}, E{}); }) {
                        for (uint64_t i0 = 0; i0 < m && ok; i0 += block) {
                            const uint64_t i1 = std::min(m, i0 + block);
                            if (!(ok = read_rows(T, i0, i1, rows.data()))) break;
                            for (uint64_t i = i0; i < i1; ++i)
                                for (uint64_t j = 0; j < n; ++j) {
                                    if (!stored(i, j)) continue;
                                    const W t = rows[(i - i0) * n + j];
                                    const W f = d_tri ? d[i] : d[j];
                                    if constexpr (std::is_same_v<W, int64_t>) {
                                        const int128 v = u64 ? static_cast<int128>(static_cast<uint64_t>(f)) * static_cast<uint64_t>(t)
                                                               : static_cast<int128>(f) * t;
                                        if (v < lo || v > hi)
                                            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                                        typed.set(i, j, diag_elem_from_int<E>(v));
                                    } else {
                                        typed.set(i, j, diag_elem<E>(std::complex<double>(f * t)));
                                    }
                                }
                        }
                    } else {
                        ok = false;
                    }
                });
                return ok;
            };
            const bool done = mm_int(r) ? run(type_tag<int64_t>{})
                            : is_complex_dtype(r) ? run(type_tag<std::complex<double>>{}) : run(type_tag<double>{});
            if (done) {
                debug_trace::set_last("cpu.matmul.diagonal_triangular");
                return res;
            }
        }
    }

    // R5 dense.
    const DataType c = r == DataType::FLOAT16 ? DataType::FLOAT32
                     : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32
                     : r;
    std::unique_ptr<MatrixBase> ha = mm_dense_ready(a, c) ? nullptr : convert(a, c);
    std::unique_ptr<MatrixBase> hb = mm_dense_ready(b, c) ? nullptr : convert(b, c);
    auto res = ObjectFactory::create_matrix(m, n, c, Structure::DENSE, c == r ? saveas : std::string());
    device->matmul(ha ? *ha : a, hb ? *hb : b, *res);
    if (c != r) return convert(*res, r, Keep::Structure);
    return res;
}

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

// NumPy's LinAlgError and message for a non-square operand of a square-only function (it was a
// ValueError; LinAlgError is a ValueError subclass, so both still catch it; session 10 sweep).
static void require_square(const MatrixBase& a, const char* op) {
    (void)op;
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
}

// Cholesky, NumPy's cholesky: lower L with A = L L^H, reading the lower triangle; any dtype,
// structure and view in the LAPACK dtype. Not positive definite: std::domain_error.
std::unique_ptr<MatrixBase> cholesky(const MatrixBase& a, const std::string& result_file) {
    require_square(a, "cholesky");
    auto compute = [&]() -> std::unique_ptr<MatrixBase> {
    DataType dt;
    auto h = lapack_input(a, dt);
    auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), dt, Structure::DENSE, result_file);
    ComputeContext::instance().get_device()->cholesky(h ? *h : a, *out);
    return out;
    };
    // A named result file is the caller's: computed into it, not kept (PLAN D.4).
    return result_file.empty() ? cached_matrix(a, "cholesky", compute) : compute();
}

// LU with partial pivoting, SciPy's lu (NumPy has none): A = P L U with P (m, m) real,
// L (m, k) unit lower, U (k, n); any dtype, structure and view in the LAPACK dtype.
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> lu(const MatrixBase& a)
{
    return cached_tuple<MatrixBase, MatrixBase, MatrixBase>(a, "lu", "", [&] {  // PLAN D.4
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
    return cached_tuple<MatrixBase, MatrixBase>(a, "qr", complete ? "complete" : "reduced", [&] {  // PLAN D.4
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
// (review PLAN D.2, as eigvals): repeated calls on unchanged storage reuse them. Keyed on the
// caller's matrix, before the write-out below (a fresh copy each call).
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd(
    const MatrixBase& a, bool full_matrices, bool compute_uv)
{
    if (!compute_uv) {
        auto s = cached_vector(a, "svdvals", [&] { return std::get<1>(svd_compute(a, full_matrices, false)); });
        const DataType dt = lapack_dtype(a.get_data_type(), a.get_data_type());
        auto u = ObjectFactory::create_matrix(a.rows(), 0, dt, Structure::DENSE, "");
        auto vt = ObjectFactory::create_matrix(0, a.cols(), dt, Structure::DENSE, "");
        return std::make_tuple(std::move(u), std::move(s), std::move(vt));
    }
    return cached_tuple<MatrixBase, VectorBase, MatrixBase>(a, "svd", full_matrices ? "full" : "reduced",
                                                            [&] { return svd_compute(a, full_matrices, true); });  // PLAN D.4
}

static std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd_compute(
    const MatrixBase& a, bool full_matrices, bool compute_uv)
{
    // The LAPACK kernel reads dense storage in a LAPACK dtype: integers/bit in float64,
    // float16 in float32, complex32 in complex64 (NumPy's rule); any structure or view is
    // written out first (F-062, F-079: complex SVD used to fall back to NumPy).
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
    // or read packed storage as dense, F-068).
    const DataType dt = lapack_dtype(a.get_data_type(), b.get_data_type());
    auto ready = [dt](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && m.get_data_type() == dt && is_plain(m);
    };
    std::unique_ptr<MatrixBase> pa = ready(a) ? nullptr : convert(a, dt);
    std::unique_ptr<MatrixBase> pb = ready(b) ? nullptr : convert(b, dt);
    const MatrixBase& A = pa ? *pa : a;
    const MatrixBase& B = pb ? *pb : b;

    auto x = ObjectFactory::create_matrix(B.rows(), B.cols(), dt, Structure::DENSE, result_file);
    // Structure rule: a triangular or diagonal A is one triangular solve on its dense form, not an
    // LU (review 3.6 C-17). A strictly triangular A (no diagonal) is singular.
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

std::unique_ptr<MatrixBase> inverse(const MatrixBase& a) {
    if (a.rows() != a.cols()) throw linalg_error("Last 2 dimensions of the array must be square");  // NumPy's
    return cached_matrix(a, "inv", [&] { return inverse_compute(a); });  // PLAN D.4
}

static std::unique_ptr<MatrixBase> inverse_compute(const MatrixBase& a) {
    const uint64_t n = a.rows();
    const DataType in = a.get_data_type();
    const DataType dt = lapack_dtype(in, in);
    const Structure st = a.get_structure();
    auto singular = []() -> std::unique_ptr<MatrixBase> { throw linalg_error("inverse: matrix is singular"); };
    auto set_complex = [](MatrixBase& m, uint64_t i, uint64_t j, std::complex<double> z) {
        visit_matrix(m, [&](auto& typed) {
            using E = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (std::is_same_v<E, float> || std::is_same_v<E, double>) typed.set(i, j, static_cast<E>(z.real()));
            else if constexpr (std::is_same_v<E, std::complex<float>> || std::is_same_v<E, std::complex<double>>)
                typed.set(i, j, E(z));
            else throw std::logic_error("inverse: result is not in a LAPACK dtype");
        });
    };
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

// The iterative eigen entries take real input only: their kernels read stored values as
// double (complex input lost its imaginary part or failed inside, review 3.6 C-10).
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
}

std::unique_ptr<VectorBase> eigvals_arnoldi(
    const MatrixBase& a,
    int k,
    int m,
    double tol,
    const std::string& result_file
) {
    if (k <= 0 || m <= 0) {
        throw std::invalid_argument("eigvals_arnoldi: k and m must be positive");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eigvals_arnoldi: matrix must be square");
    }
    require_real(a, "eigvals_arnoldi");

    // Symmetric input -> real eigenvalues (Lanczos path, float64 output); otherwise
    // complex128. Symmetry is decided exactly (structure, then an element check).
    const bool symmetric = is_exactly_symmetric(a);
    auto out = ObjectFactory::create_vector(static_cast<uint64_t>(k),
                                            symmetric ? DataType::FLOAT64 : DataType::COMPLEX_FLOAT64,
                                            Structure::VECTOR, result_file);
    ComputeContext::instance().get_device()->eigvals_arnoldi(a, *out, k, m, tol);
    return out;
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
    if (cplx) {
        const auto* p = static_cast<const DenseMatrix<std::complex<double>>&>(*d).data();
        for (uint64_t i = 0; i < total; ++i) out[i] = std::abs(p[i]);
    } else {
        const auto* p = static_cast<const DenseMatrix<double>&>(*d).data();
        for (uint64_t i = 0; i < total; ++i) out[i] = std::abs(p[i]);
    }
    return out;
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
    if (ord == "fro") return norm(a);
    if (ord == "nuc" || ord == "2" || ord == "-2") {
        const auto s = singular_values(a);
        // NumPy: the largest (and the sum) of no singular values is 0; the smallest raises
        // (review 3.6 C-12: every order raised).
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
    const auto v = abs_values(a);
    std::vector<double> sums(cols ? n : m, 0.0);
    for (uint64_t i = 0; i < m; ++i)
        for (uint64_t j = 0; j < n; ++j) sums[cols ? j : i] += v[i * n + j];
    const bool largest = ord == "1" || ord == "inf";
    // NumPy's max / min propagate nan (std::max_element skipped it unless it came first: the
    // 1-norm of a matrix with a nan column was finite; found by the composition sweep, session 10).
    if (std::any_of(sums.begin(), sums.end(), [](double x) { return std::isnan(x); })) return std::nan("");
    return largest ? *std::max_element(sums.begin(), sums.end()) : *std::min_element(sums.begin(), sums.end());
}

double matrix_norm(const MatrixBase& a, const std::string& ord) {
    return cached<double>(a, "norm", ord, [&] { return matrix_norm_compute(a, ord); });
}

// NumPy's vector norms: p = inf (max |x|), -inf (min |x|), 0 (count of non-zeros), otherwise
// (sum |x|^p)^(1/p). Computed in double precision.
double vector_norm(const VectorBase& v, double p) {
    const auto x = abs_values(*as_row_matrix(v));
    if (std::isinf(p)) {
        if (x.empty()) throw std::invalid_argument("norm: empty vector");
        if (std::any_of(x.begin(), x.end(), [](double t) { return std::isnan(t); })) return std::nan("");  // as NumPy's max
        return p > 0 ? *std::max_element(x.begin(), x.end()) : *std::min_element(x.begin(), x.end());
    }
    if (p == 0) return static_cast<double>(std::count_if(x.begin(), x.end(), [](double t) { return t != 0.0; }));
    if (p == 2) return norm(v);
    double acc = 0;
    for (double t : x) acc += p == 1 ? t : std::pow(t, p);
    return p == 1 ? acc : std::pow(acc, 1.0 / p);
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
    return cached<int64_t>(a, "rank", p, [&] { return matrix_rank_compute(a, tol); });
}

// Eigen decompositions, NumPy's eig / eigvals / eigh / eigvalsh: any dtype, structure and view
// in the LAPACK dtype (float16 and float32 in single precision, as NumPy). eig: complex
// eigenvalues and right eigenvectors (?geev); eigh: real ascending eigenvalues of the lower
// triangle (?syevd / ?heevd) and eigenvectors in the input's LAPACK dtype.
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_compute(const MatrixBase& in);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig(const MatrixBase& in) {
    require_square(in, "eig");
    return cached_pair(in, "eig", [&] { return eig_compute(in); });  // PLAN D.4
}
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_compute(const MatrixBase& in) {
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
    DataType dt;
    auto h = lapack_input(in, dt);
    auto w = ObjectFactory::create_vector(in.rows(), complex_dtype(dt), Structure::VECTOR, "");
    ComputeContext::instance().get_device()->eigvals(h ? *h : in, *w);
    return w;
}

std::unique_ptr<VectorBase> eigvals(const MatrixBase& in) {
    return cached_vector(in, "eigvals", [&] { return eigvals_compute(in); });
}

static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh_compute(const MatrixBase& in);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh(const MatrixBase& in) {
    require_square(in, "eigh");
    return cached_pair(in, "eigh", [&] { return eigh_compute(in); });  // PLAN D.4
}
static std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh_compute(const MatrixBase& in) {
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
    DataType dt;
    auto h = lapack_input(in, dt);
    auto w = ObjectFactory::create_vector(in.rows(), real_dtype(dt), Structure::VECTOR, "");
    ComputeContext::instance().get_device()->eigvalsh(h ? *h : in, *w, 'L');
    return w;
}

std::unique_ptr<VectorBase> eigvalsh(const MatrixBase& in) {
    return cached_vector(in, "eigvalsh", [&] { return eigvalsh_compute(in); });
}

// Moore-Penrose pseudoinverse, NumPy's pinv: A = U S V^H, A+ = V S+ U^H, singular values at or
// below max(m, n) * eps * max(s) treated as zero (NumPy's default rtol). V S+ is formed in
// place (columns of V^H scaled) and multiplied by U^H through dispatch_matmul.
std::unique_ptr<MatrixBase> pinv(const MatrixBase& a) {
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
    // C) and divided by a = 0 (review 3.4 C-4).
    const auto* C = dynamic_cast<const pycauset::TriangularMatrix<bool>*>(&c);
    if (C == nullptr) {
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
