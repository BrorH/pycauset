#include "pycauset/math/Compare.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include <cstdio>
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include <utility>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/TempBudget.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/math/Normaliser.hpp"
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
#include "pycauset/core/BufferPool.hpp"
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
#include "../compute/cpu/CpuKernelsCommon.hpp"  // halves_to_floats
#include <stdexcept>
#include <bit>
#include <vector>
#include <map>
#include <unordered_map>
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
// float32 / float64 / complex64 / complex128: the dtypes whose products the lazy consumers
// reorder (tier A, LAZY.md §3). Integers keep the eager order unless exact (path counts).
bool lazy_float(DataType d) {
    return d == DataType::FLOAT32 || d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT32 ||
           d == DataType::COMPLEX_FLOAT64;
}


    inline std::pair<uint64_t, uint64_t> broadcast_shape_2d(const MatrixBase& a, const MatrixBase& b, const char* opname) {
        const uint64_t ar = a.rows();
        const uint64_t ac = a.cols();
        const uint64_t br = b.rows();
        const uint64_t bc = b.cols();
        if (ar == br && ac == bc) return {ar, ac};
        // NumPy's 2D broadcasting: equal axes, or one of them 1 (then the other, 0 included). A
        // flag, not 0, marks failure: (0, 3) + (1, 3) is (0, 3).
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

namespace {
// Where m's structural zeros are (ViewValue.hpp's structural_zero: 0 times anything is 0): a
// triangle's empty part, a diagonal or identity's off-diagonal, an antisymmetric diagonal.
// Decided once per operand; at(i, j) is the per-element test.
struct StructuralRule {
    enum Kind { None, OffDiagonal, Diagonal, Triangle } kind = None;
    bool transposed = false, with_diagonal = false;
    explicit StructuralRule(const MatrixBase& m) {
        switch (m.get_structure()) {
        case Structure::DIAGONAL:
        case Structure::IDENTITY:
            kind = OffDiagonal;
            break;
        case Structure::ANTISYMMETRIC:
            kind = Diagonal;
            break;
        case Structure::TRIANGULAR:
            if (const auto* t = dynamic_cast<const TriangularMatrixBase*>(&m)) {
                kind = Triangle;
                transposed = m.is_transposed();
                with_diagonal = t->has_diagonal();
            }
            break;
        default:
            break;
        }
    }
    bool at(uint64_t i, uint64_t j) const {
        switch (kind) {
        case OffDiagonal:
            return i != j;
        case Diagonal:
            return i == j;
        case Triangle: {
            const uint64_t r = transposed ? j : i, c = transposed ? i : j;
            return with_diagonal ? r > c : r >= c;
        }
        default:
            return false;
        }
    }
};

// Whether m's view factor is inf or nan (a kernel that applies the factor after a sum is then
// not the product of the view's values).
bool factor_not_finite(const MatrixBase& m) {
    const std::complex<double> f = m.get_scalar();
    return !std::isfinite(f.real()) || !std::isfinite(f.imag());
}

// A product whose result is single precision (float32 with float64 is float32, Differences from
// NumPy) computes from single-precision operands on every route: a double operand rounded first,
// class kept, as the dense route did. The structured kernels read it in double: diag([1e-310, 1])
// @ B32 was inf where the dense matrix of the same values gave nan, a float64 1e39 met the
// structural zeros as 0 * inf (VERIFY 239, 240). Null: nothing to round.
std::unique_ptr<MatrixBase> single_operand(const MatrixBase& m, DataType result) {
    const DataType d = m.get_data_type();
    if (result == DataType::FLOAT32 && d == DataType::FLOAT64) return convert(m, DataType::FLOAT32, Keep::Structure);
    if (result == DataType::COMPLEX_FLOAT32 && (d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT64))
        return convert(m, d == DataType::FLOAT64 ? DataType::FLOAT32 : DataType::COMPLEX_FLOAT32, Keep::Structure);
    return nullptr;
}
}  // namespace

// Two exact integer factors (an integer identity's) whose product double does not hold exactly:
// past 2**53 it was rounded into the composed factor ((k I) @ (k I) for k = 2**31 + 1 read
// 4611686022722355200 for ...201, and element reads raised "non-integer scale factor"; round 29).
// The callers apply the two factors one after the other instead (scalar_op is exact for an
// integer factor and writes the result out when a factor passes 2**53).
static bool int_factors_compose_inexact(std::complex<double> s, std::complex<double> t) {
    if (!scalar::is_exact_int_factor(s) || !scalar::is_exact_int_factor(t)) return false;
    const int128 p = static_cast<int128>(static_cast<int64_t>(s.real())) * static_cast<int128>(static_cast<int64_t>(t.real()));
    const int128 lim = int128{1} << 53;
    return p > lim || p < -lim;
}

// Structure rule: identity (+ - *) identity of one dtype is a scaled identity, O(1), for every
// dtype whose result dtype is the operands' (bool + bool counts in int32: the general path).
// The factor is the combined value of the two views: conj?(s_a) op conj?(s_b).
static std::unique_ptr<MatrixBase> identity_pair(const MatrixBase& a, const MatrixBase& b, promotion::BinaryOp op,
                                          const char* name, const std::string& result_file) {
    if (!is_identity(a) || !is_identity(b)) return nullptr;
    // Unequal shapes broadcast (a 1 x 1 identity) or raise: the general path decides (it threw
    // where NumPy broadcasts).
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
    // An integer factor double does not hold exactly (past 2**53): the general path, exact.
    if (is_integer_or_bit(dt) && (std::abs(f.real()) > 9007199254740992.0 ||
                                  (op != promotion::BinaryOp::Add && op != promotion::BinaryOp::Subtract &&
                                   int_factors_compose_inexact(value(a), value(b)))))
        return nullptr;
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
    // The cells in the bit +- bit result dtype (int8: 0 / 1 sums).
    const DataType r = promotion::resolve(sign_op > 0 ? promotion::BinaryOp::Add : promotion::BinaryOp::Subtract,
                                          DataType::BIT, DataType::BIT).result_dtype;
    std::unique_ptr<BitClosureMatrix> out;
    if (r == DataType::INT8) out = std::make_unique<BitClosure<int8_t>>(a.rows(), a.shared_mapper(), sign_op);
    else if (r == DataType::INT32) out = std::make_unique<BitClosure<int32_t>>(a.rows(), a.shared_mapper(), sign_op);
    else return nullptr;
    if (sign_op < 0 && a.is_transposed()) out->set_scalar(-1.0);  // C^T - C = -(C - C^T)
    return out;
}

// K - K^T (or K^T - K) for a cast view K = k * C (K_R - K_A, the Pauli-Jordan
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
        else return static_cast<T>(view_value(c, f, false).real());
    };
    const T empty = read(T(0));
    auto at = [&](const MatrixBase& x, T c) { return x.is_transposed() ? empty : read(c); };
    if constexpr (std::is_same_v<T, double>) {
        const T one = at(a, ka->one()) - at(b, ka->one());
        const T zero = at(a, ka->zero()) - at(b, ka->zero());
        return std::make_unique<BitClosure<T>>(a.rows(), a.shared_mapper(), -1, one, zero);
    } else {
        // Integer cells: the exact differences, and their negations (the lower triangle), must
        // fit T, the operands' dtype; otherwise the value bounds widen the eager result (int8
        // -128 * C: the mirrored cell is 128). Integers never wrap.
        const int64_t one = int64_t{at(a, ka->one())} - int64_t{at(b, ka->one())};
        const int64_t zero = int64_t{at(a, ka->zero())} - int64_t{at(b, ka->zero())};
        auto fits = [](int64_t v) {
            return v >= std::numeric_limits<T>::min() && v <= std::numeric_limits<T>::max() &&
                   -v >= std::numeric_limits<T>::min() && -v <= std::numeric_limits<T>::max();
        };
        if (!fits(one) || !fits(zero)) return nullptr;
        return std::make_unique<BitClosure<T>>(a.rows(), a.shared_mapper(), -1, static_cast<T>(one), static_cast<T>(zero));
    }
}

static std::unique_ptr<MatrixBase> try_view_closure(const MatrixBase& a, const MatrixBase& b, const std::string& result_file) {
    if (!lazy_enabled().load() || !result_file.empty() || a.get_data_type() != b.get_data_type()) return nullptr;
    if (a.get_data_type() == DataType::INT8) return try_view_closure_t<int8_t>(a, b);
    if (a.get_data_type() == DataType::INT16) return try_view_closure_t<int16_t>(a, b);
    if (a.get_data_type() == DataType::INT32) return try_view_closure_t<int32_t>(a, b);
    if (a.get_data_type() == DataType::FLOAT64) return try_view_closure_t<double>(a, b);
    return nullptr;
}

// Normaliser rule: A^T op B^T for dense A, B of one shape is (A op B)^T. The kernel then reads
// both operands contiguously and the result is returned viewed transposed, as NumPy keeps
// column order (strided reads made dense.T + dense.T 0.27x NumPy; complex32 too since its dense
// class is the generic one: X.T + Y.T 19 -> ~3 ms at n = 1024). Bit storage is its
// own class and goes the general way (bool + - * stay bits: the entry counts the words). For
// `division`, transposed triangles and bits too: the quotient is dense (0 / 0 is nan in a
// triangle's empty part; + - * keep a lower triangle through lower_pair) and of a float dtype;
// A^T / B^T was read row by row from the column-stored triangles (float32 at n = 1024 1.35 ms,
// A / B 0.32, NumPy 0.6) and from bits transposed in blocks.
template <typename Op>
static std::unique_ptr<MatrixBase> transposed_pair(const MatrixBase& a, const MatrixBase& b,
                                                   const std::string& result_file, Op op, bool division = false) {
    if (!result_file.empty()) return nullptr;
    auto layout = [division](const MatrixBase& m) {
        const Structure s = m.get_structure();
        return s == Structure::DENSE || (division && s == Structure::TRIANGULAR);
    };
    if (!layout(a) || !layout(b)) return nullptr;
    if (a.is_subview() || b.is_subview()) return nullptr;
    // A transposed dense matrix against a broadcast row or column (any layout: a line's
    // transpose reads the same storage): A^T op c = (A op c^T)^T, A read in its own order.
    // A.T + col of int8 at n = 1500 read A down its columns, 8.4 ms, NumPy 0.22.
    auto line = [](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && (m.rows() == 1 || m.cols() == 1);
    };
    auto big_t = [&](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && m.is_transposed() && m.rows() > 1 && m.cols() > 1;
    };
    const bool broadcast = (big_t(a) && line(b)) || (line(a) && big_t(b));
    if (!broadcast) {
        if (!a.is_transposed() || !b.is_transposed()) return nullptr;
        if (a.rows() != b.rows() || a.cols() != b.cols()) return nullptr;
    }
    for (DataType dt : {a.get_data_type(), b.get_data_type()}) {
        if (dt == DataType::BIT && !division) return nullptr;
    }
    const auto at = a.transpose();
    const auto bt = b.transpose();
    return op(*at, *bt)->transpose();
}

// Normaliser rule: an operand lower triangular (a transposed triangle: T.T, C.T * 2) and none
// upper: A op B = (A^T op B^T)^T, so the structure rules (which know the upper triangle) keep
// the lower one: lower + diagonal, lower + lower and lower * anything are lower triangular.
// They came out dense. Division keeps no structure.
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
    if (r != DataType::INT8 && r != DataType::INT16 && r != DataType::INT32 && r != DataType::FLOAT64) return nullptr;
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
    auto int_view = [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = decltype(tag);
        return std::make_unique<BitScaledMatrix<T>>(c.rows(), c.shared_mapper(), false, static_cast<T>(at(0, 1)),
                                                    static_cast<T>(at(0, 2)), static_cast<T>(at(0, 0)));
    };
    if (r == DataType::INT8) return int_view(int8_t{});
    if (r == DataType::INT16) return int_view(int16_t{});
    if (r == DataType::INT32) return int_view(int32_t{});
    return std::make_unique<BitScaledMatrix<double>>(c.rows(), c.shared_mapper(), false, at(0, 1), at(0, 2), at(0, 0));
}

namespace {
enum class Ew { Add, Sub, Mul, Div };

// The one entry of the four element-wise operations (four copies of this body).
// Shortcuts by structure first (a transposed pair, an identity operand, a causal closure
// C +- C^T, bool counts / AND on the packed words); then the result's dtype and structure from
// the resolvers, and the kernel. Division is not structure-preserving (0 / 0 off a triangle):
// its result is dense.
// Value bounds (maintainer decision: integer arithmetic never wraps silently). For
// integer operands the result's exact range (the operands' extremes, interval arithmetic)
// chooses the dtype: NumPy's when it holds the range (the usual path, nullptr here), otherwise
// the smallest wider one (ValueBounds.hpp), the operands converted to it first (their extremes
// carry over). Past 64 bits: computed exactly per element in int64 / uint64, OverflowError on an
// actual overflow. bool + bool counting keeps its int32 (F1.4b).
std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, const std::string& result_file,
                                              DataType bounded = DataType::UNKNOWN);

// `range` is the result's exact range (the operands' extremes): when the target holds all of it,
// no element can overflow, so the products and sums are taken modulo 2^64 (exact there) with no
// 128-bit arithmetic and no check, and they vectorize (uint64 - uint64 into int64: 12 ms at 2^20,
// NumPy's wrapping 1.0). Rows x column spans: a vector is one row.
static std::unique_ptr<MatrixBase> checked_int64_elementwise(Ew op, const MatrixBase& a, const MatrixBase& b, bool to_signed,
                                                             const std::pair<uint64_t, uint64_t>& shape, const IntRange& range) {
    const auto [rows, cols] = shape;
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    std::unique_ptr<MatrixBase> ha, hb;
    std::vector<int64_t> x(a.rows() * a.cols()), y(b.rows() * b.cols());
    if (!x.empty() && !read_rows(a, 0, a.rows(), x.data())) { ha = write_out(a); read_rows(*ha, 0, a.rows(), x.data()); }
    if (!y.empty() && !read_rows(b, 0, b.rows(), y.data())) { hb = write_out(b); read_rows(*hb, 0, b.rows(), y.data()); }
    // A range that needs a sign and reaches past int64 fits neither type, though the elements
    // themselves may (uint64 [2**63 + 1, 0] - [1, 0]: the range [-1, 2**63 + 1], the result
    // [2**63, 0]; it raised OverflowError, round 28). The type is then the elements' own: int64
    // when they fit it, uint64 when they are non-negative, else the OverflowError below.
    if (to_signed && range.lo < 0 && range.hi > static_cast<int128>(std::numeric_limits<int64_t>::max())) {
        int128 lo_seen = 0, hi_seen = 0;
        bool any = false, past = false;
        for (uint64_t i = 0; i < rows && !past; ++i) {
            const uint64_t ra = (a.rows() == 1 ? 0 : i) * a.cols(), rb = (b.rows() == 1 ? 0 : i) * b.cols();
            for (uint64_t j = 0; j < cols; ++j) {
                const uint64_t ka = ra + (a.cols() == 1 ? 0 : j), kb = rb + (b.cols() == 1 ? 0 : j);
                const int128 p = ua ? static_cast<int128>(static_cast<uint64_t>(x[ka])) : static_cast<int128>(x[ka]);
                const int128 q = ub ? static_cast<int128>(static_cast<uint64_t>(y[kb])) : static_cast<int128>(y[kb]);
                int128 r;
                if (op == Ew::Add) r = p + q;
                else if (op == Ew::Sub) r = p - q;
                else if (mul_overflow(p, q, &r)) { past = true; break; }
                lo_seen = any ? std::min(lo_seen, r) : r;
                hi_seen = any ? std::max(hi_seen, r) : r;
                any = true;
            }
        }
        if (!past && any && hi_seen > static_cast<int128>(std::numeric_limits<int64_t>::max()) && lo_seen >= 0)
            to_signed = false;
    }
    auto out = ObjectFactory::create_matrix(rows, cols, to_signed ? DataType::INT64 : DataType::UINT64, Structure::DENSE, "");
    const int128 lo = to_signed ? std::numeric_limits<int64_t>::min() : 0;
    const int128 hi = to_signed ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                  : static_cast<int128>(std::numeric_limits<uint64_t>::max());
    debug_trace::set_last("elementwise.checked_int64");
    std::atomic<bool> overflow{false};
    auto val = [](const std::vector<int64_t>& v, bool u, uint64_t k) -> int128 {
        return u ? static_cast<int128>(static_cast<uint64_t>(v[k])) : static_cast<int128>(v[k]);
    };
    const bool fits = range.lo >= lo && range.hi <= hi;
    // int64 and uint64 storage take the same 64-bit pattern (signed / unsigned variants may alias).
    uint64_t* dst = to_signed ? reinterpret_cast<uint64_t*>(static_cast<DenseMatrix<int64_t>&>(*out).data())
                              : static_cast<DenseMatrix<uint64_t>&>(*out).data();
    const uint64_t spans = rows >= 32 ? 1 : std::clamp<uint64_t>(cols >> 14, 1, 64);
    const uint64_t span = (cols + spans - 1) / spans;
    ParallelFor(0, rows * spans, [&](size_t t) {
        const uint64_t i = t / spans, j0 = (t % spans) * span, j1 = std::min(cols, j0 + span);
        const uint64_t sa = a.cols() == 1 ? 0 : 1, sb = b.cols() == 1 ? 0 : 1;
        const uint64_t ra = (a.rows() == 1 ? 0 : i) * a.cols(), rb = (b.rows() == 1 ? 0 : i) * b.cols();
        uint64_t* __restrict o = dst + i * cols;
        if (fits) {
            const int64_t* __restrict xp = x.data() + ra;
            const int64_t* __restrict yp = y.data() + rb;
            auto loop = [&](auto f) {
                for (uint64_t j = j0; j < j1; ++j) o[j] = f(static_cast<uint64_t>(xp[j * sa]), static_cast<uint64_t>(yp[j * sb]));
            };
            if (op == Ew::Add) loop([](uint64_t p, uint64_t q) { return p + q; });
            else if (op == Ew::Sub) loop([](uint64_t p, uint64_t q) { return p - q; });
            else loop([](uint64_t p, uint64_t q) { return p * q; });
            return;
        }
        for (uint64_t j = j0; j < j1; ++j) {
            const int128 p = val(x, ua, ra + j * sa), q = val(y, ub, rb + j * sb);
            // |p|, |q| < 2^64: a sum or difference is exact in 128 bits, a product may not be
            // (two values near 2^64: past 2^127, signed overflow; UBSan).
            int128 r;
            if (op == Ew::Add) r = p + q;
            else if (op == Ew::Sub) r = p - q;
            else if (mul_overflow(p, q, &r)) { overflow = true; return; }
            if (r < lo || r > hi) { overflow = true; return; }
            o[j] = static_cast<uint64_t>(r);
        }
    });
    if (overflow) throw std::overflow_error("integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    return out;
}

// The exact 64-bit loop writes a dense result: the class the structure rules give for these
// operands, packed from it (D * X with uint64 values past int64 was dense, with smaller values a
// DiagonalMatrix; DiagonalMatrix.md, TriangularMatrix.md). A lower triangle by the rules on the
// transposes (they know upper ones, as lower_pair); never an identity result.
static std::unique_ptr<MatrixBase> rule_structure(promotion::BinaryOp bop, const MatrixBase& a, const MatrixBase& b,
                                                  std::unique_ptr<MatrixBase> r) {
    if (!r || r->get_structure() != Structure::DENSE || r->rows() != r->cols()) return r;
    auto lower = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR && m.is_transposed(); };
    auto upper = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR && !m.is_transposed(); };
    if (a.is_subview() || b.is_subview()) return r;
    if (lower(a) || lower(b)) {  // the rules on the transposes, the result packed transposed
        if (upper(a) || upper(b)) return r;
        const auto at = a.transpose(), bt = b.transpose();
        const auto rs = structure::resolve_result_structure(bop, *at, *bt, r->get_data_type());
        // A diagonal is its own transpose (T.T * D gave a dense result here, a diagonal with
        // smaller values).
        if (rs.structure == Structure::DIAGONAL) return pack_as(*r, rs.structure, rs.has_diagonal);
        if (rs.structure != Structure::TRIANGULAR) return r;
        return pack_as(*r->transpose(), rs.structure, rs.has_diagonal)->transpose();
    }
    const auto rs = structure::resolve_result_structure(bop, a, b, r->get_data_type());
    if (rs.structure == Structure::DENSE || rs.structure == Structure::IDENTITY) return r;
    return pack_as(*r, rs.structure, rs.has_diagonal);
}

// The exact 64-bit loop for operands whose result the structure rules make diagonal (D + D,
// D * X): the n diagonal values of each as a 1 x n row, the loop on them, a diagonal result. The
// dense loop read and wrote n x n (int64 diagonals past int64 at n = 8000: 1.5 GB and 0.34 s;
// uint64 D * D raised only after 1.2 GB). Anything else: the dense loop, then the class.
static std::unique_ptr<MatrixBase> checked_int64_structured(Ew op, promotion::BinaryOp bop, const MatrixBase& a,
                                                            const MatrixBase& b, bool to_signed, const char* name,
                                                            const IntRange& range) {
    const uint64_t n = a.rows();
    const bool square_pair = n == a.cols() && b.rows() == n && b.cols() == n && n > 0 && !a.is_subview() && !b.is_subview();
    if (square_pair && (a.get_structure() != Structure::DENSE || b.get_structure() != Structure::DENSE) &&
        structure::resolve_result_structure(bop, a, b, to_signed ? DataType::INT64 : DataType::UINT64).structure ==
            Structure::DIAGONAL) {
        auto diag_row = [n](const MatrixBase& m) -> std::unique_ptr<MatrixBase> {
            const DataType dt = m.get_data_type() == DataType::UINT64 ? DataType::UINT64 : DataType::INT64;
            auto row = ObjectFactory::create_matrix(1, n, dt, Structure::DENSE, "");
            int64_t* dst = dt == DataType::UINT64 ? reinterpret_cast<int64_t*>(static_cast<DenseMatrix<uint64_t>&>(*row).data())
                                                  : static_cast<DenseMatrix<int64_t>&>(*row).data();
            if (!read_diagonal(m, dst)) return nullptr;
            return row;
        };
        const auto ra = diag_row(a), rb = diag_row(b);
        if (ra && rb) {
            auto r = checked_int64_elementwise(op, *ra, *rb, to_signed, {1, n}, range);
            return diagonal_from_vector(*as_vector(std::move(r), false));
        }
    }
    return rule_structure(bop, a, b, checked_int64_elementwise(op, a, b, to_signed, broadcast_shape_2d(a, b, name), range));
}

static std::unique_ptr<MatrixBase> bounded_elementwise(Ew op, promotion::BinaryOp bop, const MatrixBase& a, const MatrixBase& b,
                                                       const char* name, const std::string& result_file) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool ia = is_int_dtype(da), ib = is_int_dtype(db);
    if (!(ia || ib) || !(ia || da == DataType::BIT) || !(ib || db == DataType::BIT)) return nullptr;
    // uint64 with a signed integer: no integer dtype holds both ranges, so NumPy computes
    // in float64 (inexact) and PyCauset raised. The exact result's range picks int64 or uint64.
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da))) {
        const auto ra = int_range(a), rb = int_range(b);
        if (!ra || !rb) return nullptr;
        const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
        // Exact per element from the operands themselves (converting one operand to the other's
        // type could wrap it): int64 when the result's range fits it, otherwise uint64 when it is
        // non-negative; an element past the chosen type raises OverflowError.
        const bool to_signed = bounded_int_dtype(r, DataType::INT64).has_value() || r.lo < 0;
        // Both operands and the result within int64 (uint64 values below 2^63): the operands in
        // int64, structure kept, so the structure rules apply (D * X, S + S, U + U stayed
        // structured with an int64 operand but were dense with a uint64 one).
        auto in64 = [](const IntRange& x) { return bounded_int_dtype(x, DataType::INT64).has_value(); };
        const bool structured = a.get_structure() != Structure::DENSE || b.get_structure() != Structure::DENSE;
        if (structured && in64(*ra) && in64(*rb) && in64(r)) {
            const auto wa = da == DataType::INT64 ? nullptr : widen(a, DataType::INT64);
            const auto wb = db == DataType::INT64 ? nullptr : widen(b, DataType::INT64);
            return elementwise_entry(op, wa ? *wa : a, wb ? *wb : b, result_file);
        }
        return checked_int64_structured(op, bop, a, b, to_signed, name, r);
    }
    const DataType floor = promotion::resolve(bop, da, db).result_dtype;
    if (!is_int_dtype(floor)) return nullptr;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
    const auto dt = bounded_int_dtype(r, floor);
    if (dt && *dt == floor) return nullptr;
    // The kernels compute in the wider dtype from the operands as they are (the strided and row
    // readers convert while reading): widening copies of both operands first cost two passes and
    // two operand-sized allocations (uint8 - uint8 into int16 at 2^20: 1.3 ms, NumPy's wrapping).
    // (Identities and bit operands keep the widening: their structure rules, O(1) or on the bits,
    // read the operands in the result's dtype.)
    auto plain_kind = [](const MatrixBase& m) {
        return m.get_structure() != Structure::IDENTITY && m.get_data_type() != DataType::BIT &&
               dynamic_cast<const BitView*>(&m) == nullptr;
    };
    if (dt && plain_kind(a) && plain_kind(b)) return elementwise_entry(op, a, b, result_file, *dt);
    if (dt) {
        const auto wa = widen(a, *dt), wb = widen(b, *dt);
        return elementwise_entry(op, *wa, *wb, result_file);
    }
    return checked_int64_structured(op, bop, a, b, past64_signed(r, floor), name, r);
}

// `bounded`: the value-bounds dtype bounded_elementwise chose (UNKNOWN: decide here).
std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, const std::string& result_file,
                                              DataType bounded) {
    static constexpr const char* names[] = {"add", "subtract", "elementwise_multiply", "elementwise_divide"};
    static constexpr promotion::BinaryOp bops[] = {promotion::BinaryOp::Add, promotion::BinaryOp::Subtract,
                                                   promotion::BinaryOp::ElementwiseMultiply, promotion::BinaryOp::Divide};
    const char* name = names[static_cast<int>(op)];
    const promotion::BinaryOp bop = bops[static_cast<int>(op)];
    // Two bool (or bool and signed integer) diagonals or identities whose result is diagonal: the
    // op on their n diagonal values (1 x n rows), stored as a diagonal. Bool ones went through
    // n x n bits packed again (D * E at n = 4 x 10^4: 0.1-0.2 s, quadratic).
    if (op != Ew::Div && result_file.empty() &&
        (a.get_data_type() == DataType::BIT || b.get_data_type() == DataType::BIT) &&
        a.rows() == b.rows() && a.cols() == b.cols())
        if (const auto ra = diagonal_row(a))
            if (const auto rb = diagonal_row(b)) {
                auto r = elementwise_entry(op, *ra, *rb, "", bounded);
                if (r && r->rows() == 1 &&
                    structure::resolve_result_structure(bop, a, b, r->get_data_type()).structure == Structure::DIAGONAL)
                    return diagonal_from_vector(*as_vector(std::move(r), false));
            }
    if (op != Ew::Div && bounded == DataType::UNKNOWN)
        if (auto r = bounded_elementwise(op, bop, a, b, name, result_file)) return r;

    if (auto r = transposed_pair(a, b, result_file, [op](const MatrixBase& x, const MatrixBase& y) {
            return elementwise_entry(op, x, y, "");
        }, op == Ew::Div)) return r;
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
    const DataType res_dtype = bounded != DataType::UNKNOWN ? bounded : promotion::resolve(bop, type_a, type_b).result_dtype;
    // A half / single operand whose view rounds its values (VERIFY 38), read into a wider result:
    // its rounded values, written out first (the widening reads carried the unrounded product:
    // float16 (3 * h) + float32 was 415.125 where 3 * h is 415, VERIFY 109).
    {
        const bool ra = view_rounds_values(a) && type_a != res_dtype, rb = view_rounds_values(b) && type_b != res_dtype;
        if (ra || rb) {
            const std::unique_ptr<MatrixBase> wa = ra ? convert(a, type_a, Keep::Structure) : nullptr;
            const std::unique_ptr<MatrixBase> wb = rb ? convert(b, type_b, Keep::Structure) : nullptr;
            return elementwise_entry(op, wa ? *wa : a, wb ? *wb : b, result_file, bounded);
        }
    }
    // A storage-tier result (review/features/TIERS.md): computed in its compute dtype, which holds
    // every value of the result (the value bounds chose res_dtype to hold it), then narrowed once.
    // float16 / complex32: the op in float32 / complex64 rounded once to half precision is the
    // correctly rounded half result. Integer results past int64 have no exact compute dtype: uint64
    // values from 2^63 raise (maintainer, 2026-12-03).
    if (is_storage_tier(res_dtype)) {
        const DataType c = compute_dtype(res_dtype);
        if (is_int_dtype(res_dtype) && op != Ew::Div) {
            // Operands or results past int64 (uint64 from 2^63): no compute dtype holds them; the
            // exact 64-bit loop does (a plain loop, not a kernel family; dense result).
            const auto ra = int_range(a), rb = int_range(b);
            if (!ra || !rb) throw std::logic_error(std::string(name) + ": an integer operand without a value range");
            const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
            const int128 top = std::numeric_limits<int64_t>::max();
            if (ra->hi > top || rb->hi > top || r.hi > top)
                return checked_int64_structured(op, bop, a, b, past64_signed(r, res_dtype), name, r);
        }
        if (!result_file.empty()) throw std::logic_error(std::string(name) + ": no named result file for a storage-tier dtype");
        // Storage-tier operands in their compute dtype (structure kept), so the structure rules
        // and kernels see a fast-tier operation. A dense one is not copied: the strided reader
        // converts it while reading (the two widening copies were most of uint8 + uint8: 11.7 ms
        // at 4000 x 4000, NumPy 2.7).
        auto needs_widening = [](const MatrixBase& m) {
            return is_storage_tier(m.get_data_type()) && m.get_structure() != Structure::DENSE;
        };
        std::unique_ptr<MatrixBase> wa, wb;
        if (needs_widening(a)) wa = convert(a, compute_dtype(type_a), Keep::Structure);
        if (needs_widening(b)) wb = convert(b, compute_dtype(type_b), Keep::Structure);
        auto wide = elementwise_entry(op, wa ? *wa : a, wb ? *wb : b, "", c);
        auto out = convert(*wide, res_dtype, Keep::Structure);
        if (const auto e = kept_extremes(*wide)) record_extremes(*out, *e);  // the same values
        return out;
    }
    Structure res_mtype = Structure::DENSE;
    bool has_diagonal = false;
    {
        // (Division too: symmetric / symmetric and antisymmetric / antisymmetric are symmetric.)
        const auto res_shape = structure::resolve_result_structure(bop, a, b, res_dtype);
        res_mtype = res_shape.structure;
        has_diagonal = res_shape.has_diagonal;
    }
    // Structure rules on the packed words for two bool operands of one shape: + and - count,
    // * is an AND.
    if (type_a == DataType::BIT && type_b == DataType::BIT && res_mtype == Structure::DENSE && result_file.empty() &&
        a.rows() == b.rows() && a.cols() == b.cols()) {
        if ((op == Ew::Add || op == Ew::Sub) && res_dtype == DataType::INT8) return bit_counts(a, b, op == Ew::Add ? 1 : -1);
        if (op == Ew::Mul && res_dtype == DataType::BIT) return bitwise(a, b, BitwiseOp::And);
    }
    // Any other bool product (operands that broadcast, a structured result): the element-wise
    // kernels have no bit result, so the product is taken in int8 (0 or 1) and packed. It raised
    // "no element-wise kernel for bool".
    if (op == Ew::Mul && res_dtype == DataType::BIT && bounded == DataType::UNKNOWN && result_file.empty()) {
        auto counted = elementwise_entry(op, a, b, "", DataType::INT8);
        const auto zero = ObjectFactory::create_matrix(1, 1, DataType::INT8, Structure::DENSE, "");  // one 0
        return compare(*counted, *zero, CompareOp::Ne);
    }

    std::unique_ptr<MatrixBase> result;
    {
        // A dense result is written completely by the kernel: no zeroing.
        std::optional<UninitializedStorage> u;
        if (res_mtype == Structure::DENSE && res_dtype != DataType::BIT && result_file.empty()) u.emplace();
        result = ObjectFactory::create_matrix(out_rows, out_cols, res_dtype, res_mtype, result_file, MatrixOptions{has_diagonal});
    }
    // The normaliser (N.1b): each operand in a form the kernels read in bulk. A view over causal
    // bits is packed first (read through the view, X + X for X = C + C.T took 7.7 ms at n = 1024,
    // NumPy 0.15), except when both operands are closures (the closure-pair kernel
    // reads both from the bits); a window of a structured class is written out.
    // (Structure first: a view over bits is never dense, and a failing dynamic_cast compares type
    // names across the shared libraries.)
    auto open_closure = [](const MatrixBase& m) {
        if (m.get_structure() == Structure::DENSE) return false;
        const auto* c = dynamic_cast<const BitClosureMatrix*>(&m);
        return c && !c->is_materialized();
    };
    // Two views over causal bits (cast views k * C, or a bit triangle with one) stay views too:
    // the bit-pair kernel reads both from the bits ((C * 2.5) + (D * 2.5) packed both to float64
    // triangles first: 3.8 ms at n = 1024, NumPy 0.95).
    auto bit_side = [](const MatrixBase& m) {
        if (m.get_structure() == Structure::DENSE) return 0;
        if (dynamic_cast<const TriangularMatrix<bool>*>(&m)) return 1;
        const auto* v = dynamic_cast<const BitView*>(&m);
        return v && !v->is_materialized() && !dynamic_cast<const BitClosureMatrix*>(&m) ? 2 : 0;
    };
    const int sa = bit_side(a), sb = bit_side(b);
    const bool closures = (open_closure(a) && open_closure(b)) || (sa && sb && (sa == 2 || sb == 2));
    const Operand oa = rows_operand(a, closures), ob = rows_operand(b, closures);
    const MatrixBase& xa = *oa;
    const MatrixBase& xb = *ob;
    auto* device = ComputeContext::instance().get_device();
    switch (op) {
        case Ew::Add: device->add(xa, xb, *result); break;
        case Ew::Sub: device->subtract(xa, xb, *result); break;
        case Ew::Mul: device->elementwise_multiply(xa, xb, *result); break;
        case Ew::Div: device->elementwise_divide(xa, xb, *result); break;
    }
    // A structural zero times anything is 0 (documented rule; Differences from NumPy), but a kernel
    // reads it as a stored 0, so 0 * inf = nan where the other operand holds inf / nan: an
    // antisymmetric operand's diagonal (VERIFY 192), a strict triangle's or causal matrix's
    // diagonal against a diagonal or identity holding inf / nan (a diagonal result), and an
    // upper times a lower triangle (a dense result, every structural position; VERIFY 232). The
    // kernel's other values there are 0 already, so only a nan is replaced (a signed zero the
    // kernel wrote stays). A structured result holds the operands' other zeros as its own.
    if (op == Ew::Mul && (is_real_float_dtype(res_dtype) || is_complex_dtype(res_dtype))) {
        const StructuralRule sra(a), srb(b);
        auto shaped = [&](const MatrixBase& m) {
            return m.rows() == result->rows() && m.cols() == result->cols() && !m.is_subview();
        };
        const bool ua = sra.kind != StructuralRule::None && shaped(a);
        const bool ub = srb.kind != StructuralRule::None && shaped(b);
        auto structural = [&](uint64_t i, uint64_t j) { return (ua && sra.at(i, j)) || (ub && srb.at(i, j)); };
        const uint64_t k = std::min(result->rows(), result->cols());
        if ((ua || ub) && k > 0 && structural(0, 0)) {  // (the same rule at every diagonal position)
            std::vector<std::complex<double>> d(k);
            const bool bulk = read_diagonal(*result, d.data());
            for (uint64_t i = 0; i < k; ++i) {
                const std::complex<double> z = bulk ? d[i] : result->get_element_as_complex(i, i);
                if (std::isnan(z.real()) || std::isnan(z.imag())) result->set_element_as_double(i, i, 0.0);
            }
        }
        // A dense result with an operand whose structural zeros are off the diagonal (upper *
        // lower, a lower triangle times a dense matrix, a rectangular identity; VERIFY 232, 235).
        auto off_diagonal = [](const StructuralRule& r) {
            return r.kind == StructuralRule::Triangle || r.kind == StructuralRule::OffDiagonal;
        };
        if (((ua && off_diagonal(sra)) || (ub && off_diagonal(srb))) && result->get_structure() == Structure::DENSE) {
            const uint64_t rows = result->rows(), cols = result->cols();
            std::vector<std::complex<double>> row(cols);
            for (uint64_t i = 0; i < rows; ++i) {
                if (!read_rows(*result, i, i + 1, row.data())) break;
                for (uint64_t j = 0; j < cols; ++j)
                    if ((std::isnan(row[j].real()) || std::isnan(row[j].imag())) && structural(i, j))
                        result->set_element_as_double(i, j, 0.0);
            }
        }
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



// a . b of two dense vectors of one dtype with any views (factors, conjugation), in Acc (double
// for real dtypes, complex<double> for complex ones): fixed blocks in parallel, each element
// through the view rule (ViewValue.hpp) straight from storage, summed in block order. NumPy
// scales each element first too; this keeps the scaled values in double (complex64 times a
// factor: not rounded to complex64 first). The typed reader copied both vectors whole: an
// operand-sized buffer costs its page faults (8 MB: ~3 ms), a scaled float64 dot took 8.1 ms
// (NumPy 0.17) and a scaled complex128 one 3.9 (NumPy 0.37). Null: not this case.
template <typename Acc>
static std::optional<Acc> dot_views(const VectorBase& a, const VectorBase& b) {
    constexpr bool kComplexAcc = std::is_same_v<Acc, std::complex<double>>;
    const DataType dt = a.get_data_type();
    if (dt != b.get_data_type() || dt == DataType::BIT || a.get_structure() != Structure::VECTOR ||
        b.get_structure() != Structure::VECTOR || is_complex_dtype(dt) != kComplexAcc)
        return std::nullopt;
    if constexpr (!kComplexAcc)
        if (a.get_scalar().imag() != 0.0 || b.get_scalar().imag() != 0.0) return std::nullopt;
    std::optional<Acc> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!std::is_same_v<T, bool>) {
            const auto* va = dynamic_cast<const DenseVector<T>*>(&a);
            const auto* vb = dynamic_cast<const DenseVector<T>*>(&b);
            if (!va || !vb) return;
            const T* x = va->data();
            const T* y = vb->data();
            const std::complex<double> sa = a.get_scalar(), sb = b.get_scalar();
            const bool ca = a.is_conjugated(), cb = b.is_conjugated();
            const uint64_t n = a.size();
            constexpr uint64_t kBlock = uint64_t{1} << 14;
            const uint64_t blocks = (n + kBlock - 1) / kBlock;
            std::vector<Acc> part(std::max<uint64_t>(blocks, 1), Acc(0));
            ParallelFor(0, blocks, [&](size_t blk) {
                const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
                // 256 viewed values of each operand into small buffers, then a reduction the
                // compiler vectorizes with several accumulators (omp simd): one accumulator per
                // product ran at the add latency (a scaled complex128 dot 2.1 ms at 2^20, NumPy).
                constexpr uint64_t kChunk = 256;
                if constexpr (kComplexAcc) {
                    double pr[kChunk], pi[kChunk], qr[kChunk], qi[kChunk];
                    double sr = 0.0, si = 0.0;
                    for (uint64_t c0 = i0; c0 < i1; c0 += kChunk) {
                        const uint64_t len = std::min(kChunk, i1 - c0);
                        for (uint64_t k = 0; k < len; ++k) {
                            const std::complex<double> p = view_value(x[c0 + k], sa, ca), q = view_value(y[c0 + k], sb, cb);
                            pr[k] = p.real(); pi[k] = p.imag(); qr[k] = q.real(); qi[k] = q.imag();
                        }
#pragma omp simd reduction(+ : sr, si)
                        for (uint64_t k = 0; k < len; ++k) {
                            sr += pr[k] * qr[k] - pi[k] * qi[k];  // NumPy's plain product
                            si += pr[k] * qi[k] + pi[k] * qr[k];
                        }
                    }
                    part[blk] = Acc(sr, si);
                } else {
                    double pv[kChunk], qv[kChunk];
                    double s0 = 0.0;
                    for (uint64_t c0 = i0; c0 < i1; c0 += kChunk) {
                        const uint64_t len = std::min(kChunk, i1 - c0);
                        for (uint64_t k = 0; k < len; ++k) {
                            pv[k] = view_value(x[c0 + k], sa, ca).real();
                            qv[k] = view_value(y[c0 + k], sb, cb).real();
                        }
#pragma omp simd reduction(+ : s0)
                        for (uint64_t k = 0; k < len; ++k) s0 += pv[k] * qv[k];
                    }
                    part[blk] = s0;
                }
            });
            Acc acc(0);
            for (const Acc& p : part) acc += p;
            out = acc;
        }
    });
    if (out) debug_trace::set_last("cpu.dot.views");
    return out;
}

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
    if (const auto r = dot_views<double>(a, b)) return *r;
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
    // Every other dtype and view: the typed row reader over the 1 x n bridge, summed in fixed
    // blocks in parallel, added in block order (one thread summed 2^20 products: a scaled
    // float64 dot 8.1 ms, NumPy 0.17).
    std::vector<double> x(a.size()), y(b.size());
    if (read_rows(*as_row_matrix(a), 0, 1, x.data()) && read_rows(*as_row_matrix(b), 0, 1, y.data())) {
        debug_trace::set_last("cpu.dot.typed");
        constexpr uint64_t kBlock = uint64_t{1} << 14;
        const uint64_t n = x.size(), blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> part(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            const double* __restrict xp = x.data();
            const double* __restrict yp = y.data();
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint64_t i = i0;
            for (; i + 4 <= i1; i += 4) {
                s0 += xp[i] * yp[i]; s1 += xp[i + 1] * yp[i + 1];
                s2 += xp[i + 2] * yp[i + 2]; s3 += xp[i + 3] * yp[i + 3];
            }
            for (; i < i1; ++i) s0 += xp[i] * yp[i];
            part[blk] = (s0 + s1) + (s2 + s3);
        });
        double acc = 0.0;
        for (const double p : part) acc += p;
        return acc;
    }
    throw std::logic_error("dot: the typed reader could not read a real vector");
}

// The value-bounds dtype of an integer product with inner dimension k: NumPy's r
// when k x the corner products fit it, the smallest wider integer dtype otherwise, past 64 bits
// int64 / uint64 (where the exact accumulation raises on an actual overflow). One rule for
// matmul and dot.
static DataType product_int_dtype(const IntRange& ra, const IntRange& rb, uint64_t k, DataType r) {
    const IntRange sum = range_scale(range_mul(ra, rb), k);
    if (const auto dt = bounded_int_dtype(sum, r)) return *dt;
    return past64_signed(sum, r) ? DataType::INT64 : DataType::UINT64;
}

// Integer dot (the 1-D case of matmul, same dtype rule): the exact sum of products, blocks in
// parallel, read in place for two plain dense vectors of one dtype and through the typed reader
// otherwise; int64 accumulation where the bound fits int64, 128 bits elsewhere. As a 1 x n @
// n x 1 product it wrote the transposed column out and ran the general integer kernel: 0.04x
// NumPy at n = 2^20. `length`, when given, is the length the dtype is chosen for (unit vectors'
// short proxies stand for the full vectors: the same values, the full length's dtype).
static std::unique_ptr<MatrixBase> int_dot(const VectorBase& a, const VectorBase& b, DataType r, uint64_t length = 0) {
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const uint64_t n = a.size();
    const DataType target = product_int_dtype(*ra, *rb, length ? length : n, r);
    const bool fits64 = bounded_int_dtype(range_scale(range_mul(*ra, *rb), n), DataType::INT64).has_value();
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    constexpr uint64_t kBlock = uint64_t{1} << 14;
    const uint64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<int128> part(std::max<uint64_t>(blocks, 1), int128{0});
    std::atomic<bool> wide_overflow{false};  // a product or sum past 128 bits: past any dtype
    auto run = [&](auto xp, auto yp) {  // element readers: i -> int128
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            if (fits64) {
                int64_t acc = 0;  // the bound fits int64: no partial sum can leave it
                for (uint64_t i = i0; i < i1; ++i) acc += static_cast<int64_t>(xp(i)) * static_cast<int64_t>(yp(i));
                part[blk] = int128{acc};
            } else {
                // uint64 products reach 2^128: checked (unchecked was undefined, UBSan).
                int128 acc{0}, p;
                for (uint64_t i = i0; i < i1; ++i) {
                    if (mul_overflow(xp(i), yp(i), &p) || add_overflow(acc, p, &acc)) {
                        wide_overflow = true;
                        return;
                    }
                }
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
    for (const auto& p : part)  // block order: deterministic
        if (add_overflow(total, p, &total)) wide_overflow = true;
    // The message names the type the value bounds chose: a non-negative result past int64 raises
    // when the bound reaches below zero (it named no type).
    const std::string past = std::string("dot: the exact result does not fit ") + dtype_name(target) +
                             ", the type the operands' value bounds give; convert an operand first (e.g. to float64)";
    if (wide_overflow) throw std::overflow_error(past);
    IntRange tr{total, total};
    if (bounded_int_dtype(tr, target) != target) throw std::overflow_error(past);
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
// written out first: 0.05x NumPy at n = 2^20.
static std::unique_ptr<MatrixBase> complex_dot(const VectorBase& a, const VectorBase& b, DataType r) {
    if (a.get_data_type() != b.get_data_type() || a.get_data_type() != r) return nullptr;
    // complex32: blocks of halves widened to floats (F16C where the CPU has it), summed in double
    // and rounded once to the half type (as the half matvec). It took the general 1 x n @ n x 1
    // product: 8.7 ms at n = 2^20, NumPy's complex64 dot 0.36.
    if (r == DataType::COMPLEX_FLOAT16) {
        const auto* da = dynamic_cast<const DenseVector<complex_half>*>(&a);
        const auto* db = dynamic_cast<const DenseVector<complex_half>*>(&b);
        const auto one = std::complex<double>(1.0, 0.0);
        if (!da || !db || a.get_scalar() != one || b.get_scalar() != one) return nullptr;
        const bool ca = a.is_conjugated(), cb = b.is_conjugated();
        const bool one_conj = ca != cb, both_conj = ca && cb;
        const auto* x = reinterpret_cast<const uint16_t*>((cb && !ca) ? db->data() : da->data());
        const auto* y = reinterpret_cast<const uint16_t*>((cb && !ca) ? da->data() : db->data());
        const uint64_t n = a.size();
        constexpr uint64_t kBlock = 4096;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> re(std::max<uint64_t>(blocks, 1), 0.0), im(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock), len = i1 - i0;
            float fx[2 * kBlock], fy[2 * kBlock];
            cpu_detail::halves_to_floats(x + 2 * i0, fx, 2 * len);
            cpu_detail::halves_to_floats(y + 2 * i0, fy, 2 * len);
            const double cx = one_conj ? -1.0 : 1.0;
            // Four independent sums (a single chain of double additions ran at 1.1 ms for 2^20).
            double sr[4] = {0.0, 0.0, 0.0, 0.0}, si[4] = {0.0, 0.0, 0.0, 0.0};
            uint64_t k = 0;
            for (; k + 4 <= len; k += 4)
                for (int l = 0; l < 4; ++l) {
                    const uint64_t e = 2 * (k + l);
                    const double xr = fx[e], xi = cx * fx[e + 1], yr = fy[e], yi = fy[e + 1];
                    sr[l] += xr * yr - xi * yi;
                    si[l] += xr * yi + xi * yr;
                }
            for (; k < len; ++k) {
                const double xr = fx[2 * k], xi = cx * fx[2 * k + 1], yr = fy[2 * k], yi = fy[2 * k + 1];
                sr[0] += xr * yr - xi * yi;
                si[0] += xr * yi + xi * yr;
            }
            re[blk] = (sr[0] + sr[1]) + (sr[2] + sr[3]);
            im[blk] = (si[0] + si[1]) + (si[2] + si[3]);
        });
        double sr = 0.0, si = 0.0;
        for (uint64_t k = 0; k < blocks; ++k) { sr += re[k]; si += im[k]; }
        if (both_conj) si = -si;
        auto res = std::make_unique<DenseMatrix<complex_half>>(1, 1, std::string());
        res->data()[0] = complex_half(std::complex<double>(sr, si));
        debug_trace::set_last("cpu.dot.complex32");
        return res;
    }
    // Conjugated operands too (x.conj() @ y went to the generic product,
    // 25x NumPy's time): conj is exact, so conj(x) . y is ?dotc's sum, x . conj(y) the same with
    // the operands swapped, and conj(x) . conj(y) = conj(x . y). With a factor other than 1 each
    // element goes through the view rule first, as NumPy scales each element (dot_views).
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0)) {
        // A factor: each element through the view rule (dot_views).
        const auto z = dot_views<std::complex<double>>(a, b);
        if (!z) return nullptr;
        if (r == DataType::COMPLEX_FLOAT64) {
            auto res = std::make_unique<DenseMatrix<std::complex<double>>>(1, 1, std::string());
            res->data()[0] = *z;
            return res;
        }
        auto res = std::make_unique<DenseMatrix<std::complex<float>>>(1, 1, std::string());
        res->data()[0] = std::complex<float>(*z);
        return res;
    }
    const bool ca = a.is_conjugated(), cb = b.is_conjugated();
    std::unique_ptr<MatrixBase> out;
    auto run = [&](auto tag) {
        using C = typename decltype(tag)::type;
        const auto* da = dynamic_cast<const DenseVector<C>*>(&a);
        const auto* db = dynamic_cast<const DenseVector<C>*>(&b);
        if (!da || !db) return;
        // x . y with x the conjugated one when exactly one is (dotc conjugates its first operand).
        const C* x = (cb && !ca) ? db->data() : da->data();
        const C* y = (cb && !ca) ? da->data() : db->data();
        const bool one_conj = ca != cb, both_conj = ca && cb;
        const uint64_t n = a.size();
        constexpr uint64_t kBlock = 8192;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> re(std::max<uint64_t>(blocks, 1), 0.0), im(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            if constexpr (std::is_same_v<C, std::complex<double>>) {
                // complex128: BLAS zdotu per block (its AVX kernel; the plain loop ran at 0.35x NumPy).
                std::complex<double> d;
                if (one_conj) cblas_zdotc_sub(static_cast<blas_int>(i1 - i0), x + i0, 1, y + i0, 1, &d);
                else cblas_zdotu_sub(static_cast<blas_int>(i1 - i0), x + i0, 1, y + i0, 1, &d);
                re[blk] = d.real();
                im[blk] = d.imag();
                return;
            }
            const double cx = one_conj ? -1.0 : 1.0;  // conj(x): x's imaginary parts negated
            double sr = 0.0, si = 0.0;
            for (uint64_t i = i0; i < i1; ++i) {
                const double xr = x[i].real(), xi = cx * x[i].imag(), yr = y[i].real(), yi = y[i].imag();
                sr += xr * yr - xi * yi;
                si += xr * yi + xi * yr;
            }
            re[blk] = sr;
            im[blk] = si;
        });
        double sr = 0.0, si = 0.0;
        for (uint64_t k = 0; k < blocks; ++k) { sr += re[k]; si += im[k]; }
        if (both_conj) si = -si;  // conj(x) . conj(y) = conj(x . y)
        auto res = std::make_unique<DenseMatrix<C>>(1, 1, std::string());
        res->data()[0] = C(static_cast<typename C::value_type>(sr), static_cast<typename C::value_type>(si));
        out = std::move(res);
    };
    if (r == DataType::COMPLEX_FLOAT64) run(type_tag<std::complex<double>>{});
    else if (r == DataType::COMPLEX_FLOAT32) run(type_tag<std::complex<float>>{});
    if (out) debug_trace::set_last("cpu.dot.complex");
    return out;
}

// uint64 with a signed integer: no integer dtype holds both ranges, so the dtype rule raises;
// the matrix product picks int64 or uint64 from the operands' value bounds (exact, raising past
// them; NumPy computes in float64). The vector routes take it (VERIFY 57: matvec and dot raised).
static bool uint64_with_signed(DataType a, DataType b) {
    return (a == DataType::UINT64 && is_signed_int_dtype(b)) || (b == DataType::UINT64 && is_signed_int_dtype(a));
}

std::unique_ptr<MatrixBase> dot(const VectorBase& a, const VectorBase& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dot: vector sizes differ");
    if (uint64_with_signed(a.get_data_type(), b.get_data_type())) {
        auto row = as_row_matrix(a);
        auto col = as_row_matrix(b);
        col->set_transposed(true);  // n x 1
        return dispatch_matmul(*row, *col);
    }
    // Two unit vectors: the dot of one-hot proxies of length 3 (the same dtype and views: the same
    // products; the other terms are exact zeros, which add nothing). Both were written out first
    // (2^20 elements: 6 ms for complex128, NumPy 0.3; int8 1.8 ms, NumPy 0.4). An integer
    // result's dtype depends on the length: the proxies' dot takes the full length's.
    if (a.get_structure() == Structure::UNIT_VECTOR && b.get_structure() == Structure::UNIT_VECTOR && a.size() > 3) {
        const DataType r0 = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
        auto proxy = [](const VectorBase& u, uint64_t idx) {
            auto p = std::make_unique<UnitVector>(3, idx, std::string(), u.get_data_type());
            p->set_scalar(u.get_scalar());
            p->set_conjugated(u.is_conjugated());
            return p;
        };
        const uint64_t ka = static_cast<const UnitVector&>(a).get_active_index();
        const uint64_t kb = static_cast<const UnitVector&>(b).get_active_index();
        const auto pa = proxy(a, 0), pb = proxy(b, ka == kb ? 0 : 1);
        if (is_real_float_dtype(r0) || is_complex_dtype(r0)) return dot(*pa, *pb);
        if (is_int_dtype(r0) && !(a.get_data_type() == DataType::BIT && b.get_data_type() == DataType::BIT))
            if (auto out = int_dot(*pa, *pb, r0, a.size())) return out;
    }
    // One rule with matmul (three implementations; the integer one in the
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
    // Two bool vectors (packed bits, no factor): the count of common set bits, popcount(a & b)
    // over the words in parallel blocks; matmul's int32 (the general 1 x n @ n x 1 bit product
    // transposed the column first: 11.7 ms at n = 2^20).
    if (da == DataType::BIT && db == DataType::BIT && r == DataType::INT32) {
        const auto* va = dynamic_cast<const DenseVector<bool>*>(&a);
        const auto* vb = dynamic_cast<const DenseVector<bool>*>(&b);
        const auto one = std::complex<double>(1.0, 0.0);
        if (va && vb && a.get_scalar() == one && b.get_scalar() == one && a.size() <= uint64_t{INT32_MAX}) {
            const uint64_t n = a.size(), words = n / 64, tail = n % 64;
            const uint64_t* wa = va->data();
            const uint64_t* wb = vb->data();
            constexpr uint64_t kBlock = uint64_t{1} << 12;  // words
            const uint64_t blocks = (words + kBlock - 1) / kBlock;
            std::vector<uint64_t> part(std::max<uint64_t>(blocks, 1), 0);
            ParallelFor(0, blocks, [&](size_t blk) {
                const uint64_t w0 = blk * kBlock, w1 = std::min(words, w0 + kBlock);
                uint64_t c = 0;
                for (uint64_t w = w0; w < w1; ++w) c += static_cast<uint64_t>(std::popcount(wa[w] & wb[w]));
                part[blk] = c;
            });
            uint64_t count = 0;
            for (const uint64_t p : part) count += p;
            if (tail) count += static_cast<uint64_t>(std::popcount(wa[words] & wb[words] & ((uint64_t{1} << tail) - 1)));
            auto out = std::make_unique<DenseMatrix<int32_t>>(1, 1, std::string());
            out->data()[0] = static_cast<int32_t>(count);
            debug_trace::set_last("cpu.dot.bits");
            return out;
        }
    }
    if (is_int_dtype(r) && !(da == DataType::BIT && db == DataType::BIT) && a.size() > 0)
        if (auto out = int_dot(a, b, r)) return out;
    if (r == DataType::COMPLEX_FLOAT64 || r == DataType::COMPLEX_FLOAT32 || r == DataType::COMPLEX_FLOAT16)
        if (auto out = complex_dot(a, b, r)) return out;
    auto row = as_row_matrix(a);
    auto col = as_row_matrix(b);
    col->set_transposed(true);  // n x 1
    return dispatch_matmul(*row, *col);
}

double norm(const VectorBase& v) {
    if (auto p = unit_reduction_proxy(v)) return norm(*p);  // (VectorOps.hpp: the same value)
    // A half / single view's values are rounded (VERIFY 197), as the matrix norms.
    if (const auto rv = as_row_matrix(v); view_rounds_values(*rv)) return norm(*write_out(*rv));
    return ComputeContext::instance().get_device()->l2_norm(v);
}

double norm(const MatrixBase& m) {
    // A closure C +- C^T: from its value counts (Reductions.cpp), not all n^2 elements.
    if (const auto r = closure_frobenius_norm(m)) return *r;
    const Structure st = m.get_structure();
    const bool diagonal = (st == Structure::DIAGONAL || st == Structure::IDENTITY) && !m.is_subview();
    if (view_rounds_values(m)) {
        // A diagonal or identity's rounded values kept in its class (n values; written out it was
        // n x n: float32 3 D at n = 12000 2 s and 0.5 GB).
        if (diagonal) {
            auto kept = convert(m, m.get_data_type(), Keep::Structure);
            if (kept && is_plain(*kept) && (kept->get_structure() == Structure::DIAGONAL || kept->get_structure() == Structure::IDENTITY))
                return norm(*kept);
        }
        return norm(*write_out(m));
    }
    // A half or bool diagonal / identity: its n values (the device's packed pass takes neither
    // and read all n^2 elements: float16 at n = 12000 70 ms).
    const DataType dt = m.get_data_type();
    if (diagonal && (dt == DataType::FLOAT16 || dt == DataType::COMPLEX_FLOAT16 || dt == DataType::BIT)) {
        std::vector<std::complex<double>> d(std::min(m.rows(), m.cols()));
        if (read_diagonal(m, d.data())) {
            double q = 0.0;
            for (const auto& z : d) q += std::norm(z);
            debug_trace::set_last("norm.diagonal");
            return std::sqrt(q);
        }
    }
    // An integer diagonal / identity of at most 32 bits under an integer factor below 2**31 (its
    // values fit int64 exactly): its n values (the integer-view pass read all n^2 elements).
    const std::complex<double> f = m.get_scalar();
    if (diagonal && is_int_dtype(dt) && dt != DataType::INT64 && dt != DataType::UINT64 && f.imag() == 0.0 &&
        f.real() == std::trunc(f.real()) && std::abs(f.real()) < 2147483648.0) {
        std::vector<int64_t> d(std::min(m.rows(), m.cols()));
        if (read_diagonal(m, d.data())) {
            double q = 0.0;
            for (const int64_t x : d) q += static_cast<double>(x) * static_cast<double>(x);
            debug_trace::set_last("norm.diagonal");
            return std::sqrt(q);
        }
    }
    return ComputeContext::instance().get_device()->frobenius_norm(m);
}



// Cross product of two 3-vectors, NumPy's cross: NumPy's multiply dtype (bool raises, as
// NumPy's subtract does); integers wrap. float16 / complex32: each product is rounded to the
// dtype, then the difference (NumPy computes every step in the dtype).
// Value bounds for integer outer and cross products: the result interval chooses the
// dtype (NumPy's when it holds it, else the smallest wider one; uint64 with a signed integer:
// int64 / uint64 by the values). `exact` when the operands can be converted to that dtype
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
    if (!dt) return IntPlan{past64_signed(r, mixed ? DataType::UINT64 : numpy_r) ? DataType::INT64 : DataType::UINT64, false};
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
    // Value bounds: the interval of a[i] * b[j] chooses an integer result's dtype; the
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
    std::unique_ptr<MatrixBase> out;
    {
        // Every element is written below (bool: only the rows where a[i] is set; zeroed there).
        std::optional<UninitializedStorage> u;
        if (c != DataType::BIT) u.emplace();
        out = ObjectFactory::create_matrix(n, m, c, Structure::DENSE, c == r ? result_file : std::string());
    }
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
                // Integers: the value bounds chose a dtype that holds every product (int_plan's fast
                // case), so a plain product in it vectorizes (the wrapping functor did not: uint8
                // outer at n = 1024 0.26 ms, NumPy 0.07).
                ParallelFor(0, n, [&](size_t i) {
                    const T xi = x[i];
                    T* __restrict zi = z + i * m;
                    for (uint64_t j = 0; j < m; ++j) zi[j] = static_cast<T>(xi * y[j]);
                });
                return;
            }
        }
        throw std::logic_error(std::string("outer: no kernel for ") + dtype_name(c));
    });
    if (c != r) return convert(*out, r, Keep::Structure);
    return out;
}

static std::unique_ptr<VectorBase> int_matvec_exact(const MatrixBase& m, const VectorBase& v, DataType r);

namespace {
// Structure rule for matrix-vector products: a bit matrix (dense or causal triangular, not a
// window, no scale) times a real vector whose result is int8..int64, uint8..uint32, float32 or
// float64 is summed over the packed bits (CpuSolver's bit kernel). It converted the n x n
// bits to the result dtype first (0.27 ms at n = 256; NumPy's float32 gemv 0.004
// ms). nullptr when the rule does not apply.
// S x for a bool symmetric S (one 0 / 1 byte per stored upper element) and a bool x: the upper
// triangle U (diagonal included) packed into bits, then S x = U x + U^T x - diag(S) x through the
// bit kernels' popcounts (no mirror into a dense bit matrix: 0.20 ms at n = 1024, the packing and
// its 64 x 64 transposes; 0.03x NumPy's short-circuiting bool product).
static std::unique_ptr<VectorBase> bool_symmetric_counts(const SymmetricMatrix<bool>& sb, const VectorBase& v,
                                                         DataType rd) {
    const auto* xb = dynamic_cast<const DenseVector<bool>*>(&v);
    if (!xb || !is_int_dtype(rd) || v.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    const uint64_t n = sb.rows();
    auto U = std::make_unique<TriangularMatrix<bool>>(n, std::string(), true);
    {
        auto* ub = reinterpret_cast<char*>(U->data());
        const auto* base = static_cast<const uint8_t*>(sb.require_mapper()->get_data());
        ParallelFor(0, n, [&](size_t i) {
            const uint8_t* r = base + sb.get_row_offset(i);  // columns i .., one 0 / 1 byte each
            auto* w = reinterpret_cast<uint64_t*>(ub + U->get_row_offset(i));
            const uint64_t len = n - i;
            uint64_t k = 0, q = 0;
            for (; k + 64 <= len; k += 64, ++q) {  // 8 bytes to 8 bits by one multiply (Conversions.cpp)
                uint64_t word = 0;
                for (uint64_t b = 0; b < 8; ++b) {
                    uint64_t x;
                    std::memcpy(&x, r + k + 8 * b, 8);
                    word |= ((x * 0x0102040810204080ULL) >> 56) << (8 * b);
                }
                w[q] = word;
            }
            if (k < len) {
                uint64_t word = 0;
                for (uint64_t b = 0; k + b < len; ++b) word |= static_cast<uint64_t>(r[k + b] != 0) << b;
                w[q] = word;
            }
        });
    }
    auto up = std::make_unique<DenseVector<int64_t>>(n, std::string());
    auto down = std::make_unique<DenseVector<int64_t>>(n, std::string());
    auto* dev = ComputeContext::instance().get_device();
    dev->matrix_vector_multiply(*U, v, *up);
    dev->matrix_vector_multiply(*U->transposed_clone(), v, *down);
    int64_t* y = up->data();
    const int64_t* z = down->data();
    const uint64_t* x = xb->data();
    const auto* ub = reinterpret_cast<const char*>(U->data());
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t diag = *reinterpret_cast<const uint64_t*>(ub + U->get_row_offset(i)) & 1;  // bit 0: (i, i)
        y[i] += z[i] - static_cast<int64_t>(diag & (x[i / 64] >> (i % 64)));
    }
    debug_trace::set_last("cpu.matvec.bool_symmetric");
    if (rd == DataType::INT64) return up;
    return as_vector(convert(*as_row_matrix(*up), rd), false);
}

std::unique_ptr<VectorBase> bit_matvec_rule(const MatrixBase& m0, const VectorBase& v, DataType rd);

// Bits times int64 / uint64 values whose sums may pass int64 (bit_matvec_rule): two passes of the
// int64 bit kernel over the halves of x, joined in 128 bits, then checked against the dtype the
// product rule picks (OverflowError past it, as int_matvec_exact). Null: not this case.
static std::unique_ptr<VectorBase> bit_int_halves_matvec(const MatrixBase& m0, const VectorBase& v, DataType rd) {
    const DataType vd = v.get_data_type();
    if ((vd != DataType::INT64 && vd != DataType::UINT64) || m0.cols() >= (uint64_t{1} << 31) || m0.rows() == 0 ||
        m0.cols() == 0)
        return nullptr;
    // Bit storage only (the passes are the bit kernel's): a bool identity or diagonal has no bit
    // kernel, and its null pass was read (a segfault at |x| >= 2^62; round 26).
    const bool bit_m = dynamic_cast<const TriangularMatrix<bool>*>(&m0) || dynamic_cast<const DenseMatrix<bool>*>(&m0);
    if (!bit_m || m0.is_subview() || m0.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    const auto ra = int_range(m0), rb = int_range(v);
    if (!ra || !rb || ra->lo < 0 || ra->hi > 1) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, m0.cols(), rd);
    if (!is_int_dtype(target)) return nullptr;
    const uint64_t n = v.size();
    std::vector<int64_t> x(n);
    if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return nullptr;
    const bool ux = vd == DataType::UINT64;
    DenseVector<int64_t> lo(n, std::string()), hi(n, std::string());
    for (uint64_t j = 0; j < n; ++j) {
        const uint64_t bits = static_cast<uint64_t>(x[j]);
        lo.data()[j] = static_cast<int64_t>(bits & 0xFFFFFFFFull);
        hi.data()[j] = ux ? static_cast<int64_t>(bits >> 32) : (x[j] >> 32);  // floor: x = hi 2^32 + lo
    }
    auto pass = [&](const DenseVector<int64_t>& part) -> std::vector<int64_t> {
        auto y = bit_matvec_rule(m0, part, DataType::INT64);
        if (!y) throw std::logic_error("matmul: the bit kernel declined a bit matrix");
        std::vector<int64_t> out(y->size());
        if (!out.empty() && !read_rows(*as_row_matrix(*y), 0, 1, out.data()))
            throw std::runtime_error("matmul: an integer bit product could not be read back");
        return out;
    };
    const std::vector<int64_t> ylo = pass(lo), yhi = pass(hi);
    const uint64_t rows = ylo.size();
    auto out = ObjectFactory::create_vector(rows, target, Structure::VECTOR, "");
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            T* o = static_cast<DenseVector<T>&>(*out).data();
            for (uint64_t i = 0; i < rows; ++i) {
                const int128 value = int128{yhi[i]} * (int128{1} << 32) + int128{ylo[i]};
                if (bounded_int_dtype(IntRange{value, value}, target) != target)
                    throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                o[i] = static_cast<T>(value);
            }
        }
    });
    debug_trace::set_last("cpu.matvec.bit_int_halves");
    return out;
}

std::unique_ptr<VectorBase> bit_matvec_rule(const MatrixBase& m0, const VectorBase& v, DataType rd) {
    // Bits times an integer vector whose sums may leave the vector's dtype (three ones times
    // int8 100): the rule sums in `rd` and raised "Integer matmul overflow". The vector is
    // widened to the dtype the product's bound needs, as every other integer product is
    // (n values), and the sums are taken in that.
    if (m0.get_data_type() == DataType::BIT && is_int_dtype(v.get_data_type()) && is_int_dtype(rd)) {
        const auto ra = int_range(m0), rb = int_range(v);
        if (ra && rb && !bounded_int_dtype(range_scale(range_mul(*ra, *rb), m0.cols()), DataType::INT64)) {
            // Sums that may pass int64: x = hi 2^32 + lo with lo in [0, 2^32) and |hi| <= 2^32,
            // whose bit-kernel sums stay in int64 (fewer than 2^31 columns), joined in 128 bits
            // and checked. The rows read as int64 for 128-bit sums took 22-84 s at n = 150,000
            // where the int64 bit kernel takes 3 (round 23, VERIFY 317).
            if (auto out = bit_int_halves_matvec(m0, v, rd)) return out;
            if (auto out = int_matvec_exact(m0, v, rd)) return out;
        }
        if (ra && rb) {
            const DataType target = product_int_dtype(*ra, *rb, m0.cols(), rd);
            if (target != rd && is_int_dtype(target) && target != v.get_data_type()) {
                const auto wide = as_vector(convert(*as_row_matrix(v), target), false);
                return bit_matvec_rule(m0, *wide, target);
            }
        }
    }
    if (const auto* sb = dynamic_cast<const SymmetricMatrix<bool>*>(&m0);
        sb && sb->kind() == Structure::SYMMETRIC && !m0.is_subview() && m0.get_scalar() == std::complex<double>(1.0, 0.0) &&
        m0.rows() > 0) {
        if (auto out = bool_symmetric_counts(*sb, v, rd)) return out;
    }
    // A bool symmetric matrix (C | C.T, one byte per stored element) is packed into dense bits
    // first, O(n^2 / 8) (through the general product: 2.7 ms at n = 1024, NumPy 0.006).
    std::unique_ptr<MatrixBase> packed;
    const MatrixBase* mp = &m0;
    const bool rd_ok = rd == DataType::INT8 || rd == DataType::INT16 || rd == DataType::INT32 || rd == DataType::INT64 ||
                       rd == DataType::UINT8 || rd == DataType::UINT16 || rd == DataType::UINT32 ||
                       rd == DataType::FLOAT32 || rd == DataType::FLOAT64;
    if (const auto* sb = dynamic_cast<const SymmetricMatrix<bool>*>(&m0); rd_ok &&
        sb && sb->kind() == Structure::SYMMETRIC && !m0.is_subview() && m0.get_scalar() == std::complex<double>(1.0, 0.0) &&
        m0.rows() > 0) {
        packed = convert(m0, DataType::BIT, Keep::Dense);
        mp = packed.get();
    }
    const MatrixBase& m = *mp;
    const bool bit_m = dynamic_cast<const TriangularMatrix<bool>*>(&m) || dynamic_cast<const DenseMatrix<bool>*>(&m);
    if (!bit_m || !rd_ok || m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0) || m.rows() == 0) return nullptr;
    auto out = ObjectFactory::create_vector(m.rows(), rd, Structure::VECTOR, "");
    ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *out);
    return out;
}
}  // namespace

// Matrix-vector products, NumPy's matmul with a 1-D operand: one path with matmul. The vector
// is an n x 1 column (M @ v) or a 1 x n row (v @ M) over its own storage (as_row_matrix, its
// view kept), so every structure, dtype, view and matmul rule (identity, bit-packed,
// triangular, diagonal, dense; integer overflow raises) applies. Structure rule: a lazy
// closure C +- C^T over causal bits keeps its two-pass bit kernel (no materialisation) when
// the result is float64. Replaces ~900 lines of hand-written per-dtype matvec / vecmat kernels
// whose structured and complex paths read every element through the virtual accessor.
// A complex128 closure L (C +- C^T) with zero cells (the Pauli-Jordan operator) times x: L times
// the real unit closure's bit matvec of x, the real and imaginary parts of x a pass each.
// The closure is never materialized (16 n^2 / 2 bytes). Null: not this case.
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

// A causal matrix or a real view of its bits (k C, C +- C^T, transposed or not) times a
// float32, complex64 or complex128 vector (finite): its products with the vector's real and
// imaginary parts in float64, each one pass of the float64 bit kernels, joined and rounded once
// to the result dtype (as the complex64 and half-precision results are; integer cells are exact
// in float64). Those dtypes had no bit kernel: the complex vectors read C's rows as complex
// values, 20-40x the float64 product (n = 20,000: 2-3 s against 0.1), and float32 or complex64
// with a view wrote the view out as an n x n matrix (refused past n = 50,000; round 23, VERIFY
// 315). left: v @ M. Null: not this case.
// Whether a float64 view of a causal matrix's bits has float32 values only (its cells times its
// factor): rounded to float32 first, as a float64 operand of a float32 product is
// (single_operand), it is then the same view.
static bool bit_view_single_exact(const MatrixBase& m) {
    const double f = m.get_scalar().real();
    auto exact = [f](double x) { return static_cast<double>(static_cast<float>(x * f)) == x * f; };
    if (const auto* b = dynamic_cast<const BitScaledMatrix<double>*>(&m))
        return exact(b->one()) && exact(b->zero()) && (!b->diag() || exact(*b->diag()));
    if (const auto* c = dynamic_cast<const BitClosure<double>*>(&m)) return exact(c->one()) && exact(c->zero());
    return false;
}

static std::unique_ptr<VectorBase> bit_split_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType md = m.get_data_type(), vd = v.get_data_type();
    if (md == DataType::FLOAT64 && vd != DataType::COMPLEX_FLOAT64 && !bit_view_single_exact(m)) return nullptr;
    if (is_complex_dtype(md) || m.is_subview() || m.rows() == 0 || m.cols() == 0 || view_leaves_range(m)) return nullptr;
    const auto* bv = dynamic_cast<const BitView*>(&m);
    if (!(dynamic_cast<const TriangularMatrix<bool>*>(&m) || (bv && !bv->is_materialized()))) return nullptr;
    const std::complex<double> f = m.get_scalar();
    if (f.imag() != 0.0 || !std::isfinite(f.real())) return nullptr;
    const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    if (rd != DataType::FLOAT32 && rd != DataType::COMPLEX_FLOAT32 && rd != DataType::COMPLEX_FLOAT64) return nullptr;
    if (vd != DataType::FLOAT32 && vd != DataType::COMPLEX_FLOAT32 && vd != DataType::COMPLEX_FLOAT64) return nullptr;
    const bool cplx = is_complex_dtype(vd);
    if (!cplx && dynamic_cast<const TriangularMatrix<bool>*>(&m)) return nullptr;  // the bit kernel takes float32
    const uint64_t n = v.size();
    DenseVector<double> re(n, std::string()), im(cplx ? n : 0, std::string());
    bool imag = false;
    for (uint64_t i = 0; i < n; ++i) {
        const std::complex<double> z = v.get_element_as_complex(i);  // the vector's view value
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return nullptr;  // NumPy's 0 * inf terms
        re.data()[i] = z.real();
        if (cplx) im.data()[i] = z.imag();
        imag |= z.imag() != 0.0;
    }
    auto pass = [&](const DenseVector<double>& x) {
        auto y = left ? vector_matrix_multiply(x, m) : matrix_vector_multiply(m, x);
        return y->get_data_type() == DataType::FLOAT64 ? std::move(y) : nullptr;
    };
    auto yr = pass(re);
    if (!yr) return nullptr;
    std::unique_ptr<VectorBase> yi;
    if (imag && !(yi = pass(im))) return nullptr;
    const uint64_t len = yr->size();
    std::unique_ptr<MatrixBase> row;
    if (cplx) {
        auto w = std::make_unique<DenseMatrix<std::complex<double>>>(1, len, std::string());
        for (uint64_t i = 0; i < len; ++i)
            w->data()[i] = std::complex<double>(yr->get_element_as_double(i), yi ? yi->get_element_as_double(i) : 0.0);
        row = std::move(w);
    } else {
        row = as_row_matrix(*yr);
    }
    auto out = as_vector(rd == row->get_data_type() ? std::move(row) : convert(*row, rd), left && v.is_transposed());
    debug_trace::set_last(left ? "vecmat.bit_split" : "matvec.bit_split");
    return out;
}

// An integer closure C +- C^T (0 off C's bits, an exact integer factor) times an integer or bool
// vector: k (C v +- C^T v) over C's bits (the bit kernels; popcounts for a bool v), exact in int64,
// then the product rule's dtype. It went through the general integer product, the closure
// written out as an n x n float64 matrix for a dgemm: C + C.T @ v of bools 4.5 ms at n = 1024,
// NumPy's bool product 0.55. v @ (C +- C^T) comes here too (vecmat).
static std::unique_ptr<VectorBase> closure_int_matvec(const MatrixBase& m, const VectorBase& v) {
    const auto* cl = dynamic_cast<const BitClosureMatrix*>(&m);
    if (!cl || cl->is_materialized() || m.is_subview() || m.rows() == 0) return nullptr;
    const DataType dm = m.get_data_type(), dv = v.get_data_type();
    if (!is_int_dtype(dm) || !(is_int_dtype(dv) || dv == DataType::BIT)) return nullptr;
    const std::optional<double> unit = cl->bit_unit();  // the set cells' value (cells 0 elsewhere)
    if (!unit || std::trunc(*unit) != *unit || std::abs(*unit) > 2147483647.0) return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dm, dv).result_dtype;
    if (!is_int_dtype(r)) return nullptr;
    const auto ra = int_range(m), rb = int_range(v);
    if (!ra || !rb) return nullptr;
    if (!bounded_int_dtype(range_scale(range_mul(*ra, *rb), m.cols()), DataType::INT64)) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, m.cols(), r);
    const uint64_t n = m.rows();
    auto up = std::make_unique<DenseVector<int64_t>>(n, std::string());
    auto down = std::make_unique<DenseVector<int64_t>>(n, std::string());
    auto* dev = ComputeContext::instance().get_device();
    dev->matrix_vector_multiply(cl->bits(), v, *up);
    dev->matrix_vector_multiply(*cl->bits().transposed_clone(), v, *down);
    const int64_t k = static_cast<int64_t>(*unit), sg = cl->sign();
    int64_t* y = up->data();
    const int64_t* z = down->data();
    for (uint64_t i = 0; i < n; ++i) y[i] = k * (y[i] + sg * z[i]);  // within the bound: no overflow
    debug_trace::set_last("cpu.matvec.int_closure");
    if (target == DataType::INT64) return up;
    return as_vector(convert(*as_row_matrix(*up), target), false);
}

// Structure rule: a dense float / complex matrix (any transpose, conjugation, factor; no window)
// times a vector of its dtype is one ?gemv with the view in its arguments. It went through the
// general product with an n x 1 right-hand side (cgemm: 0.29 ms vs NumPy's 0.04 at n = 1024) and
// wrote a conjugated view out first (5 ms).
// Two finite factors whose product leaves double's normal range (1e200 * 1e200, 1e-200 *
// 1e-200): carried through a product as one factor, s t (A B) was inf / nan or 0 where the
// values (s A)(t B) are in range (VERIFY 119). Such operands are written out first.
static bool composed_factor_leaves_range(std::complex<double> s, std::complex<double> t) {
    auto finite = [](std::complex<double> z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); };
    if (!finite(s) || !finite(t) || s == std::complex<double>(0.0, 0.0) || t == std::complex<double>(0.0, 0.0)) return false;
    if (s == std::complex<double>(1.0, 0.0) || t == std::complex<double>(1.0, 0.0)) return false;
    const std::complex<double> k = compose_factors(s, t);
    return !finite(k) || std::abs(k) < std::numeric_limits<double>::min();
}

static std::unique_ptr<VectorBase> dense_gemv_rule(const MatrixBase& m, const VectorBase& v) {
    const DataType dt = m.get_data_type();
    if (!lazy_float(dt) || v.get_data_type() != dt || m.get_structure() != Structure::DENSE || m.is_subview() ||
        (is_complex_dtype(dt) && v.is_conjugated()) || m.rows() == 0 || m.cols() == 0) {
        return nullptr;
    }
    // A non-finite factor (M * inf, M * nan, x * inf) is no BLAS alpha: inf * (A x) is inf where
    // NumPy's product of the logical values is nan (an element 0: 0 * inf). Composed as complex
    // numbers, (inf + 0i) * (1 + 0i) = inf + nan i, it was refused besides ("complex factor on
    // real storage": (M * inf).sum(axis=1) raised). Such an operand is written out first.
    auto finite = [](std::complex<double> s) { return std::isfinite(s.real()) && std::isfinite(s.imag()); };
    if (!finite(m.get_scalar()) || !finite(v.get_scalar())) {
        const std::unique_ptr<MatrixBase> mw = finite(m.get_scalar()) ? nullptr : write_out(m);
        const std::unique_ptr<VectorBase> vw = finite(v.get_scalar()) ? nullptr : as_vector(write_out(*as_row_matrix(v)), false);
        return dense_gemv_rule(mw ? *mw : m, vw ? *vw : v);
    }
    if (composed_factor_leaves_range(m.get_scalar(), v.get_scalar())) {
        const auto mw = write_out(m);
        return dense_gemv_rule(*mw, *as_vector(write_out(*as_row_matrix(v)), false));
    }
    // A half / single view's values are rounded products (VERIFY 38): not the factor as alpha
    // (1e300 * A of float32 is +-inf; its axis sums were 1e300 * the sums, VERIFY 109 / 120).
    // A float64 / complex128 view whose factor takes its values out of range likewise (195).
    if (view_rounds_values(m) || view_leaves_range(m)) return dense_gemv_rule(*write_out(m), v);
    if (const auto rv = as_row_matrix(v); view_rounds_values(*rv))
        return dense_gemv_rule(m, *as_vector(write_out(*rv), false));
    std::unique_ptr<VectorBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, std::complex<float>> ||
                      std::is_same_v<T, std::complex<double>>) {
            out = std::make_unique<DenseVector<T>>(m.rows(), std::string());
        }
    });
    if (!out || !ComputeContext::instance().get_device()->dense_gemv(m, v, *out)) return nullptr;
    return out;
}

// Integer matrix-vector products (not bit x bit: the bit rules), exactly in float64 when every
// partial sum is below 2^53 in magnitude (the bound: inner dimension x the corner products, the
// same one that chooses the dtype): the blocked row reader and ?gemv, then the n results in the
// dtype the product rule picks (product_int_dtype). The general product widened the whole
// matrix first: int matvec at n = 1024 1.0-2.2 ms, a diagonal one 1.35, NumPy 0.5.
// Null: not this case (the general product's exact kernels decide).
// Integer matrix-vector products whose sums may pass 2^53 (every case int_matvec_rule's float64
// route does not take), and bits times integers whose sums may pass int64: exact, over the
// stored rows read a block at a time as int64 (the view's values), each row's sum in 128 bits with
// every product and partial sum checked; then each sum checked against the dtype the product rule
// picks (OverflowError past it, as the general product). They went to the general product,
// which wrote the matrix out as a dense integer matrix first: `(C + I) @ x` with int64 values
// near 2^40 took 200 MB at n = 5,000 (VERIFY 294), `C @ v` whose sums overflow int64 ~1 GB
// at n = 5,001 before raising (VERIFY 295). O(n) memory besides a block of rows.
// Null: not readable as int64 rows (the general product decides).
static std::unique_ptr<VectorBase> int_matvec_exact(const MatrixBase& m, const VectorBase& v, DataType r) {
    if (m.rows() == 0 || m.cols() == 0 || !rows_readable(m) || dynamic_cast<const BitClosureMatrix*>(&m) ||
        m.get_structure() == Structure::IDENTITY)
        return nullptr;
    const auto ra = int_range(m), rb = int_range(v);
    if (!ra || !rb) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, m.cols(), r);
    if (!is_int_dtype(target)) return nullptr;
    const uint64_t rows = m.rows(), cols = m.cols();
    std::vector<int64_t> x(cols);
    if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return nullptr;
    // uint64 elements are read as their bits in int64: taken back as unsigned.
    const bool ux = v.get_data_type() == DataType::UINT64, um = m.get_data_type() == DataType::UINT64;
    std::vector<int128> y(rows);
    std::atomic<bool> overflow{false}, unreadable{false};
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 15) / cols);
    const uint64_t blocks = (rows + block - 1) / block;
    ParallelFor(0, blocks, [&](size_t b) {
        if (overflow.load(std::memory_order_relaxed) || unreadable.load(std::memory_order_relaxed)) return;
        const uint64_t i0 = b * block, i1 = std::min(rows, i0 + block);
        const core::PoolScratch<int64_t> buf((i1 - i0) * cols);
        if (!read_rows(m, i0, i1, buf.get())) {
            unreadable = true;
            return;
        }
        for (uint64_t i = i0; i < i1; ++i) {
            const int64_t* row = buf.get() + (i - i0) * cols;
            int128 acc{0}, p;
            for (uint64_t j = 0; j < cols; ++j) {
                if (row[j] == 0) continue;  // (bits and triangles: most of a row)
                const int128 a = um ? int128{static_cast<uint64_t>(row[j])} : int128{row[j]};
                const int128 c = ux ? int128{static_cast<uint64_t>(x[j])} : int128{x[j]};
                if (mul_overflow(a, c, &p) || add_overflow(acc, p, &acc)) {
                    overflow = true;
                    return;
                }
            }
            y[i] = acc;
        }
    });
    if (unreadable) return nullptr;
    if (overflow) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    for (const int128& value : y)
        if (bounded_int_dtype(IntRange{value, value}, target) != target)
            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    auto out = ObjectFactory::create_vector(rows, target, Structure::VECTOR, "");
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            T* o = static_cast<DenseVector<T>&>(*out).data();
            for (uint64_t i = 0; i < rows; ++i) o[i] = static_cast<T>(y[i]);
        }
    });
    debug_trace::set_last("cpu.matvec.int_exact");
    return out;
}

// The stored diagonal of an integer or bool DiagonalMatrix<T> as exact integers (false: not T).
template <typename T>
static bool diagonal_ints(const MatrixBase& m, std::vector<int128>& d) {
    const auto* p = dynamic_cast<const DiagonalMatrix<T>*>(&m);
    if (!p) return false;
    const T* s = p->data();
    for (uint64_t i = 0; i < d.size(); ++i) {
        if constexpr (std::is_unsigned_v<T>) d[i] = int128{static_cast<uint64_t>(s[i])};
        else d[i] = int128{static_cast<int64_t>(s[i])};
    }
    return true;
}

// y_i = d_i x_i stored as T, every product known to fit T (the caller's bound).
template <typename T>
static bool store_diagonal_products(const int128* d, const int64_t* x, bool ux, uint64_t n, T* o) {
    for (uint64_t i = 0; i < n; ++i) {
        const int128 c = ux ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
        o[i] = static_cast<T>(d[i] * c);
    }
    return true;
}

// An integer or bool diagonal times an integer vector: y_i = d_i x_i, exact, n products in the
// dtype the product rule picks (x @ D comes here as D^T @ x). It read all n^2 elements through
// the row reader: int8 at n = 4000 4.4 ms, bool 12 ms (the axis sums of `D != 0`, so `any(axis)`).
// Null: not a plain DiagonalMatrix of an integer or bool dtype.
static std::unique_ptr<VectorBase> int_diagonal_matvec(const MatrixBase& m, const VectorBase& v, DataType target) {
    const uint64_t n = m.rows();
    std::vector<int128> d(n);
    if (!(diagonal_ints<bool>(m, d) || diagonal_ints<int8_t>(m, d) || diagonal_ints<uint8_t>(m, d) ||
          diagonal_ints<int16_t>(m, d) || diagonal_ints<uint16_t>(m, d) || diagonal_ints<int32_t>(m, d) ||
          diagonal_ints<uint32_t>(m, d) || diagonal_ints<int64_t>(m, d) || diagonal_ints<uint64_t>(m, d)))
        return nullptr;
    std::vector<int64_t> x(n);
    if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return nullptr;
    const bool ux = v.get_data_type() == DataType::UINT64;
    auto out = ObjectFactory::create_vector(n, target, Structure::VECTOR, "");
    // The products' bound from d's and x's ranges: inside the target, each product is stored
    // without its own range check (per element it cost 29 ms at n = 10^6, NumPy's d * x 0.3).
    if (n > 0) {
        IntRange rd{d[0], d[0]}, rx;
        rx.lo = rx.hi = ux ? int128{static_cast<uint64_t>(x[0])} : int128{x[0]};
        for (uint64_t i = 0; i < n; ++i) {
            const int128 c = ux ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
            if (d[i] < rd.lo) rd.lo = d[i];
            if (rd.hi < d[i]) rd.hi = d[i];
            if (c < rx.lo) rx.lo = c;
            if (rx.hi < c) rx.hi = c;
        }
        if (bounded_int_dtype(range_mul(rd, rx), target) == target) {
            bool stored = false;
            visit_dtype(target, [&](auto tag) {
                using T = typename decltype(tag)::type;
                if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                    stored = store_diagonal_products(d.data(), x.data(), ux, n, static_cast<DenseVector<T>&>(*out).data());
                }
            });
            if (stored) {
                debug_trace::set_last("cpu.matvec.int_diagonal");
                return out;
            }
        }
    }
    std::vector<int128> y(n);
    for (uint64_t i = 0; i < n; ++i) {
        const int128 c = ux ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
        if (mul_overflow(d[i], c, &y[i]) || bounded_int_dtype(IntRange{y[i], y[i]}, target) != target)
            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    }
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            T* o = static_cast<DenseVector<T>&>(*out).data();
            for (uint64_t i = 0; i < n; ++i) o[i] = static_cast<T>(y[i]);
        }
    });
    debug_trace::set_last("cpu.matvec.int_diagonal");
    return out;
}

static std::unique_ptr<VectorBase> int_matvec_rule(const MatrixBase& m, const VectorBase& v) {
    const DataType dm = m.get_data_type(), dv = v.get_data_type();
    auto int_like = [](DataType d) { return is_int_dtype(d) || d == DataType::BIT; };
    if (!int_like(dm) || !int_like(dv) || (dm == DataType::BIT && dv == DataType::BIT)) return nullptr;
    if (m.rows() == 0 || m.cols() == 0 || !rows_readable(m) || dynamic_cast<const BitClosureMatrix*>(&m) ||
        m.get_structure() == Structure::IDENTITY)  // (the product's identity rule: a scaling)
        return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, dm, dv).result_dtype;
    if (!is_int_dtype(r)) return nullptr;
    const auto ra = int_range(m), rb = int_range(v);
    if (!ra || !rb) return nullptr;
    if (m.get_structure() == Structure::DIAGONAL && !m.is_subview() && m.rows() == m.cols() &&
        m.get_scalar() == std::complex<double>(1.0, 0.0))
        if (auto out = int_diagonal_matvec(m, v, product_int_dtype(*ra, *rb, m.cols(), r))) return out;
    const IntRange bound = range_scale(range_mul(*ra, *rb), m.cols());
    const int128 lim = int128{1} << 53;
    if (bound.lo < -lim || bound.hi > lim) return int_matvec_exact(m, v, r);
    const DataType target = product_int_dtype(*ra, *rb, m.cols(), r);
    auto wide = std::make_unique<DenseVector<double>>(m.rows(), std::string());
    ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *wide);
    auto out = as_vector(convert(*as_row_matrix(*wide), target), false);  // exact: integers below 2^53
    debug_trace::set_last("cpu.matvec.int_via_f64");
    return out;
}

namespace {


// A non-finite value of an operand outside its structural zeros (logical coordinates, value).
struct NonfiniteEntry {
    uint64_t i, j;
    double v;
};

// x's non-finite values outside its structural zeros, appended to `out`; false where the row
// reader cannot read x. A real float x only (the others hold none). float64: the kept stored
// magnitudes answer "none" without a scan after the first (stored_magnitudes); a diagonal or
// identity by its diagonal.
bool nonfinite_entries(const MatrixBase& x, const StructuralRule& rule, std::vector<NonfiniteEntry>& out) {
    if (!is_real_float_dtype(x.get_data_type())) return true;
    // (Not when the factor takes a stored value out of range: 2 * [[1e308]] holds inf.)
    if (const auto mags = stored_magnitudes(x, true); mags && !mags->nonfinite && !view_leaves_range(x)) return true;
    const uint64_t rows = x.rows(), cols = x.cols();
    if (rows == 0 || cols == 0) return true;
    if (rule.kind == StructuralRule::OffDiagonal) {
        std::vector<double> d(std::min(rows, cols));
        if (!read_diagonal(x, d.data())) return false;
        for (uint64_t i = 0; i < d.size(); ++i)
            if (!std::isfinite(d[i])) out.push_back({i, i, d[i]});
        return true;
    }
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 16) / cols);
    std::vector<double> buf(std::min(block, rows) * cols);
    for (uint64_t i0 = 0; i0 < rows; i0 += block) {
        const uint64_t i1 = std::min(rows, i0 + block);
        if (!read_rows(x, i0, i1, buf.data())) return false;
        for (uint64_t i = i0; i < i1; ++i) {
            const double* p = buf.data() + (i - i0) * cols;
            for (uint64_t j = 0; j < cols; ++j)
                if (!std::isfinite(p[j]) && !rule.at(i, j)) out.push_back({i, j, p[j]});
        }
    }
    return true;
}

template <typename T>
bool add_nonfinite_terms(VectorBase& out, const std::vector<double>& extra, const std::vector<char>& hit) {
    auto* d = dynamic_cast<DenseVector<T>*>(&out);
    if (!d) return false;
    for (uint64_t i = 0; i < extra.size(); ++i)
        if (hit[i]) d->set(i, static_cast<T>(static_cast<double>(d->get(i)) + extra[i]));
    return true;
}

// M @ v (left: v @ M) with a real vector holding inf or nan, M real and not a plain dense float
// matrix: the product of the vector with those entries 0 (every kernel agrees on finite input),
// then each such entry's terms a(i, j) x_j added where (i, j) is not a structural zero. NumPy's
// value (a stored 0 or False times inf is nan) with the structural rule, on every route: the bit
// kernels added the set bits' x_j only (VERIFY 169, 194: a causal matrix's False bits), dense
// bool times float16 skipped its False entries, a scaled causal view took a third route, and a
// diagonal's off-diagonal gave nan in some (VERIFY 192). Exact: a non-finite term absorbs the
// order of the sum. Null: not this case.
std::unique_ptr<VectorBase> nonfinite_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType vd = v.get_data_type(), md = m.get_data_type();
    if (!is_real_float_dtype(vd) || is_complex_dtype(md) || m.is_subview() || v.size() == 0 ||
        m.rows() == 0 || m.cols() == 0)
        return nullptr;
    if (m.get_structure() == Structure::DENSE && is_real_float_dtype(md) && dynamic_cast<const BitView*>(&m) == nullptr &&
        m.get_scalar() == std::complex<double>(1.0, 0.0) && v.get_scalar() == std::complex<double>(1.0, 0.0))
        return nullptr;  // BLAS: NumPy's values already (a factor of either is applied after it: 0 * A @ inf was 0, VERIFY 195)
    const uint64_t n = v.size();
    std::vector<double> x(n);
    if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return nullptr;
    std::vector<uint64_t> bad;
    for (uint64_t k = 0; k < n; ++k)
        if (!std::isfinite(x[k])) bad.push_back(k);
    if (bad.empty()) return nullptr;
    std::vector<double> xs = x;
    for (uint64_t k : bad) xs[k] = 0.0;
    auto row = std::make_unique<DenseMatrix<double>>(1, n, std::string());
    std::copy(xs.begin(), xs.end(), row->data());
    // A float16 vector's finite part in float32, as NumPy's half products accumulate: in
    // float16 a finite term past its range was already -inf, and the vector's inf added to it
    // gave nan ([[1, 2]] uint8 @ [inf, -60000] float16: NumPy inf; round 23).
    const DataType want = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    // (Only for a float16 result: with a wider matrix the vector's own dtype keeps the product's,
    // float64 with float64; in float32 it gave float32, round 25.)
    const auto v0 = as_vector(convert(*row, vd == DataType::FLOAT16 && want == DataType::FLOAT16 ? DataType::FLOAT32 : vd),
                              v.is_transposed());
    // The matrix's own non-finite values are 0 in the product too, and their terms added below:
    // a stored inf times the vector's zeroed entry was nan (diag([inf, 1]) @ [inf, 1] gave
    // [nan, 1]; (2 * M) @ v of a dense M too; VERIFY 229).
    const StructuralRule rule(m);
    std::vector<NonfiniteEntry> bad_m;
    if (!nonfinite_entries(m, rule, bad_m)) bad_m.clear();
    std::unique_ptr<MatrixBase> m0;
    if (!bad_m.empty()) {
        m0 = convert(m, md, Keep::Structure);  // its values, factor 1
        for (const NonfiniteEntry& e : bad_m) m0->set_element_as_double(e.i, e.j, 0.0);
    }
    const MatrixBase& mz = m0 ? *m0 : m;
    std::unique_ptr<VectorBase> out = left ? vector_matrix_multiply(*v0, mz) : matrix_vector_multiply(mz, *v0);
    const DataType rd = out->get_data_type();
    if (!is_real_float_dtype(rd)) return out;
    // Plain storage to patch (a result can be a view: v @ (-2 I) is -2 times the stored values).
    if ((!dynamic_cast<const DenseVector<double>*>(out.get()) && !dynamic_cast<const DenseVector<float>*>(out.get()) &&
         !dynamic_cast<const DenseVector<float16_t>*>(out.get())) ||
        out->get_scalar() != std::complex<double>(1.0, 0.0) || out->is_conjugated()) {
        const bool t = out->is_transposed();
        out = as_vector(write_out(*as_row_matrix(*out)), t);
    }
    const uint64_t len = out->size();
    std::vector<double> extra(len, 0.0);
    std::vector<char> hit(len, 0);
    for (uint64_t k : bad) {
        for (uint64_t r = 0; r < len; ++r) {
            const uint64_t i = left ? k : r, j = left ? r : k;
            if (rule.at(i, j)) continue;
            extra[r] += m.get_element_as_double(i, j) * x[k];
            hit[r] = 1;
        }
    }
    // The matrix's non-finite terms against a finite entry (the others are counted above).
    for (const NonfiniteEntry& e : bad_m) {
        const uint64_t k = left ? e.i : e.j, r = left ? e.j : e.i;
        if (!std::isfinite(x[k])) continue;
        extra[r] += e.v * x[k];
        hit[r] = 1;
    }
    add_nonfinite_terms<double>(*out, extra, hit) || add_nonfinite_terms<float>(*out, extra, hit) ||
        add_nonfinite_terms<float16_t>(*out, extra, hit);
    if (want == DataType::FLOAT16 && out->get_data_type() != want) {
        const bool t = out->is_transposed();
        out = as_vector(convert(*as_row_matrix(*out), want), t);
    }
    debug_trace::set_last(left ? "vecmat.nonfinite" : "matvec.nonfinite");
    return out;
}

// A real structured matrix times a complex vector holding inf or nan (a complex128 result): two
// real products, A re(x) + i A im(x), each through this entry, whose non-finite rule keeps a
// structural zero 0 against inf. Through the complex row reader every structural zero was 0 + 0j
// and 0 * inf made every row nan (Differences from NumPy: products skip structural zeros). Null:
// not this case (finite vectors keep the one complex product).
static std::unique_ptr<VectorBase> real_complex_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType md = m.get_data_type(), vd = v.get_data_type();
    const Structure st = m.get_structure();
    const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    if ((vd != DataType::COMPLEX_FLOAT64 && vd != DataType::COMPLEX_FLOAT32) || is_complex_dtype(md) ||
        m.get_scalar().imag() != 0.0 || st == Structure::DENSE || st == Structure::IDENTITY ||
        dynamic_cast<const BitClosureMatrix*>(&m) != nullptr || v.size() == 0 || m.rows() == 0 || m.cols() == 0 ||
        (rd != DataType::COMPLEX_FLOAT64 && rd != DataType::COMPLEX_FLOAT32))
        return nullptr;
    const uint64_t n = v.size();
    std::vector<std::complex<double>> x(n);
    if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return nullptr;
    if (std::all_of(x.begin(), x.end(), [](const std::complex<double>& z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }))
        return nullptr;
    // The parts in the vector's real precision (complex64: float32, exact), so each real product
    // follows the dtype rules a real vector of that precision does.
    auto part = [&](bool imag) -> std::unique_ptr<VectorBase> {
        auto row = std::make_unique<DenseMatrix<double>>(1, n, std::string());
        for (uint64_t k = 0; k < n; ++k) row->data()[k] = imag ? x[k].imag() : x[k].real();
        if (vd == DataType::COMPLEX_FLOAT32) return as_vector(convert(*row, DataType::FLOAT32), false);
        return as_vector(std::move(row), false);
    };
    const auto xr = part(false), xi = part(true);
    const auto yr = left ? vector_matrix_multiply(*xr, m) : matrix_vector_multiply(m, *xr);
    const auto yi = left ? vector_matrix_multiply(*xi, m) : matrix_vector_multiply(m, *xi);
    const uint64_t ny = yr->size();
    std::vector<double> pr(ny), pi(ny);
    if (!read_rows(*as_row_matrix(*yr), 0, 1, pr.data()) || !read_rows(*as_row_matrix(*yi), 0, 1, pi.data()))
        throw std::logic_error("real_complex_product: a float64 product the row reader does not read");
    std::unique_ptr<VectorBase> out;
    if (rd == DataType::COMPLEX_FLOAT64) {
        auto o = std::make_unique<DenseVector<std::complex<double>>>(ny, std::string());
        for (uint64_t k = 0; k < ny; ++k) o->data()[k] = std::complex<double>(pr[k], pi[k]);
        out = std::move(o);
    } else {  // complex64: float32 parts (the rules gave a float32 product), exact in float
        auto o = std::make_unique<DenseVector<std::complex<float>>>(ny, std::string());
        for (uint64_t k = 0; k < ny; ++k) o->data()[k] = std::complex<float>(static_cast<float>(pr[k]), static_cast<float>(pi[k]));
        out = std::move(o);
    }
    out->set_transposed(left && v.is_transposed());
    debug_trace::set_last("matvec.real_times_complex");
    return out;
}
}  // namespace

namespace {
// A scaled rectangular identity times a vector: the plain identity times the scaled vector (as
// dispatch_matmul; VERIFY 237). Null: not this case.
std::unique_ptr<VectorBase> rect_identity_product(const MatrixBase& m, const VectorBase& v, bool left);

// float32 with float64 (or complex64 with a 64-bit operand) in a matrix-vector product: the
// double operand rounded first (single_operand; VERIFY 239, 240). Null: nothing to round.
std::unique_ptr<VectorBase> single_precision_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType dm = m.get_data_type(), dv = v.get_data_type();
    auto single = [](DataType d) { return d == DataType::FLOAT32 || d == DataType::COMPLEX_FLOAT32; };
    auto dbl = [](DataType d) { return d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT64; };
    if (!((single(dm) && dbl(dv)) || (dbl(dm) && single(dv)))) return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dm, dv).result_dtype;
    const auto wm = single_operand(m, r);
    auto wrow = single_operand(*as_row_matrix(v), r);
    if (!wm && !wrow) return nullptr;
    const auto wv = wrow ? as_vector(std::move(wrow), v.is_transposed()) : nullptr;
    const MatrixBase& mm = wm ? *wm : m;
    const VectorBase& vv = wv ? *wv : v;
    return left ? vector_matrix_multiply(vv, mm) : matrix_vector_multiply(mm, vv);
}
}  // namespace

namespace {
// The bound of a matrix-vector product's own storage (core/TempBudget.hpp): twice its operands'
// storage and its result plus 64 MB, or half the memory free now, whichever is larger. A copy
// of the matrix (a window written out, an int8 matrix widened for a float vector) runs while it
// fits in memory; a temporary that would spill to disk (the bits of C written out as int64:
// 320 GB at n = 200,000) is refused. It decides whether a call runs, never what it computes.
uint64_t matvec_temp_budget(const MatrixBase& m, const VectorBase& v) {
    uint64_t ms = m.rows() * m.cols() * 16;  // (no storage of its own read here: the widest element)
    if (const auto mp = m.shared_mapper(); mp && !mp->is_pending()) ms = mp->get_data_size();
    const uint64_t vs = (v.size() + m.rows() + m.cols()) * 16;
    const uint64_t own = 2 * (ms + vs) + (uint64_t{64} << 20);
    const double ram = static_cast<double>(core::MemoryGovernor::instance().get_available_system_ram());
    return std::max<uint64_t>(own, static_cast<uint64_t>(ram * core::temp_budget_ram_fraction()));
}

// A scaled bit matrix (k C, k an exact integer) times an integer or bool vector: k (C x), C x
// over the bits (exact), then the factor (checked). Where k C x's bound passed 2^53 it went to
// the general integer product, which wrote k C out as a dense integer matrix: (2 C) @ x with
// int64 values near 2^40 took 818 MB at n = 5,000 for a 40 KB result, and at n = 200,000 it
// filled the machine's memory and disk (round 21, VERIFY 293).
template <typename T>
std::optional<int64_t> scaled_bit_unit(const MatrixBase& m) {
    const auto* b = dynamic_cast<const BitScaledMatrix<T>*>(&m);
    if (!b || b->is_materialized() || b->zero() != T(0) || b->diag()) return std::nullopt;
    const std::complex<double> f = m.get_scalar();
    if (!scalar::is_exact_int_factor(f)) return std::nullopt;
    const double k = static_cast<double>(b->one()) * f.real();
    if (std::abs(k) > 9.0e15) return std::nullopt;
    return static_cast<int64_t>(k);
}
std::unique_ptr<VectorBase> scaled_bit_int_matvec(const MatrixBase& m, const VectorBase& v) {
    const DataType dv = v.get_data_type();
    if (!(is_int_dtype(dv) || dv == DataType::BIT) || m.is_conjugated() || m.is_subview()) return nullptr;
    std::optional<int64_t> k = scaled_bit_unit<int8_t>(m);
    if (!k) k = scaled_bit_unit<int16_t>(m);
    if (!k) k = scaled_bit_unit<int32_t>(m);
    if (!k) return nullptr;
    const auto& bits = m.get_data_type() == DataType::INT8 ? dynamic_cast<const BitScaledMatrix<int8_t>&>(m).bits()
                     : m.get_data_type() == DataType::INT16 ? dynamic_cast<const BitScaledMatrix<int16_t>&>(m).bits()
                                                            : dynamic_cast<const BitScaledMatrix<int32_t>&>(m).bits();
    const auto bt = m.is_transposed() ? bits.transpose() : nullptr;
    const auto y = matrix_vector_multiply(bt ? *bt : static_cast<const MatrixBase&>(bits), v);
    if (!is_int_dtype(y->get_data_type())) return nullptr;
    auto out = as_vector(scalar_op(*as_row_matrix(*y), ScalarOpKind::Mul, ScalarArg::from_int64(*k)), false);
    // The dtype of the product of k C's dtype with the vector's, as the dense route gives
    // (product_int_dtype; exact: the bound holds every value): it was C x's dtype times k, so
    // (2 C) @ uint8 v was uint8 (NumPy and the dense copy int16) and @ bool v int32 (int8).
    // A signed matrix with a uint64 vector: the uint64 rule (int64 when it holds both operands and
    // the bound, else uint64 when the bound is non-negative; v @ (2 C) was uint64, the dense copy
    // int64).
    const DataType dm = m.get_data_type();
    const auto ra = int_range(m), rb = int_range(v);
    if (ra && rb) {
        DataType t = DataType::UNKNOWN;
        if (uint64_with_signed(dm, dv)) {
            const IntRange bound = range_scale(range_mul(*ra, *rb), m.cols());
            auto fits_in = [](const IntRange& x, DataType d) { return bounded_int_dtype(x, d).has_value(); };
            const bool in64 = fits_in(bound, DataType::INT64) && fits_in(*ra, DataType::INT64) && fits_in(*rb, DataType::INT64);
            t = in64 ? DataType::INT64 : bound.lo >= 0 ? DataType::UINT64 : DataType::UNKNOWN;
        } else {
            const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dm, dv).result_dtype;
            if (is_int_dtype(r)) t = product_int_dtype(*ra, *rb, m.cols(), r);
        }
        const auto ro = int_range(*as_row_matrix(*out));
        if (is_int_dtype(t) && t != out->get_data_type() && ro && bounded_int_dtype(*ro, t))
            out = as_vector(convert(*as_row_matrix(*out), t), false);
    }
    debug_trace::set_last("cpu.matvec.bit_scaled_int");
    return out;
}
}  // namespace

// A view's factor carried through a matrix-vector product is applied after the stored values'
// sums, which can leave the result dtype's range on their own ((0.25 D) @ v of 3e38 in float32:
// D v is inf, the values' product 2.25e38; round 24, VERIFY 319). The product's result tells (a
// scan of n values, not of the matrix): an inf or nan, or a sum below the normal range before
// the factor, and the product is taken again on the view's values (its class kept).
static thread_local bool g_carried_check = false;
static bool carried_factor(const MatrixBase& m) {
    const std::complex<double> f = m.get_scalar();
    const DataType md = m.get_data_type();
    return !g_carried_check && f != std::complex<double>(1.0, 0.0) && f != std::complex<double>(-1.0, 0.0) &&
           std::isfinite(f.real()) && std::isfinite(f.imag()) && !m.is_subview() &&
           m.get_structure() != Structure::IDENTITY && (is_real_float_dtype(md) || is_complex_dtype(md));
}
static bool carried_result_suspect(const VectorBase& y, std::complex<double> f) {
    const DataType rd = y.get_data_type();
    double low = std::numeric_limits<double>::min();
    if (rd == DataType::FLOAT32 || rd == DataType::COMPLEX_FLOAT32) low = std::numeric_limits<float>::min();
    else if (rd == DataType::FLOAT16 || rd == DataType::COMPLEX_FLOAT16) low = 6.103515625e-05;
    const double tiny = low * std::max(std::abs(f.real()) + std::abs(f.imag()), 1.0);
    auto bad = [tiny](double x) { return !std::isfinite(x) || (x != 0.0 && std::abs(x) < tiny); };
    // (The storage itself: an accessor call per element is the generic path.)
    if (y.get_scalar() != std::complex<double>(1.0, 0.0)) {  // (a view result: its values)
        for (uint64_t i = 0; i < y.size(); ++i) {
            const std::complex<double> z = y.get_element_as_complex(i);
            if (bad(z.real()) || bad(z.imag())) return true;
        }
        return false;
    }
    return visit_dtype(y.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr bool cplx = std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>> ||
                              std::is_same_v<T, complex_half>;
        constexpr bool real = std::is_same_v<T, double> || std::is_same_v<T, float> || std::is_same_v<T, float16_t>;
        if constexpr (cplx || real) {
            const auto* typed = dynamic_cast<const DenseVector<T>*>(&y);
            if (!typed) return false;
            const T* p = typed->data();
            for (uint64_t i = 0; i < y.size(); ++i) {
                if constexpr (cplx) {
                    if (bad(static_cast<double>(p[i].real())) || bad(static_cast<double>(p[i].imag()))) return true;
                } else {
                    if (bad(static_cast<double>(p[i]))) return true;
                }
            }
        }
        return false;  // (integer results: no factor rounding)
    });
}
static bool carried_vector_factor(const VectorBase& v) {
    const std::complex<double> f = v.get_scalar();
    const DataType vd = v.get_data_type();
    return !g_carried_check && f != std::complex<double>(1.0, 0.0) && f != std::complex<double>(-1.0, 0.0) &&
           std::isfinite(f.real()) && std::isfinite(f.imag()) && (is_real_float_dtype(vd) || is_complex_dtype(vd));
}
// `product(m, v)` with the check above; a suspect result: again on the values of whichever
// operand carries a factor (the vector's too: int32 [[2]] @ (0.5 * [1e308]) gave inf; round 25).
template <typename Product>
static std::unique_ptr<VectorBase> with_carried_check(const MatrixBase& m, const VectorBase& v, Product&& product) {
    const bool on_m = carried_factor(m), on_v = carried_vector_factor(v);
    g_carried_check = true;
    std::unique_ptr<VectorBase> y;
    try {
        y = product(m, v);
    } catch (...) {
        g_carried_check = false;
        throw;
    }
    g_carried_check = false;
    const std::complex<double> f = (on_m ? m.get_scalar() : std::complex<double>(1.0, 0.0)) *
                                   (on_v ? v.get_scalar() : std::complex<double>(1.0, 0.0));
    if (!carried_result_suspect(*y, f)) return y;
    std::unique_ptr<MatrixBase> wm;
    std::unique_ptr<VectorBase> wv;
    if (on_m) {
        wm = convert(m, m.get_data_type(), Keep::Structure);
        if (wm->get_scalar() != std::complex<double>(1.0, 0.0)) wm.reset();
    }
    if (on_v) wv = as_vector(convert(*as_row_matrix(v), v.get_data_type()), v.is_transposed());
    if (!wm && !wv) return y;
    return product(wm ? *wm : m, wv ? *wv : v);
}

std::unique_ptr<VectorBase> matrix_vector_multiply(const MatrixBase& m, const VectorBase& v) {
    if (m.cols() != v.size()) throw std::invalid_argument("Matrix columns must match vector size");
    const core::TempBudget budget(matvec_temp_budget(m, v), "matrix @ vector");
    if (auto r = rect_identity_product(m, v, false)) return r;
    if (uint64_with_signed(m.get_data_type(), v.get_data_type())) {  // (dot's comment)
        auto col = as_row_matrix(v);
        col->set_transposed(true);  // n x 1
        return as_vector(dispatch_matmul(m, *col), /*transposed=*/false);
    }
    if (auto r = bit_split_product(m, v, false)) return r;
    if (auto r = real_complex_product(m, v, false)) return r;
    if (auto r = single_precision_product(m, v, false)) return r;
    if (auto r = nonfinite_product(m, v, false)) return r;
    // A pending product: (A @ B) x = A (B x), two matrix-vector products and no
    // matrix product (recursively: a chain is k of them). Float / complex results (tier A).
    // A view of one (s * P, P.T): s (L R) x with (L, R) = (A, B) or (B^T, A^T), the factor on x.
    if (const auto p = pending_product_view(m)) {
        auto mv = [](DataType x, DataType y) {
            return promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, x, y).result_dtype;
        };
        const DataType r = (lazy_float(m.get_data_type()) || lazy_float(v.get_data_type()))
                               ? mv(m.get_data_type(), v.get_data_type()) : DataType::UNKNOWN;
        if (lazy_float(r) && mv(p->left->get_data_type(), mv(p->right->get_data_type(), v.get_data_type())) == r) {
            std::unique_ptr<VectorBase> sv;
            if (p->factor != std::complex<double>(1.0, 0.0)) sv = scaled_vector_view(v, p->factor);
            if (sv || p->factor == std::complex<double>(1.0, 0.0)) {
                auto x = matrix_vector_multiply(*p->right, sv ? *sv : v);
                auto out = matrix_vector_multiply(*p->left, *x);
                debug_trace::set_last("lazy.matvec");
                return out;
            }
        }
    }
    // A structured view whose factor takes its values out of range (T * inf: nan at its stored
    // zeros, 0 at the structural ones; row sums were inf where the values give nan): its values
    // first, class kept (VERIFY 195; dense views: dense_gemv_rule).
    // An inf / nan factor too, whatever the dtype (the kept magnitudes answer for float64 only:
    // float32 (inf * T) @ v applied inf after the sum, -inf where the values give nan; VERIFY 231).
    if (m.get_structure() != Structure::DENSE && !m.is_subview() && (view_leaves_range(m) || factor_not_finite(m))) {
        auto w = convert(m, m.get_data_type(), Keep::Structure);
        if (!factor_not_finite(*w)) return matrix_vector_multiply(*w, v);
    }
    if (carried_factor(m) || carried_vector_factor(v))
        return with_carried_check(m, v, [](const MatrixBase& x, const VectorBase& y) { return matrix_vector_multiply(x, y); });
    if (auto out = dense_gemv_rule(m, v)) return out;
    if (auto out = complex_closure_matvec(m, v)) return out;
    if (auto out = closure_int_matvec(m, v)) return out;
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
        // float32 / complex64 results: the packed kernel in that type, for the storage it reads (a
        // triangle, the symmetric family, a diagonal of the result dtype; not a window, not a
        // transposed Hermitian kind). They were written out to an n x n dense matrix first (a
        // float32 symmetric matvec 0.67 ms at n = 1024, NumPy 0.013).
        auto packed32 = [&](auto tag) {
            using W = decltype(tag);
            if (m.is_subview() || m.get_data_type() != rd) return false;
            if (dynamic_cast<const TriangularMatrix<W>*>(&m) || dynamic_cast<const DiagonalMatrix<W>*>(&m)) return true;
            if (dynamic_cast<const SymmetricMatrix<W>*>(&m) == nullptr) return false;
            return !((st == Structure::HERMITIAN || st == Structure::SKEW_HERMITIAN) && m.is_transposed());
        };
        const bool single = (rd == DataType::FLOAT32 && packed32(float{})) ||
                           (rd == DataType::COMPLEX_FLOAT32 && packed32(std::complex<float>{}));
        if (st != Structure::DENSE && st != Structure::IDENTITY && m.rows() > 0 &&
            (rd == DataType::FLOAT64 || rd == DataType::COMPLEX_FLOAT64 || single) &&
            dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) {
            std::unique_ptr<VectorBase> out;
            if (rd == DataType::FLOAT64) out = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            else if (rd == DataType::FLOAT32) out = std::make_unique<DenseVector<float>>(m.rows(), std::string());
            else if (rd == DataType::COMPLEX_FLOAT32) out = std::make_unique<DenseVector<std::complex<float>>>(m.rows(), std::string());
            else out = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *out);
            return out;
        }
        // Causal bits or a structured integer matrix (C + I) times a complex64 vector (not dense
        // classes: the device takes no dense bool or integer matrix here): the blocked row reader
        // in complex128 (integer values are exact there), the n results rounded once to complex64
        // (as the half-precision results below). The general product wrote the matrix out as a
        // dense complex64 matrix, 8 bytes an element (320 GB at n = 200,000; VERIFY 299).
        if (rd == DataType::COMPLEX_FLOAT32 && m.rows() > 0 && st != Structure::IDENTITY && rows_readable(m) &&
            (m.get_data_type() == DataType::BIT || is_int_dtype(m.get_data_type())) && st != Structure::DENSE &&
            m.get_scalar().imag() == 0.0 && std::isfinite(m.get_scalar().real()) && !view_leaves_range(m) &&
            dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) {
            auto wide = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *wide);
            auto out = as_vector(convert(*as_row_matrix(*wide), rd), false);
            debug_trace::set_last("cpu.matvec.bit_complex64");
            return out;
        }
        // Half-precision results (float16 / complex32), any structure: the same blocked row
        // reader in float64 / complex128, then the n results rounded once to the half type. The
        // general product wrote the matrix out widened first (n x n float32 / complex64):
        // complex32 at n = 1024 3.5-6 ms, 0.01-0.02x NumPy's complex64.
        if ((rd == DataType::FLOAT16 || rd == DataType::COMPLEX_FLOAT16) && m.rows() > 0 && rows_readable(m) &&
            st != Structure::IDENTITY &&  // (the product's identity rule: a scaling, O(n))
            dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) {
            // A scaled half view's values are rounded products (2 * 40000 is inf in float16): read
            // in float64 they were finite, and (2 M) x missed the inf / nan NumPy gives (VERIFY 172).
            // (A diagonal rounded in its own class: written out, 2 * D of float16 at n = 10^4
            // took 0.6 s and at 10^5 asked for 20 GB.)
            if (view_rounds_values(m))
                return matrix_vector_multiply(m.get_structure() == Structure::DIAGONAL && !m.is_subview()
                                                  ? *convert(m, m.get_data_type(), Keep::Structure)
                                                  : *write_out(m),
                                              v);
            if (const auto rv = as_row_matrix(v); view_rounds_values(*rv) || factor_not_finite(*rv))
                return matrix_vector_multiply(m, *as_vector(write_out(*rv), false));
            // A non-finite factor is no factor of the sum ((M * inf) x was inf * (M x): -inf
            // where NumPy has inf * 0 = nan; VERIFY 243): the view's values, its class kept (a
            // structural zero stays 0), as the float64 product does.
            if (factor_not_finite(m)) {
                auto w = convert(m, m.get_data_type(), Keep::Structure);
                return matrix_vector_multiply(factor_not_finite(*w) ? *write_out(m) : *w, v);
            }
            std::unique_ptr<VectorBase> wide;
            if (rd == DataType::FLOAT16) wide = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            else wide = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            ComputeContext::instance().get_device()->matrix_vector_multiply(m, v, *wide);
            auto out = as_vector(convert(*as_row_matrix(*wide), rd), false);
            debug_trace::set_last("cpu.matvec.rows_half");
            return out;
        }
    }
    if (auto out = scaled_bit_int_matvec(m, v)) return out;
    if (auto out = int_matvec_rule(m, v)) return out;
    auto col = as_row_matrix(v);
    col->set_transposed(true);  // n x 1
    return as_vector(dispatch_matmul(m, *col), /*transposed=*/false);
}

// The block product of the iterative eigensolver (CpuIterative.cpp): Y = M X for w float64
// vectors (X and Y n x w, row-major), column c of Y bit for bit matrix_vector_multiply(M, X[:, c])
// read as float64. Rule: a lazy closure k (C +- C^T) whose single products take the closure's
// bit kernel (the conditions of that path in matrix_vector_multiply: real k below 2^30 and a
// float64 product, no window, no view rule above it applying) is multiplied in one pass over its
// bits for all w vectors (CpuSolver::closure_block_multiply: w of 4, 8 or 16, from 32,768
// columns); every other matrix, and the closure outside that contract, column by column.
static bool closure_block_rule(const MatrixBase& m) {
    const auto* cl = dynamic_cast<const BitClosureMatrix*>(&m);
    return cl && !cl->is_materialized() && !m.is_subview() &&
           promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(), DataType::FLOAT64).result_dtype ==
               DataType::FLOAT64 &&
           !view_leaves_range(m) && !factor_not_finite(m) && ComputeContext::instance().get_device()->closure_block_ok(m);
}

static std::atomic<uint64_t> g_block_width{0};  // set_block_width: 0 automatic, else 1, 4, 8 or 16

uint64_t set_block_width(uint64_t w) {
    if (w != 0 && w != 1 && w != 4 && w != 8 && w != 16) throw std::invalid_argument("block width: 0 (automatic), 1, 4, 8 or 16");
    return g_block_width.exchange(w);
}

static std::atomic<double> g_eigen_check_offset{0.0};  // set_eigen_check_offset

double set_eigen_check_offset(double offset) { return g_eigen_check_offset.exchange(offset); }

double eigen_check_offset() { return g_eigen_check_offset.load(std::memory_order_relaxed); }

uint64_t matrix_block_width(const MatrixBase& m) {
    if (!closure_block_rule(m)) return 1;
    const uint64_t w = g_block_width.load();
    // 4 by default: out of core a 4-wide pass costs a single pass (the disk is the limit) and an
    // 8-wide one 1.4-1.5, so 17-18 passes of width 4 beat 13-14 of width 8 (n = 10^6, 10 cores:
    // BLOCK_EIGENSOLVER.md section 6); in RAM too. One width everywhere: the values (to rounding)
    // depend on it, and must not on the machine.
    return w ? w : 4;
}

void matrix_block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y) {
    const uint64_t n = m.rows();
    if (m.rows() != m.cols()) throw std::invalid_argument("matrix_block_multiply: matrix must be square");
    if (w > 1 && closure_block_rule(m) && ComputeContext::instance().get_device()->closure_block_multiply(m, x, w, y)) return;
    DenseVector<double> xv(n, std::string());
    std::vector<double> col(n);
    for (uint64_t c = 0; c < w; ++c) {
        for (uint64_t i = 0; i < n; ++i) xv.data()[i] = x[i * w + c];
        const auto out = matrix_vector_multiply(m, xv);
        if (!read_rows(*as_row_matrix(*out), 0, 1, col.data()))
            for (uint64_t i = 0; i < n; ++i) col[i] = out->get_element_as_double(i);
        for (uint64_t i = 0; i < n; ++i) y[i * w + c] = col[i];
    }
}

std::unique_ptr<VectorBase> vector_matrix_multiply(const VectorBase& v, const MatrixBase& m) {
    if (v.size() != m.rows()) throw std::invalid_argument("Vector size must match matrix rows");
    const core::TempBudget budget(matvec_temp_budget(m, v), "vector @ matrix");
    // x @ (k C) = ((k C)^T x)^T: the scaled bit matrix's own rule on its transpose (it went to
    // the general integer product, which wrote k C out dense; round 21).
    if (dynamic_cast<const BitScaledMatrix<int8_t>*>(&m) || dynamic_cast<const BitScaledMatrix<int16_t>*>(&m) ||
        dynamic_cast<const BitScaledMatrix<int32_t>*>(&m)) {
        if (auto r = scaled_bit_int_matvec(*m.transpose(), v)) {
            r->set_transposed(v.is_transposed());
            return r;
        }
    }
    if (auto r = rect_identity_product(m, v, true)) return r;
    if (uint64_with_signed(v.get_data_type(), m.get_data_type()))  // (dot's comment)
        return as_vector(dispatch_matmul(*as_row_matrix(v), m), v.is_transposed());
    if (auto r = bit_split_product(m, v, true)) return r;
    if (auto r = real_complex_product(m, v, true)) return r;
    if (auto r = single_precision_product(m, v, true)) return r;
    if (auto r = nonfinite_product(m, v, true)) return r;
    // A pending product: v (A @ B) = (v A) B (as matrix_vector_multiply).
    if (const auto p = pending_product_view(m)) {
        auto mv = [](DataType x, DataType y) {
            return promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, x, y).result_dtype;
        };
        const DataType r = (lazy_float(m.get_data_type()) || lazy_float(v.get_data_type()))
                               ? mv(m.get_data_type(), v.get_data_type()) : DataType::UNKNOWN;
        if (lazy_float(r) && mv(p->right->get_data_type(), mv(p->left->get_data_type(), v.get_data_type())) == r) {
            std::unique_ptr<VectorBase> sv;
            if (p->factor != std::complex<double>(1.0, 0.0)) sv = scaled_vector_view(v, p->factor);
            if (sv || p->factor == std::complex<double>(1.0, 0.0)) {
                auto x = vector_matrix_multiply(sv ? *sv : v, *p->left);
                auto out = vector_matrix_multiply(*x, *p->right);
                out->set_transposed(v.is_transposed());
                debug_trace::set_last("lazy.vecmat");
                return out;
            }
        }
    }
    // A structured view whose factor takes its values out of range: its values first (as
    // matrix_vector_multiply; column sums of T * inf, VERIFY 195).
    if (m.get_structure() != Structure::DENSE && !m.is_subview() && (view_leaves_range(m) || factor_not_finite(m))) {
        auto w = convert(m, m.get_data_type(), Keep::Structure);
        if (!factor_not_finite(*w)) return vector_matrix_multiply(v, *w);
    }
    if (carried_factor(m) || carried_vector_factor(v))
        return with_carried_check(m, v, [](const MatrixBase& x, const VectorBase& y) { return vector_matrix_multiply(y, x); });
    // Dense float / complex: v @ M = M^T v, one ?gemv on the transposed view (O(1)).
    if (m.get_structure() == Structure::DENSE && !m.is_subview() && lazy_float(m.get_data_type()) &&
        v.get_data_type() == m.get_data_type()) {
        if (auto out = dense_gemv_rule(*m.transpose(), v)) {
            out->set_transposed(v.is_transposed());
            return out;
        }
    }
    // A closure C +- C^T is its own transpose up to sign (M^T = M, or -M for C - C^T, whatever
    // its view flags): v @ M = +-(M v), the closure's bit kernel. It was written out as an
    // n x n float64 matrix.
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
        // (float32 / complex64 results too: the packed single-precision kernel; v @ S of a float32
        // symmetric S took 1.1 ms at n = 1024 through the general product, NumPy 0.02.)
        // (Half-precision results too, dense included: matrix_vector_multiply's half rule.)
        const bool half = rd == DataType::FLOAT16 || rd == DataType::COMPLEX_FLOAT16;
        if (((st != Structure::DENSE && st != Structure::IDENTITY) || (half && st == Structure::DENSE)) &&
            m.rows() > 0 &&
            (rd == DataType::FLOAT64 || rd == DataType::COMPLEX_FLOAT64 || rd == DataType::FLOAT32 ||
             rd == DataType::COMPLEX_FLOAT32 || half) &&
            dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) {
            auto out = matrix_vector_multiply(*m.transpose(), v);
            out->set_transposed(v.is_transposed());
            return out;
        }
    }
    if (auto out = int_matvec_rule(*m.transpose(), v)) {  // v @ M = (M^T v)^T
        out->set_transposed(v.is_transposed());
        return out;
    }
    auto row = as_row_matrix(v);  // 1 x n
    // NumPy's shapes: (k,) @ (k, n) is 1-D (n,); a transposed (1, k) vector gives the (1, n) row.
    // It was always the row, while ndarray @ M and pc.dot gave (n,).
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
    // (A conjugated complex operand too: the dense kernel passes BLAS's conj op.)
    const bool conj_ok = (c == DataType::COMPLEX_FLOAT64 || c == DataType::COMPLEX_FLOAT32) && m.is_conjugated();
    return m.get_structure() == Structure::DENSE && m.get_data_type() == c && !m.is_subview() && (mm_factor_ok(m) || conj_ok);
}

// An operand as DenseMatrix<c> for the dense kernel: nullptr when it is one already. A packed
// operand (a triangle, the symmetric family) of dtype c with a finite factor (real for a real
// dtype) or conjugated is written out from its stored values (the one-pass rule, convert's
// packed copy) and keeps the factor and the conjugation as the dense view's, folded by the
// kernel as a dense operand's are; applying them element by element took the generic route
// (float32 (2.5 S) @ (2.5 S) at n = 384 1.1 ms, NumPy 0.32; complex64 conj(T) @ conj(T) 2.1 ms,
// NumPy 1.0).
static std::unique_ptr<MatrixBase> mm_dense_operand(const MatrixBase& x, DataType c) {
    if (mm_dense_ready(x, c)) return nullptr;
    const Structure st = x.get_structure();
    const std::complex<double> f = x.get_scalar();
    const bool cx = is_complex_dtype(c);
    const bool conj = cx && x.is_conjugated();
    if ((st == Structure::TRIANGULAR || is_symmetric_family(st)) && x.get_data_type() == c &&
        (cx || is_real_float_dtype(c)) && !x.is_subview() && std::isfinite(f.real()) && std::isfinite(f.imag()) &&
        (cx || f.imag() == 0.0) && (f != std::complex<double>(1.0, 0.0) || conj)) {
        auto cl = x.clone();
        std::unique_ptr<MatrixBase> raw(static_cast<MatrixBase*>(cl.release()));
        raw->set_scalar(1.0);
        raw->set_conjugated(false);
        auto d = convert(*raw, c);
        if (d->get_structure() == Structure::DENSE && d->get_scalar() == std::complex<double>(1.0, 0.0) &&
            !d->is_conjugated()) {
            d->set_scalar(f);
            d->set_conjugated(conj);
            if (mm_dense_ready(*d, c)) return d;
        }
    }
    return convert(x, c);
}

// The dense kernel's result, m x n of dtype c. A BLAS product (float and complex, m, n > 1,
// k > 0: ?gemm with beta = 0) writes every element: RAM storage is not zeroed first (42 us of a
// 400 us float32 product at n = 384; NumPy's result is not zeroed either).
static std::unique_ptr<MatrixBase> mm_dense_result(uint64_t m, uint64_t n, uint64_t k, DataType c, const std::string& saveas) {
    const bool blas = (is_real_float_dtype(c) && c != DataType::FLOAT16) ||
                      c == DataType::COMPLEX_FLOAT32 || c == DataType::COMPLEX_FLOAT64;
    std::optional<UninitializedStorage> u;
    if (blas && m > 1 && n > 1 && k > 0) u.emplace();
    return ObjectFactory::create_matrix(m, n, c, Structure::DENSE, saveas);
}

// Triangular kernel contract: upper TriangularMatrix<r>, no window, factor as above (a
// conjugated complex triangle too: the kernel passes BLAS's conj op, as the dense kernel does).
bool mm_triangular_ready(const MatrixBase& m, DataType r) {
    // A cast view k * C is triangular but not the kernels' TriangularMatrix<r>: converted first.
    const bool conj_ok = (r == DataType::COMPLEX_FLOAT64 || r == DataType::COMPLEX_FLOAT32) && m.is_conjugated();
    return m.get_structure() == Structure::TRIANGULAR && m.get_data_type() == r && !m.is_subview() &&
           !m.is_transposed() && (mm_factor_ok(m) || conj_ok) && dynamic_cast<const BitView*>(&m) == nullptr;
}

bool mm_has_triangular_kernel(DataType r) {
    return r == DataType::FLOAT64 || r == DataType::FLOAT32 || r == DataType::COMPLEX_FLOAT64 ||
           r == DataType::COMPLEX_FLOAT32 || mm_int(r);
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

// The triangular kernels' result: TriangularMatrix<r> from the catalogue (a
// per-dtype switch repeated it).
std::unique_ptr<MatrixBase> mm_make_triangular(DataType r, uint64_t n, const std::string& saveas, bool diag) {
    return ObjectFactory::create_matrix(n, n, r, Structure::TRIANGULAR, saveas, MatrixOptions{diag});
}

// R2's operands: bit-packed, plain or transposed, dense or triangular, a factor the kernels take.
bool mm_bit_ready(const MatrixBase& x) {
    return x.get_data_type() == DataType::BIT && !x.is_subview() && mm_factor_ok(x) &&
           (x.get_structure() == Structure::DENSE || x.get_structure() == Structure::TRIANGULAR);
}

bool mm_has_diagonal(const MatrixBase& m);

// The causal path count C @ C': strict upper bit triangles (the path-count kernel).
bool mm_path_count_pair(const MatrixBase& a, const MatrixBase& b) {
    return mm_bit_ready(a) && mm_bit_ready(b) && a.get_structure() == Structure::TRIANGULAR &&
           b.get_structure() == Structure::TRIANGULAR && !a.is_transposed() && !b.is_transposed() &&
           !mm_has_diagonal(a) && !mm_has_diagonal(b);
}

// Value bounds: a path count of strict n x n triangles is at most n - 2 (the
// elements strictly between i and j), so C @ C is int8 / int16 / int32 by n: half the memory of
// int32 up to n = 32,769 (VALUE_BOUNDS.md's example).
DataType path_count_dtype(uint64_t n) {
    const int128 hi = n >= 2 ? static_cast<int128>(n) - 2 : 0;
    return bounded_int_dtype(IntRange{0, hi}, DataType::INT8).value_or(DataType::INT32);
}

bool mm_has_diagonal(const MatrixBase& m) {
    auto* t = dynamic_cast<const TriangularMatrixBase*>(&m);
    return t != nullptr && t->has_diagonal();
}
}  // namespace

// Matrix product. One normaliser in front of a few kernels with declared contracts
// (CpuSolver::matmul). The result dtype is the resolver's. Rules:
//   R1 identity:   I @ X and X @ I are scalar operations on X.
//   R2 bit-packed: bit @ bit counts paths (int32; strictly upper x strictly upper stays
//                  triangular); bit @ dense float64/float32/int32/int16 keeps the bit operand packed.
//   R3 triangular: upper @ upper stays upper triangular (every real dtype and complex64 /
//                  complex128).
//   R4 diagonal:   diag @ diag stays diagonal (O(n)); diag @ triangular stays triangular (R4b);
//                  diag (or a rectangular identity) @ anything else scales rows / columns (R4c).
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

// Value bounds: an integer product's entries lie in k x the operands' corner
// products (k the inner dimension). When NumPy's dtype cannot hold that range, the integer
// operands are widened to the bounds-chosen dtype (bool operands stay packed bits: their
// kernels take any integer result), and past 64 bits to int64 / uint64, where the kernels'
// exact accumulation raises OverflowError on an actual overflow (it raised for any result
// outside NumPy's dtype: int8 @ int8 with entries past 127). bool @ bool keeps its int32
// count (F1.4b).
std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b, std::string saveas);

// An integer matrix product computed exactly: each element's sum in 128 bits, every product and
// partial sum checked, stored in `target` (OverflowError past it). b is read whole as int64 (its
// own size), a a block of rows at a time. O(n k m) 128-bit steps: for the corners the fast
// kernels cannot take (a uint64 result from negative operands), not for speed.
static std::unique_ptr<MatrixBase> int_matmul_exact(const MatrixBase& a, const MatrixBase& b, DataType target,
                                                    const std::string& saveas) {
    if (!rows_readable(a) || !rows_readable(b)) return nullptr;
    const uint64_t n = a.rows(), k = a.cols(), m = b.cols();
    std::vector<int64_t> bv(k * m);
    if (k * m != 0 && !read_rows(b, 0, k, bv.data())) return nullptr;
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    auto out = ObjectFactory::create_matrix(n, m, target, Structure::DENSE, saveas);
    std::atomic<bool> overflow{false}, unreadable{false};
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 15) / std::max<uint64_t>(k, 1));
    const uint64_t blocks = (n + block - 1) / block;
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            T* o = static_cast<DenseMatrix<T>&>(*out).data();
            ParallelFor(0, blocks, [&](size_t blk) {
                const uint64_t i0 = blk * block, i1 = std::min(n, i0 + block);
                std::vector<int64_t> av((i1 - i0) * k);
                if (k != 0 && !read_rows(a, i0, i1, av.data())) {
                    unreadable = true;
                    return;
                }
                std::vector<int128> acc(m);
                for (uint64_t i = i0; i < i1 && !overflow.load(std::memory_order_relaxed); ++i) {
                    std::fill(acc.begin(), acc.end(), int128{0});
                    for (uint64_t t = 0; t < k; ++t) {
                        const int64_t raw = av[(i - i0) * k + t];
                        if (raw == 0) continue;
                        const int128 x = ua ? int128{static_cast<uint64_t>(raw)} : int128{raw};
                        const int64_t* brow = bv.data() + t * m;
                        for (uint64_t j = 0; j < m; ++j) {
                            const int128 y = ub ? int128{static_cast<uint64_t>(brow[j])} : int128{brow[j]};
                            int128 p;
                            if (mul_overflow(x, y, &p) || add_overflow(acc[j], p, &acc[j])) {
                                overflow = true;
                                return;
                            }
                        }
                    }
                    for (uint64_t j = 0; j < m; ++j) {
                        if (bounded_int_dtype(IntRange{acc[j], acc[j]}, target) != target) {
                            overflow = true;
                            return;
                        }
                        o[i * m + j] = static_cast<T>(acc[j]);
                    }
                }
            });
        }
    });
    if (unreadable) return nullptr;
    if (overflow) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    debug_trace::set_last("cpu.matmul.int_exact");
    return out;
}

static std::unique_ptr<MatrixBase> bounded_matmul(const MatrixBase& a, const MatrixBase& b, DataType r, const std::string& saveas) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!is_int_dtype(r) || (da == DataType::BIT && db == DataType::BIT)) return nullptr;
    if (!(is_int_dtype(da) || da == DataType::BIT) || !(is_int_dtype(db) || db == DataType::BIT)) return nullptr;
    if (a.cols() == 0) return nullptr;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    DataType target = product_int_dtype(*ra, *rb, a.cols(), r);
    // uint64 (a non-negative product past int64) from a negative operand: the operands cannot be
    // widened to uint64 (a negative one would wrap), and int64 does not hold the result. Exact in
    // 128 bits per element ([[-2^33]] @ [[-2^30]] = 2^63 raised "does not fit"; VERIFY 296).
    if (target == DataType::UINT64 && (ra->lo < 0 || rb->lo < 0)) {
        if (auto out = int_matmul_exact(a, b, target, saveas)) return out;
        target = DataType::INT64;  // (not readable as rows: the kernel raises on an actual overflow)
    }
    if (target == r) return nullptr;  // NumPy's dtype holds it, or already 64-bit: the kernels' check decides
    auto keep = [](const MatrixBase& m) {
        auto c = m.clone();
        return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
    };
    const auto wa = da == DataType::BIT ? keep(a) : widen(a, target);
    const auto wb = db == DataType::BIT ? keep(b) : widen(b, target);
    return dispatch_matmul(*wa, *wb, saveas);
}

// The cap of nonnegative_int_power's intermediate powers: a stored cap means "at least the cap".
static constexpr uint64_t kPowerCap = ~uint64_t{0};

// Kernel contract: x, y and z are the row-major storage of plain dense n x n uint64 matrices,
// x and y of non-negative values each min(exact, cap), z all zero on entry. Writes
// z = min(X Y, cap) = min(exact X Y, cap): an exact entry that reaches the cap has either only
// exact terms (their sum reaches it) or a capped factor times a factor of at least 1. Rows in
// parallel, each written by one thread. `upper`: both are upper triangular (zero below the
// diagonal), so row i reads k >= i and column j >= k only.
static void capped_product(const uint64_t* x, const uint64_t* y, uint64_t* z, uint64_t n, bool upper) {
    ParallelFor(0, n, [&](size_t i) {
        uint64_t* zi = z + i * n;
        for (uint64_t k = upper ? i : 0; k < n; ++k) {
            const uint64_t xik = x[i * n + k];
            if (xik == 0) continue;
            const uint64_t* yk = y + k * n;
            for (uint64_t j = upper ? k : 0; j < n; ++j) {
                if (yk[j] == 0 || zi[j] == kPowerCap) continue;
                int128 p;
                if (mul_overflow(int128{xik}, int128{yk[j]}, &p) || p >= int128{kPowerCap - zi[j]}) zi[j] = kPowerCap;
                else zi[j] += static_cast<uint64_t>(p);
            }
        }
    });
}

// matrix_power's integer path past the value bound (DType System §5.1). Squaring through matmul
// raised OverflowError when an intermediate power passed 64 bits though the result fits: a
// 70-element chain's C^32 holds binom(68, 31) ~ 2.8e19 at its corner while C^68 is at most 68
// and C^70 is zero (the large counts are only ever multiplied by zeros). Here every intermediate
// power is capped (capped_product), so the result is exact wherever it fits the 64-bit family
// (int64; uint64 for unsigned operands; an entry of exactly 2^64 - 1 counts as past uint64) and
// OverflowError otherwise. Taken only for a non-negative integer or bool square matrix whose
// bound n^(e-1) max^e passes that family (nullptr otherwise: no product of the squaring can
// overflow then), and not for diagonal or identity classes (their powers are elementwise: no
// intermediate exceeds the result). The operand and the intermediate powers are uint64 storage
// (temporary matrices, placed like any new object: Adding Operations §7). The dtype is the
// value-bounds one of the result's exact range (no narrower than NumPy's matmul dtype); dense,
// or triangular for a plain upper triangular operand.
std::unique_ptr<MatrixBase> nonnegative_int_power(const MatrixBase& a, uint64_t e) {
    const DataType da = a.get_data_type();
    const Structure s = a.get_structure();
    const uint64_t n = a.rows();
    if (e < 2 || n == 0 || a.cols() != n || !is_integer_or_bit(da)) return nullptr;
    if (s == Structure::DIAGONAL || s == Structure::IDENTITY) return nullptr;
    const auto r = int_range(a);
    if (!r || r->lo < 0 || r->hi == 0) return nullptr;
    const bool u = is_unsigned_int_dtype(da);
    // A non-negative result passing int64 is uint64 (R1's rule, as squaring's products give).
    const uint64_t top = kPowerCap - 1;
    int128 bound = r->hi, step = 0;
    bool past = bound > int128{top} || mul_overflow(int128{n}, r->hi, &step);
    if (!past && step > 1)
        for (uint64_t k = 1; k < e && !past; ++k) past = mul_overflow(bound, step, &bound) || bound > int128{top};
    if (!past) return nullptr;

    debug_trace::set_last("matrix_power.capped");
    const bool upper = s == Structure::TRIANGULAR && !a.is_transposed() && !a.is_subview();
    auto words = [](const MatrixBase& m) { return static_cast<const DenseMatrix<uint64_t>&>(m).data(); };
    auto product = [&](const MatrixBase& x, const MatrixBase& y) {
        auto z = ObjectFactory::create_matrix(n, n, DataType::UINT64, Structure::DENSE, "");  // zeroed
        capped_product(words(x), words(y), static_cast<DenseMatrix<uint64_t>&>(*z).data(), n, upper);
        return z;
    };
    // a's logical values (>= 0, below 2^64: exact in uint64) as plain dense storage.
    std::shared_ptr<MatrixBase> base = convert(a, DataType::UINT64), result;
    for (uint64_t m = e;;) {
        if (m & 1) result = result ? std::shared_ptr<MatrixBase>(product(*result, *base)) : base;
        m >>= 1;
        if (m == 0) break;
        base = product(*base, *base);
    }
    const uint64_t* rv = words(*result);
    uint64_t lo = top, hi = 0;
    for (uint64_t k = 0; k < n * n; ++k) {
        const uint64_t x = rv[k];
        if (x > top)
            throw std::overflow_error("matrix_power: an entry of the result passes 2**64 - 1, past uint64 (PyCauset does not wrap)");
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    const DataType numpy_r = promotion::resolve(promotion::BinaryOp::Matmul, da, da).result_dtype;
    const DataType dt = bounded_int_dtype(IntRange{int128{lo}, int128{hi}}, numpy_r)
                            .value_or(u || hi > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) ? DataType::UINT64
                                                                                                    : DataType::INT64);
    auto out = convert(*result, dt);
    if (upper) return pack_as(*out, Structure::TRIANGULAR, mm_has_diagonal(a));
    return out;
}

// ---- Lazy products (LAZY.md L3, "deferred storage")
// A product the planner takes is returned at once as the eager result's class with pending
// storage: the first read of its elements computes them by matmul_now (the eager path), once.
// Matrix-vector products, sum, trace and diagonal read the recipe instead (A (B x), ...).
static std::unique_ptr<MatrixBase> matmul_now(const MatrixBase& a, const MatrixBase& b, std::string saveas);

namespace {

std::shared_ptr<const MatrixBase> keep_operand(const MatrixBase& m) {
    auto c = m.clone();  // shares the storage, copy-on-write
    return std::shared_ptr<const MatrixBase>(static_cast<MatrixBase*>(c.release()));
}

int recipe_depth(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending()) return 0;
    const auto r = mp->recipe();
    return r ? r->depth : 0;
}

// The planner: the class the eager product has, for the products L3.1 makes lazy; nothing
// otherwise (eager). A pure function of the expression (LAZY.md §3 rule 1).
struct ProductPlan {
    Structure structure;
    DataType dtype;
};

std::optional<ProductPlan> plan_lazy_product(const MatrixBase& a, const MatrixBase& b, const std::string& saveas) {
    if (!lazy_enabled().load() || !saveas.empty()) return std::nullopt;
    const uint64_t m = a.rows(), n = b.cols();
    // Small products: the bookkeeping costs more than it saves (LAZY.md §6); a matrix-vector
    // shaped product (n = 1) is consumed at once.
    if (std::min(m, n) < 16 || m * n < (uint64_t{1} << 16)) return std::nullopt;
    const DataType da = a.get_data_type(), db = b.get_data_type();
    // (Only these operand dtypes; the resolver is asked after: it raises for some integer pairs,
    // which the eager path handles first.)
    if (!(lazy_float(da) && lazy_float(db)) && !(da == DataType::BIT && db == DataType::BIT)) return std::nullopt;
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
    const Structure sa = a.get_structure(), sb = b.get_structure();
    if (lazy_float(da) && lazy_float(db) && lazy_float(r) && sa == Structure::DENSE && sb == Structure::DENSE)
        return ProductPlan{Structure::DENSE, r};  // R5 with c = r
    if (r == DataType::INT32 && mm_path_count_pair(a, b))
        return ProductPlan{Structure::TRIANGULAR, path_count_dtype(m)};  // R2, the path count
    return std::nullopt;
}

std::unique_ptr<MatrixBase> lazy_product(const MatrixBase& a, const MatrixBase& b, const std::string& saveas) {
    const auto plan = plan_lazy_product(a, b, saveas);
    if (!plan) return nullptr;
    const int depth = 1 + std::max(recipe_depth(a), recipe_depth(b));
    if (depth > 8) return nullptr;  // deep trees are computed now (LAZY.md §7)
    auto recipe = std::make_shared<ProductRecipe>();
    recipe->a = keep_operand(a);
    recipe->b = keep_operand(b);
    recipe->depth = depth;
    const uint64_t m = a.rows(), n = b.cols();
    const ProductPlan pl = *plan;
    std::weak_ptr<const ProductRecipe> weak = recipe;  // the recipe owns the operands
    auto producer = [weak, pl, m, n]() -> std::shared_ptr<MemoryMapper> {
        const auto r = weak.lock();
        if (!r) throw std::logic_error("lazy matmul: the recipe is gone before the product was computed");
        auto res = matmul_now(*r->a, *r->b, std::string());
        // The eager product of scaled operands carries their factors as a view factor; the
        // pending storage holds the logical values (written out once: the same values).
        if (res->get_scalar() != std::complex<double>(1.0, 0.0) || res->is_conjugated())
            res = convert(*res, res->get_data_type(), Keep::Structure);
        const auto* tri = dynamic_cast<const TriangularMatrixBase*>(res.get());
        if (res->get_structure() != pl.structure || res->get_data_type() != pl.dtype || res->rows() != m ||
            res->cols() != n || res->is_transposed() || res->is_subview() || res->is_conjugated() ||
            res->get_scalar() != std::complex<double>(1.0, 0.0) || (tri && tri->has_diagonal())) {
            throw std::logic_error("lazy matmul: the eager product is not the planned class (matmul rules changed?)");
        }
        return res->shared_mapper();
    };
    MatrixOptions opts;
    opts.has_diagonal = false;
    auto out = adopt_matrix(pl.structure, pl.dtype, MemoryMapper::pending(std::move(producer), recipe), m, n, opts);
    debug_trace::set_last("lazy.matmul");
    return out;
}

// Chain ordering (L3.1): a pending (A @ B) times a narrow c is A @ (B @ c) when that costs less
// than computing A @ B (multiply-adds by shape: m k n + m n p against k n p + m k p); a @ (C @ D)
// likewise (a @ C) @ D. Floats only (tier A), and only when both orders give the eager dtype.
std::unique_ptr<MatrixBase> reordered_product(const MatrixBase& a, const MatrixBase& b) {
    const auto pa = pending_product_view(a);
    std::optional<ProductView> pb;
    if (!pa) pb = pending_product_view(b);
    if (!pa && !pb) return nullptr;
    if (!lazy_float(a.get_data_type()) && !lazy_float(b.get_data_type())) return nullptr;  // a float result needs one
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
    if (!lazy_float(r)) return nullptr;
    auto mm = [](DataType x, DataType y) { return promotion::resolve(promotion::BinaryOp::Matmul, x, y).result_dtype; };
    // The factor goes on the other operand as an O(1) view, when that keeps its dtype.
    auto scaled = [](const MatrixBase& x, std::complex<double> s) -> std::unique_ptr<MatrixBase> {
        const DataType dt = x.get_data_type();
        if (!lazy_float(dt) || (s.imag() != 0.0 && !is_complex_dtype(dt)) || (x.is_conjugated() && is_complex_dtype(dt)))
            return nullptr;
        return x.scaled_clone(s);
    };
    if (pa) {
        const MatrixBase& L = *pa->left;
        const MatrixBase& R = *pa->right;
        const double m = double(L.rows()), k = double(L.cols()), n = double(R.cols()), q = double(b.cols());
        if (k * n * q + m * k * q < m * k * n + m * n * q && mm(L.get_data_type(), mm(R.get_data_type(), b.get_data_type())) == r) {
            std::unique_ptr<MatrixBase> sb;
            if (pa->factor != std::complex<double>(1.0, 0.0) && !(sb = scaled(b, pa->factor))) return nullptr;
            auto right = dispatch_matmul(R, sb ? *sb : b);
            auto out = dispatch_matmul(L, *right);
            debug_trace::set_last("lazy.matmul.reordered");
            return out;
        }
    } else {
        const MatrixBase& L = *pb->left;
        const MatrixBase& R = *pb->right;
        const double m = double(a.rows()), n = double(a.cols()), k = double(L.cols()), q = double(R.cols());
        if (m * n * k + m * k * q < n * k * q + m * n * q && mm(mm(a.get_data_type(), L.get_data_type()), R.get_data_type()) == r) {
            std::unique_ptr<MatrixBase> sa;
            if (pb->factor != std::complex<double>(1.0, 0.0) && !(sa = scaled(a, pb->factor))) return nullptr;
            auto left = dispatch_matmul(sa ? *sa : a, L);
            auto out = dispatch_matmul(*left, R);
            debug_trace::set_last("lazy.matmul.reordered");
            return out;
        }
    }
    return nullptr;
}

}  // namespace

std::shared_ptr<const ProductRecipe> pending_product(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending() || m.is_transposed() || m.is_subview() || m.is_conjugated() ||
        m.get_scalar() != std::complex<double>(1.0, 0.0)) {
        return nullptr;
    }
    return std::dynamic_pointer_cast<const ProductRecipe>(mp->recipe());
}

std::optional<ProductView> pending_product_view(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending() || m.is_subview() || (m.is_conjugated() && is_complex_dtype(m.get_data_type())))
        return std::nullopt;
    const auto r = std::dynamic_pointer_cast<const ProductRecipe>(mp->recipe());
    if (!r) return std::nullopt;
    auto shared = [](std::unique_ptr<MatrixBase> x) { return std::shared_ptr<const MatrixBase>(std::move(x)); };
    ProductView out;
    out.factor = m.get_scalar();
    if (m.is_transposed()) {
        out.left = shared(r->b->transpose());
        out.right = shared(r->a->transpose());
    } else {
        out.left = r->a;
        out.right = r->b;
    }
    return out;
}

std::unique_ptr<VectorBase> scaled_vector_view(const VectorBase& v, std::complex<double> s) {
    const DataType dt = v.get_data_type();
    if (!lazy_float(dt) || (s.imag() != 0.0 && !is_complex_dtype(dt)) || (v.is_conjugated() && is_complex_dtype(dt)))
        return nullptr;
    auto c = v.clone();
    std::unique_ptr<VectorBase> out(static_cast<VectorBase*>(c.release()));
    out->set_scalar(out->get_scalar() * s);
    return out;
}

namespace {
// A @ B with a real float result, an operand with structural zeros, and an inf or nan among
// either operand's values: R1.md §8's rule (a structural zero times anything is 0, a stored
// value follows NumPy) for matrix products, as nonfinite_product for matrix-vector ones. The
// product of the operands with their non-finite entries 0 (every kernel agrees on finite
// input), then each output a non-finite term reaches is the sum of those terms a(i, k) b(k, j)
// over the k where neither (i, k) of A nor (k, j) of B is structural (a sum of non-finite terms
// does not depend on the finite rest). The kernels differed: D @ v kept the rule, D @ X and
// X @ D (dense X), the bit kernels against a dense float operand, triangular and antisymmetric
// @ dense and the BLAS route of T @ T from n = 128 read structural zeros as stored 0
// (0 * inf = nan; VERIFY 192). The cost when it applies: one pass over each float operand
// (float64 kept with the storage, stored_magnitudes) and, per non-finite entry, one row or
// column of the other operand. Null: not this case.
std::unique_ptr<MatrixBase> nonfinite_matmul(const MatrixBase& a, const MatrixBase& b, const std::string& saveas) {
    const StructuralRule ra(a), rb(b);
    if (ra.kind == StructuralRule::None && rb.kind == StructuralRule::None) return nullptr;
    // A square identity is the scaling of the other operand (matmul_now's identity rule): exact
    // already. A rectangular one goes through the kernels, which read its zeros as stored (X @
    // identity([3, 5]) had nan where X's inf met them; VERIFY 235).
    auto square_identity = [](const MatrixBase& m) {
        return m.get_structure() == Structure::IDENTITY && m.rows() == m.cols();
    };
    if (square_identity(a) || square_identity(b)) return nullptr;
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (is_complex_dtype(da) || is_complex_dtype(db) || (!is_real_float_dtype(da) && !is_real_float_dtype(db)))
        return nullptr;
    // (A window of a structured class: its structural positions are not its source's,
    // matrix_vector_multiply's limit too. A window of a dense matrix has none, and the other
    // operand's are still skipped: M[1:2, :] @ T had nan where T's zeros met M's nan, M @ T and
    // the copy did not (round 20). A pending product is not read here: that would compute it
    // before the reordered product.)
    if ((a.is_subview() && ra.kind != StructuralRule::None) || (b.is_subview() && rb.kind != StructuralRule::None) ||
        pending_product_view(a) || pending_product_view(b))
        return nullptr;
    const uint64_t m = a.rows(), inner = a.cols(), n = b.cols();
    if (m == 0 || inner == 0 || n == 0) return nullptr;
    if (!is_real_float_dtype(promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype)) return nullptr;

    using Entry = NonfiniteEntry;
    std::vector<Entry> bad_a, bad_b;
    if (!nonfinite_entries(a, ra, bad_a) || !nonfinite_entries(b, rb, bad_b)) return nullptr;
    if (bad_a.empty() && bad_b.empty()) return nullptr;

    // A's non-finite entries by row (k, value); the rows of B they meet. B's non-finite entries
    // by row k (j, value); the columns of A they meet (k ascending).
    std::vector<std::vector<std::pair<uint64_t, double>>> a_by_row(m);
    std::unordered_map<uint64_t, std::vector<double>> b_rows;
    for (const Entry& e : bad_a) {
        a_by_row[e.i].push_back({e.j, e.v});
        if (b_rows.count(e.j)) continue;
        std::vector<double> row(n);
        if (!read_rows(b, e.j, e.j + 1, row.data())) return nullptr;
        b_rows.emplace(e.j, std::move(row));
    }
    std::map<uint64_t, std::vector<std::pair<uint64_t, double>>> b_by_row;
    for (const Entry& e : bad_b) b_by_row[e.i].push_back({e.j, e.v});
    std::vector<uint64_t> b_keys;
    std::vector<std::vector<double>> a_cols;
    if (!b_by_row.empty()) {
        const auto at = a.transpose();
        for (const auto& kv : b_by_row) {
            std::vector<double> col(m);
            if (!read_rows(*at, kv.first, kv.first + 1, col.data())) return nullptr;
            b_keys.push_back(kv.first);
            a_cols.push_back(std::move(col));
        }
    }

    auto zeroed = [](const MatrixBase& x, const std::vector<Entry>& bad) -> std::unique_ptr<MatrixBase> {
        if (bad.empty()) return nullptr;
        auto c = convert(x, x.get_data_type(), Keep::Structure);  // its values, factor 1
        for (const Entry& e : bad) c->set_element_as_double(e.i, e.j, 0.0);
        return c;
    };
    const auto za = zeroed(a, bad_a), zb = zeroed(b, bad_b);
    auto out = matmul_now(za ? *za : a, zb ? *zb : b, saveas);
    if (out->get_scalar() != std::complex<double>(1.0, 0.0) || out->is_conjugated())
        out = convert(*out, out->get_data_type(), Keep::Structure);

    // Each output row's non-finite sums: A's entries (i, k) against B's row k; B's entries (k, j)
    // against a finite a(i, k) (a non-finite one is counted with A's).
    std::vector<std::vector<std::pair<uint64_t, double>>> patch(m);
    ParallelFor(0, m, [&](size_t i) {
        std::vector<double> acc;
        std::vector<char> hit;
        auto touch = [&](uint64_t j, double t) {
            if (acc.empty()) {
                acc.assign(n, 0.0);
                hit.assign(n, 0);
            }
            acc[j] += t;
            hit[j] = 1;
        };
        for (const auto& [k, v] : a_by_row[i]) {
            const std::vector<double>& row = b_rows.at(k);
            for (uint64_t j = 0; j < n; ++j)
                if (!rb.at(k, j)) touch(j, v * row[j]);
        }
        for (size_t q = 0; q < b_keys.size(); ++q) {
            const uint64_t k = b_keys[q];
            const double av = a_cols[q][i];
            if (ra.at(i, k) || !std::isfinite(av)) continue;
            for (const auto& [j, v] : b_by_row.at(k)) touch(j, av * v);
        }
        for (uint64_t j = 0; j < hit.size(); ++j)
            if (hit[j]) patch[i].push_back({j, acc[j]});
    });
    for (uint64_t i = 0; i < m; ++i)
        for (const auto& [j, v] : patch[i]) out->set_element_as_double(i, j, v);
    debug_trace::set_last("matmul.nonfinite");
    return out;
}
}  // namespace

namespace {
// The precision of a float / complex dtype (0 for integers and bits).
int float_rank(DataType d) {
    switch (d) {
        case DataType::FLOAT16: case DataType::COMPLEX_FLOAT16: return 1;
        case DataType::FLOAT32: case DataType::COMPLEX_FLOAT32: return 2;
        case DataType::FLOAT64: case DataType::COMPLEX_FLOAT64: return 3;
        default: return 0;
    }
}

// An identity's factor moved onto the other operand of its product ((s I) @ X = s X), in the
// product's result dtype r. An operand of a narrower float type is widened first: the factor
// applied in its own precision rounded where the product's does not ((3 I) @ x of float16
// 711.5 gave 2134, NumPy 2134.5; round 23). The scaled operand ends in r unless r is UNKNOWN (an int8 operand
// times 2.0 is float64, and a float16 identity's product with it is float16; round 23).
std::unique_ptr<MatrixBase> identity_scaled_operand(const MatrixBase& other, const ScalarArg& arg, DataType r) {
    const DataType d = other.get_data_type();
    std::unique_ptr<MatrixBase> out;
    if (float_rank(d) > 0 && float_rank(d) < float_rank(r)) out = scalar_op(*convert(other, r, Keep::Structure), ScalarOpKind::Mul, arg);
    else out = scalar_op(other, ScalarOpKind::Mul, arg);
    // An integer the factor widened by its value bounds keeps its width: converted back to the
    // pair's dtype it wrapped (int8 [[100, 1]] @ (3 * identity((2, 3), int8)) gave 44; round 26).
    // Values that fit the pair's integer dtype go to it (A int32 @ identity uint32 is int64; a
    // bool operand of a uint64 identity is uint64). Whether they fit is the value bounds' answer,
    // not the dtype rule's: that pair can have no integer dtype (uint64 with int8, int64 with
    // uint64), and asking it raised ValueError for 0/1 values (round 28).
    const DataType od = out->get_data_type();
    bool kept_wider = false;
    if (is_int_dtype(r) && is_int_dtype(od) && od != r) {
        const auto rg = int_range(*out);
        kept_wider = !rg || bounded_int_dtype(*rg, r) != r;
    }
    if (r != DataType::UNKNOWN && od != r && !kept_wider) out = convert(*out, r, Keep::Structure);
    return out;
}

// A scaled identity's factor as its elements read (a float16 / float32 / complex64 identity
// rounds it to its dtype, VERIFY 38's rule): the unrounded factor gave 0.1 for
// (0.1 * identity((3, 2), float16)) @ ones where the export holds 0.0999755859375 (round 26).
static std::complex<double> identity_factor(const MatrixBase& id) {
    return id.rows() > 0 && id.cols() > 0 ? id.get_element_as_complex(0, 0)
                                          : view_value(1.0, id.get_scalar(), id.is_conjugated());
}

std::unique_ptr<VectorBase> rect_identity_product(const MatrixBase& m, const VectorBase& v, bool left) {
    if (m.get_structure() != Structure::IDENTITY || m.rows() == m.cols() ||
        (m.get_scalar() == std::complex<double>(1.0, 0.0) && !m.is_conjugated()))
        return nullptr;
    const std::complex<double> f = identity_factor(m);
    const DataType md = m.get_data_type(), vd = v.get_data_type();
    const bool int_factor = is_integer_or_bit(md) && scalar::is_exact_int_factor(f);
    const ScalarArg arg = int_factor ? ScalarArg::from_int64(static_cast<int64_t>(f.real()))
                          : f.imag() == 0.0 ? ScalarArg::from_double(f.real()) : ScalarArg::from_complex(f);
    // Integers: the plain identity's product (the value-bounds dtype, as the unscaled identity
    // gives), then the factor, exact and checked; each element is one term k x. Through the
    // dtype rule int16 k I with a uint64 vector raised "no integer dtype holds both" though the
    // values fit (round 24, VERIFY 321).
    if (int_factor && (is_int_dtype(vd) || vd == DataType::BIT)) {
        auto plain = ObjectFactory::create_matrix(m.rows(), m.cols(), md, Structure::IDENTITY, "");
        const auto y = left ? vector_matrix_multiply(v, *plain) : matrix_vector_multiply(*plain, v);
        return as_vector(scalar_op(*as_row_matrix(*y), ScalarOpKind::Mul, arg), y->is_transposed());
    }
    const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    // The plain identity in the pair's result dtype (its values are exact there): in its own
    // dtype the product with the scaled vector took that, float32 for int32 x and a float32 k I
    // where NumPy gives float64 (VERIFY 320).
    const DataType pd = (is_real_float_dtype(r) || is_complex_dtype(r)) ? r : md;
    auto plain = ObjectFactory::create_matrix(m.rows(), m.cols(), pd, Structure::IDENTITY, "");
    const auto sv = as_vector(identity_scaled_operand(*as_row_matrix(v), arg, r), v.is_transposed());
    return left ? vector_matrix_multiply(*sv, *plain) : matrix_vector_multiply(*plain, *sv);
}
}  // namespace

std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b, std::string saveas) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    // A scaled rectangular identity: (s I) @ X = I @ (s X), each result element one term s x, so
    // the factor goes to the other operand and the identity keeps its structural zeros (the
    // guards below wrote it out dense: (I[2, 3] * inf) @ X had nan where X's inf met its zeros,
    // and a finite factor against a subnormal too; VERIFY 237). A square identity is the
    // product's scaling rule already.
    auto rect_identity = [](const MatrixBase& m) {
        return m.get_structure() == Structure::IDENTITY && m.rows() != m.cols() &&
               (m.get_scalar() != std::complex<double>(1.0, 0.0) || m.is_conjugated());
    };
    if (rect_identity(a) || rect_identity(b)) {
        // Only the part of the other operand that meets the identity's diagonal is in the result:
        // the rows (columns) past it are dropped, and for integers their values must not decide
        // the dtype or raise (uint64 [[2**62 + 3, 2**64 - 3]] @ (2 * identity((2, 1), int32))
        // raised OverflowError for the dropped 2**64 - 3; so did a dropped -2**63 beside a kept
        // value past int64; round 28). That part times the square identity of the same factor.
        if (is_integer_or_bit(a.get_data_type()) && is_integer_or_bit(b.get_data_type()) &&
            (rect_identity(a) ? b : a).get_structure() != Structure::IDENTITY) {
            const bool left = rect_identity(a);
            const MatrixBase& id = left ? a : b;
            const MatrixBase& other = left ? b : a;
            const uint64_t k = std::min(id.rows(), id.cols());
            if (left ? other.rows() > k : other.cols() > k) {
                std::vector<uint64_t> rows(left ? k : other.rows());
                for (uint64_t i = 0; i < rows.size(); ++i) rows[i] = i;
                if (auto part = window_copy(other, rows, 0, left ? other.cols() : k)) {
                    auto sq = ObjectFactory::create_matrix(left ? id.rows() : k, left ? k : id.cols(), id.get_data_type(),
                                                           Structure::IDENTITY, "");
                    sq->set_scalar(id.get_scalar());
                    sq->set_conjugated(id.is_conjugated());
                    return left ? dispatch_matmul(*sq, *part, std::move(saveas)) : dispatch_matmul(*part, *sq, std::move(saveas));
                }
            }
        }
        // uint64 with a signed integer has no matmul dtype: the product widens both operands from
        // their value bounds first (matmul_now), and the widened identity comes back here
        // ((2 * identity((2, 3), int16)) @ uint64 raised the dtype rule's ValueError; round 25).
        if (uint64_with_signed(a.get_data_type(), b.get_data_type())) return matmul_now(a, b, std::move(saveas));
        // Two identities: s t (I @ J), the plain product (an identity, or the diagonal of k ones)
        // scaled once. Moving the factor to the other identity made it a scaled rectangular
        // identity in turn, and the product called itself until the stack ran out ((2 *
        // identity((3, 2))) @ identity((2, 4)) crashed the process; round 21).
        if (a.get_structure() == Structure::IDENTITY && b.get_structure() == Structure::IDENTITY) {
            // k >= min(m, n): an identity of the composed factor (matmul_now's identity rule).
            if (a.cols() >= std::min(a.rows(), b.cols())) return matmul_now(a, b, std::move(saveas));
            // Narrower: the first k diagonal places hold the composed factor, every other place is
            // a structural zero on both sides, so 0 whatever the factor (inf too).
            const auto pa = ObjectFactory::create_matrix(a.rows(), a.cols(), a.get_data_type(), Structure::IDENTITY, "");
            const auto pb = ObjectFactory::create_matrix(b.rows(), b.cols(), b.get_data_type(), Structure::IDENTITY, "");
            const auto prod = dispatch_matmul(*pa, *pb, "");
            if (is_integer_or_bit(prod->get_data_type()) && int_factors_compose_inexact(identity_factor(a), identity_factor(b)))
                return scalar_op(*scalar_op(*prod, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(identity_factor(a).real()))),
                                 ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(identity_factor(b).real())));
            const std::complex<double> f = compose_factors(identity_factor(a), identity_factor(b));
            const ScalarArg arg = is_integer_or_bit(prod->get_data_type()) && scalar::is_exact_int_factor(f)
                                      ? ScalarArg::from_int64(static_cast<int64_t>(f.real()))
                                  : f.imag() == 0.0 ? ScalarArg::from_double(f.real()) : ScalarArg::from_complex(f);
            auto out = scalar_op(*prod, ScalarOpKind::Mul, arg);
            // Non-finite as the result reads it: a factor finite in double can be inf in the
            // result's dtype (1e40 in float32: (1e20 * identity((2, 3), float32)).T @ itself
            // read nan off the diagonal; round 29). (0, 0) is a diagonal place (k >= 1).
            const std::complex<double> e0 = a.cols() > 0 && out->rows() > 0 && out->cols() > 0
                                                ? out->get_element_as_complex(0, 0) : std::complex<double>(0.0, 0.0);
            if (!std::isfinite(f.real()) || !std::isfinite(f.imag()) || !std::isfinite(e0.real()) || !std::isfinite(e0.imag())) {
                if (out->get_scalar() != std::complex<double>(1.0, 0.0) || out->is_conjugated())
                    out = convert(*out, out->get_data_type(), Keep::Structure);
                const uint64_t k = a.cols();
                for (uint64_t i = 0; i < out->rows(); ++i)
                    for (uint64_t j = 0; j < out->cols(); ++j)
                        if (i != j || i >= k) out->set_element_as_double(i, j, 0.0);
            }
            return out;
        }
        const MatrixBase& id = rect_identity(a) ? a : b;
        const MatrixBase& other = rect_identity(a) ? b : a;
        const std::complex<double> f = identity_factor(id);
        // The plain identity in the pair's own result dtype: scaling the other operand changes its
        // dtype (int64 * 2.0 is float64), and float64 with a float32 identity is float32, where
        // int64 with float32 is float64 (int64 @ (2 * identity((2, 3), float32)) was float32,
        // 2147483648 for 2147483650; round 21).
        const DataType pr = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
        auto plain = ObjectFactory::create_matrix(id.rows(), id.cols(), pr == DataType::BIT ? id.get_data_type() : pr,
                                                  Structure::IDENTITY, "");
        const ScalarArg arg = is_integer_or_bit(id.get_data_type()) && scalar::is_exact_int_factor(f)
                                  ? ScalarArg::from_int64(static_cast<int64_t>(f.real()))
                              : f.imag() == 0.0 ? ScalarArg::from_double(f.real()) : ScalarArg::from_complex(f);
        const auto scaled = identity_scaled_operand(other, arg, pr == DataType::BIT ? DataType::UNKNOWN : pr);
        return rect_identity(a) ? dispatch_matmul(*plain, *scaled, std::move(saveas))
                                : dispatch_matmul(*scaled, *plain, std::move(saveas));
    }
    {
        const DataType da = a.get_data_type(), db = b.get_data_type();
        auto single = [](DataType d) { return d == DataType::FLOAT32 || d == DataType::COMPLEX_FLOAT32; };
        auto dbl = [](DataType d) { return d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT64; };
        if ((single(da) && dbl(db)) || (dbl(da) && single(db))) {
            const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
            const auto wa = single_operand(a, r), wb = single_operand(b, r);
            if (wa || wb) return dispatch_matmul(wa ? *wa : a, wb ? *wb : b, std::move(saveas));
        }
    }
    // A non-finite factor (M * inf, M * nan) is not carried through the product: s (A @ B) is
    // inf where NumPy's product of the logical values has 0 * inf = nan. Such an operand is
    // written out (its logical values) first, as dense_gemv_rule does for matrix-vector.
    {
        auto finite = [](std::complex<double> s) { return std::isfinite(s.real()) && std::isfinite(s.imag()); };
        const bool fa = finite(a.get_scalar()), fb = finite(b.get_scalar());
        // Two double-precision identities the identity rule takes keep their class: the rule's
        // composed factor is NumPy's diagonal product (inf, 0 or a subnormal there too), and the
        // zeros stay structural, as the diagonal this branch would write (matrix_power(2.0**600 *
        // I, k) was dense, then diagonal). Real only: complex infinities are not R1 (R1.md §8).
        auto real_identity = [](const MatrixBase& m) {
            return m.get_structure() == Structure::IDENTITY && m.get_data_type() == DataType::FLOAT64;
        };
        auto wide_identity = [&real_identity](const MatrixBase& m) {
            return real_identity(m) ||
                   (m.get_structure() == Structure::IDENTITY && m.get_data_type() == DataType::COMPLEX_FLOAT64);
        };
        const bool square_rule = a.cols() >= std::min(a.rows(), b.cols());
        const bool identity_rule = wide_identity(a) && wide_identity(b) && square_rule;
        if ((!fa || !fb) && !(real_identity(a) && real_identity(b) && square_rule)) {
            // With its class: written out dense, a diagonal's or triangle's structural zeros
            // became stored ones, so (inf * D) @ (inf * D) and matrix_power(inf * T, k) had nan
            // where they are 0, and a dense class (VERIFY 230).
            // (An identity keeps its factor through the conversion: a square real one becomes the
            // diagonal of its value, anything else dense.)
            auto written = [&finite](const MatrixBase& m) -> std::unique_ptr<MatrixBase> {
                if (m.get_structure() != Structure::IDENTITY) {
                    auto w = convert(m, m.get_data_type(), Keep::Structure);
                    return finite(w->get_scalar()) ? std::move(w) : write_out(m);  // (never the same view again)
                }
                if (m.rows() != m.cols() || is_complex_dtype(m.get_data_type())) return write_out(m);
                auto d = ObjectFactory::create_matrix(m.rows(), m.cols(), m.get_data_type(), Structure::DIAGONAL, "");
                const double val = m.rows() > 0 ? m.get_element_as_double(0, 0) : 0.0;
                for (uint64_t i = 0; i < m.rows(); ++i) d->set_element_as_double(i, i, val);
                return d;
            };
            const std::unique_ptr<MatrixBase> wa = fa ? nullptr : written(a);
            const std::unique_ptr<MatrixBase> wb = fb ? nullptr : written(b);
            return dispatch_matmul(wa ? *wa : a, wb ? *wb : b, std::move(saveas));
        }
        if (!identity_rule && composed_factor_leaves_range(a.get_scalar(), b.get_scalar()))
            return dispatch_matmul(*write_out(a), *write_out(b), std::move(saveas));
        // A view whose factor takes its stored values out of range (0 * M of 1e300: (0 * M) @
        // (0 * M) was nan, the values' product 0; VERIFY 195): its values, class kept.
        // (Not for a pending product: its factor goes to the reordered product's vector side.
        // Nor for the identity rule's pair: its product is the composed factor, no sum.)
        if (!identity_rule && !pending_product_view(a) && !pending_product_view(b)) {
            // Or a factor carried through a product of stored values that leaves the range on its
            // own (1e-300 * M of 1e300 times B of 1e10: M B is inf, the values' product 1e10).
            auto carried = [](const MatrixBase& m) {
                const std::complex<double> f = m.get_scalar();
                return f != std::complex<double>(1.0, 0.0) && f != std::complex<double>(-1.0, 0.0);
            };
            bool la = view_leaves_range(a), lb = view_leaves_range(b);
            // An integer or bool operand's magnitudes from its value range (its least nonzero
            // value is at least 1): int32 [[2]] @ (0.5 * [[1e308]]) gave inf, the values'
            // product 1e308 (round 25).
            auto mags = [](const MatrixBase& m) -> std::optional<StoredMagnitudes> {
                if (auto r = stored_magnitudes(m, true)) return r;
                const auto ir = int_range(m);
                if (!ir) return std::nullopt;
                StoredMagnitudes out;
                const int128 big = std::max(ir->hi, -ir->lo);
                out.hi = static_cast<double>(big);
                out.lo = big > 0 ? 1.0 : std::numeric_limits<double>::infinity();
                return out;
            };
            if (!la && !lb && (carried(a) || carried(b))) {
                const auto sa = mags(a), sb = mags(b);
                if (sa && sb && sa->hi > 0 && sb->hi > 0 &&
                    (sa->hi * sb->hi * static_cast<double>(std::max<uint64_t>(a.cols(), 1)) >
                         std::numeric_limits<double>::max() / 4 ||
                     sa->lo * sb->lo < std::numeric_limits<double>::min()))
                    la = carried(a), lb = carried(b);
            }
            // (Not an identity: converted with its class it is the same scaled identity, and the
            // product called itself until the stack ran out: (2 * identity((3, 2))) @
            // identity((2, 4)) crashed, round 21. Its products are matmul_now's identity rules.)
            la = la && a.get_structure() != Structure::IDENTITY;
            lb = lb && b.get_structure() != Structure::IDENTITY;
            if (la || lb) {
                const std::unique_ptr<MatrixBase> wa = la ? convert(a, a.get_data_type(), Keep::Structure) : nullptr;
                const std::unique_ptr<MatrixBase> wb = lb ? convert(b, b.get_data_type(), Keep::Structure) : nullptr;
                return dispatch_matmul(wa ? *wa : a, wb ? *wb : b, std::move(saveas));
            }
        }
        // A half / single view's values are rounded products (VERIFY 38): its own values, not the
        // factor carried to the product (as for the matrix-vector rule).
        // (Not a square identity: its product is the scaling rule, the other operand times the
        // identity's rounded value; written out, its zeros met inf as stored ones: VERIFY 244.)
        // (Nor a rectangular identity: converted with its class it is the same view again; the
        // rounded value is read where it is written out.)
        const bool ra = view_rounds_values(a) && a.get_structure() != Structure::IDENTITY,
                   rb = view_rounds_values(b) && b.get_structure() != Structure::IDENTITY;
        if (ra || rb) {
            // Its class kept (a scaled triangle's product stays triangular).
            const std::unique_ptr<MatrixBase> wa = ra ? convert(a, a.get_data_type(), Keep::Structure) : nullptr;
            const std::unique_ptr<MatrixBase> wb = rb ? convert(b, b.get_data_type(), Keep::Structure) : nullptr;
            return dispatch_matmul(wa ? *wa : a, wb ? *wb : b, std::move(saveas));
        }
    }
    if (auto out = nonfinite_matmul(a, b, saveas)) return out;
    if (saveas.empty()) {
        if (auto out = reordered_product(a, b)) return out;
    }
    if (auto out = lazy_product(a, b, saveas)) return out;
    return matmul_now(a, b, std::move(saveas));
}

// R4c's loop: rows [i0, i1) of the dense result `out` (n columns) from rows of X read as W
// (`x`, xc wide) and the diagonal d. Each operand value is rounded to the kernel dtype c, as
// R5's operands are DenseMatrix<c> (float32 / complex64 for the half dtypes); one product
// (exact in double for real c), rounded to c, then to E. Integers exact: false when a product
// leaves [lo, hi]. A function template, not a lambda nested in a generic one (MSVC).
template <typename W>
static W diag_round_to(W v, DataType c) {
    if constexpr (std::is_same_v<W, double>) {
        return c == DataType::FLOAT32 ? static_cast<double>(static_cast<float>(v)) : v;
    } else if constexpr (std::is_same_v<W, std::complex<double>>) {
        return c == DataType::COMPLEX_FLOAT32 ? std::complex<double>(std::complex<float>(v)) : v;
    } else {
        return v;
    }
}

template <typename W, typename E>
static bool diag_dense_fill(const W* x, uint64_t xc, const W* d, bool left, uint64_t i0, uint64_t i1,
                            uint64_t cols_out, DataType c, bool u64, int128 lo, int128 hi, E* out, uint64_t n) {
    for (uint64_t i = i0; i < i1; ++i) {
        const W* xr = x + (i - i0) * xc;
        E* z = out + i * n;
        for (uint64_t j = 0; j < cols_out; ++j) {
            const W f = left ? d[i] : d[j];
            if constexpr (std::is_same_v<W, int64_t>) {
                int128 v;
                const bool wide = u64 ? mul_overflow(static_cast<int128>(static_cast<uint64_t>(f)),
                                                     static_cast<int128>(static_cast<uint64_t>(xr[j])), &v)
                                      : mul_overflow(static_cast<int128>(f), static_cast<int128>(xr[j]), &v);
                if (wide || v < lo || v > hi) return false;
                z[j] = diag_elem_from_int<E>(v);
            } else {
                z[j] = diag_elem<E>(std::complex<double>(diag_round_to<W>(f * diag_round_to<W>(xr[j], c), c)));
            }
        }
    }
    return true;
}

template <typename W, typename E>
static bool diag_dense_blocks(const MatrixBase& D, const MatrixBase& X, bool left, DataType r, DataType c, E* out,
                              uint64_t m, uint64_t n) {
    const uint64_t nd = std::min(D.rows(), D.cols());
    const uint64_t xc = X.cols();
    const uint64_t rows_out = left ? std::min(m, nd) : m;  // the rows of X read
    const uint64_t cols_out = left ? n : std::min(nd, n);  // the columns written
    std::vector<W> d(nd);
    if (nd > 0 && !read_diagonal(D, d.data())) return false;
    for (auto& v : d) v = diag_round_to<W>(v, c);
    const auto [lo_d, hi_d] = mm_int(r) ? mm_int_range(r) : std::pair<double, double>{0.0, 0.0};
    const bool u64 = r == DataType::UINT64;
    const int128 lo = static_cast<int128>(lo_d);
    const int128 hi = r == DataType::INT64 ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                      : u64 ? static_cast<int128>(std::numeric_limits<uint64_t>::max())
                            : static_cast<int128>(hi_d);
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(xc, 1));
    std::vector<W> rows(std::min(block, rows_out) * xc);
    const W* x = rows.data();
    const W* dp = d.data();
    for (uint64_t i0 = 0; i0 < rows_out; i0 += block) {
        const uint64_t i1 = std::min(rows_out, i0 + block);
        if (!read_rows(X, i0, i1, rows.data())) return false;
        std::atomic<bool> overflow{false};
        ParallelForRange(i0, i1, [&](size_t r0, size_t r1) {
            if (!diag_dense_fill<W, E>(x + (r0 - i0) * xc, xc, dp, left, r0, r1, cols_out, c, u64, lo, hi, out, n))
                overflow.store(true, std::memory_order_relaxed);
        }, 16);
        if (overflow.load()) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    }
    return true;
}

template <typename W>
static bool diag_dense_product(const MatrixBase& D, const MatrixBase& X, bool left, DataType r, MatrixBase& res) {
    const DataType c = r == DataType::FLOAT16 ? DataType::FLOAT32
                     : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32
                     : r;
    bool ok = false;
    visit_matrix(res, [&](auto& typed) {
        if constexpr (requires { typed.data(); }) {
            if constexpr (!std::is_same_v<std::remove_pointer_t<decltype(typed.data())>, bool>)
                ok = diag_dense_blocks<W>(D, X, left, r, c, typed.data(), res.rows(), res.cols());
        }
    });
    return ok;
}

static std::unique_ptr<MatrixBase> matmul_now(const MatrixBase& a, const MatrixBase& b, std::string saveas) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da))) {
        // uint64 with a signed integer (see bounded_elementwise): int64 when the bound fits it, else uint64 when the
        // bound is non-negative, else int64, where the exact accumulation raises past 64 bits.
        // Only when both operands' values fit the chosen type (a conversion must not wrap them);
        // otherwise the TypeError below (NumPy computes in float64).
        // A square identity with an exact integer factor first: f X element by element, each
        // element one term, exact as `*` is (DType System §7; (-1 * identity(2, int8)) @ uint64
        // [2**63, 1] raised though [-2**63, -1] fits int64; round 31, VERIFY 367).
        if (saveas.empty())
            for (const bool left : {true, false}) {
                const MatrixBase& id = left ? a : b;
                const MatrixBase& x = left ? b : a;
                if (id.get_structure() != Structure::IDENTITY || id.rows() != id.cols() || id.is_subview()) continue;
                const std::complex<double> f = identity_factor(id);
                if (!scalar::is_exact_int_factor(f)) continue;
                auto r = scalar_op(x, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(f.real())));
                // The dtype the rule below gives a dense operand (int64 when it holds both operands
                // and the bound, else uint64 when the bound is non-negative), where it holds the
                // result: f X alone kept X's dtype, so identity(uint64) @ int8 X was int8 (narrower
                // than NumPy's float64) and identity(int8) @ uint64 X uint64 (a dense eye int64).
                const auto ia = int_range(a), ib = int_range(b);
                if (ia && ib) {
                    const IntRange bound = range_scale(range_mul(*ia, *ib), a.cols());
                    auto fits_in = [](const IntRange& v, DataType t) { return bounded_int_dtype(v, t).has_value(); };
                    const bool in64 = fits_in(bound, DataType::INT64) && fits_in(*ia, DataType::INT64) && fits_in(*ib, DataType::INT64);
                    const DataType t = in64 ? DataType::INT64 : bound.lo >= 0 ? DataType::UINT64 : DataType::UNKNOWN;
                    const auto rr = int_range(*r);
                    if (t != DataType::UNKNOWN && t != r->get_data_type() && rr && fits_in(*rr, t)) return widen(*r, t);
                }
                return r;
            }
        const auto ra = int_range(a), rb = int_range(b);
        if (ra && rb) {
            // An empty inner dimension sums no terms: the bound is [0, 0] (an empty operand
            // raised the dtype rule's ValueError, where the same dtypes with values worked).
            const IntRange sum = a.cols() > 0 ? range_scale(range_mul(*ra, *rb), a.cols()) : IntRange{0, 0};
            // int64 when it holds both operands and the bound; else uint64 when the bound is
            // non-negative (a uint64 operand from 2**63 times a signed operand of zeros has the
            // bound [0, 0], which alone would choose int64, and int64 does not hold 2**63).
            auto fits_in = [](const IntRange& x, DataType t) { return bounded_int_dtype(x, t).has_value(); };
            const bool in64 = fits_in(sum, DataType::INT64) && fits_in(*ra, DataType::INT64) && fits_in(*rb, DataType::INT64);
            const DataType t = in64 ? DataType::INT64 : sum.lo >= 0 ? DataType::UINT64 : DataType::INT64;
            auto fits = [&](const IntRange& x) { return fits_in(x, t); };
            if (fits(*ra) && fits(*rb)) return dispatch_matmul(*widen(a, t), *widen(b, t), saveas);
            // uint64 values of 2^63 or more with a signed operand: the uint64 rule (R1.md §8: uint64
            // computes in int64; such values raise OverflowError). It was the dtype rule's
            // ValueError "no integer dtype holds both" (VERIFY 267).
            throw std::overflow_error(
                "matmul: a uint64 operand with values of 2**63 or more and a signed integer operand with "
                "negative values: no integer type holds both; convert one operand first (e.g. to float64)");
        }
    }
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
    if (auto w = bounded_matmul(a, b, r, saveas)) return w;
    const Structure sa = a.get_structure(), sb = b.get_structure();
    CpuSolver* device = ComputeContext::instance().get_device();
    const uint64_t m = a.rows(), n = b.cols();

    // R1 identity.
    // I(m, k) @ I(k, n) is I(m, n) only when k >= min(m, n); with a narrower k the product has
    // k ones (IdentityMatrix(3, 2) @ IdentityMatrix(2, 3) is diag(1, 1, 0)).
    if (sa == Structure::IDENTITY && sb == Structure::IDENTITY && a.cols() >= std::min(m, n)) {
        // An identity entry's value is conj?(1 * s) (math/ViewValue.hpp).
        // Integers by the value bounds, as every integer product (VERIFY 200: (2^40 I) @ (2^40 I)
        // of int64 was an int64 identity of factor 2^80, read as INT64_MIN; the diagonal and
        // dense products raise).
        DataType rt = r;
        if (is_integer_or_bit(r) && r != DataType::BIT) {
            const auto ra = int_range(a), rb = int_range(b);
            if (ra && rb) {
                const auto t = bounded_int_dtype(range_mul(*ra, *rb), r);
                if (!t) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                rt = *t;
            }
        }
        // Each factor as its elements read (a scaled float16 / float32 / complex64 identity rounds
        // it to its dtype, VERIFY 38's rule): identity(int32) @ (0.1 * identity(float16)) read 0.1
        // where the operand holds 0.0999755859375 (round 29).
        const std::complex<double> fa = identity_factor(a), fb = identity_factor(b);
        if (is_integer_or_bit(r) && saveas.empty() && int_factors_compose_inexact(fa, fb)) {
            const auto plain = ObjectFactory::create_matrix(m, n, r, Structure::IDENTITY, "");
            return scalar_op(*scalar_op(*plain, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(fa.real()))),
                             ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(fb.real())));
        }
        auto res = ObjectFactory::create_matrix(m, n, rt, Structure::IDENTITY, saveas);
        res->set_scalar(compose_factors(fa, fb));
        return res;
    }
    auto identity_times = [&](const MatrixBase& id, const MatrixBase& other) {
        // The identity's element as it reads (a scaled single-precision view rounds its value to
        // its dtype: (1/3) I of float32 is 0.3333333432674408 everywhere else, and an int32
        // [3, 3] @ it gave 1.0 where the export gives 1.0000000298023224; VERIFY 38's rule, 266).
        const std::complex<double> s = id.rows() > 0 ? id.get_element_as_complex(0, 0)
                                                     : view_value(1.0, id.get_scalar(), id.is_conjugated());
        // An integer result multiplies by an exact integer: a Python float 1.0 promoted int64 /
        // uint64 to float64 and back, rounding above 2^53.
        const bool int_factor = is_integer_or_bit(r) && scalar::is_exact_int_factor(s);
        const ScalarArg arg = int_factor ? ScalarArg::from_int64(static_cast<int64_t>(s.real()))
                            : s.imag() == 0.0 ? ScalarArg::from_double(s.real()) : ScalarArg::from_complex(s);
        return identity_scaled_operand(other, arg, r);  // integer-safe, promotes
    };
    if (sa == Structure::IDENTITY && a.rows() == a.cols()) return identity_times(a, b);
    if (sb == Structure::IDENTITY && b.rows() == b.cols()) return identity_times(b, a);

    // R2 bit-packed.
    const auto bit_ready = mm_bit_ready;
    if (r == DataType::INT32 && bit_ready(a) && bit_ready(b)) {
        if (mm_path_count_pair(a, b)) {  // the path-count kernel: strict operands
            const DataType dt = path_count_dtype(m);
            std::unique_ptr<MatrixBase> res;
            if (dt == DataType::INT8) res = std::make_unique<TriangularMatrix<int8_t>>(m, saveas);
            else if (dt == DataType::INT16) res = std::make_unique<TriangularMatrix<int16_t>>(m, saveas);
            else res = std::make_unique<TriangularMatrix<int32_t>>(m, saveas);
            device->matmul(a, b, *res);
            return res;
        }
        auto res = std::make_unique<DenseMatrix<int32_t>>(m, n, saveas);
        // M M^T / M^T M of one stored bit matrix (C @ C.T, C.T @ C): written out once, the other
        // operand its transposed view, so the kernel sees one storage (a symmetric product over
        // one set of packed rows).
        if (a.shared_mapper() && a.shared_mapper() == b.shared_mapper() && a.is_transposed() != b.is_transposed() &&
            (sa != Structure::DENSE || sb != Structure::DENSE)) {
            const MatrixBase& stored = a.is_transposed() ? b : a;  // the untransposed one
            const auto d = write_out(stored);
            const auto dt = d->transpose();
            device->matmul(a.is_transposed() ? *dt : *d, a.is_transposed() ? *d : *dt, *res);
            return res;
        }
        std::unique_ptr<MatrixBase> ha = sa == Structure::DENSE ? nullptr : write_out(a);
        std::unique_ptr<MatrixBase> hb = sb == Structure::DENSE ? nullptr : write_out(b);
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
    // a lower or windowed triangular operand is not upper triangular and goes dense. A half result
    // is computed in float32 / complex64 and rounded once, as the dense product (R5): it was dense,
    // so matrix_power of a float16 triangle stored its zeros (VERIFY 225).
    const DataType tc = r == DataType::FLOAT16 ? DataType::FLOAT32
                      : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32
                      : r;
    if (sa == Structure::TRIANGULAR && sb == Structure::TRIANGULAR && mm_has_triangular_kernel(tc) &&
        !a.is_transposed() && !b.is_transposed() && !a.is_subview() && !b.is_subview()) {
        std::unique_ptr<MatrixBase> ha = mm_triangular_ready(a, tc) ? nullptr : convert(a, tc, Keep::Structure);
        std::unique_ptr<MatrixBase> hb = mm_triangular_ready(b, tc) ? nullptr : convert(b, tc, Keep::Structure);
        const MatrixBase& A = ha ? *ha : a;
        const MatrixBase& B = hb ? *hb : b;
        if (mm_triangular_ready(A, tc) && mm_triangular_ready(B, tc)) {
            // Upper x upper; the diagonal is a(i,i) b(i,i), stored only if both have one.
            auto res = mm_make_triangular(tc, m, tc == r ? saveas : std::string(), mm_has_diagonal(A) && mm_has_diagonal(B));
            device->matmul(A, B, *res);
            if (tc != r) return convert(*res, r, Keep::Structure);
            return res;
        }
    }

    // R4 diagonal: the typed diagonal reader (any dtype); integer products are exact (128 bits)
    // and raise when they leave the result dtype.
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
                // wrapped. The range ends are exact integers in double, except
                // the 64-bit maxima, which are 2**63 - 1 / 2**64 - 1.
                const int128 lo = static_cast<int128>(lo_d);
                const int128 hi = r == DataType::INT64 ? static_cast<int128>(std::numeric_limits<int64_t>::max())
                                  : u64 ? static_cast<int128>(std::numeric_limits<uint64_t>::max())
                                        : static_cast<int128>(hi_d);
                std::vector<int128> p(m);
                for (uint64_t i = 0; i < m; ++i) {
                    // (uint64 products reach 2^128: checked, as in int_dot.)
                    const bool wide = u64 ? mul_overflow(static_cast<int128>(static_cast<uint64_t>(x[i])),
                                                         static_cast<int128>(static_cast<uint64_t>(y[i])), &p[i])
                                          : mul_overflow(static_cast<int128>(x[i]), static_cast<int128>(y[i]), &p[i]);
                    if (wide || p[i] < lo || p[i] > hi) {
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
    // Integer products are exact (128 bits) and raise when they leave the result dtype;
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
                                        int128 v;
                                        const bool wide = u64 ? mul_overflow(static_cast<int128>(static_cast<uint64_t>(f)),
                                                                             static_cast<int128>(static_cast<uint64_t>(t)), &v)
                                                              : mul_overflow(static_cast<int128>(f), static_cast<int128>(t), &v);
                                        if (wide || v < lo || v > hi)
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

    // R4c diagonal x any other class (dense, the symmetric family, a scaled or windowed view): D @ X
    // scales row i of X by d_i, X @ D column j by d_j; a rectangular identity is a diagonal of
    // ones, the rows (columns) past it 0. Structural zeros are skipped, as in R4 / R4b. It was
    // R5: D written out n x n and a GEMM (n = 4000: 0.47 s, NumPy's d[:, None] * A 0.026;
    // VERIFY 61). The values are R5's (diag_dense_fill).
    {
        auto diag_like = [](const MatrixBase& x) {
            return !x.is_subview() && ((x.get_structure() == Structure::DIAGONAL && x.rows() == x.cols()) ||
                                       x.get_structure() == Structure::IDENTITY);
        };
        const bool left = diag_like(a) && !diag_like(b);
        const bool right = !left && diag_like(b) && !diag_like(a);
        if ((left || right) && r != DataType::BIT && m > 0 && n > 0) {
            // Zeroed only when rows or columns lie past the diagonal (a rectangular identity).
            const uint64_t nd = std::min((left ? a : b).rows(), (left ? a : b).cols());
            std::unique_ptr<MatrixBase> res;
            {
                std::optional<UninitializedStorage> u;
                if (nd >= (left ? m : n) && r != DataType::BIT) u.emplace();
                res = ObjectFactory::create_matrix(m, n, r, Structure::DENSE, saveas);
            }
            const bool done = mm_int(r) ? diag_dense_product<int64_t>(left ? a : b, left ? b : a, left, r, *res)
                            : is_complex_dtype(r)
                                ? diag_dense_product<std::complex<double>>(left ? a : b, left ? b : a, left, r, *res)
                                : diag_dense_product<double>(left ? a : b, left ? b : a, left, r, *res);
            if (done) {
                debug_trace::set_last("cpu.matmul.diagonal_dense");
                return res;
            }
        }
    }

    // R5 dense.
    const DataType c = r == DataType::FLOAT16 ? DataType::FLOAT32
                     : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32
                     : r;
    // Operands as DenseMatrix<c> (mm_dense_operand). One operand used twice (A @ A) is written
    // out once.
    const bool same = &a == &b;
    std::unique_ptr<MatrixBase> ha = mm_dense_operand(a, c);
    std::unique_ptr<MatrixBase> hb = same ? nullptr : mm_dense_operand(b, c);
    const MatrixBase& A = ha ? *ha : a;
    const MatrixBase& B = same ? A : (hb ? *hb : b);
    auto res = mm_dense_result(m, n, a.cols(), c, c == r ? saveas : std::string());
    device->matmul(A, B, *res);
    if (c != r) return convert(*res, r, Keep::Structure);
    return res;
}

}  // namespace pycauset
