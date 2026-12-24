// The element-wise entry of LinearAlgebra.hpp (add, subtract, multiply, divide of two matrices): rules, then the zip family.
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "LinearAlgebraShared.hpp"
#include "Values.hpp"
#include "ZipEntry.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/core/MemoryPlan.hpp"  // Plan::keep

namespace pycauset {

// Structure rule: identity (+ - *) identity of one dtype is a scaled identity, O(1), for every
// dtype whose result dtype is the operands' (bool + bool counts in int32: the general path).
// The factor is the combined value of the two views: conj?(s_a) op conj?(s_b).
static std::unique_ptr<MatrixBase> identity_pair(const MatrixBase& a, const MatrixBase& b, promotion::BinaryOp op,
                                          const char* name) {
    if (!is_identity(a) || !is_identity(b)) return nullptr;
    // Unequal shapes broadcast (a 1 x 1 identity) or raise: the general path decides (it threw
    // where NumPy broadcasts).
    if (a.rows() != b.rows() || a.cols() != b.cols()) return nullptr;
    (void)name;
    const DataType dt = a.get_data_type();
    if (b.get_data_type() != dt || a.is_subview() || b.is_subview()) return nullptr;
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
    auto out = a.view_clone();
    out->set_conjugated(false);
    out->set_scalar(f);
    return out;
}

// C + C^T / C - C^T for a causal (bit, strictly upper triangular) C: a closure view over C's
// bits (LAZY.md L2b). sign_op = +1 for add, -1 for subtract.
static std::unique_ptr<MatrixBase> try_bit_closure(const MatrixBase& a, const MatrixBase& b, int sign_op) {
    if (!lazy_enabled().load()) return nullptr;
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
    const auto& bits = static_cast<const TriangularMatrix<bool>&>(a);  // (bit, triangular: the class)
    std::unique_ptr<BitClosureMatrix> out;
    if (r == DataType::INT8) out = std::make_unique<BitClosure<int8_t>>(bits, sign_op);
    else if (r == DataType::INT32) out = std::make_unique<BitClosure<int32_t>>(bits, sign_op);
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
    const auto* ka = &cls::expect<BitScaledMatrix<T>>(a);  // try_view_closure checked the tags
    const auto* kb = &cls::expect<BitScaledMatrix<T>>(b);
    if (ka->is_materialized() || kb->is_materialized() || ka->has_diagonal() || kb->has_diagonal()) return nullptr;
    if (a.shared_mapper() != b.shared_mapper() || a.is_transposed() == b.is_transposed()) return nullptr;
    if (a.view_origin() != b.view_origin()) return nullptr;  // one evaluation: K and K.T (PersistentObject)
    if (a.get_scalar() != b.get_scalar() || a.get_scalar().imag() != 0.0 || a.is_subview() || b.is_subview()) return nullptr;
    auto same = [](T x, T y) {
        if constexpr (rules::Rules<T>::is_real) return std::memcmp(&x, &y, sizeof x) == 0;
        else return x == y;
    };
    if (!same(ka->one(), kb->one()) || !same(ka->zero(), kb->zero())) return nullptr;
    const std::complex<double> f = a.get_scalar();
    auto read = [&](T c) -> T {  // the element-wise kernel's logical read
        return static_cast<T>(view_value(c, f, false).real());
    };
    const T empty = read(T(0));
    auto at = [&](const MatrixBase& x, T c) { return x.is_transposed() ? empty : read(c); };
    if constexpr (rules::Rules<T>::is_real) {
        const T one = at(a, ka->one()) - at(b, ka->one());
        const T zero = at(a, ka->zero()) - at(b, ka->zero());
        return std::make_unique<BitClosure<T>>(ka->bits(), -1, one, zero);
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
        return std::make_unique<BitClosure<T>>(ka->bits(), -1, static_cast<T>(one), static_cast<T>(zero));
    }
}

static std::unique_ptr<MatrixBase> try_view_closure(const MatrixBase& a, const MatrixBase& b) {
    if (!lazy_enabled().load() || a.get_data_type() != b.get_data_type()) return nullptr;
    // Two cast views k * C (triangular views over bits) of one of their dtypes.
    auto cast_view = [](const MatrixBase& x) { return x.get_structure() == Structure::TRIANGULAR && cls::bit_view(x); };
    if (!cast_view(a) || !cast_view(b)) return nullptr;
    std::unique_ptr<MatrixBase> out;
    visit_dtype_in<int8_t, int16_t, int32_t, double>(a.get_data_type(), [&](auto t) {
        out = try_view_closure_t<typename decltype(t)::type>(a, b);
    });
    return out;
}

// C + cI, C - cI, cI +- C for a strict causal C (LAZY.md L2, the diagonal shift; I - C is the
// matrix whose inverse counts chains): a BitScaledMatrix over C's bits with a diagonal value,
// when the result is int32 / float64 triangular. Its three stored values (bit set, bit clear,
// diagonal) are the eager result's, read off the same operation on a 3 x 3 probe through the
// same code path (`op`), so they are the eager values by construction (signed zeros of -0.0 * I
// included). No packed copy of the result is made.
template <typename Op>
static std::unique_ptr<MatrixBase> bit_shift(const MatrixBase& a, const MatrixBase& b, promotion::BinaryOp bop,
                                             Op op) {
    static thread_local bool probing = false;
    if (probing || !lazy_enabled().load()) return nullptr;
    const bool c_first = a.get_data_type() == DataType::BIT;
    const MatrixBase& c = c_first ? a : b;
    const MatrixBase& id = c_first ? b : a;
    if (!cls::plain_bits(c) || c.get_structure() != Structure::TRIANGULAR || c.is_subview() || c.is_transposed() ||
        cls::stored_diagonal(c) ||
        c.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    const auto* bits = &cls::expect<TriangularMatrix<bool>>(c);  // a causal matrix (dtype bit)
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
    if (!cls::stored_diagonal(*p)) return nullptr;
    auto at = [&](uint64_t i, uint64_t j) { return p->get_element_as_complex(i, j).real(); };
    if (std::signbit(at(0, 0)) != std::signbit(at(2, 2)) || !(at(0, 0) == at(2, 2) || std::isnan(at(0, 0)))) return nullptr;
    auto int_view = [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = decltype(tag);
        return std::make_unique<BitScaledMatrix<T>>(*bits, static_cast<T>(at(0, 1)),
                                                    static_cast<T>(at(0, 2)), static_cast<T>(at(0, 0)));
    };
    if (r == DataType::INT8) return int_view(int8_t{});
    if (r == DataType::INT16) return int_view(int16_t{});
    if (r == DataType::INT32) return int_view(int32_t{});
    return std::make_unique<BitScaledMatrix<double>>(*bits, at(0, 1), at(0, 2), at(0, 0));
}

namespace {
enum class Ew { Add, Sub, Mul, Div };

// What each operation declares (StructureResolver.hpp): + and - keep zeros and are odd, * absorbs
// zeros and multiplies signs, / keeps nothing (0 / 0 is nan). (Not a mirror rule for /: (-a) / 0
// is -(a / 0) only where the zero has a sign to flip.)
constexpr structure::BinaryAlgebra algebra[] = {
    {.zero = true, .swap = 1, .negate = 1, .conj = true, .unit = true},
    {.zero = true, .swap = -1, .negate = 1, .conj = true, .unit = true},
    {.zero = true, .absorbs = true, .swap = 1, .negate = -1, .conj = true},
    {},
};

// The one entry of the four element-wise operations (defined below).
std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, DataType bounded = DataType::UNKNOWN);

// `range` is the result's exact range (the operands' extremes): when the target holds all of it,
// no element can overflow, so the products and sums are taken modulo 2^64 (exact there) with no
// 128-bit arithmetic and no check, and they vectorize (uint64 - uint64 into int64: 12 ms at 2^20,
// NumPy's wrapping 1.0). Rows x column spans: a vector is one row.
static std::unique_ptr<MatrixBase> checked_int64_elementwise(Ew op, const MatrixBase& a, const MatrixBase& b, bool to_signed,
                                                             const std::pair<uint64_t, uint64_t>& shape, const IntRange& range) {
    const auto [rows, cols] = shape;
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    std::vector<int64_t> x(a.rows() * a.cols()), y(b.rows() * b.cols());
    if (!x.empty()) read_rows(a, 0, a.rows(), x.data());
    if (!y.empty()) read_rows(b, 0, b.rows(), y.data());
    // A range that needs a sign and reaches past int64 fits neither type, though the elements
    // themselves may (uint64 [2**63 + 1, 0] - [1, 0]: the range [-1, 2**63 + 1], the result
    // [2**63, 0]). The type is then the elements' own: int64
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
// operands, packed from it (D * X with uint64 values past int64 is as structured as with smaller values: a
// DiagonalMatrix; DiagonalMatrix.md, TriangularMatrix.md). A lower triangle by the rules on the
// transposes (they know upper ones; ZipEntry.hpp runs_transposed); never an identity result.
static std::unique_ptr<MatrixBase> rule_structure(Ew op, const MatrixBase& a, const MatrixBase& b,
                                                  std::unique_ptr<MatrixBase> r) {
    if (!r || r->get_structure() != Structure::DENSE || r->rows() != r->cols()) return r;
    auto lower = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR && m.is_transposed(); };
    auto upper = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR && !m.is_transposed(); };
    if (a.is_subview() || b.is_subview()) return r;
    if (lower(a) || lower(b)) {  // the rules on the transposes, the result packed transposed
        if (upper(a) || upper(b)) return r;
        const auto at = a.transpose(), bt = b.transpose();
        const auto rs = structure::resolve_result_structure(algebra[static_cast<int>(op)], *at, *bt, r->get_data_type());
        // A diagonal is its own transpose (T.T * D is diagonal whatever the values).
        if (rs.structure == Structure::DIAGONAL) return pack_as(*r, rs.structure, rs.has_diagonal);
        if (rs.structure != Structure::TRIANGULAR) return r;
        return pack_as(*r->transpose(), rs.structure, rs.has_diagonal)->transpose();
    }
    const auto rs = structure::resolve_result_structure(algebra[static_cast<int>(op)], a, b, r->get_data_type());
    if (rs.structure == Structure::DENSE || rs.structure == Structure::IDENTITY) return r;
    return pack_as(*r, rs.structure, rs.has_diagonal);
}

// The exact 64-bit loop for operands whose result the structure rules make diagonal (D + D,
// D * X): the n diagonal values of each as a 1 x n row, the loop on them, a diagonal result (the
// dense loop reads and writes n x n). Anything else: the dense loop, then the class.
static std::unique_ptr<MatrixBase> checked_int64_structured(Ew op, const MatrixBase& a, const MatrixBase& b,
                                                            bool to_signed, const char* name, const IntRange& range) {
    const uint64_t n = a.rows();
    const bool square_pair = n == a.cols() && b.rows() == n && b.cols() == n && n > 0 && !a.is_subview() && !b.is_subview();
    if (square_pair && (a.get_structure() != Structure::DENSE || b.get_structure() != Structure::DENSE) &&
        structure::resolve_result_structure(algebra[static_cast<int>(op)], a, b, to_signed ? DataType::INT64 : DataType::UINT64).structure ==
            Structure::DIAGONAL) {
        auto diag_row = [n](const MatrixBase& m) -> std::unique_ptr<MatrixBase> {
            const DataType dt = m.get_data_type() == DataType::UINT64 ? DataType::UINT64 : DataType::INT64;
            auto row = ObjectFactory::create_matrix(1, n, dt, Structure::DENSE, "");
            int64_t* dst = dt == DataType::UINT64 ? reinterpret_cast<int64_t*>(static_cast<DenseMatrix<uint64_t>&>(*row).data())
                                                  : static_cast<DenseMatrix<int64_t>&>(*row).data();
            read_diagonal(m, dst);
            return row;
        };
        const auto ra = diag_row(a), rb = diag_row(b);
        if (ra && rb) {
            auto r = checked_int64_elementwise(op, *ra, *rb, to_signed, {1, n}, range);
            return diagonal_from_vector(*as_vector(std::move(r)));
        }
    }
    return rule_structure(op, a, b, checked_int64_elementwise(op, a, b, to_signed, zip::broadcast_shape(a, b, name), range));
}

// Value bounds (integer arithmetic never wraps silently). For
// integer operands the result's exact range (the operands' extremes, interval arithmetic)
// chooses the dtype: NumPy's when it holds the range (the usual path, nullptr here), otherwise
// the smallest wider one (ValueBounds.hpp), the operands converted to it first (their extremes
// carry over). Past 64 bits: computed exactly per element in int64 / uint64, OverflowError on an
// actual overflow. bool + bool counting keeps its int32.
static std::unique_ptr<MatrixBase> bounded_elementwise(Ew op, promotion::BinaryOp bop, const MatrixBase& a, const MatrixBase& b,
                                                       const char* name) {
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
        // int64, structure kept, so the structure rules apply (D * X, S + S, U + U are as structured with a uint64
        // operand as with an int64 one).
        auto in64 = [](const IntRange& x) { return bounded_int_dtype(x, DataType::INT64).has_value(); };
        const bool structured = a.get_structure() != Structure::DENSE || b.get_structure() != Structure::DENSE;
        if (structured && in64(*ra) && in64(*rb) && in64(r)) {
            const auto wa = da == DataType::INT64 ? nullptr : widen(a, DataType::INT64);
            const auto wb = db == DataType::INT64 ? nullptr : widen(b, DataType::INT64);
            return elementwise_entry(op, wa ? *wa : a, wb ? *wb : b);
        }
        return checked_int64_structured(op, a, b, to_signed, name, r);
    }
    const DataType floor = promotion::resolve(bop, da, db).result_dtype;
    if (!is_int_dtype(floor)) return nullptr;
    // Operands whose extremes would take a scan: the result in NumPy's dtype with the reads
    // measured (`measured`, Reductions.hpp; catalog 558), kept where the rule picks that dtype.
    std::unique_ptr<MatrixBase> optimistic;
    // (Packed kinds too: the kernels read their stored part, measured.)
    if (floor != DataType::UINT64) optimistic = measured({&a, &b}, [&] { return elementwise_entry(op, a, b, floor); }, true);
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return optimistic;
    const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
    const auto dt = bounded_int_dtype(r, floor);
    if (dt && *dt == floor) return optimistic;
    // The kernels compute in the wider dtype from the operands as they are (the strided and row
    // readers convert while reading): widening copies of both operands first cost two passes and
    // two operand-sized allocations (uint8 - uint8 into int16 at 2^20: 1.3 ms, NumPy's wrapping).
    // (Identities and bit operands keep the widening: their structure rules, O(1) or on the bits,
    // read the operands in the result's dtype.)
    auto plain_kind = [](const MatrixBase& m) {
        return m.get_structure() != Structure::IDENTITY && m.get_data_type() != DataType::BIT &&
               cls::bit_view(m) == nullptr;
    };
    if (dt && plain_kind(a) && plain_kind(b)) return elementwise_entry(op, a, b, *dt);
    if (dt) {
        const auto wa = widen(a, *dt), wb = widen(b, *dt);
        return elementwise_entry(op, *wa, *wb);
    }
    return checked_int64_structured(op, a, b, past64_signed(r, floor), name, r);
}

// The one entry of the four element-wise operations (four copies of this body).
// Shortcuts by structure first (a transposed pair, an identity operand, a causal closure
// C +- C^T, bool counts / AND on the packed words); then the result's dtype and structure from
// the resolvers, and the kernel. Division is not structure-preserving (0 / 0 off a triangle):
// its result is dense. `bounded`: the value-bounds dtype bounded_elementwise chose (UNKNOWN:
// decide here).
std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, DataType bounded) {
    if (auto g = block::tilewise({&a, &b}, [&](const auto& t) { return elementwise_entry(op, *t[0], *t[1], bounded); })) return g;  // a grid: per leaf (BlockOps.hpp)
    static constexpr const char* names[] = {"add", "subtract", "elementwise_multiply", "elementwise_divide"};
    static constexpr promotion::BinaryOp bops[] = {promotion::BinaryOp::Add, promotion::BinaryOp::Subtract,
                                                   promotion::BinaryOp::ElementwiseMultiply, promotion::BinaryOp::Divide};
    const char* name = names[static_cast<int>(op)];
    // A zero identity (a zero block) times a matrix of its shape: 0, inf and nan there too (the
    // structural-zero rule; dispatch_matmul's), float and complex results, with no storage.
    if (op == Ew::Mul && cls::zero_identity(a, b) && a.rows() == b.rows() && a.cols() == b.cols()) {
        const DataType r = promotion::resolve(bops[2], a.get_data_type(), b.get_data_type()).result_dtype;
        if (is_real_float_dtype(r) || is_complex_dtype(r)) return ObjectFactory::create_zero(a.rows(), a.cols(), r);
    }
    const promotion::BinaryOp bop = bops[static_cast<int>(op)];
    // Two bool (or bool and signed integer) diagonals or identities whose result is diagonal: the
    // op on their n diagonal values (1 x n rows), stored as a diagonal (not n x n bits packed
    // again: quadratic).
    if (op != Ew::Div && (a.get_data_type() == DataType::BIT || b.get_data_type() == DataType::BIT) &&
        a.rows() == b.rows() && a.cols() == b.cols())
        if (const auto ra = diagonal_row(a))
            if (const auto rb = diagonal_row(b)) {
                auto r = elementwise_entry(op, *ra, *rb, bounded);
                if (r && r->rows() == 1 &&
                    structure::resolve_result_structure(algebra[static_cast<int>(op)], a, b, r->get_data_type()).structure ==
                        Structure::DIAGONAL)
                    return diagonal_from_vector(*as_vector(std::move(r)));
            }
    if (op != Ew::Div && bounded == DataType::UNKNOWN)
        if (auto r = bounded_elementwise(op, bop, a, b, name)) return r;

    if (zip::runs_transposed(a, b, algebra[static_cast<int>(op)].absorbs))
        return elementwise_entry(op, *a.transpose(), *b.transpose(), bounded)->transpose();
    if (op != Ew::Div)
        if (auto r = identity_pair(a, b, bop, name)) return r;
    if (op == Ew::Add || op == Ew::Sub) {
        if (auto closure = try_bit_closure(a, b, op == Ew::Add ? +1 : -1)) return closure;
        if (op == Ew::Sub)
            if (auto closure = try_view_closure(a, b)) return closure;
        if (auto shift = bit_shift(a, b, bop, [op](const MatrixBase& x, const MatrixBase& y) {
                return elementwise_entry(op, x, y);
            })) return shift;
    }
    (void)zip::broadcast_shape(a, b, name);

    const DataType type_a = a.get_data_type(), type_b = b.get_data_type();
    const DataType res_dtype = bounded != DataType::UNKNOWN ? bounded : promotion::resolve(bop, type_a, type_b).result_dtype;
    // A half / single operand whose view rounds its values, read into a wider result: its rounded
    // values, written out first (a widening read would carry the unrounded product: float16
    // (3 * h) + float32 would be 415.125 where 3 * h is 415).
    {
        const bool ra = view_rounds_values(a) && type_a != res_dtype, rb = view_rounds_values(b) && type_b != res_dtype;
        if (ra || rb) {
            const std::unique_ptr<MatrixBase> wa = ra ? convert_operand(a, type_a, Keep::Structure) : nullptr;
            const std::unique_ptr<MatrixBase> wb = rb ? convert_operand(b, type_b, Keep::Structure) : nullptr;
            return elementwise_entry(op, wa ? *wa : a, wb ? *wb : b, bounded);
        }
    }
    // Integer results past int64 (uint64 from 2^63): the exact 64-bit loop (a plain loop, not a
    // kernel family; dense result).
    if (res_dtype == DataType::UINT64 && op != Ew::Div) {
        const auto ra = int_range(a), rb = int_range(b);
        if (!ra || !rb) throw std::logic_error(std::string(name) + ": an integer operand without a value range");
        const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
        const int128 top = std::numeric_limits<int64_t>::max();
        if (ra->hi > top || rb->hi > top || r.hi > top)
            return checked_int64_structured(op, a, b, past64_signed(r, res_dtype), name, r);
    }
    // A bool product is an AND (the zip family writes its words; any structure, broadcasting).
    if (op == Ew::Mul && res_dtype == DataType::BIT && bounded == DataType::UNKNOWN)
        return bitwise(a, b, BitwiseOp::And);
    const auto rs = zip::result_class(algebra[static_cast<int>(op)], a, b, res_dtype,
                                      [op](const MatrixBase& x, const MatrixBase& y) { return elementwise_entry(op, x, y); });

    static constexpr detail::Arith ariths[] = {detail::Arith::Add, detail::Arith::Sub, detail::Arith::Mul, detail::Arith::Div};
    const DataType compute = promotion::compute_dtype_for(res_dtype, res_dtype, promotion::Compute::Arithmetic);
    auto result = zip::run(name, a, b, res_dtype, rs, [&](const MatrixBase& x, const MatrixBase& y, MatrixBase& out) {
        detail::zip_arithmetic(ariths[static_cast<int>(op)], x, y, out, compute);
    });
    // A structural zero times anything is 0 (documented rule; Differences from NumPy), but a kernel
    // reads it as a stored 0, so 0 * inf = nan where the other operand holds inf / nan: an
    // antisymmetric operand's diagonal, a strict triangle's or causal matrix's
    // diagonal against a diagonal or identity holding inf / nan (a diagonal result), and an
    // upper times a lower triangle (a dense result, every structural position). The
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
            read_diagonal(*result, d.data());
            for (uint64_t i = 0; i < k; ++i)
                if (std::isnan(d[i].real()) || std::isnan(d[i].imag())) result->set_element_as_double(i, i, 0.0);
        }
        // A dense result with an operand whose structural zeros are off the diagonal (upper *
        // lower, a lower triangle times a dense matrix, a rectangular identity).
        auto off_diagonal = [](const StructuralRule& r) {
            return r.kind == StructuralRule::Triangle || r.kind == StructuralRule::OffDiagonal;
        };
        if (((ua && off_diagonal(sra)) || (ub && off_diagonal(srb))) && result->get_structure() == Structure::DENSE) {
            const uint64_t rows = result->rows(), cols = result->cols();
            std::vector<std::complex<double>> row(cols);
            for (uint64_t i = 0; i < rows; ++i) {
                read_rows(*result, i, i + 1, row.data());
                for (uint64_t j = 0; j < cols; ++j)
                    if ((std::isnan(row[j].real()) || std::isnan(row[j].imag())) && structural(i, j))
                        result->set_element_as_double(i, j, 0.0);
            }
        }
    }
    return result;
}
}  // namespace

namespace {
// Lazy element-wise results (LAZY.md L3.4, L5): A + B, A - B and A * B of one shape, at least 2^16
// elements, returned as the eager result's class with pending storage (pending_result): the first
// read of the elements computes them by elementwise_entry, once; a matrix-vector product reads
// the terms of a sum instead (MatVec.cpp: (A + B) x = A x + B x, nothing n x n written), an axis
// sum through it, and a routine reading the storage by panels the operands' rows where they share
// the result's storage (elementwise_rows: (S + S) @ v, sum(S * S) of a packed file, one pass). The
// planner covers the results that are the zip family's (no closure, no shortcut by structure): two
// whole operands of one class, dense, triangles or of the symmetric family, either transposed
// (A - A.T: the eager result's class, antisymmetric there), both of float32 / float64 / complex
// dtypes, or both integer (bool with an integer: a causal C + 2 C), the dtype by the value bounds
// as the eager entry's (bounded_elementwise; their extremes, which a causal matrix answers from
// its bit count). Not inside an in-place operator or `out=` (a destination is written now). A pure
// function of the expression and the operands' values (LAZY.md §3 rule 1).
using EwOp = ElementwiseRecipe::Op;

std::unique_ptr<MatrixBase> lazy_zip(Ew op, const MatrixBase& a, const MatrixBase& b) {
    if (!lazy_enabled().load() || core::Destination::open() || op == Ew::Div) return nullptr;
    const uint64_t m = a.rows(), n = a.cols();
    if (b.rows() != m || b.cols() != n || std::min(m, n) < 16 || m * n < (uint64_t{1} << 16)) return nullptr;
    const Structure st = a.get_structure();
    auto whole = [st](const MatrixBase& x) {
        return x.get_structure() == st && !x.is_subview() && !cls::lazy_closure(x);
    };
    if ((st != Structure::DENSE && st != Structure::TRIANGULAR && !is_symmetric_family(st)) || !whole(a) || !whole(b))
        return nullptr;
    // The eager entry's orientation rule (A.T - B.T is (A - B).T): the same result of the transposes.
    if (zip::runs_transposed(a, b, algebra[static_cast<int>(op)].absorbs)) {
        auto t = lazy_zip(op, *a.transpose(), *b.transpose());
        return t ? t->transpose() : nullptr;
    }
    const int depth = 1 + std::max(recipe_depth(a), recipe_depth(b));
    if (depth > 8) return nullptr;  // deep trees are computed now (LAZY.md §7)
    const promotion::BinaryOp bop = op == Ew::Add   ? promotion::BinaryOp::Add
                                    : op == Ew::Sub ? promotion::BinaryOp::Subtract
                                                    : promotion::BinaryOp::ElementwiseMultiply;
    const DataType da = a.get_data_type(), db = b.get_data_type();
    DataType dt = promotion::resolve(bop, da, db).result_dtype;
    auto integer = [](DataType d) { return d != DataType::UINT64 && (is_int_dtype(d) || d == DataType::BIT); };
    if (lazy_float(da) && lazy_float(db)) {
        if (!lazy_float(dt)) return nullptr;
    } else if (integer(da) && integer(db) && (da != DataType::BIT || db != DataType::BIT) && is_int_dtype(dt)) {
        // Its dtype now would take a scan of an operand: computed now instead, the operands
        // measured on the result's own read (bounded_elementwise; one pass, not a scan and then
        // the result's: catalog 558).
        if (measures_extremes(a, true) || measures_extremes(b, true)) return nullptr;
        const auto ra = int_range(a), rb = int_range(b);
        if (!ra || !rb) return nullptr;
        const IntRange r = op == Ew::Add ? range_add(*ra, *rb) : op == Ew::Sub ? range_sub(*ra, *rb) : range_mul(*ra, *rb);
        const auto bounded = bounded_int_dtype(r, dt);
        if (!bounded || *bounded == DataType::UINT64) return nullptr;
        dt = *bounded;
    } else {
        return nullptr;
    }
    const auto rs = zip::result_class(algebra[static_cast<int>(op)], a, b, dt,
                                      [op](const MatrixBase& x, const MatrixBase& y) { return elementwise_entry(op, x, y); });
    auto recipe = std::make_shared<ElementwiseRecipe>();
    recipe->a = keep_operand(a);
    recipe->b = keep_operand(b);
    recipe->op = op == Ew::Add ? EwOp::Add : op == Ew::Sub ? EwOp::Sub : EwOp::Mul;
    recipe->depth = depth;
    auto out = pending_result(std::move(recipe), rs.structure, dt, m, n, rs.has_diagonal, "lazy element-wise",
                              [](const ElementwiseRecipe& r) {
                                  return elementwise_entry(r.op == EwOp::Add ? Ew::Add : r.op == EwOp::Sub ? Ew::Sub : Ew::Mul,
                                                           *r.a, *r.b);
                              });
    debug_trace::set_last(op == Ew::Mul ? "lazy.multiply" : "lazy.sum");
    return out;
}

uint64_t element_bytes(DataType d) {
    return visit_dtype(d, [](auto t) -> uint64_t { return sizeof(typename decltype(t)::type); });
}

// Whether x's storage gives its logical values where `like` (of dtype dt) holds its own: whole
// (no transpose or window; a factor and a conjugation are read through, the value reader's
// rule), laid out as `like` (dense of one shape; the symmetric family; a triangle storing the same
// diagonal), of dt or of a dtype of its kind that dt holds exactly (an integer one for an integer
// dt: int8 + int8 as int16; float32 for float64), or for a cast (`cast`) of any dtype the cast
// into dt reads (integers, float16, float32 / float64, complex into complex). A pending x: its
// own rows made so too.
bool plain_view(const MatrixBase& x) {
    return x.get_scalar() == std::complex<double>(1.0, 0.0) && !(x.is_conjugated() && is_complex_dtype(x.get_data_type()));
}

bool same_storage(const MatrixBase& x, const MatrixBase& like, DataType dt, bool cast = false) {
    const Structure sx = x.get_structure(), sl = like.get_structure();
    const DataType dx = x.get_data_type();
    const bool holds = cast ? dx != DataType::BIT && lazy_float(dt) &&
                                  (!is_complex_dtype(dx) || is_complex_dtype(dt))
                            : dx == dt || (is_int_dtype(dx) && is_int_dtype(dt) && element_bytes(dx) < element_bytes(dt)) ||
                                  (dx == DataType::FLOAT32 && (dt == DataType::FLOAT64 || dt == DataType::COMPLEX128)) ||
                                  (dx == DataType::COMPLEX64 && dt == DataType::COMPLEX128) ||
                                  (dx == DataType::FLOAT64 && dt == DataType::COMPLEX128) ||
                                  (dx == DataType::FLOAT32 && dt == DataType::COMPLEX64);
    if (!holds || x.rows() != like.rows() || x.cols() != like.cols() || x.is_subview() || x.is_transposed() ||
        cls::bit_view(x) || cls::closure(x) || !x.shared_mapper())
        return false;
    if (x.shared_mapper()->is_pending() && (!plain_view(x) || !elementwise_rows(x))) return false;
    if (sl == Structure::DENSE) return sx == Structure::DENSE;
    if (x.rows() != x.cols()) return false;
    if (is_symmetric_family(sl)) return is_symmetric_family(sx);
    return sl == Structure::TRIANGULAR && sx == Structure::TRIANGULAR && cls::stored_diagonal(x) == cls::stored_diagonal(like);
}

// One element of the result in T (the eager zip / map family's operation in the result's dtype).
template <typename T>
void rows_op(EwOp op, const T* x, const T* y, T* out, uint64_t len) {
    using R = rules::Rules<T>;
    switch (op) {
        case EwOp::Add: for (uint64_t k = 0; k < len; ++k) out[k] = R::add(x[k], y[k]); break;
        case EwOp::Sub: for (uint64_t k = 0; k < len; ++k) out[k] = R::sub(x[k], y[k]); break;
        case EwOp::Mul: for (uint64_t k = 0; k < len; ++k) out[k] = R::mul(x[k], y[k]); break;
        case EwOp::Abs:
            if constexpr (rules::Rules<T>::is_real) for (uint64_t k = 0; k < len; ++k) out[k] = std::fabs(x[k]);
            else throw std::logic_error("make_rows: abs of this dtype");
            break;
        case EwOp::Cast: throw std::logic_error("make_rows: a cast is read converted, never combined");
    }
}

// The element types make_rows computes in, and the operand types it reads them from (same_storage
// says which pairs an operation reads; values::logical_span reads them, the view rule applied).
template <typename T>
constexpr bool kRowsType = rules::is_blas_v<T> || (rules::Rules<T>::is_int && !std::is_same_v<T, bool>);
template <typename X, typename T>
constexpr bool kRowsFrom = kRowsType<T> && !rules::Rules<X>::is_bool && !(rules::Rules<X>::is_half && rules::Rules<X>::is_complex) &&
                           (!rules::Rules<X>::is_complex || rules::Rules<T>::is_complex);
// rows with m's storage: its size, and its packed rows' offsets.
std::optional<ElementwiseRows> with_storage(const MatrixBase& m, ElementwiseRows rows) {
    if (m.get_structure() == Structure::DENSE) {
        rows.bytes = m.rows() * m.cols() * element_bytes(rows.dtype);
    } else {
        rows.layout = cls::expect<TriangularMatrixBase>(m).layout();
        if (!rows.layout) return std::nullopt;
        rows.bytes = rows.layout->size_in_bytes;
    }
    return rows;
}
}  // namespace

std::optional<ElementwiseRows> elementwise_rows(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending() || m.is_subview()) return std::nullopt;
    const auto r = std::dynamic_pointer_cast<const ElementwiseRecipe>(mp->recipe());
    const DataType dt = m.get_data_type();
    const bool map = r && (r->op == EwOp::Abs || r->op == EwOp::Cast);
    if (!r || !(lazy_float(dt) || (is_int_dtype(dt) && !map)) || map != !r->b) return std::nullopt;
    // (m's class as stored: its own view is the reader's.)
    const auto stored = m.clone();
    auto* plain = static_cast<MatrixBase*>(stored.get());
    plain->set_transposed(false);
    if (!same_storage(*r->a, *plain, dt, r->op == EwOp::Cast) || (r->b && !same_storage(*r->b, *plain, dt))) return std::nullopt;
    ElementwiseRows out{r->a, r->b, r->op, dt, 0, nullptr};
    return with_storage(m, out);
}

std::optional<ElementwiseRows> view_rows(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || mp->is_pending() || m.is_subview() || !lazy_float(m.get_data_type()) || cls::bit_view(m) || cls::closure(m))
        return std::nullopt;
    auto c = m.clone();
    std::shared_ptr<MatrixBase> stored(static_cast<MatrixBase*>(c.release()));
    stored->set_transposed(false);
    return with_storage(m, ElementwiseRows{std::move(stored), nullptr, EwOp::Cast, m.get_data_type(), 0, nullptr});
}

// An operand's scratch for a panel: its size rounded up to 16 MiB, so the panels of one pass
// (about 64 MiB each, a little more or less) take the same pooled block again.
static uint64_t scratch_bytes(uint64_t bytes) {
    constexpr uint64_t kStep = uint64_t{16} << 20;
    return (bytes + kStep - 1) / kStep * kStep;
}

// The byte of x's storage (an operand of s) where s's byte b (a row's first, or the end) is: the
// same in its dtype; else the same element (dense) or row (packed rows of another element size:
// their own offsets and padding).
static uint64_t own(const ElementwiseRows& s, const MatrixBase& x, uint64_t b) {
    const uint64_t e = element_bytes(s.dtype), ex = element_bytes(x.get_data_type());
    if (ex == e || b == 0 || !s.layout) return b / e * ex;
    const auto& off = s.layout->row_offsets;
    const uint64_t i = b >= s.bytes ? off.size() : std::lower_bound(off.begin(), off.end(), b) - off.begin();
    return access::packed_layout(cls::expect<TriangularMatrixBase>(x), ex, nullptr, x.require_mapper()->get_data_size(), false).offset(i);
}

// The files s's bytes between the boundaries `at` are read from (a pending operand's own, in turn).
static void inputs_of(const ElementwiseRows& s, const std::vector<uint64_t>& at, std::vector<io::MadeInput>& out) {
    for (const MatrixBase* x : {s.a.get(), s.b.get()}) {
        if (!x) continue;
        std::vector<uint64_t> in(at.size());
        for (size_t k = 0; k < at.size(); ++k) in[k] = own(s, *x, at[k]);
        if (x->shared_mapper()->is_pending()) {
            if (const auto inner = elementwise_rows(*x)) inputs_of(*inner, in, out);
            continue;
        }
        const MemoryMapper* m = x->require_mapper();
        const auto* base = static_cast<const char*>(m->get_data());
        if (!x->is_file_backed() || std::any_of(out.begin(), out.end(), [&](const io::MadeInput& i) { return i.bytes.base == base; }))
            continue;  // (one storage twice, S + S: walked once)
        out.push_back({io::pitched_rows(base, m->get_data_size(), 1, true), std::move(in), core::choose_read_route(*m)});
    }
}

void make_rows(const ElementwiseRows& s, uint64_t from, uint64_t to, void* out, const std::vector<io::HeldBytes>& held) {
    if (to <= from) return;
    visit_dtype(s.dtype, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (kRowsType<T>) {
            // An operand's elements of bytes [from, to) in T: its storage, or made into dest or
            // scratch (pending: its own rows; stored in another dtype: read converted).
            auto operand = [&](const MatrixBase& x, std::optional<core::PoolScratch<char>>& buf, T* dest) -> const T* {
                const DataType dx = x.get_data_type();
                const uint64_t lo = own(s, x, from), hi = own(s, x, to);
                const bool as_is = dx == s.dtype && !dest && plain_view(x);
                std::optional<core::PoolScratch<char>> made;
                auto& raw = as_is ? buf : made;
                const char* src = nullptr;
                if (const auto inner = x.shared_mapper()->is_pending() ? elementwise_rows(x) : std::nullopt) {
                    raw.emplace(scratch_bytes(hi - lo));
                    make_rows(*inner, lo, hi, raw->get(), held);
                    src = raw->get();
                } else {
                    src = io::held_at(held, static_cast<const char*>(x.require_mapper()->get_data()), lo, hi);
                }
                if (as_is) return reinterpret_cast<const T*>(src);
                T* d = dest;
                if (!d) {
                    buf.emplace(scratch_bytes(to - from));
                    d = reinterpret_cast<T*>(buf->get());
                }
                visit_dtype(dx, [&](auto xt) {
                    using X = typename decltype(xt)::type;
                    if constexpr (kRowsFrom<X, T>) {
                        const X* p = reinterpret_cast<const X*>(src);
                        const std::complex<double> f = x.get_scalar();
                        const bool conj = x.is_conjugated();
                        if (!s.layout || sizeof(X) == sizeof(T)) {  // the same elements
                            ParallelForRange(0, (to - from) / sizeof(T), [&](size_t k0, size_t k1) {
                                values::logical_span<T>(p + k0, 1, d + k0, k1 - k0, f, conj);
                            }, 1 << 14);
                            return;
                        }
                        const auto& off = s.layout->row_offsets;
                        const uint64_t r0 = std::lower_bound(off.begin(), off.end(), from) - off.begin();
                        const uint64_t r1 = to >= s.bytes ? off.size() : std::lower_bound(off.begin(), off.end(), to) - off.begin();
                        // x's rows r0.. at src (lo: its row r0's offset)
                        const access::Layout Lx =
                            access::packed_layout(cls::expect<TriangularMatrixBase>(x), sizeof(X), nullptr, 0, false).rebased(src, r0);
                        ParallelFor(r0, r1, [&](size_t i) {
                            const access::Layout::Row q = Lx.stored_row(i);
                            T* o = reinterpret_cast<T*>(reinterpret_cast<char*>(d) + (off[i] - from));
                            values::logical_span<T>(reinterpret_cast<const X*>(q.ptr), 1, o, q.last - q.first, f, conj);
                        });
                    } else {
                        throw std::logic_error("make_rows: an operand dtype it does not read");
                    }
                });
                return d;
            };
            T* o = static_cast<T*>(out);
            if (s.op == EwOp::Cast) {  // (read converted straight into out)
                std::optional<core::PoolScratch<char>> unused;
                operand(*s.a, unused, o);
            } else {
                std::optional<core::PoolScratch<char>> ba, bb;
                const T* x = operand(*s.a, ba, nullptr);
                // (One storage twice, S + S: read once.)
                const bool twice = s.b && s.b->shared_mapper() == s.a->shared_mapper() && s.b->get_data_type() == s.a->get_data_type() &&
                               s.b->get_scalar() == s.a->get_scalar() && s.b->is_conjugated() == s.a->is_conjugated();
                const T* y = s.b && !twice ? operand(*s.b, bb, nullptr) : x;
                ParallelForRange(0, (to - from) / sizeof(T), [&](size_t k0, size_t k1) {
                    rows_op<T>(s.op, x + k0, y + k0, o + k0, k1 - k0);
                }, 1 << 14);
            }
        } else {
            throw std::logic_error("make_rows: not a dtype of element-wise rows");
        }
    });
}

io::MadeRows made_rows(const ElementwiseRows& s) {
    return {[](const void* c, uint64_t from, uint64_t to, void* out, const std::vector<io::HeldBytes>& held) {
                make_rows(*static_cast<const ElementwiseRows*>(c), from, to, out, held);
            },
            [](const void* c, const std::vector<uint64_t>& at) {
                std::vector<io::MadeInput> out;
                inputs_of(*static_cast<const ElementwiseRows*>(c), at, out);
                return out;
            },
            &s};
}

std::unique_ptr<MatrixBase> add(const MatrixBase& a, const MatrixBase& b) {
    if (auto out = lazy_zip(Ew::Add, a, b)) return out;
    return elementwise_entry(Ew::Add, a, b);
}

std::unique_ptr<MatrixBase> subtract(const MatrixBase& a, const MatrixBase& b) {
    if (auto out = lazy_zip(Ew::Sub, a, b)) return out;
    return elementwise_entry(Ew::Sub, a, b);
}

std::unique_ptr<MatrixBase> elementwise_multiply(const MatrixBase& a, const MatrixBase& b) {
    if (auto out = lazy_zip(Ew::Mul, a, b)) return out;
    return elementwise_entry(Ew::Mul, a, b);
}

std::unique_ptr<MatrixBase> elementwise_divide(const MatrixBase& a, const MatrixBase& b) {
    return elementwise_entry(Ew::Div, a, b);
}

}  // namespace pycauset
