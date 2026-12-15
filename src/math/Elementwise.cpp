// The element-wise entry of LinearAlgebra.hpp (add, subtract, multiply, divide of two matrices): rules, then the zip family.
#include "LinearAlgebraShared.hpp"

namespace pycauset {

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
// A^T / B^T is read in the storage order of the column-stored triangles (row by row would be
// several times slower) and from bits transposed in blocks.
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
    // (Reading A.T down its columns would be far slower.)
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
// included). No packed copy of the result is made.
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

// The one entry of the four element-wise operations (defined below).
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
        // A diagonal is its own transpose (T.T * D is diagonal whatever the values).
        if (rs.structure == Structure::DIAGONAL) return pack_as(*r, rs.structure, rs.has_diagonal);
        if (rs.structure != Structure::TRIANGULAR) return r;
        return pack_as(*r->transpose(), rs.structure, rs.has_diagonal)->transpose();
    }
    const auto rs = structure::resolve_result_structure(bop, a, b, r->get_data_type());
    if (rs.structure == Structure::DENSE || rs.structure == Structure::IDENTITY) return r;
    return pack_as(*r, rs.structure, rs.has_diagonal);
}

// The exact 64-bit loop for operands whose result the structure rules make diagonal (D + D,
// D * X): the n diagonal values of each as a 1 x n row, the loop on them, a diagonal result (the
// dense loop reads and writes n x n). Anything else: the dense loop, then the class.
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

// Value bounds (integer arithmetic never wraps silently). For
// integer operands the result's exact range (the operands' extremes, interval arithmetic)
// chooses the dtype: NumPy's when it holds the range (the usual path, nullptr here), otherwise
// the smallest wider one (ValueBounds.hpp), the operands converted to it first (their extremes
// carry over). Past 64 bits: computed exactly per element in int64 / uint64, OverflowError on an
// actual overflow. bool + bool counting keeps its int32.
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
        // int64, structure kept, so the structure rules apply (D * X, S + S, U + U are as structured with a uint64
        // operand as with an int64 one).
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

// The one entry of the four element-wise operations (four copies of this body).
// Shortcuts by structure first (a transposed pair, an identity operand, a causal closure
// C +- C^T, bool counts / AND on the packed words); then the result's dtype and structure from
// the resolvers, and the kernel. Division is not structure-preserving (0 / 0 off a triangle):
// its result is dense. `bounded`: the value-bounds dtype bounded_elementwise chose (UNKNOWN:
// decide here).
std::unique_ptr<MatrixBase> elementwise_entry(Ew op, const MatrixBase& a, const MatrixBase& b, const std::string& result_file,
                                              DataType bounded) {
    static constexpr const char* names[] = {"add", "subtract", "elementwise_multiply", "elementwise_divide"};
    static constexpr promotion::BinaryOp bops[] = {promotion::BinaryOp::Add, promotion::BinaryOp::Subtract,
                                                   promotion::BinaryOp::ElementwiseMultiply, promotion::BinaryOp::Divide};
    const char* name = names[static_cast<int>(op)];
    const promotion::BinaryOp bop = bops[static_cast<int>(op)];
    // Two bool (or bool and signed integer) diagonals or identities whose result is diagonal: the
    // op on their n diagonal values (1 x n rows), stored as a diagonal (not n x n bits packed
    // again: quadratic).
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
    // A half / single operand whose view rounds its values, read into a wider result: its rounded
    // values, written out first (a widening read would carry the unrounded product: float16
    // (3 * h) + float32 would be 415.125 where 3 * h is 415).
    {
        const bool ra = view_rounds_values(a) && type_a != res_dtype, rb = view_rounds_values(b) && type_b != res_dtype;
        if (ra || rb) {
            const std::unique_ptr<MatrixBase> wa = ra ? convert(a, type_a, Keep::Structure) : nullptr;
            const std::unique_ptr<MatrixBase> wb = rb ? convert(b, type_b, Keep::Structure) : nullptr;
            return elementwise_entry(op, wa ? *wa : a, wb ? *wb : b, result_file, bounded);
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
            return checked_int64_structured(op, bop, a, b, past64_signed(r, res_dtype), name, r);
    }
    Structure res_mtype = Structure::DENSE;
    bool has_diagonal = false;
    {
        // (Division too: symmetric / symmetric and antisymmetric / antisymmetric are symmetric.)
        const auto res_shape = structure::resolve_result_structure(bop, a, b, res_dtype);
        res_mtype = res_shape.structure;
        has_diagonal = res_shape.has_diagonal;
    }
    // A bool product is an AND (the zip family writes its words; any structure, broadcasting).
    if (op == Ew::Mul && res_dtype == DataType::BIT && bounded == DataType::UNKNOWN && result_file.empty())
        return bitwise(a, b, BitwiseOp::And);

    std::unique_ptr<MatrixBase> result;
    {
        // A dense result is written completely by the kernel: no zeroing.
        std::optional<UninitializedStorage> u;
        if (res_mtype == Structure::DENSE && res_dtype != DataType::BIT && result_file.empty()) u.emplace();
        result = ObjectFactory::create_matrix(out_rows, out_cols, res_dtype, res_mtype, result_file, MatrixOptions{has_diagonal});
    }
    // The normaliser: a window of a structured class written out; a view over causal bits kept
    // (the zip family reads its bits) unless it is transposed.
    auto keep_views = [](const MatrixBase& m) { return m.get_structure() != Structure::DENSE && !m.is_transposed(); };
    const Operand oa = rows_operand(a, keep_views(a)), ob = rows_operand(b, keep_views(b));
    static constexpr detail::Arith ariths[] = {detail::Arith::Add, detail::Arith::Sub, detail::Arith::Mul, detail::Arith::Div};
    detail::zip_arithmetic(ariths[static_cast<int>(op)], *oa, *ob, *result,
                           promotion::compute_dtype_for(res_dtype, res_dtype, promotion::Compute::Arithmetic));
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
            const bool bulk = read_diagonal(*result, d.data());
            for (uint64_t i = 0; i < k; ++i) {
                const std::complex<double> z = bulk ? d[i] : result->get_element_as_complex(i, i);
                if (std::isnan(z.real()) || std::isnan(z.imag())) result->set_element_as_double(i, i, 0.0);
            }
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

}  // namespace pycauset
