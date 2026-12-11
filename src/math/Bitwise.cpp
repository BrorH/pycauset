// Bitwise operations for every structure and view (review: Adding Operations protocol).
//
//   entry:      bitwise(a, b, op), bitwise_not(a)
//   result:     bool op bool -> bool; integers: NumPy's promotion (promotion::resolve Add)
//   normaliser: bool result -> plain DenseMatrix<bool> operands (write_out otherwise);
//               integer result -> DenseMatrix<r> operands (convert, the shared typed reader)
//   kernels:    words of packed bits (64 elements per operation); one flat loop per integer T
// Before: only dense bool matrices had & | ^ (every integer dtype and every structure raised),
// and ~ went through per-class methods.
#include <array>
#include "pycauset/math/Bitwise.hpp"

#include <algorithm>
#include <cstring>
#include <atomic>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/TileRead.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {
namespace {


void require_bitwise_dtype(DataType d, const char* what) {
    if (d != DataType::BIT && !is_int_dtype(d)) {
        throw dtype_error(std::string(what) + " is defined for bool and integer dtypes (got " + dtype_name(d) + ")");
    }
}

// A plain bit matrix whose storage words can be combined directly (no view, full span).
bool plain_bits(const MatrixBase& m) {
    const auto* b = dynamic_cast<const DenseMatrix<bool>*>(&m);
    return b != nullptr && is_plain(m) && m.rows() == m.base_rows() && m.cols() == m.base_cols();
}

template <typename T>
T apply_op(BitwiseOp op, T x, T y) {
    switch (op) {
        case BitwiseOp::And: return static_cast<T>(x & y);
        case BitwiseOp::Or: return static_cast<T>(x | y);
        default: return static_cast<T>(x ^ y);
    }
}

using tile::bulk_readable;
using tile::plain_dense;
using tile::read_tile;

template <typename T>
std::unique_ptr<MatrixBase> int_bitwise(const MatrixBase& a, const MatrixBase& b, BitwiseOp op, DataType r) {
    // Plain dense operands are read in place; other bulk-readable ones a tile of rows at a
    // time; the rest (other element types, views) written out once as before.
    const bool pa = plain_dense<T>(a), pb = plain_dense<T>(b);
    const bool ta = !pa && bulk_readable<T>(a), tb = !pb && bulk_readable<T>(b);
    std::unique_ptr<MatrixBase> ha = (pa || ta) ? nullptr : convert(a, r);
    std::unique_ptr<MatrixBase> hb = (pb || tb) ? nullptr : convert(b, r);
    const T* x = ta ? nullptr : static_cast<const DenseMatrix<T>&>(ha ? *ha : a).data();
    const T* y = tb ? nullptr : static_cast<const DenseMatrix<T>&>(hb ? *hb : b).data();
    std::unique_ptr<DenseMatrix<T>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseMatrix<T>>(a.rows(), a.cols(), std::string());
    }
    T* z = out->data();
    const uint64_t rows = a.rows(), cols = a.cols();
    debug_trace::set_last("cpu.bitwise.int");
    // The operator chosen outside the loop: a switch per element kept it scalar.
    auto run = [&](auto f) {
        const uint64_t tile = std::clamp<uint64_t>(rows / 32, 1, 32);
        std::atomic<bool> ok{true};
        ParallelFor(0, (rows + tile - 1) / tile, [&](size_t t) {
            const uint64_t r0 = t * tile, r1 = std::min(rows, r0 + tile), len = (r1 - r0) * cols;
            std::unique_ptr<T[]> bx, by;
            const T* xs = x ? x + r0 * cols : nullptr;
            const T* ys = y ? y + r0 * cols : nullptr;
            if (!xs) { bx.reset(new T[len]); if (!read_tile<T>(a, r0, r1, bx.get())) { ok = false; return; } xs = bx.get(); }
            if (!ys) { by.reset(new T[len]); if (!read_tile<T>(b, r0, r1, by.get())) { ok = false; return; } ys = by.get(); }
            const T* __restrict xr = xs;
            const T* __restrict yr = ys;
            T* __restrict zr = z + r0 * cols;
            for (uint64_t i = 0; i < len; ++i) zr[i] = static_cast<T>(f(xr[i], yr[i]));
        });
        if (!ok) throw std::logic_error("bitwise: a bulk-readable operand could not be read");
    };
    switch (op) {
        case BitwiseOp::And: run([](T p, T q) { return p & q; }); break;
        case BitwiseOp::Or: run([](T p, T q) { return p | q; }); break;
        default: run([](T p, T q) { return p ^ q; }); break;
    }
    return out;
}

// m repeated to rows x cols along its length-1 axes (NumPy broadcasting), dense, m's dtype. Row by
// row in bulk: a fill for a repeated element, a copy for a repeated row (a scalar operand of
// A & 3 went through set() per element: 0.26 s at n = 4000, NumPy 0.015 s).
std::unique_ptr<MatrixBase> broadcast_copy(const MatrixBase& m, uint64_t rows, uint64_t cols) {
    const DataType dt = m.get_data_type();
    const bool r1 = m.rows() == 1, c1 = m.cols() == 1;
    if (dt == DataType::BIT) {
        const auto h = write_out(m);
        const auto& s = static_cast<const DenseMatrix<bool>&>(*h);
        auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
        const uint64_t ws = s.stride_bytes() / 8, wo = out->stride_bytes() / 8, words = (cols + 63) / 64;
        const uint64_t* sp = s.data();
        uint64_t* op = out->data();
        ParallelFor(0, rows, [&](size_t i) {
            const uint64_t* srow = sp + (r1 ? 0 : i) * ws;
            uint64_t* orow = op + i * wo;
            if (c1) {
                const uint64_t fill = (srow[0] & 1u) ? ~uint64_t{0} : 0;
                for (uint64_t w = 0; w < words; ++w) orow[w] = fill;
                if (cols % 64) orow[words - 1] &= (uint64_t{1} << (cols % 64)) - 1;  // padding stays zero
            } else {
                std::memcpy(orow, srow, words * 8);
            }
        });
        return out;
    }
    const auto h = convert(m, dt);
    return visit_dtype(dt, [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> && !is_storage_tier_element_v<T>) {
            const auto& s = static_cast<const DenseMatrix<T>&>(*h);
            std::unique_ptr<DenseMatrix<T>> out;
            {
                UninitializedStorage u;  // every element is written below
                out = std::make_unique<DenseMatrix<T>>(rows, cols, std::string());
            }
            const T* sp = s.data();
            T* op = out->data();
            const uint64_t sc = s.cols();
            ParallelFor(0, rows, [&](size_t i) {
                const T* srow = sp + (r1 ? 0 : i) * sc;
                T* orow = op + i * cols;
                if (c1) std::fill(orow, orow + cols, srow[0]);
                else std::memcpy(orow, srow, cols * sizeof(T));
            });
            return out;
        } else {
            throw std::logic_error("bitwise broadcast: not an integer dtype");
        }
    });
}

}  // namespace

// The structure of a & | ^ result (every result but bit triangle with bit
// triangle was dense). & is zero where either operand is (the product's rules), | and ^ where
// both are (the sum's rules, A | A^T symmetric included). Bitwise operations are not odd
// functions, so an antisymmetric operand gives no symmetry (a & b at (j, i) is (-a) & (-b)).
// With a scalar k (a 1 x 1 operand): any element-wise function keeps a symmetric matrix
// symmetric; & k, | 0 and ^ 0 keep zeros zero (a triangle, a diagonal); | 0 and ^ 0 are the
// identity (an antisymmetric matrix too). The result is computed dense and packed.
static structure::ResultStructure bitwise_structure(const MatrixBase& a, const MatrixBase& b, BitwiseOp op, DataType r) {
    using S = Structure;
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa != sb) {
        const MatrixBase& m = sa ? b : a;
        const int64_t k = static_cast<int64_t>((sa ? a : b).get_element_as_complex(0, 0).real());
        const bool identity = op != BitwiseOp::And && k == 0;
        const bool keeps_zero = op == BitwiseOp::And || identity;
        const S st = m.get_structure();
        S out = S::DENSE;
        bool diag = false;
        if (st == S::SYMMETRIC) out = S::SYMMETRIC;
        else if (st == S::ANTISYMMETRIC && identity) out = S::ANTISYMMETRIC;
        else if (st == S::TRIANGULAR && !m.is_transposed() && keeps_zero) {
            out = S::TRIANGULAR;
            diag = dynamic_cast<const TriangularMatrixBase&>(m).has_diagonal();
        } else if ((st == S::DIAGONAL || st == S::IDENTITY) && keeps_zero) out = S::DIAGONAL;
        // (bool results too: a causal matrix & True is the causal matrix, packed bits.)
        if (out == S::DENSE || !is_offered(out, r) || m.rows() != m.cols()) return {};
        return {out, diag};
    }
    // The resolver's rules, asked for a writable dtype: its "bit is not writable" is about the
    // element-wise kernels, and this result is computed dense and packed (C & ~(C2 > 0), the links,
    // is a bool triangle). Then the structure must exist for the result dtype.
    auto res = structure::resolve_result_structure(
        op == BitwiseOp::And ? promotion::BinaryOp::ElementwiseMultiply : promotion::BinaryOp::Add, a, b,
        r == DataType::BIT ? DataType::INT8 : r);
    const bool anti = a.get_structure() == S::ANTISYMMETRIC || b.get_structure() == S::ANTISYMMETRIC;
    if (res.structure == S::ANTISYMMETRIC || (res.structure == S::SYMMETRIC && anti)) return {};
    if (res.structure != S::DENSE && !is_offered(res.structure, r)) return {};
    return res;
}

static std::unique_ptr<MatrixBase> bitwise_dense(const MatrixBase& a, const MatrixBase& b, BitwiseOp op);

// The structure rule's kernel (as the packed path of + - * in CpuElementwise): when the result
// keeps a packed structure (triangle, symmetric, diagonal) and every matrix operand is stored in
// that class with the result's element type and layout, read as stored (no factor, window or
// conjugation; a triangle not transposed), the op runs over the stored elements; a 1 x 1
// operand is a constant. An operand of the structure in another dtype (or an identity for a
// diagonal result) is converted once, keeping its structure. Computed dense and packed, a
// symmetric | symmetric took 3x NumPy's dense time (atlas timing). Null otherwise.
template <typename C>
static const C* stored_as(const MatrixBase& m, const MatrixBase& like) {
    const auto* c = dynamic_cast<const C*>(&m);
    // (Integer and bool values: a conjugation flag changes nothing.)
    if (!c || m.get_structure() != like.get_structure() || m.is_subview() ||
        m.get_scalar() != std::complex<double>(1.0, 0.0))
        return nullptr;
    if (m.get_structure() != Structure::SYMMETRIC && m.is_transposed()) return nullptr;  // a lower triangle; -A
    if constexpr (requires { c->has_diagonal(); }) {
        if (c->has_diagonal() != static_cast<const C&>(like).has_diagonal()) return nullptr;
    }
    if (c->require_mapper()->get_data_size() != like.require_mapper()->get_data_size()) return nullptr;
    return c;
}

template <typename T, typename C>
static std::unique_ptr<MatrixBase> packed_run(const MatrixBase& a, const MatrixBase& b, BitwiseOp op, DataType r,
                                              const structure::ResultStructure& rs) {
    auto res = ObjectFactory::create_matrix(a.rows() == 1 && a.cols() == 1 ? b.rows() : a.rows(),
                                            a.rows() == 1 && a.cols() == 1 ? b.cols() : a.cols(), r, rs.structure,
                                            std::string(), MatrixOptions{rs.has_diagonal});
    auto* out = dynamic_cast<C*>(res.get());
    if (!out) return nullptr;
    // An operand: a constant (1 x 1), the stored elements, or null (not this layout).
    struct Src { const T* p = nullptr; T k{}; bool scalar = false; std::unique_ptr<MatrixBase> hold; };
    auto source = [&](const MatrixBase& m) -> std::optional<Src> {
        Src s;
        if (m.rows() == 1 && m.cols() == 1) {
            s.hold = convert(m, r);
            if constexpr (std::is_same_v<T, bool>) s.k = static_cast<const DenseMatrix<bool>&>(*s.hold).get(0, 0);
            else s.k = static_cast<const DenseMatrix<T>&>(*s.hold).data()[0];
            s.scalar = true;
            return s;
        }
        if (const C* c = stored_as<C>(m, *out)) { s.p = c->data(); return s; }
        const Structure st = m.get_structure();
        const bool same = st == rs.structure || (rs.structure == Structure::DIAGONAL && st == Structure::IDENTITY);
        if (!same || (st == Structure::TRIANGULAR && m.is_transposed())) return std::nullopt;  // (antisymmetric T: convert applies the sign)
        if constexpr (!std::is_same_v<T, bool>) {
            if (st == Structure::IDENTITY) {  // no storage: its diagonal, read exactly (view applied)
                std::vector<int64_t> row(m.cols());
                if (!read_rows(m, 0, 1, row.data())) return std::nullopt;
                auto d = std::make_unique<DiagonalMatrix<T>>(m.rows(), std::string());
                T* p = d->data();
                for (uint64_t i = 0; i < m.rows(); ++i) p[i] = static_cast<T>(row[0]);
                s.hold = std::move(d);
                s.p = static_cast<const DiagonalMatrix<T>&>(*s.hold).data();
                return s;
            }
        }
        const auto* bv = dynamic_cast<const BitView*>(&m);
        if (bv && !bv->is_materialized() && m.get_data_type() == r) s.hold = bv->materialized_copy();  // row by row from the bits
        else if constexpr (std::is_same_v<T, bool>) s.hold = pack_as(m, rs.structure, rs.has_diagonal);  // no bool convert
        else s.hold = convert(m, r, Keep::Structure);
        const C* c = stored_as<C>(*s.hold, *out);
        if (!c) return std::nullopt;
        s.p = c->data();
        return s;
    };
    auto x = source(a);
    if (!x) return nullptr;
    auto y = source(b);
    if (!y) return nullptr;
    const size_t len = out->require_mapper()->get_data_size() / sizeof(T);
    T* z = out->data();
    debug_trace::set_last("cpu.bitwise.packed");
    auto run = [&](auto f) {
        ParallelForRange(0, len, [&](size_t k0, size_t k1) {
            T* __restrict zr = z;
            if (x->scalar) { const T* __restrict yr = y->p; const T k = x->k; for (size_t i = k0; i < k1; ++i) zr[i] = static_cast<T>(f(k, yr[i])); }
            else if (y->scalar) { const T* __restrict xr = x->p; const T k = y->k; for (size_t i = k0; i < k1; ++i) zr[i] = static_cast<T>(f(xr[i], k)); }
            else { const T* __restrict xr = x->p; const T* __restrict yr = y->p; for (size_t i = k0; i < k1; ++i) zr[i] = static_cast<T>(f(xr[i], yr[i])); }
        });
    };
    switch (op) {
        case BitwiseOp::And: run([](T p, T q) { return p & q; }); break;
        case BitwiseOp::Or: run([](T p, T q) { return p | q; }); break;
        default: run([](T p, T q) { return p ^ q; }); break;
    }
    return res;
}

static std::unique_ptr<MatrixBase> bitwise_packed(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool bits = da == DataType::BIT && db == DataType::BIT;  // bool symmetric storage is bytes
    if (!bits && (!is_int_dtype(da) || !is_int_dtype(db))) return nullptr;
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa && sb) return nullptr;
    if (!sa && !sb && (a.rows() != b.rows() || a.cols() != b.cols())) return nullptr;
    auto is_signed = [](DataType d) {
        return d == DataType::INT8 || d == DataType::INT16 || d == DataType::INT32 || d == DataType::INT64;
    };
    if ((da == DataType::UINT64 && is_signed(db)) || (db == DataType::UINT64 && is_signed(da))) return nullptr;
    const DataType r = bits ? DataType::BIT : promotion::resolve(promotion::BinaryOp::Add, da, db).result_dtype;
    const auto rs = bitwise_structure(a, b, op, r);
    if (bits && rs.structure != Structure::SYMMETRIC) return nullptr;  // bit triangles: the word kernels
    if (rs.structure != Structure::TRIANGULAR && rs.structure != Structure::SYMMETRIC &&
        rs.structure != Structure::ANTISYMMETRIC && rs.structure != Structure::DIAGONAL)
        return nullptr;
    return visit_dtype(r, [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, bool>) {
            return packed_run<bool, SymmetricMatrix<bool>>(a, b, op, r, rs);
        } else if constexpr (std::is_integral_v<T> && !is_storage_tier_element_v<T>) {
            switch (rs.structure) {
                case Structure::TRIANGULAR: return packed_run<T, TriangularMatrix<T>>(a, b, op, r, rs);
                case Structure::DIAGONAL: return packed_run<T, DiagonalMatrix<T>>(a, b, op, r, rs);
                default: return packed_run<T, SymmetricMatrix<T>>(a, b, op, r, rs);
            }
        } else {
            return nullptr;
        }
    });
}

// An unmaterialized C + C^T closure with integer cells (int8 / int16 / int32) and an exact
// integer factor: its two cell values (a set bit's, a clear bit's, the latter also the
// diagonal), wrapped as an integer view of its cell type wraps, and its bits. Null otherwise
// (C - C^T: its lower cells are the negation).
struct ClosureCells { int64_t one, zero; const TriangularMatrix<bool>* bits; };
static std::optional<ClosureCells> closure_cells(const MatrixBase& m) {
    if (m.is_subview() || !scalar::is_exact_int_factor(m.get_scalar())) return std::nullopt;
    const int64_t k = static_cast<int64_t>(m.get_scalar().real());
    return with_int_cells<BitClosure>(m, [&](const auto* c) -> std::optional<ClosureCells> {
        if (!c || c->is_materialized() || c->sign() < 0) return std::nullopt;
        return ClosureCells{static_cast<int64_t>(scalar::wrap_scale(c->one(), k)),
                            static_cast<int64_t>(scalar::wrap_scale(c->zero(), k)), &c->bits()};
    });
}

// The symmetric R result of a cell table over C's bits: tab[2x + y] at a stored cell whose two
// bits are x, y; tab[0] on the diagonal (op(zero, zero)). (A function template, not a lambda in
// the dtype visit: CLAUDE.md's MSVC rule.)
template <typename R>
static std::unique_ptr<MatrixBase> closure_table(uint64_t n, const TriangularMatrix<bool>& ba, const TriangularMatrix<bool>* bb,
                                                 const R (&tab)[4]) {
    auto out = std::make_unique<SymmetricMatrix<R>>(n, std::string(), Structure::SYMMETRIC);
    auto* zb = static_cast<uint8_t*>(out->require_mapper()->get_data());
    const auto* ab = reinterpret_cast<const uint8_t*>(ba.data());
    const auto* bbw = bb ? reinterpret_cast<const uint8_t*>(bb->data()) : nullptr;
    [[maybe_unused]] uint64_t c00 = 0, cx = 0, cy = 0, cxy = 0;  // one-byte cells: the xor-affine form below
    if constexpr (sizeof(R) == 1) {
        uint8_t t[4];
        std::memcpy(t, tab, 4);
        c00 = t[0] * 0x0101010101010101ull;
        cx = static_cast<uint8_t>(t[0] ^ t[2]);
        cy = static_cast<uint8_t>(t[0] ^ t[1]);
        cxy = static_cast<uint8_t>(t[0] ^ t[1] ^ t[2] ^ t[3]);
    }
    ParallelFor(0, n, [&](size_t i) {
        R* z = reinterpret_cast<R*>(zb + out->get_row_offset(i));
        z[0] = tab[0];  // the diagonal
        const uint64_t len = ba.row_bits(i);  // columns i + 1 .. n - 1
        const auto* wa = reinterpret_cast<const uint64_t*>(ab + ba.get_row_offset(i));
        const auto* wb = bb ? reinterpret_cast<const uint64_t*>(bbw + bb->get_row_offset(i)) : nullptr;
        // A word at a time, the table indexed (a shift by k and a branch on the second operand per
        // element: ~X at n = 1024 0.22 ms, NumPy's bool not 0.05).
        if (!wb) {
            const R t2[2] = {tab[0], tab[2]};
            spread_bits(wa, len, t2, z + 1);
            return;
        }
        uint64_t q = 0;
        if constexpr (sizeof(R) == 1) {
            // Eight cells at a time: a table over two bits is xor-affine in them, tab[2x + y] =
            // t00 ^ x (t00 ^ t10) ^ y (t00 ^ t01) ^ xy (t00 ^ t01 ^ t10 ^ t11), each term a byte
            // per lane (a shift, two masks and a load per cell: X & Y of int8 closures at
            // n = 1024 0.29 ms, NumPy's bool & 0.11).
            for (; (q + 1) * 64 <= len; ++q) {
                const uint64_t x = wa[q], y = wb[q], xy = x & y;
                auto* d = reinterpret_cast<unsigned char*>(z + 1 + q * 64);
                for (int b = 0; b < 8; ++b) {
                    const int s = 8 * b;
                    const uint64_t v = c00 ^ (bits_to_bytes(x >> s) * cx) ^ (bits_to_bytes(y >> s) * cy) ^
                                       (bits_to_bytes(xy >> s) * cxy);
                    std::memcpy(d + s, &v, 8);
                }
            }
        }
        for (; q * 64 < len; ++q) {
            const uint64_t x = wa[q], y = wb[q];
            const uint64_t lim = std::min<uint64_t>(64, len - q * 64);
            R* d = z + 1 + q * 64;
            for (uint64_t k = 0; k < lim; ++k) d[k] = tab[(((x >> k) & 1u) << 1) | ((y >> k) & 1u)];
        }
    });
    return out;
}

// Two C + C^T closures under & | ^ with a symmetric integer result (the structure rule's): each
// stored cell above the diagonal is op of the two cells the two bits pick, the diagonal
// op(zero, zero). Both closures were packed first: X & Y at n = 1024 3.9 ms.
// Bitwise ops commute with truncation, so the table is computed on the cells' int64 values.
template <typename R>
static std::unique_ptr<MatrixBase> closure_pair_table(uint64_t n, const ClosureCells& ca, const ClosureCells& cb, BitwiseOp op) {
    const R tab[4] = {static_cast<R>(apply_op(op, ca.zero, cb.zero)), static_cast<R>(apply_op(op, ca.zero, cb.one)),
                      static_cast<R>(apply_op(op, ca.one, cb.zero)), static_cast<R>(apply_op(op, ca.one, cb.one))};
    return closure_table<R>(n, *ca.bits, cb.bits, tab);
}

static std::unique_ptr<MatrixBase> bitwise_closure_pair(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    const auto ca = closure_cells(a), cb = closure_cells(b);
    if (!ca || !cb || a.rows() != b.rows() || a.rows() != a.cols() || ca->bits->rows() != cb->bits->rows() ||
        ca->bits->has_diagonal() || cb->bits->has_diagonal())
        return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::Add, a.get_data_type(), b.get_data_type()).result_dtype;
    const auto rs = bitwise_structure(a, b, op, r);
    if (rs.structure != Structure::SYMMETRIC) return nullptr;
    std::unique_ptr<MatrixBase> out;
    if (r == DataType::INT8) out = closure_pair_table<int8_t>(a.rows(), *ca, *cb, op);
    else if (r == DataType::INT16) out = closure_pair_table<int16_t>(a.rows(), *ca, *cb, op);
    else if (r == DataType::INT32) out = closure_pair_table<int32_t>(a.rows(), *ca, *cb, op);
    else return nullptr;
    debug_trace::set_last("cpu.bitwise.closure_pair");
    return out;
}

// Diagonal-like operands (a diagonal or identity, or a 1 x 1 operand beside one) whose result
// is diagonal by the structure rules: the op on their n diagonal values (1 x n rows), stored as a
// diagonal. Bool diagonals went through n x n bits packed again (D | E at n = 10^5: seconds and
// gigabytes). Null: not this case.
static std::unique_ptr<MatrixBase> bitwise_diagonal(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    auto one = [](const MatrixBase& m) { return m.rows() == 1 && m.cols() == 1; };
    auto diag_like = [](const MatrixBase& m) {
        return (m.get_structure() == Structure::DIAGONAL || m.get_structure() == Structure::IDENTITY) && !m.is_subview() &&
               m.rows() == m.cols();
    };
    const bool pair = diag_like(a) && diag_like(b) && a.rows() == b.rows();
    if (!(pair || (diag_like(a) && one(b)) || (diag_like(b) && one(a))) || (one(a) && one(b))) return nullptr;
    const auto ra = diag_like(a) ? diagonal_row(a) : nullptr;
    const auto rb = diag_like(b) ? diagonal_row(b) : nullptr;
    if ((diag_like(a) && !ra) || (diag_like(b) && !rb)) return nullptr;
    auto r = bitwise(ra ? *ra : a, rb ? *rb : b, op);
    if (!r || r->rows() != 1) return nullptr;
    if (bitwise_structure(a, b, op, r->get_data_type()).structure != Structure::DIAGONAL) return nullptr;
    return diagonal_from_vector(*as_vector(std::move(r), false));
}

std::unique_ptr<MatrixBase> bitwise(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    // The storage tier (review/features/TIERS.md): unsigned operands in their compute dtype, the
    // result narrowed to NumPy's dtype for the original operands. Bitwise results of two's
    // complement values have the same low bits, and the casts are modular: exact for every value,
    // uint64 from 2^63 included. (A mix without a common integer dtype keeps its error below.)
    if (const DataType da = a.get_data_type(), db = b.get_data_type(); is_unsigned_int_dtype(da) || is_unsigned_int_dtype(db)) {
        const bool mixed64 = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
        const DataType r = mixed64 ? DataType::UNKNOWN : promotion::resolve(promotion::BinaryOp::Add, da, db).result_dtype;
        if (is_int_dtype(r)) {
            const auto wa = is_unsigned_int_dtype(da) ? convert(a, compute_dtype(da), Keep::Structure) : nullptr;
            const auto wb = is_unsigned_int_dtype(db) ? convert(b, compute_dtype(db), Keep::Structure) : nullptr;
            auto out = bitwise(wa ? *wa : a, wb ? *wb : b, op);
            return out->get_data_type() == r ? std::move(out) : convert(*out, r, Keep::Structure);
        }
    }
    // A^T op B^T = (A op B)^T for dense integer operands of one shape (LinearAlgebra.cpp's
    // transposed_pair for + - * /): the kernel reads both contiguously, the result is viewed
    // transposed (NumPy keeps column order). Strided reads: int8 A.T & B.T at n = 1024 0.44 ms,
    // NumPy 0.12. Bit storage goes its own way (the word kernels).
    if (a.get_structure() == Structure::DENSE && b.get_structure() == Structure::DENSE && a.is_transposed() &&
        b.is_transposed() && !a.is_subview() && !b.is_subview() && a.rows() == b.rows() && a.cols() == b.cols() &&
        a.get_data_type() != DataType::BIT && b.get_data_type() != DataType::BIT) {
        const auto at = a.transpose();
        const auto bt = b.transpose();
        return bitwise(*at, *bt, op)->transpose();
    }
    if (auto p = bitwise_closure_pair(a, b, op)) return p;
    if (auto p = bitwise_diagonal(a, b, op)) return p;
    if (auto p = bitwise_packed(a, b, op)) return p;
    auto out = bitwise_dense(a, b, op);
    if (out->get_structure() != Structure::DENSE) return out;  // the bit-triangle kernel
    const auto rs = bitwise_structure(a, b, op, out->get_data_type());
    if (rs.structure == Structure::DENSE) return out;
    return pack_as(*out, rs.structure, rs.has_diagonal);
}

static std::unique_ptr<MatrixBase> bitwise_dense(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    require_bitwise_dtype(da, "bitwise &, |, ^");
    require_bitwise_dtype(db, "bitwise &, |, ^");
    // Signed with uint64: no integer dtype holds both (NumPy's TypeError), before any broadcast
    // (the broadcast operand was cast to their float64 promotion: RuntimeError "not an integer
    // dtype", VERIFY 130).
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da)))
        throw dtype_error(std::string("bitwise ops: no common integer dtype for ") + dtype_name(da) + " and " +
                          dtype_name(db));
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        // NumPy's broadcasting, as + - * / and the comparisons: the operand with a
        // length-1 axis is repeated, then the equal-shape kernels run.
        auto fits = [](uint64_t x, uint64_t y) { return x == y || x == 1 || y == 1; };
        if (!fits(a.rows(), b.rows()) || !fits(a.cols(), b.cols()))  // NumPy's message, as + - * /
            throw std::invalid_argument("bitwise ops: operands could not be broadcast together with shapes (" +
                                        std::to_string(a.rows()) + "," + std::to_string(a.cols()) + ") and (" +
                                        std::to_string(b.rows()) + "," + std::to_string(b.cols()) + ")");
        auto dim = [](uint64_t x, uint64_t y) -> uint64_t { return (x == y || y == 1) ? x : y; };
        const uint64_t rows = dim(a.rows(), b.rows()), cols = dim(a.cols(), b.cols());
        const auto ea = (a.rows() == rows && a.cols() == cols) ? nullptr : broadcast_copy(a, rows, cols);
        const auto eb = (b.rows() == rows && b.cols() == cols) ? nullptr : broadcast_copy(b, rows, cols);
        return bitwise_dense(ea ? *ea : a, eb ? *eb : b, op);
    }

    // Two causal (upper triangular bit) matrices: & | ^ map zero to zero, so the result is the
    // same triangle, computed word by word over the packed rows (identical layouts: same n, same
    // diagonal flag; zero padding stays zero). It was written out dense (twice the memory).
    if (da == DataType::BIT && db == DataType::BIT) {
        const auto* ta = dynamic_cast<const TriangularMatrix<bool>*>(&a);
        const auto* tb = dynamic_cast<const TriangularMatrix<bool>*>(&b);
        auto plain_tri = [](const MatrixBase& m) {
            return !m.is_subview() && m.get_scalar() == std::complex<double>(1.0, 0.0);
        };
        if (ta && tb && plain_tri(a) && plain_tri(b) && ta->has_diagonal() == tb->has_diagonal() &&
            a.is_transposed() == b.is_transposed() && a.rows() == a.cols()) {
            auto out = std::make_unique<TriangularMatrix<bool>>(a.rows(), std::string(), ta->has_diagonal());
            const size_t bytes = out->require_mapper()->get_data_size();
            if (ta->require_mapper()->get_data_size() >= bytes && tb->require_mapper()->get_data_size() >= bytes) {
                out->set_transposed(a.is_transposed());
                const uint64_t* px = ta->data();
                const uint64_t* py = tb->data();
                uint64_t* pz = out->data();
                debug_trace::set_last("cpu.bitwise.triangular_bits");
                ParallelForRange(0, bytes / 8, [&](size_t w0, size_t w1) {
                    for (size_t w = w0; w < w1; ++w) pz[w] = apply_op<uint64_t>(op, px[w], py[w]);
                });
                return out;
            }
        }
    }

    if (da == DataType::BIT && db == DataType::BIT) {
        std::unique_ptr<MatrixBase> ha = plain_bits(a) ? nullptr : write_out(a);
        std::unique_ptr<MatrixBase> hb = plain_bits(b) ? nullptr : write_out(b);
        const auto& x = static_cast<const DenseMatrix<bool>&>(ha ? *ha : a);
        const auto& y = static_cast<const DenseMatrix<bool>&>(hb ? *hb : b);
        auto out = std::make_unique<DenseMatrix<bool>>(a.rows(), a.cols(), std::string());
        const uint64_t* px = x.data();
        const uint64_t* py = y.data();
        uint64_t* pz = out->data();
        // Same shape, same stride: padding bits of both are zero, so they stay zero for & | ^.
        const uint64_t words = x.stride_bytes() * x.rows() / 8;
        debug_trace::set_last("cpu.bitwise.bits");
        ParallelForRange(0, words, [&](size_t w0, size_t w1) {
            const uint64_t* __restrict xr = px;
            const uint64_t* __restrict yr = py;
            uint64_t* __restrict zr = pz;
            for (size_t w = w0; w < w1; ++w) zr[w] = apply_op<uint64_t>(op, xr[w], yr[w]);
        });
        return out;
    }

    // Signed with uint64: no integer dtype holds both (NumPy raises TypeError here too).
    auto is_signed = [](DataType d) {
        return d == DataType::INT8 || d == DataType::INT16 || d == DataType::INT32 || d == DataType::INT64;
    };
    if ((da == DataType::UINT64 && is_signed(db)) || (db == DataType::UINT64 && is_signed(da))) {
        throw dtype_error(std::string("bitwise ops: no common integer dtype for ") + dtype_name(da) + " and " +
                                dtype_name(db));
    }
    const DataType r = promotion::resolve(promotion::BinaryOp::Add, da, db).result_dtype;
    return visit_dtype(r, [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> && !is_storage_tier_element_v<T>) {
            return int_bitwise<T>(a, b, op, r);
        } else {
            throw std::logic_error("bitwise: integer promotion gave " + std::string(dtype_name(r)));
        }
    });
}

std::unique_ptr<MatrixBase> bitwise_not(const MatrixBase& a) {
    const DataType d = a.get_data_type();
    require_bitwise_dtype(d, "~ (bitwise not)");
    if (is_unsigned_int_dtype(d)) {  // the storage tier (as bitwise above): ~x in the compute dtype, narrowed
        auto out = bitwise_not(*convert(a, compute_dtype(d), Keep::Structure));
        return convert(*out, d, Keep::Structure);
    }
    if (d == DataType::BIT && a.get_structure() == Structure::SYMMETRIC) {
        // ~ of a bool symmetric matrix is symmetric, over its stored bytes.
        auto res = std::make_unique<SymmetricMatrix<bool>>(a.rows(), std::string());
        std::unique_ptr<MatrixBase> h;
        const auto* c = stored_as<SymmetricMatrix<bool>>(a, *res);
        if (!c) {
            h = pack_as(a, Structure::SYMMETRIC, true);
            c = stored_as<SymmetricMatrix<bool>>(*h, *res);
        }
        if (c) {
            const bool* x = c->data();
            bool* z = res->data();
            debug_trace::set_last("cpu.bitwise.not_packed");
            ParallelForRange(0, res->require_mapper()->get_data_size(), [&](size_t k0, size_t k1) {
                for (size_t k = k0; k < k1; ++k) z[k] = !x[k];
            });
            return res;
        }
    }
    if (d == DataType::BIT) {
        std::unique_ptr<MatrixBase> h = plain_bits(a) ? nullptr : write_out(a);
        debug_trace::set_last("cpu.bitwise.not_bits");
        return static_cast<const DenseMatrix<bool>&>(h ? *h : a).bitwise_not("");  // masks row padding
    }
    return visit_dtype(d, [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> && !is_storage_tier_element_v<T>) {
            // ~ of a C + C^T closure (integer cells): ~one where a bit is set, ~zero elsewhere and
            // on the diagonal, from the bits (it was packed first: 2.1 ms at n = 1024).
            if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t>) {
                if (const auto cc = closure_cells(a); cc && !cc->bits->has_diagonal()) {
                    const T tab[4] = {static_cast<T>(~cc->zero), static_cast<T>(~cc->zero), static_cast<T>(~cc->one),
                                      static_cast<T>(~cc->one)};
                    auto res = closure_table<T>(a.rows(), *cc->bits, nullptr, tab);
                    debug_trace::set_last("cpu.bitwise.not_closure");
                    return res;
                }
            }
            // ~ of a symmetric matrix is symmetric (as S | k): over the stored elements.
            if (a.get_structure() == Structure::SYMMETRIC) {
                auto res = std::make_unique<SymmetricMatrix<T>>(a.rows(), std::string());
                std::unique_ptr<MatrixBase> h;
                const auto* c = stored_as<SymmetricMatrix<T>>(a, *res);
                if (!c) {
                    h = convert(a, d, Keep::Structure);
                    c = stored_as<SymmetricMatrix<T>>(*h, *res);
                }
                if (c) {
                    const T* x = c->data();
                    T* z = res->data();
                    debug_trace::set_last("cpu.bitwise.not_packed");
                    ParallelForRange(0, res->require_mapper()->get_data_size() / sizeof(T), [&](size_t k0, size_t k1) {
                        for (size_t k = k0; k < k1; ++k) z[k] = static_cast<T>(~x[k]);
                    });
                    return res;
                }
            }
            // A diagonal-class operand: ~0 off the diagonal (an integer view keeps a zero zero),
            // ~d on it. It was written out dense first, then inverted: ~I of int8 at n = 1024
            // 1.3 ms, NumPy 0.05. Not uint64 (the int64 diagonal reader).
            const Structure st = a.get_structure();
            if ((st == Structure::DIAGONAL || st == Structure::IDENTITY) && !a.is_subview() && d != DataType::UINT64 &&
                a.rows() > 0 && a.cols() > 0) {
                const uint64_t rows = a.rows(), cols = a.cols(), n = std::min(rows, cols);
                std::vector<int64_t> dg(n);
                if (read_diagonal(a, dg.data())) {
                    std::unique_ptr<DenseMatrix<T>> out;
                    {
                        UninitializedStorage u;  // every element is written below
                        out = std::make_unique<DenseMatrix<T>>(rows, cols, std::string());
                    }
                    T* z = out->data();
                    const T off = static_cast<T>(~T(0));
                    ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) { std::fill(z + k0, z + k1, off); });
                    for (uint64_t i = 0; i < n; ++i) z[i * cols + i] = static_cast<T>(~static_cast<T>(dg[i]));
                    debug_trace::set_last("cpu.bitwise.not_diagonal");
                    return out;
                }
            }
            const bool p = plain_dense<T>(a), tiled = !p && bulk_readable<T>(a);
            std::unique_ptr<MatrixBase> h = (p || tiled) ? nullptr : convert(a, d);
            const T* x = tiled ? nullptr : static_cast<const DenseMatrix<T>&>(h ? *h : a).data();
            std::unique_ptr<DenseMatrix<T>> out;
            {
                UninitializedStorage u;  // every element is written below
                out = std::make_unique<DenseMatrix<T>>(a.rows(), a.cols(), std::string());
            }
            T* z = out->data();
            debug_trace::set_last("cpu.bitwise.not_int");
            const uint64_t rows = a.rows(), cols = a.cols();
            const uint64_t tile = std::clamp<uint64_t>(rows / 32, 1, 32);
            std::atomic<bool> ok{true};
            ParallelFor(0, (rows + tile - 1) / tile, [&](size_t t) {
                const uint64_t r0 = t * tile, r1 = std::min(rows, r0 + tile), len = (r1 - r0) * cols;
                std::unique_ptr<T[]> buf;
                const T* xs = x ? x + r0 * cols : nullptr;
                if (!xs) { buf.reset(new T[len]); if (!read_tile<T>(a, r0, r1, buf.get())) { ok = false; return; } xs = buf.get(); }
                const T* __restrict xr = xs;
                T* __restrict zr = z + r0 * cols;
                for (uint64_t i = 0; i < len; ++i) zr[i] = static_cast<T>(~xr[i]);
            });
            if (!ok) throw std::logic_error("bitwise_not: a bulk-readable operand could not be read");
            return out;
        } else {
            throw std::logic_error("bitwise_not: not an integer dtype");
        }
    });
}

// Byte t of kExpandBits[m] is bit t of m: 8 bits as 8 bytes of 0 / 1.
static constexpr std::array<uint64_t, 256> make_expand_bits() {
    std::array<uint64_t, 256> t{};
    for (uint64_t m = 0; m < 256; ++m)
        for (uint64_t b = 0; b < 8; ++b) t[m] |= ((m >> b) & 1u) << (8 * b);
    return t;
}
static constexpr std::array<uint64_t, 256> kExpandBits = make_expand_bits();

// a + b (sign +1) or a - b (sign -1) for two bool matrices of equal shape: int8 counts (bit
// arithmetic counts; int8: every value is in [-1, 2]),
// straight from the packed words (both operands as plain bits).
std::unique_ptr<MatrixBase> bit_counts(const MatrixBase& a, const MatrixBase& b, int sign) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) throw std::invalid_argument("bit_counts: equal shapes");
    std::unique_ptr<MatrixBase> ha = plain_bits(a) ? nullptr : write_out(a);
    std::unique_ptr<MatrixBase> hb = plain_bits(b) ? nullptr : write_out(b);
    const auto& x = static_cast<const DenseMatrix<bool>&>(ha ? *ha : a);
    const auto& y = static_cast<const DenseMatrix<bool>&>(hb ? *hb : b);
    const uint64_t rows = a.rows(), cols = a.cols(), stride = x.stride_bytes() / 8;
    std::unique_ptr<DenseMatrix<int8_t>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseMatrix<int8_t>>(rows, cols, std::string());
    }
    int8_t* z = out->data();
    const uint64_t* px = x.data();
    const uint64_t* py = y.data();
    debug_trace::set_last("cpu.bitwise.counts");
    // Rows x word-aligned column spans (a vector is one row: B + B at 2^20 ran on one thread).
    tile::row_spans(rows, cols, [&](uint64_t i, uint64_t jb, uint64_t je) {
        const uint64_t* wx = px + i * stride;
        const uint64_t* wy = py + i * stride;
        int8_t* __restrict row = z + i * cols;
        for (uint64_t j0 = jb; j0 < je; j0 += 64) {
            const uint64_t u = wx[j0 / 64], v = wy[j0 / 64];
            // 8 counts at a time, as 8 bytes of one word: a + b is expand(u) + expand(v) (each
            // byte 0-2, no carry); a - b is 1 where only u is set and 0xFF (-1) where only v is.
            const uint64_t p = sign > 0 ? u : u & ~v, q = sign > 0 ? v : v & ~u;
            const uint64_t len = std::min<uint64_t>(64, cols - j0);
            for (uint64_t k = 0; k < len; k += 8) {
                const uint64_t ep = kExpandBits[(p >> k) & 0xFFu], eq = kExpandBits[(q >> k) & 0xFFu];
                const uint64_t w = sign > 0 ? ep + eq : ep | (eq * 0xFFu);
                unsigned char bytes[8];
                for (int t = 0; t < 8; ++t) bytes[t] = static_cast<unsigned char>(w >> (8 * t));
                std::memcpy(row + j0 + k, bytes, std::min<uint64_t>(8, len - k));
            }
        }
    });
    return out;
}

}  // namespace pycauset
