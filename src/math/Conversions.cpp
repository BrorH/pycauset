// Conversions between dtypes and structures (convert, write_out, pack_as, has_structure,
// diagonal_from_vector). Declared in ScalarOps.hpp; the exact conversion is the scalar kernel's
// multiply by one (ScalarOpsDetail.hpp).
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "ScalarOpsDetail.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/Reductions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <array>
#include <optional>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include <cstring>
#include <utility>
#include "pycauset/core/Int128.hpp"

namespace pycauset {
using detail::run_exact;

bool is_plain(const MatrixBase& a) {
    return !a.is_transposed() && !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) &&
           !(a.is_conjugated() && is_complex_dtype(a.get_data_type()));
}

// The one conversion. Multiplying by one in the target type is exact (the map family; half-precision
// targets computed in single / double precision and rounded once); a bool target only from bool.
static std::unique_ptr<MatrixBase> convert_body(const MatrixBase& a, DataType dt, Keep keep) {
    const uint64_t rows = a.rows(), cols = a.cols();
    if (dt == DataType::BIT) {
        if (a.get_data_type() != DataType::BIT)
            throw std::invalid_argument("convert: no conversion to bool (compare with != 0 instead)");
        // Keep::Structure: bits without a factor are their own stored values. A structured bool
        // class keeps its class (a transpose stays a flag, as the other dtypes' triangles:
        // C.T.copy(), D.T.copy()); everything else (a dense matrix, a window: C[0:3, 0:3].T) is
        // written out below. (The scalar kernel has no bool result.)
        if (keep == Keep::Structure && a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_subview() &&
            a.get_structure() != Structure::DENSE) {
            auto c = a.clone();  // the storage shared copy-on-write: a write to either copies it
            return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
        }
        // Packed bits from the typed row reader (a block of rows at a time); the virtual
        // accessor only where the reader cannot read (structured windows, closures).
        auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
        uint64_t* words = out->data();
        const uint64_t stride = out->stride_bytes() / 8;
        // A plain dense bit matrix: its rows are already the output's words (through int64 rows, a
        // 2000 x 2000 copy took 12 ms; M[:, :] = P of two bool matrices 15 ms, NumPy 0.3).
        if (const auto* db = dynamic_cast<const DenseMatrix<bool>*>(&a); db && is_plain(a) && rows == a.base_rows() &&
                                                                             cols == a.base_cols()) {
            debug_trace::set_last("convert.bit_copy");
            const auto* src = reinterpret_cast<const char*>(db->data());
            const uint64_t ss = db->stride_bytes(), ds = out->stride_bytes(), nb = std::min(ss, ds);
            ParallelBlocks(rows, ds / 8, [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) std::memcpy(reinterpret_cast<char*>(words) + i * ds, src + i * ss, nb);
            });
            return out;
        }
        // A plain bit triangle (a causal matrix): each packed row shifted into place, word by
        // word (through int64 rows, ~C at n = 4000 took 0.05 s, NumPy 0.01 s).
        if (const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&a); t && is_plain(a)) {
            const auto* src = reinterpret_cast<const uint8_t*>(t->data());
            debug_trace::set_last("convert.bit_triangle");
            ParallelFor(0, rows, [&](size_t i) {
                const uint64_t nb = t->row_bits(i);
                if (nb == 0) return;
                const uint64_t* r = reinterpret_cast<const uint64_t*>(src + t->get_row_offset(i));
                const uint64_t fc = t->first_col(i), w0 = fc / 64, sh = fc % 64, nw = (nb + 63) / 64;
                const uint64_t dw = (cols + 63) / 64;
                uint64_t* w = words + i * stride;
                for (uint64_t k = 0; k < nw; ++k) {
                    w[w0 + k] |= r[k] << sh;
                    if (sh && w0 + k + 1 < dw) w[w0 + k + 1] |= r[k] >> (64 - sh);
                }
                if (cols % 64) w[dw - 1] &= (uint64_t{1} << (cols % 64)) - 1;  // padding stays zero
            });
            return out;
        }
        // A transposed plain bit triangle (C.T, a closure's lower half): 64 x 64 bit blocks of the
        // stored rows transposed into place (element by element it was most of X < Y of two
        // closures).
        if (const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&a);
            t && a.is_transposed() && !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0)) {
            const auto* src = reinterpret_cast<const uint8_t*>(t->data());
            debug_trace::set_last("convert.bit_triangle_t");
            const uint64_t n = rows;
            ParallelFor(0, (n + 63) / 64, [&](size_t bi) {  // the output's rows [64 bi, 64 bi + 64)
                uint64_t blk[64];
                for (uint64_t bj = 0; bj <= bi; ++bj) {
                    // blk[r] bit c: stored (64 bj + r, 64 bi + c), i.e. output (64 bi + c, 64 bj + r).
                    for (uint64_t r = 0; r < 64; ++r) {
                        const uint64_t sr = 64 * bj + r;
                        blk[r] = 0;
                        if (sr >= n) continue;
                        const uint64_t nb = t->row_bits(sr), fc = t->first_col(sr);
                        if (!nb || 64 * bi + 63 < fc) continue;
                        const auto* w = reinterpret_cast<const uint64_t*>(src + t->get_row_offset(sr));
                        const uint64_t nw = (nb + 63) / 64;
                        blk[r] = 64 * bi >= fc ? bits64_at(w, nw, 64 * bi - fc) : bits64_at(w, nw, 0) << (fc - 64 * bi);
                    }
                    transpose_bits64(blk);
                    for (uint64_t c = 0; c < 64 && 64 * bi + c < n; ++c) words[(64 * bi + c) * stride + bj] = blk[c];
                }
            });
            return out;
        }
        // A bool symmetric matrix (C | C.T): its stored upper rows packed into bits, then the lower
        // triangle filled with the upper's transpose, 64 x 64 bit blocks. (Through int64 rows: 3 ms
        // at n = 1024, so S == S ran at 0.01x NumPy.)
        if (const auto* sm = dynamic_cast<const SymmetricMatrix<bool>*>(&a);
            sm && sm->kind() == Structure::SYMMETRIC && !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0)) {
            const auto* base = static_cast<const uint8_t*>(sm->require_mapper()->get_data());
            debug_trace::set_last("convert.bit_symmetric");
            ParallelFor(0, rows, [&](size_t i) {
                const auto* r = base + sm->get_row_offset(i);  // columns i .., one 0 / 1 byte each
                uint64_t* w = words + i * stride;
                const uint64_t len = cols - i;
                uint64_t k = 0;
                // 64 bytes to a word: 8 bytes to 8 bits by one multiply (byte q of v lands in bit
                // 56 + q of v * 0x0102040810204080), placed at bit i + k (a bit at a time: 0.6 ms
                // of S @ x's 1.5 at n = 1024).
                for (; k + 64 <= len; k += 64) {
                    uint64_t word = 0;
                    for (uint64_t q = 0; q < 8; ++q) {
                        uint64_t v;
                        std::memcpy(&v, r + k + 8 * q, 8);
                        word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * q);
                    }
                    const uint64_t pos = i + k, sh = pos % 64;
                    w[pos / 64] |= word << sh;
                    if (sh) w[pos / 64 + 1] |= word >> (64 - sh);
                }
                for (; k < len; ++k)
                    if (r[k]) w[(i + k) / 64] |= uint64_t{1} << ((i + k) % 64);
            });
            mirror_upper_bits(words, stride, rows, [](size_t count, auto&& f) { ParallelFor(0, count, f); });
            return out;
        }
        // A bool diagonal or identity: its n diagonal bits into the zeroed storage, O(n) (through
        // int64 rows it read n^2 elements: D == D at n = 1024 took 3.2 ms, NumPy 0.11).
        if ((a.get_structure() == Structure::DIAGONAL || a.get_structure() == Structure::IDENTITY) && !a.is_subview() &&
            a.get_scalar() == std::complex<double>(1.0, 0.0)) {
            const uint64_t n = std::min(rows, cols);
            std::vector<int64_t> d(n);
            read_diagonal(a, d.data());
            debug_trace::set_last("convert.bit_diagonal");
            for (uint64_t i = 0; i < n; ++i)
                if (d[i] != 0) words[i * stride + i / 64] |= uint64_t{1} << (i % 64);
            return out;
        }
        // A transposed dense bit matrix (D.T; C.T is above): its stored words, 64 x 64 blocks
        // transposed in registers. (Through int64 rows: n = 4000 C.T took ~30 ms.)
        if (a.is_transposed() && !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) &&
            dynamic_cast<const DenseMatrix<bool>*>(&a)) {
            const auto u = a.transposed_clone();  // the stored orientation, plain
            const auto& d = static_cast<const DenseMatrix<bool>&>(*u);
            const uint64_t* src = d.data();
            const uint64_t ss = d.stride_bytes() / 8;
            const uint64_t srows = d.rows();  // = cols
            debug_trace::set_last("convert.bit_transpose");
            ParallelFor(0, (rows + 63) / 64, [&](size_t bi) {
                uint64_t blk[64];
                for (uint64_t bj = 0; bj < (cols + 63) / 64; ++bj) {
                    for (uint64_t r = 0; r < 64; ++r) {
                        const uint64_t sr = 64 * bj + r;
                        blk[r] = sr < srows ? src[sr * ss + bi] : 0;
                    }
                    transpose_bits64(blk);
                    for (uint64_t r = 0; r < 64 && 64 * bi + r < rows; ++r) words[(64 * bi + r) * stride + bj] = blk[r];
                }
            });
            return out;
        }
        const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(cols, 1));
        std::vector<int64_t> buf(std::min(block, rows) * cols);
        for (uint64_t i0 = 0; i0 < rows; i0 += block) {
            const uint64_t i1 = std::min(rows, i0 + block);
            read_rows(a, i0, i1, buf.data());
            ParallelFor(i0, i1, [&](size_t i) {
                const int64_t* v = buf.data() + (i - i0) * cols;
                uint64_t* w = words + i * stride;
                for (uint64_t j = 0; j < cols; ++j)
                    if (v[j] != 0) w[j / 64] |= uint64_t{1} << (j % 64);
            });
        }
        return out;
    }
    // Multiplying by one in the target type is an exact conversion (ints, floats, complex).
    return run_exact(a, dt, ScalarOpKind::Mul, ScalarArg::from_int64(1), keep == Keep::Structure);
}

// Whether an antisymmetric integer matrix stores its dtype's most negative value, which has no
// mirror (-(-128) is not an int8). An integer cast keeps antisymmetry otherwise (it is modular:
// cast(-x) = -cast(x) whenever cast(x) is not the most negative value), and that value is where
// it breaks: an int16 antisymmetric matrix holding 128 cast to int8 stored -128 on both sides,
// and the widening negation -r read the stored value's mirror as +2^31.
template <typename T>
bool stores_lowest(const SymmetricMatrix<T>& m) {
    constexpr T lowest = std::numeric_limits<T>::min();
    const uint64_t n = m.rows();
    const auto* base = static_cast<const uint8_t*>(m.require_mapper()->get_data());
    std::atomic<bool> found{false};
    ParallelFor(0, n, [&](size_t i) {
        const T* row = reinterpret_cast<const T*>(base + m.get_row_offset(i));  // row[k] is (i, i + k)
        unsigned hit = 0;  // no early exit: the loop vectorises
        for (uint64_t k = 0; k < n - i; ++k) hit |= static_cast<unsigned>(row[k] == lowest);
        if (hit) found.store(true, std::memory_order_relaxed);
    });
    return found.load();
}

static bool antisymmetric_stores_lowest(const MatrixBase& m) {
    if (m.get_structure() != Structure::ANTISYMMETRIC) return false;
    bool found = false;
    visit_dtype(m.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) {
            if (const auto* p = dynamic_cast<const SymmetricMatrix<T>*>(&m)) found = stores_lowest<T>(*p);
        }
    });
    return found;
}

// Keep::Structure keeps the class of a packed source where the target dtype offers it (the map
// family's rule, Pattern.hpp's unary_result: a Hermitian matrix's real part is symmetric, an
// antisymmetric matrix in uint8 is dense; a window or an identity's off-diagonal stores nothing
// of a class).
// A float or complex identity into another float or complex dtype, its class kept, when the
// target holds its value exactly: an identity with that value (a float16 identity
// as a dense float32 matrix on the way to float16 I * M would have its off-diagonal zeros read
// 0 * inf = nan). Null: not this case (the general path writes it out).
static std::unique_ptr<MatrixBase> identity_as(const MatrixBase& a, DataType dt) {
    const DataType in = a.get_data_type();
    auto floating = [](DataType t) { return is_real_float_dtype(t) || is_complex_dtype(t); };
    if (a.get_structure() != Structure::IDENTITY || a.is_subview() || in == dt || !floating(in) || !floating(dt))
        return nullptr;
    const std::complex<double> v = a.is_conjugated() ? std::conj(a.get_scalar()) : a.get_scalar();
    auto holds = [&v](DataType t) {
        if (!is_complex_dtype(t) && v.imag() != 0.0) return false;
        auto exact = [](double x, DataType u) {
            if (u == DataType::FLOAT32 || u == DataType::COMPLEX_FLOAT32) return static_cast<double>(static_cast<float>(x)) == x;
            if (u == DataType::FLOAT16 || u == DataType::COMPLEX_FLOAT16)
                return static_cast<double>(static_cast<float>(float16_t(x))) == x;
            return true;
        };
        return exact(v.real(), t) && exact(v.imag(), t);
    };
    if (!holds(in) || !holds(dt)) return nullptr;
    // A real non-finite factor into a complex dtype: as an identity of factor inf + 0i its
    // diagonal read 1 * (inf + 0i) = inf + nan i (complex arithmetic), where the cast of the real
    // inf is inf + 0i: written out instead (convert's identity rule).
    if (is_complex_dtype(dt) && !is_complex_dtype(in) && (!std::isfinite(v.real()) || !std::isfinite(v.imag())))
        return nullptr;
    auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), dt, Structure::IDENTITY, "");
    out->set_scalar(v);
    debug_trace::set_last("convert.identity");
    return out;
}

std::unique_ptr<MatrixBase> convert(const MatrixBase& a, DataType dt, Keep keep) {
    if (keep == Keep::Structure) {
        if (auto r = identity_as(a, dt)) return r;
    }
    const Structure source_st = a.get_structure();
    // A real identity with a non-finite factor (I * inf, I * nan), written out: the factor on the
    // diagonal and 0 at every other place, a structural zero whatever the factor (its reads and
    // the export give that), then cast as plain values. Through the factor, a rectangular one
    // read 0 * inf = nan off the diagonal (materialize, X + 0; astype("int32") gave INT_MIN
    // everywhere), and a real one into a complex dtype inf + nan i on it.
    if (source_st == Structure::IDENTITY && !a.is_subview() && !is_complex_dtype(a.get_data_type())) {
        const std::complex<double> f = a.is_conjugated() ? std::conj(a.get_scalar()) : a.get_scalar();
        if (f.imag() == 0.0 && !std::isfinite(f.real()) && (a.rows() != a.cols() || is_complex_dtype(dt))) {
            auto plain = ObjectFactory::create_matrix(a.rows(), a.cols(), DataType::FLOAT64, Structure::DENSE, "");
            const double d = a.rows() > 0 && a.cols() > 0 ? a.get_element_as_double(0, 0) : 0.0;
            for (uint64_t i = 0; i < std::min(a.rows(), a.cols()); ++i) plain->set_element_as_double(i, i, d);
            debug_trace::set_last("convert.identity_nonfinite");
            return dt == DataType::FLOAT64 ? std::move(plain) : convert(*plain, dt, keep);
        }
    }
    // Floats of the negated-pair and Hermitian classes into an integer dtype: their values
    // dense first, then the dense cast (NumPy's x86 values past the target's range: float64
    // 2.5e10 to uint16 is 0, as the dense, triangular and diagonal classes give; these classes
    // cast through int64 and would give 47616).
    const bool via_dense = (source_st == Structure::ANTISYMMETRIC || source_st == Structure::HERMITIAN ||
                            source_st == Structure::SKEW_HERMITIAN) &&
                           (is_real_float_dtype(a.get_data_type()) || is_complex_dtype(a.get_data_type())) &&
                           is_int_dtype(dt) && dt != DataType::UINT64 && dynamic_cast<const BitView*>(&a) == nullptr &&
                           dynamic_cast<const BitClosureMatrix*>(&a) == nullptr;  // (views over bits: small values, class kept)
    std::unique_ptr<MatrixBase> dense_src;
    if (via_dense) dense_src = write_out(a);
    // (A dense source's cast is the same with either keep.)
    auto out = via_dense ? convert_body(*dense_src, dt, Keep::Structure)
                         : convert_body(a, dt, keep);
    if (via_dense && keep == Keep::Structure) {
        // The class back where the cast values still form it (values past the range can break a
        // pair: 2.5e10 and -2.5e10 both INT_MIN in int32).
        const Structure target = source_st == Structure::HERMITIAN ? Structure::SYMMETRIC : Structure::ANTISYMMETRIC;
        // (The dtype's most negative value has no negative: such values stay dense, as NumPy's.)
        if (is_offered(target, dt) && has_structure(*out, target, 0.0, 0.0)) {
            try {
                out = pack_as(*out, target, false);
            } catch (const std::overflow_error&) {
            }
        }
    }
    // An integer cast that reached the most negative value: the class cannot hold it, the values
    // (NumPy's: the value on both sides) are written out dense.
    if (out && dt != a.get_data_type() && antisymmetric_stores_lowest(*out)) return write_out(*out);
    return out;
}

std::unique_ptr<MatrixBase> write_out(const MatrixBase& a) {
    debug_trace::set_last("write_out");
    return convert(a, a.get_data_type(), Keep::Dense);
}


namespace {

// Logical rows of a, a block at a time: f(i0, i1, const W* rows) with rows [i0, i1) row-major
// (a.cols() wide), typed and view-applied (read_rows).
template <typename W, typename F>
bool for_row_blocks(const MatrixBase& a, F&& f) {
    const uint64_t rows = a.rows(), cols = std::max<uint64_t>(a.cols(), 1);
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 17) / cols);
    std::vector<W> buf(std::min(block, std::max<uint64_t>(rows, 1)) * cols);
    for (uint64_t i0 = 0; i0 < rows; i0 += block) {
        const uint64_t i1 = std::min(rows, i0 + block);
        read_rows(a, i0, i1, buf.data());
        if (!f(i0, i1, static_cast<const W*>(buf.data()))) return false;
    }
    return true;
}

// The same blocks of a and of a's transpose side by side: f(i0, i1, rows, cols_of_a).
template <typename W, typename F>
bool for_row_and_column_blocks(const MatrixBase& a, F&& f) {
    const uint64_t n = a.rows();
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 17) / std::max<uint64_t>(n, 1));
    std::vector<W> r(std::min(block, std::max<uint64_t>(n, 1)) * n), c(r.size());
    // The class's own transpose (O(1) for every class): the symmetric family and C +- C.T hold
    // theirs as a factor and a conjugation, and their readers do not read the transposed flag
    // that transposed_clone() toggles (A.T of an antisymmetric matrix read as A).
    auto t = a.transpose();
    for (uint64_t i0 = 0; i0 < n; i0 += block) {
        const uint64_t i1 = std::min(n, i0 + block);
        read_rows(a, i0, i1, r.data());
        read_rows(*t, i0, i1, c.data());
        if (!f(i0, i1, static_cast<const W*>(r.data()), static_cast<const W*>(c.data()))) return false;
    }
    return true;
}

// NumPy's isclose(x, y, rtol, atol, equal_nan=True): |x - y| <= atol + rtol * |y| for
// finite operands, x == y otherwise (inf matches the same inf), and NaN matches NaN (a complex
// value is NaN when either part is): a nan and its mirror are as symmetric as NumPy's
// array_equal(a, a.T, equal_nan=True) finds them ([[nan, 2], [2, 1]] is symmetric).
template <typename W>
bool numpy_isclose(const W& x, const W& y, double rtol, double atol) {
    using R = rules::Rules<W>;
    if (R::isnan(x) && R::isnan(y)) return true;
    if (!R::isfinite(x) || !R::isfinite(y)) return x == y;
    return std::abs(x - y) <= atol + rtol * std::abs(y);
}

int int_width(DataType dt) {
    switch (dt) {
        case DataType::INT8: case DataType::UINT8: return 8;
        case DataType::INT16: case DataType::UINT16: return 16;
        case DataType::INT32: case DataType::UINT32: return 32;
        default: return 64;
    }
}

// A plain dense integer matrix's storage, n x n, compared with its transpose in 64 x 64 tiles
// (rows of tiles in parallel; each element against its mirror once): x == y, or for `anti`
// x + y == 0 in the dtype's wrapping arithmetic and a zero diagonal. The row-and-column reader
// read both as int64: int8 at n = 3000 28 ms (an antisymmetric float32 astype("int8") 34 ms).
template <typename T>
bool tiled_structure(const T* p, uint64_t n, bool anti) {
    constexpr uint64_t kTile = 64;
    const uint64_t tiles = (n + kTile - 1) / kTile;
    std::atomic<bool> ok{true};
    ParallelFor(0, tiles, [&](size_t bi) {
        const uint64_t i0 = bi * kTile, i1 = std::min(n, i0 + kTile);
        for (uint64_t j0 = i0; j0 < n && ok.load(std::memory_order_relaxed); j0 += kTile) {
            const uint64_t j1 = std::min(n, j0 + kTile);
            bool good = true;
            for (uint64_t i = i0; i < i1; ++i)
                for (uint64_t j = std::max(j0, i); j < j1; ++j) {
                    const T x = p[i * n + j], y = p[j * n + i];
                    good &= anti ? static_cast<T>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y)) == T(0) &&
                                       (j != i || x == T(0))
                                 : x == y;
                }
            if (!good) ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load();
}

}  // namespace

bool has_structure(const MatrixBase& a, Structure s, double rtol, double atol) {
    if (s != Structure::SYMMETRIC && s != Structure::ANTISYMMETRIC && s != Structure::HERMITIAN)
        throw std::invalid_argument("has_structure: symmetric, antisymmetric or hermitian");
    const DataType dt = a.get_data_type();
    if (s == Structure::ANTISYMMETRIC && (dt == DataType::BIT || is_unsigned_int_dtype(dt)))
        throw std::invalid_argument(std::string("antisymmetric matrices need a signed dtype (got ") + dtype_name(dt) + ")");
    detail::require_square(s, a.rows(), a.cols());
    debug_trace::set_last("has_structure");
    const uint64_t n = a.rows();
    std::atomic<bool> ok{true};
    if (is_int_dtype(dt) && a.get_structure() == Structure::DENSE && !a.is_transposed() && !a.is_subview() &&
        a.get_scalar() == std::complex<double>(1.0, 0.0)) {
        std::optional<bool> r;
        visit_dtype(dt, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (rules::Rules<T>::is_int)
                if (const auto* d = dynamic_cast<const DenseMatrix<T>*>(&a))
                    r = tiled_structure<T>(d->data(), n, s == Structure::ANTISYMMETRIC);
        });
        if (r) return *r;
    }
    if (is_integer_or_bit(dt)) {
        // Exact, in the dtype's own wrapping arithmetic (NumPy's -A of int8 -128 is -128; packing
        // such a matrix as antisymmetric then raises OverflowError, pack_as).
        const uint64_t mask = int_width(dt) == 64 ? ~uint64_t{0} : (uint64_t{1} << int_width(dt)) - 1;
        const bool anti = s == Structure::ANTISYMMETRIC;
        return for_row_and_column_blocks<int64_t>(a, [&](uint64_t i0, uint64_t i1, const int64_t* r, const int64_t* c) {
            ParallelFor(i0, i1, [&](size_t i) {
                const int64_t* x = r + (i - i0) * n;
                const int64_t* y = c + (i - i0) * n;  // y[j] = a(j, i)
                for (uint64_t j = 0; j < n && ok.load(std::memory_order_relaxed); ++j) {
                    const bool good = anti ? ((static_cast<uint64_t>(x[j]) + static_cast<uint64_t>(y[j])) & mask) == 0 &&
                                                 (j != i || x[j] == 0)
                                           : x[j] == y[j];
                    if (!good) ok.store(false, std::memory_order_relaxed);
                }
            });
            return ok.load();
        });
    }
    auto run = [&](auto tag) {
        using W = typename decltype(tag)::type;
        return for_row_and_column_blocks<W>(a, [&](uint64_t i0, uint64_t i1, const W* r, const W* c) {
            ParallelFor(i0, i1, [&](size_t i) {
                const W* x = r + (i - i0) * n;
                const W* y = c + (i - i0) * n;
                for (uint64_t j = 0; j < n && ok.load(std::memory_order_relaxed); ++j) {
                    bool good;
                    if (s == Structure::SYMMETRIC) {
                        good = numpy_isclose(x[j], y[j], rtol, atol);
                    } else if (s == Structure::ANTISYMMETRIC) {
                        good = numpy_isclose(x[j], W(-y[j]), rtol, atol) &&
                               (j != i || numpy_isclose(x[j], W(0), rtol, atol));
                    } else {
                        good = numpy_isclose(x[j], rules::Rules<std::remove_cvref_t<decltype(y[j])>>::conj(y[j]), rtol, atol);
                    }
                    if (!good) ok.store(false, std::memory_order_relaxed);
                }
            });
            return ok.load();
        });
    };
    return is_complex_dtype(dt) ? run(type_tag<std::complex<double>>{}) : run(type_tag<double>{});
}

std::pair<bool, bool> causal_input_check(const MatrixBase& a) {
    const DataType dt = a.get_data_type();
    const uint64_t cols = a.cols();
    std::atomic<bool> nonbinary{false}, lower{false};
    debug_trace::set_last("causal_input_check");
    // Bits (the usual input, a NumPy bool array): only "lower" can hold, read from the words of
    // columns 0 .. i of each row. (Through int64 rows: 40 ms at n = 4000.)
    if (const auto* b = dynamic_cast<const DenseMatrix<bool>*>(&a); b && is_plain(a) && !a.is_subview()) {
        const uint64_t* w = b->data();
        const uint64_t stride = b->stride_bytes() / 8;
        ParallelFor(0, a.rows(), [&](size_t i) {
            if (lower.load(std::memory_order_relaxed)) return;
            const uint64_t last = std::min<uint64_t>(i, cols - 1);  // columns 0 .. last
            if (cols == 0) return;
            const uint64_t* r = w + i * stride;
            uint64_t any = 0;
            for (uint64_t q = 0; q < last / 64; ++q) any |= r[q];
            const uint64_t rem = last % 64;
            any |= r[last / 64] & (rem == 63 ? ~uint64_t{0} : (uint64_t{2} << rem) - 1);
            if (any) lower.store(true, std::memory_order_relaxed);
        });
        return {false, lower.load()};
    }
    // A causal matrix (bits, upper triangle, read as stored): nothing below its diagonal by
    // construction, so only a stored diagonal can be "lower" (n reads). Through the generic scan,
    // element by element, it is far too slow for a large causal set (its constructor checks the
    // matrix).
    if (const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&a);
        t && !a.is_subview() && !a.is_transposed() && a.get_scalar() == std::complex<double>(1.0, 0.0)) {
        bool diag = false;
        if (t->has_diagonal())
            for (uint64_t i = 0; i < std::min(a.rows(), cols) && !diag; ++i) diag = t->get(i, i);
        return {false, diag};
    }
    auto scan = [&](auto tag) {
        using W = typename decltype(tag)::type;
        for_row_blocks<W>(a, [&](uint64_t i0, uint64_t i1, const W* rows) {
            ParallelFor(i0, i1, [&](size_t i) {
                const W* v = rows + (i - i0) * cols;
                bool nb = false, lo = false;
                for (uint64_t j = 0; j < cols; ++j) {
                    const bool zero = v[j] == W(0);
                    if (!zero && !(v[j] == W(1))) nb = true;
                    if (!zero && j <= i) lo = true;
                }
                if (nb) nonbinary.store(true, std::memory_order_relaxed);
                if (lo) lower.store(true, std::memory_order_relaxed);
            });
            return true;
        });
    };
    if (is_integer_or_bit(dt)) scan(type_tag<int64_t>{});
    else if (is_complex_dtype(dt)) scan(type_tag<std::complex<double>>{});
    else scan(type_tag<double>{});
    return {nonbinary.load(), lower.load()};
}

// The stored region of a (view applied) copied into a new matrix of structure s in a's dtype.
// Exact for every dtype: one typed read into a plain dense copy (none when a is plain dense
// already), then whole stored rows copied (memcpy; bit rows shifted into place). Entries outside
// the stored region are not read (the caller vouches for them, e.g. pc.symmetric validates its
// input first). The symmetric family's diagonal goes through `set` for its checks.
std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, const std::vector<uint64_t>& rows, uint64_t c0,
                                        uint64_t width) {
    const DataType dt = a.get_data_type();
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || (a.is_conjugated() && is_complex_dtype(dt))) return nullptr;
    if (c0 + width > a.cols()) throw std::out_of_range("window_copy: columns out of range");
    for (const uint64_t i : rows)
        if (i >= a.rows()) throw std::out_of_range("window_copy: row out of range");
    const uint64_t nr = rows.size();
    debug_trace::set_last("window_copy");
    if (dt == DataType::BIT) {
        // Row i's bits hold columns fc .. fc + len - 1 (a causal matrix: fc = i + 1; dense: 0).
        // Output word q starts at column c = c0 + 64 q: bits from c - fc, or the row's first bits
        // shifted up past the zero columns before fc.
        std::unique_ptr<MatrixBase> h;
        const auto* tri = dynamic_cast<const TriangularMatrix<bool>*>(&a);
        const auto* den = dynamic_cast<const DenseMatrix<bool>*>(&a);
        if (a.is_transposed() || a.is_subview() || !(tri || den)) {
            // The whole matrix written out first: not for a small window of a large one.
            if (nr * width * 16 < a.rows() * a.cols()) return nullptr;
            h = write_out(a);  // transposes by 64 x 64 bit blocks
            tri = nullptr;
            den = static_cast<const DenseMatrix<bool>*>(h.get());
        }
        auto out = std::make_unique<DenseMatrix<bool>>(nr, width, std::string());
        uint64_t* ow = out->data();
        const uint64_t os = out->stride_bytes() / 8, nw = (width + 63) / 64;
        // A word shifted into place counts 8 steps of ParallelBlocks' rule (2^14 words inline):
        // a row a task handed every copy of 32 rows or more to the pool (C[idx] of a 200 causal
        // matrix 62 us, NumPy 3), blocks of 8K words left 2,500-4,096 row copies on one thread.
        const uint64_t* tri_words = tri ? tri->data() : nullptr;
        const uint64_t* den_words = den ? den->data() : nullptr;
        const uint64_t den_stride = den ? den->stride_bytes() / 8 : 0, den_cols = den ? den->cols() : 0;
        ParallelBlocks(nr, 8 * nw, [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) {
                const uint64_t i = rows[k];
                const uint64_t* w;
                uint64_t fc, len;
                if (tri) {
                    w = tri_words + tri->get_row_offset(i) / 8;
                    fc = tri->first_col(i);
                    len = tri->row_bits(i);
                } else {
                    w = den_words + i * den_stride;
                    fc = 0;
                    len = den_cols;
                }
                const uint64_t sw = (len + 63) / 64;
                uint64_t* o = ow + k * os;
                for (uint64_t q = 0; q < nw; ++q) {
                    const uint64_t c = c0 + 64 * q;
                    uint64_t v = c >= fc ? bits64_at(w, sw, c - fc) : (fc - c < 64 ? bits64_at(w, sw, 0) << (fc - c) : 0);
                    if (const uint64_t left = width - 64 * q; left < 64) v &= (uint64_t{1} << left) - 1;
                    o[q] = v;
                }
            }
        });
        return out;
    }
    std::vector<uint64_t> cols(width);
    for (uint64_t j = 0; j < width; ++j) cols[j] = c0 + j;
    return gather_rows(a, rows, cols);  // rows read in bulk in a's own type (Gather.cpp rows_into)
}

namespace {

// An antisymmetric integer element needs a negative in its dtype: the most negative value has
// none (-(-128) is not an int8), and SymmetricMatrix::set refuses it. pack_as copies stored
// rows without set(), so it checks them here: p row-major, `cols` wide, the strict upper
// triangle of its first n rows.
template <typename T>
void require_negatable_upper(const T* p, uint64_t n, uint64_t cols) {
    if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) {
        constexpr T lowest = std::numeric_limits<T>::min();
        std::atomic<bool> found{false};
        ParallelFor(0, n, [&](size_t i) {
            const T* row = p + i * cols;
            unsigned hit = 0;  // no early exit: the loop vectorises
            for (uint64_t j = i + 1; j < cols; ++j) hit |= static_cast<unsigned>(row[j] == lowest);
            if (hit) found.store(true, std::memory_order_relaxed);
        });
        if (found.load())
            throw std::overflow_error("antisymmetric matrix: the negative of this value does not fit the dtype");
    } else {
        (void)p, (void)n, (void)cols;
    }
}

// `x`, as an expression that depends on `tag`: inside a generic lambda nested in another, a branch
// that names only the outer lambda's types is checked by Clang for every outer instantiation,
// though `if constexpr` on the inner parameter discards it (GCC defers it). Naming `x` through the
// inner parameter defers it on both.
template <typename Tag, typename X>
const X& dependent_on(Tag, const X& x) { return x; }

}  // namespace

std::unique_ptr<MatrixBase> pack_as(const MatrixBase& a, Structure s, bool has_diagonal) {
    MatrixOptions opts;
    opts.has_diagonal = has_diagonal;
    const DataType dt = a.get_data_type();
    const uint64_t n = a.rows(), cols = a.cols();
    if (s == Structure::DENSE) {
        // A dense copy: written out when a is a view or structured (a new matrix already), its
        // storage copied when plain dense. (Element by element: copy() of a 1900 x 2950 window
        // took 80-90 ms in every dtype, NumPy 1-13.)
        if (!(is_plain(a) && a.get_structure() == Structure::DENSE)) return write_out(a);
        auto out = make_matrix(s, dt, n, cols, "", opts);
        const size_t bytes = out->require_mapper()->get_data_size();
        if (a.require_mapper()->get_data_size() >= bytes) {
            debug_trace::set_last("pack_as.dense_copy");
            ParallelCopy(out->require_mapper()->get_data(), a.require_mapper()->get_data(), bytes);
            return out;
        }
    }
    if (s != Structure::DENSE) detail::require_square(s, a.rows(), a.cols());
    auto out = make_matrix(s, dt, a.rows(), a.cols(), "", opts);
    if (s == Structure::IDENTITY) return out;
    // The same packed class, plain (A.copy() of a triangle or a symmetric matrix): its storage
    // copied, not written out dense and packed again. Not a view over bits (another storage behind the same structure).
    if (a.get_structure() == s && is_plain(a) && !dynamic_cast<const BitView*>(&a)) {
        const auto* ta = dynamic_cast<const TriangularMatrixBase*>(&a);
        const bool same_diag = s != Structure::TRIANGULAR || (ta && ta->has_diagonal() == opts.has_diagonal);
        const size_t bytes = out->require_mapper()->get_data_size();
        if (same_diag && a.require_mapper()->get_data_size() == bytes) {
            debug_trace::set_last("pack_as.same_class_copy");
            if (bytes) ParallelCopy(out->require_mapper()->get_data(), a.require_mapper()->get_data(), bytes);
            return out;
        }
    }
    std::unique_ptr<MatrixBase> copy;
    const bool plain_dense = is_plain(a) && a.get_structure() == Structure::DENSE;
    if (!plain_dense) copy = write_out(a);
    const MatrixBase& d = plain_dense ? a : *copy;
    const bool diag = s == Structure::TRIANGULAR && opts.has_diagonal;
    auto stored = [&](uint64_t i, uint64_t j) {
        switch (s) {
            case Structure::TRIANGULAR: return diag ? j >= i : j > i;
            case Structure::DIAGONAL: return i == j;
            case Structure::ANTISYMMETRIC: return j > i;
            case Structure::SYMMETRIC: case Structure::HERMITIAN: case Structure::SKEW_HERMITIAN: return j >= i;
            default: return true;
        }
    };
    debug_trace::set_last("pack_as");
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* srcp = dynamic_cast<const typename DenseMatrixOf<T>::type*>(&d);
        std::unique_ptr<MatrixBase> fallback;
        if (!srcp) {  // a dense class outside the catalogue's (should not happen): write it out
            fallback = write_out(d);
            srcp = &static_cast<const typename DenseMatrixOf<T>::type&>(*fallback);
        }
        const auto& src = *srcp;
        visit_structure(s, [&](auto st) {
            constexpr Structure S = decltype(st)::value;
            if constexpr (offered<S, T>()) {
                auto& dst = static_cast<typename ClassOf<S, T>::type&>(*out);
                using E = T;
                const auto& srcd = dependent_on(st, src);  // the bool / packed branches below
                constexpr bool packed_rows = S == Structure::TRIANGULAR || S == Structure::SYMMETRIC ||
                                             S == Structure::ANTISYMMETRIC || S == Structure::HERMITIAN ||
                                             S == Structure::SKEW_HERMITIAN;
                if constexpr (S == Structure::DIAGONAL) {
                    for (uint64_t i = 0; i < n; ++i) dst.set_diagonal(i, E(src.get(i, i)));
                } else if constexpr (S == Structure::TRIANGULAR && rules::Rules<T>::is_bool) {
                    // Bit rows: row i of the triangle holds columns first_col(i).. from bit 0.
                    const uint64_t* sw = srcd.data();
                    const uint64_t sstride = srcd.stride_bytes() / 8;
                    const uint64_t src_words = (cols + 63) / 64;
                    uint64_t* dw = dst.data();
                    ParallelFor(0, n, [&](size_t i) {
                        const uint64_t first = dst.first_col(i), bits = dst.row_bits(i);
                        const uint64_t* row = sw + i * sstride;
                        uint64_t* out_row = dw + dst.get_row_offset(i) / 8;
                        for (uint64_t w = 0; w * 64 < bits; ++w) {
                            const uint64_t b = first + w * 64, k = b / 64, sh = b % 64;
                            uint64_t v = row[k] >> sh;
                            if (sh && k + 1 < src_words) v |= row[k + 1] << (64 - sh);
                            const uint64_t left = bits - w * 64;
                            if (left < 64) v &= (uint64_t{1} << left) - 1;
                            out_row[w] = v;
                        }
                    });
                } else if constexpr (packed_rows && rules::Rules<T>::is_bool) {
                    // Bool symmetric storage is one byte per element: the dense bit rows unpacked.
                    const uint64_t* sw = srcd.data();
                    const uint64_t sstride = srcd.stride_bytes() / 8;
                    char* base = reinterpret_cast<char*>(dst.data());
                    ParallelFor(0, n, [&](size_t i) {
                        const uint64_t first = (S == Structure::TRIANGULAR && !diag) ? i + 1 : i;
                        if (first >= cols) return;
                        unpack_bits(sw + i * sstride, first, cols - first, reinterpret_cast<bool*>(base + dst.get_row_offset(i)));
                    });
                    if constexpr (S != Structure::TRIANGULAR) {
                        for (uint64_t i = 0; i < n; ++i) dst.set(i, i, src.get(i, i));  // the diagonal checks
                    }
                } else if constexpr (packed_rows && !rules::Rules<T>::is_bool) {
                    const T* sp = srcd.data();
                    if constexpr (S == Structure::ANTISYMMETRIC) require_negatable_upper(sp, n, cols);
                    char* base = reinterpret_cast<char*>(dst.data());
                    ParallelFor(0, n, [&](size_t i) {
                        const uint64_t first = (S == Structure::TRIANGULAR && !diag) ? i + 1 : i;
                        if (first >= cols) return;
                        std::memcpy(base + dst.get_row_offset(i), sp + i * cols + first, (cols - first) * sizeof(T));
                    });
                    if constexpr (S != Structure::TRIANGULAR) {
                        for (uint64_t i = 0; i < n; ++i) {
                            T d = src.get(i, i);
                            // A Hermitian diagonal is real and a skew-Hermitian one imaginary. The
                            // caller found the matrix to have the structure, within its tolerance
                            // (pc.hermitian: the diagonal of G @ G.conj().T has imaginary parts of
                            // rounding size); the part the structure excludes is dropped, as the
                            // lower triangle is.
                            if constexpr (requires { d.imag(); }) {
                                if constexpr (S == Structure::HERMITIAN) d = T(std::complex<double>(static_cast<double>(d.real()), 0.0));
                                if constexpr (S == Structure::SKEW_HERMITIAN) d = T(std::complex<double>(0.0, static_cast<double>(d.imag())));
                            }
                            dst.set(i, i, d);  // the diagonal checks
                        }
                    }
                } else {
                    for (uint64_t i = 0; i < n; ++i)
                        for (uint64_t j = 0; j < cols; ++j)
                            if (stored(i, j)) dst.set(i, j, E(src.get(i, j)));
                }
            }
        });
    });
    return out;
}

std::unique_ptr<MatrixBase> diagonal_row(const MatrixBase& m) {
    const Structure st = m.get_structure();
    const DataType dt = m.get_data_type();
    if ((st != Structure::DIAGONAL && st != Structure::IDENTITY) || m.is_subview() || m.rows() != m.cols() ||
        (dt != DataType::BIT && !is_signed_int_dtype(dt)))
        return nullptr;
    const uint64_t n = m.rows();
    std::vector<int64_t> v(n);
    read_diagonal(m, v.data());
    debug_trace::set_last("diagonal_row");
    if (dt == DataType::BIT) {
        auto row = std::make_unique<DenseMatrix<bool>>(1, n, std::string());
        row->fill(false);
        for (uint64_t i = 0; i < n; ++i)
            if (v[i] != 0) row->set(0, i, true);
        return row;
    }
    auto row = std::make_unique<DenseMatrix<int64_t>>(1, n, std::string());
    if (n) std::copy(v.begin(), v.end(), row->data());
    return dt == DataType::INT64 ? std::unique_ptr<MatrixBase>(std::move(row)) : convert(*row, dt, Keep::Dense);
}

std::unique_ptr<MatrixBase> diagonal_from_vector(const VectorBase& v) {
    auto row = write_out(*as_row_matrix(v));
    const uint64_t n = row->cols();
    const DataType dt = row->get_data_type();
    auto out = make_matrix(Structure::DIAGONAL, dt, n, n, "", MatrixOptions{});
    debug_trace::set_last("diagonal_from_vector");
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto& src = static_cast<const typename DenseMatrixOf<T>::type&>(*row);
        auto& dst = static_cast<typename ClassOf<Structure::DIAGONAL, T>::type&>(*out);
        using E = T;
        for (uint64_t i = 0; i < n; ++i) dst.set_diagonal(i, E(src.get(0, i)));
    });
    return out;
}


}  // namespace pycauset

