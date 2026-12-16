// Conversions between dtypes and structures (convert, write_out, pack_as, has_structure,
// diagonal_from_vector). Declared in ScalarOps.hpp; the exact conversion is the scalar kernel's
// multiply by one (ScalarOpsDetail.hpp).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "MapFamily.hpp"
#include "Pattern.hpp"
#include "ScalarOpsDetail.hpp"
#include "Values.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"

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
        // The values as dense bit words (the reader's bit write-out, RawRows.hpp).
        auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());  // zeroed
        values::bit_words(a, *out);
        return out;
    }
    // Multiplying by one in the target type is an exact conversion (ints, floats, complex).
    return run_exact(a, dt, ScalarOpKind::Mul, ScalarArg::from_int64(1), keep == Keep::Structure);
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

static bool antisymmetric_stores_lowest(const MatrixBase& m);

std::unique_ptr<MatrixBase> convert(const MatrixBase& a, DataType dt, Keep keep) {
    if (keep == Keep::Structure) {
        if (auto r = identity_as(a, dt)) return r;
    }
    // A real identity with a non-finite factor (I * inf, I * nan), written out: the factor on the
    // diagonal and 0 at every other place, a structural zero whatever the factor (its reads and
    // the export give that), then cast as plain values. Through the factor, a rectangular one
    // read 0 * inf = nan off the diagonal (materialize, X + 0; astype("int32") gave INT_MIN
    // everywhere), and a real one into a complex dtype inf + nan i on it.
    if (a.get_structure() == Structure::IDENTITY && !a.is_subview() && !is_complex_dtype(a.get_data_type())) {
        const std::complex<double> f = a.is_conjugated() ? std::conj(a.get_scalar()) : a.get_scalar();
        if (f.imag() == 0.0 && !std::isfinite(f.real()) && (a.rows() != a.cols() || is_complex_dtype(dt))) {
            auto plain = ObjectFactory::create_matrix(a.rows(), a.cols(), DataType::FLOAT64, Structure::DENSE, "");
            const double d = a.rows() > 0 && a.cols() > 0 ? a.get_element_as_double(0, 0) : 0.0;
            for (uint64_t i = 0; i < std::min(a.rows(), a.cols()); ++i) plain->set_element_as_double(i, i, d);
            debug_trace::set_last("convert.identity_nonfinite");
            return dt == DataType::FLOAT64 ? std::move(plain) : convert(*plain, dt, keep);
        }
    }
    auto out = convert_body(a, dt, keep);
    // An integer cast that reached the dtype's most negative value in an antisymmetric class: the
    // class cannot hold it (it has no negative), the values (NumPy's: the value on both sides)
    // are written out dense. (A cast keeps antisymmetry otherwise: it is modular, cast(-x) =
    // -cast(x) whenever cast(x) is not that value; an int16 matrix holding 128 cast to int8
    // stores -128.)
    if (dt != a.get_data_type() && antisymmetric_stores_lowest(*out)) return write_out(*out);
    return out;
}

std::unique_ptr<MatrixBase> write_out(const MatrixBase& a) {
    debug_trace::set_last("write_out");
    return convert(a, a.get_data_type(), Keep::Dense);
}


namespace {

// f(type_tag<W>) with W the type a's values are read in: its compute type (half precision in
// single, bools as uint8), every value exact.
template <typename F>
void with_compute_type(const MatrixBase& a, F&& f) {
    const DataType dt = a.get_data_type();
    const DataType w = promotion::compute_dtype_for(dt == DataType::BIT ? DataType::UINT8 : dt, dt, promotion::Compute::Convert);
    visit_dtype(w, [&](auto tag) {
        if constexpr (values::is_compute_v<typename decltype(tag)::type>) f(tag);
        else throw std::logic_error(std::string("no compute type for ") + dtype_name(dt));
    });
}

// Rows [i0, i1) of r's operand (cols wide): rows[i - i0] is row i, in storage where the reader
// has it as it is, else in buf ((i1 - i0) * cols values). A block is read whole where the reader
// reads rows so (bits, closures, transposed and mirrored classes).
template <typename W>
void row_block(const values::Reader<W>& r, uint64_t i0, uint64_t i1, uint64_t cols, W* buf, const W** rows) {
    if (r.reads_rows()) {
        r.rows(i0, i1, buf);
        for (uint64_t i = i0; i < i1; ++i) rows[i - i0] = buf + (i - i0) * cols;
        return;
    }
    for (uint64_t i = i0; i < i1; ++i) rows[i - i0] = r.segment(i, 0, cols, buf + (i - i0) * cols);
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

// Whether x = a(i, j) and its mirror y = a(j, i) agree with structure s (diag: i == j).
// Integers and bools exactly, in the dtype's wrapping arithmetic (NumPy's -A of int8 -128 is
// -128; packing such a matrix as antisymmetric then raises OverflowError, pack_as); floats and
// complex values by NumPy's isclose in double precision.
template <typename W>
PYCAUSET_SCALAR_INLINE bool mirrors(Structure s, const W& x, const W& y, bool diag, double rtol, double atol) {
    using R = rules::Rules<W>;
    if constexpr (R::is_int) {
        if (s == Structure::ANTISYMMETRIC) return R::add(x, y) == W(0) && (!diag || x == W(0));
        return x == y;
    } else {
        using D = typename R::Wide;
        const D u = R::widen(x), v = R::widen(y);
        if (s == Structure::SYMMETRIC) return numpy_isclose(u, v, rtol, atol);
        if (s == Structure::ANTISYMMETRIC) return numpy_isclose(u, D(-v), rtol, atol) && (!diag || numpy_isclose(u, D(0), rtol, atol));
        return numpy_isclose(u, rules::Rules<D>::conj(v), rtol, atol);
    }
}

// Whether an antisymmetric matrix of a signed integer dtype W (one this file made: its stored
// rows are W) stores W's most negative value, which has no negative (-(-128) is not an int8): the
// class cannot hold it. Its strict upper rows read from storage, in parallel.
template <typename W>
bool stores_lowest(const MatrixBase& m) {
    if constexpr (rules::Rules<W>::kind != rules::Kind::Signed) {
        return false;
    } else {
        const uint64_t n = m.rows();
        const values::Reader<W> r(m);
        std::atomic<bool> found{false};
        ParallelBlocks(n, n / 2 + 1, [&](size_t i0, size_t i1) {
            const core::PoolScratch<W> buf(n);
            unsigned hit = 0;  // no early exit: the loop vectorises
            for (uint64_t i = i0; i < i1 && i + 1 < n; ++i) {
                const W* row = r.segment(i, i + 1, n, buf.get());
                for (uint64_t k = 0; k < n - i - 1; ++k) hit |= static_cast<unsigned>(row[k] == std::numeric_limits<W>::min());
            }
            if (hit) found.store(true, std::memory_order_relaxed);
        });
        return found.load();
    }
}

// Whether a (n x n) has structure s, read as W (has_structure).
template <typename W>
bool mirrored(const MatrixBase& a, Structure s, double rtol, double atol) {
    const uint64_t n = a.rows();
    const values::Reader<W> r(a);
    std::atomic<bool> ok{true};
    constexpr uint64_t kTile = 64;
    if (r.segments_cheap()) {
        // Segments from storage (dense values, every segment in storage: no whole-row reads):
        // 64 x 64 tiles of the upper triangle, each against its mirror tile, rows of tiles in
        // parallel (each element read once; the rows of A and of A.T read as int64 took 28 ms
        // for int8 at n = 3000).
        const W* flat = r.contiguous();  // (the storage as it is: no segment to find)
        ParallelFor(0, (n + kTile - 1) / kTile, [&](size_t b) {
            const uint64_t i0 = b * kTile, i1 = std::min(n, i0 + kTile);
            const core::PoolScratch<W> bx(kTile), by(kTile * kTile);
            for (uint64_t j0 = i0; j0 < n && ok.load(std::memory_order_relaxed); j0 += kTile) {
                const uint64_t j1 = std::min(n, j0 + kTile);
                // The mirror tile, (j, i) at y[(j - j0) * ys + i - i0]: the storage, or its rows
                // gathered into one buffer.
                const W* y = flat ? flat + j0 * n + i0 : by.get();
                const uint64_t ys = flat ? n : kTile;
                for (uint64_t j = j0; j < j1 && !flat; ++j) {
                    W* dst = by.get() + (j - j0) * kTile;
                    const W* p = r.segment(j, i0, i1, dst);
                    if (p != dst) std::copy(p, p + (i1 - i0), dst);
                }
                bool good = true;
                for (uint64_t i = i0; i < i1; ++i) {
                    const W* x = flat ? flat + i * n + j0 : r.segment(i, j0, j1, bx.get());
                    for (uint64_t j = std::max(j0, i); j < j1; ++j) good &= mirrors(s, x[j - j0], y[(j - j0) * ys + i - i0], i == j, rtol, atol);
                }
                if (!good) ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load();
    }
    // Otherwise blocks of whole rows of a and of its transpose side by side. (The class's own
    // transpose, O(1) for every class: the symmetric family and C +- C.T hold theirs as a factor
    // and a conjugation, and their readers do not read the transposed flag that
    // transposed_clone() toggles.)
    const auto t = a.transpose();
    const values::Reader<W> rt(*t);
    ParallelFor(0, (n + kTile - 1) / kTile, [&](size_t b) {
        const uint64_t i0 = b * kTile, i1 = std::min(n, i0 + kTile);
        if (!ok.load(std::memory_order_relaxed)) return;
        const core::PoolScratch<W> bx((i1 - i0) * n), by((i1 - i0) * n);
        const W *x[kTile], *y[kTile];
        row_block(r, i0, i1, n, bx.get(), x);
        row_block(rt, i0, i1, n, by.get(), y);  // y[i - i0][j] = a(j, i)
        bool good = true;
        for (uint64_t i = i0; i < i1; ++i)
            for (uint64_t j = 0; j < n; ++j) good &= mirrors(s, x[i - i0][j], y[i - i0][j], i == j, rtol, atol);
        if (!good) ok.store(false, std::memory_order_relaxed);
    });
    return ok.load();
}

// (nonbinary, lower) of causal_input_check from a's values read as W, a block of rows at a time.
template <typename W>
std::pair<bool, bool> causal_values(const MatrixBase& a) {
    const uint64_t rows = a.rows(), cols = a.cols();
    const values::Reader<W> r(a);
    std::atomic<bool> nonbinary{false}, lower{false};
    constexpr uint64_t kBlock = 16;
    ParallelFor(0, (rows + kBlock - 1) / kBlock, [&](size_t blk) {
        const uint64_t i0 = blk * kBlock, i1 = std::min(rows, i0 + kBlock);
        const core::PoolScratch<W> buf((i1 - i0) * cols);
        const W* v[kBlock];
        row_block(r, i0, i1, cols, buf.get(), v);
        unsigned nb = 0, lo = 0;  // (no early exit: the loops vectorise)
        for (uint64_t i = i0; i < i1; ++i) {
            const W* x = v[i - i0];
            for (uint64_t j = 0, k = std::min(i + 1, cols); j < k; ++j) lo |= static_cast<unsigned>(x[j] != W(0));
            for (uint64_t j = 0; j < cols; ++j) nb |= static_cast<unsigned>(x[j] != W(0)) & static_cast<unsigned>(x[j] != W(1));
        }
        if (nb) nonbinary.store(true, std::memory_order_relaxed);
        if (lo) lower.store(true, std::memory_order_relaxed);
    });
    return {nonbinary.load(), lower.load()};
}

}  // namespace

// An antisymmetric integer result that stores its dtype's most negative value (convert, pack_as).
static bool antisymmetric_stores_lowest(const MatrixBase& m) {
    bool r = false;
    if (m.get_structure() == Structure::ANTISYMMETRIC && is_signed_int_dtype(m.get_data_type()))
        with_compute_type(m, [&](auto tag) { r = stores_lowest<typename decltype(tag)::type>(m); });
    return r;
}

bool has_structure(const MatrixBase& a, Structure s, double rtol, double atol) {
    if (s != Structure::SYMMETRIC && s != Structure::ANTISYMMETRIC && s != Structure::HERMITIAN)
        throw std::invalid_argument("has_structure: symmetric, antisymmetric or hermitian");
    const DataType dt = a.get_data_type();
    if (s == Structure::ANTISYMMETRIC && (dt == DataType::BIT || is_unsigned_int_dtype(dt)))
        throw std::invalid_argument(std::string("antisymmetric matrices need a signed dtype (got ") + dtype_name(dt) + ")");
    detail::require_square(s, a.rows(), a.cols());
    debug_trace::set_last("has_structure");
    bool r = false;
    with_compute_type(a, [&](auto tag) { r = mirrored<typename decltype(tag)::type>(a, s, rtol, atol); });
    return r;
}

std::pair<bool, bool> causal_input_check(const MatrixBase& a) {
    const uint64_t rows = a.rows(), cols = a.cols();
    debug_trace::set_last("causal_input_check");
    if (rows == 0 || cols == 0) return {false, false};
    std::atomic<bool> lower{false};
    // Bits whose clear and set bits read 0 and 1 (the usual input, a NumPy bool array, and a
    // causal matrix): only "lower" can hold. Dense bits: read from the words of columns 0 .. i of
    // each row (through int64 rows: 40 ms at n = 4000). A triangle has nothing below its diagonal
    // by construction, so only a stored diagonal can be "lower" (n reads; element by element a
    // large causal set was far too slow, and its constructor checks the matrix).
    if (const auto b = values::Reader<std::complex<double>>(a).bit_storage(); b.words && b.v0 == 0.0 && b.v1 == 1.0) {
        if (b.triangle) {
            bool diag = false;
            for (uint64_t i = 0; i < std::min(rows, cols) && b.has_diagonal && !diag; ++i) diag = a.get_element_as_double(i, i) != 0.0;
            return {false, diag};
        }
        ParallelFor(0, rows, [&](size_t i) {
            if (lower.load(std::memory_order_relaxed)) return;
            const uint64_t last = std::min<uint64_t>(i, cols - 1);  // columns 0 .. last
            const uint64_t* r = b.words + i * b.stride;
            uint64_t any = 0;
            for (uint64_t q = 0; q < last / 64; ++q) any |= r[q];
            const uint64_t rem = last % 64;
            any |= r[last / 64] & (rem == 63 ? ~uint64_t{0} : (uint64_t{2} << rem) - 1);
            if (any) lower.store(true, std::memory_order_relaxed);
        });
        return {false, lower.load()};
    }
    // Otherwise the values, in their compute type.
    std::pair<bool, bool> r;
    with_compute_type(a, [&](auto tag) { r = causal_values<typename decltype(tag)::type>(a); });
    return r;
}

std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, const std::vector<uint64_t>& rows, uint64_t c0,
                                        uint64_t width) {
    const DataType dt = a.get_data_type();
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || (a.is_conjugated() && is_complex_dtype(dt))) return nullptr;
    if (c0 + width > a.cols()) throw std::out_of_range("window_copy: columns out of range");
    for (const uint64_t i : rows)
        if (i >= a.rows()) throw std::out_of_range("window_copy: row out of range");
    debug_trace::set_last("window_copy");
    std::vector<uint64_t> cols(width);
    for (uint64_t j = 0; j < width; ++j) cols[j] = c0 + j;
    return gather_rows(a, rows, cols);  // rows read in bulk in a's own type (bits: values::bit_words)
}

// Bools: a's values as dense bit words (written out unless plain dense: values::bit_words), then
// each stored row copied: a triangle's bits a word at a time (row_window, the one copy between bit
// rows), the bytes of a symmetric or a diagonal matrix unpacked.
static std::unique_ptr<MatrixBase> pack_bits(const MatrixBase& a, Structure s, bool has_diagonal) {
    std::unique_ptr<MatrixBase> copy;
    if (!(is_plain(a) && a.get_structure() == Structure::DENSE)) copy = write_out(a);
    const auto& d = static_cast<const DenseMatrix<bool>&>(copy ? *copy : a);
    const uint64_t n = a.rows(), stride = d.stride_bytes() / 8, nw = (n + 63) / 64;
    MatrixOptions opts;
    opts.has_diagonal = has_diagonal;
    auto out = make_matrix(s, DataType::BIT, n, n, "", opts);
    const uint64_t* w = d.data();
    auto* t = s == Structure::TRIANGULAR ? &static_cast<TriangularMatrix<bool>&>(*out) : nullptr;
    uint64_t* tw = t ? t->data() : nullptr;
    ParallelFor(0, n, [&](size_t i) {
        const auto c = pattern::stored_columns(s, has_diagonal, i, n);
        if (c.j0 >= c.j1) return;
        if (!t) return unpack_bits(w + i * stride, c.j0, c.j1 - c.j0, map::out_row<bool>(*out, i));
        row_window(w + i * stride, nw, 0, c.j0, c.j1 - c.j0, tw + t->get_row_offset(i) / 8);
    });
    return out;
}

// The stored region of a (view applied) copied into a new matrix of structure s in a's dtype.
// Exact for every dtype. Entries outside the stored region are not read (the caller vouches for
// them, e.g. pc.symmetric validates its input first). Plain storage of the same class (A.copy())
// is copied as it is; otherwise the values are read into the class (the map of the identity: a
// stored row of a dense operand is a copy of its storage), bools through their bit words. An
// antisymmetric matrix's diagonal must be zero and a Hermitian one keeps its real part (a
// skew-Hermitian one its imaginary part): the caller found the matrix to have the structure,
// within its tolerance (pc.hermitian: the diagonal of G @ G.conj().T has imaginary parts of
// rounding size), and the part the structure excludes is dropped, as the lower triangle is.
std::unique_ptr<MatrixBase> pack_as(const MatrixBase& a, Structure s, bool has_diagonal) {
    const DataType dt = a.get_data_type();
    const uint64_t n = a.rows(), cols = a.cols();
    has_diagonal = has_diagonal && s == Structure::TRIANGULAR;
    if (s != Structure::DENSE) detail::require_square(s, n, cols);
    if (s == Structure::IDENTITY || !is_offered(s, dt)) return make_matrix(s, dt, n, cols);  // (raises for a pair not offered)
    // The same class, plain (A.copy() of a dense matrix, a triangle or a symmetric matrix): its
    // storage copied. (Element by element, copy() of a 1900 x 2950 window took 80-90 ms in every
    // dtype, NumPy 1-13.) Not a view over bits: another storage behind the same class.
    if (a.get_structure() == s && is_plain(a) && !values::bit_view(a) && pattern::has_diagonal(a) == has_diagonal) {
        MatrixOptions opts;
        opts.has_diagonal = has_diagonal;
        auto out = make_matrix(s, dt, n, cols, "", opts);
        const size_t bytes = out->require_mapper()->get_data_size(), have = a.require_mapper()->get_data_size();
        if (s == Structure::DENSE ? have >= bytes : have == bytes) {
            debug_trace::set_last("pack_as.same_class_copy");
            if (bytes) ParallelCopy(out->require_mapper()->get_data(), a.require_mapper()->get_data(), bytes);
            return out;
        }
    }
    if (s == Structure::DENSE) return write_out(a);
    if (s == Structure::ANTISYMMETRIC) {
        std::vector<std::complex<double>> d(n);
        read_diagonal(a, d.data());
        if (std::any_of(d.begin(), d.end(), [](const std::complex<double>& z) { return z != 0.0; }))
            throw std::invalid_argument("Diagonal of an antisymmetric matrix must be zero");
    }
    debug_trace::set_last("pack_as");
    if (dt == DataType::BIT) return pack_bits(a, s, has_diagonal);
    auto out = detail::convert_into(a, s, has_diagonal, dt);
    if (antisymmetric_stores_lowest(*out))
        throw std::overflow_error("antisymmetric matrix: the negative of this value does not fit the dtype");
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

