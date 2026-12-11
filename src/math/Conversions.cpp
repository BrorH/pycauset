// Conversions between dtypes and structures (convert, write_out, pack_as, has_structure,
// diagonal_from_vector). Declared in ScalarOps.hpp; the exact conversion is the scalar kernel's
// multiply by one (ScalarOpsDetail.hpp).
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "ScalarOpsDetail.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/TileRead.hpp"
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
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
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

// The one conversion (materialize, write_out, cast_to and to_dense were four
// bodies of this). Multiplying by one in the target type is exact; half-precision targets go
// through float64 / complex128 and round once (always dense); a bool target only from bool.
namespace {
// An unmaterialized closure C +- C^T written out dense in a real dtype O: the upper rows from C's
// bits, the lower ones from C^T's (a bit transpose), each through a two-value table (the
// closure's logical values; the mirror below), the diagonal its own value. Through the generic
// element reader 2.8 ms for 0.5 (C - C^T) at n = 1024, half of a closure @ closure product's
// overhead over dgemm. (A function template: CLAUDE.md's MSVC rule.)
template <typename O>
std::unique_ptr<MatrixBase> closure_dense(const BitClosureMatrix& cl, double v1, double v0, double w1, double w0, double d) {
    const uint64_t n = cl.rows();
    const auto& bits = cl.bits();
    auto lower = convert(*bits.transposed_clone(), DataType::BIT, Keep::Dense);  // C^T: row i has columns < i
    const auto* lb = dynamic_cast<const DenseMatrix<bool>*>(lower.get());
    if (!lb) return nullptr;
    std::unique_ptr<DenseMatrix<O>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseMatrix<O>>(n, n, std::string());
    }
    O* z = out->data();
    const auto* ub = reinterpret_cast<const char*>(bits.data());
    const uint64_t* lw = lb->data();
    const uint64_t lstride = lb->stride_bytes() / 8;
    const O tu[2] = {static_cast<O>(v0), static_cast<O>(v1)}, tl[2] = {static_cast<O>(w0), static_cast<O>(w1)};
    const O dv = static_cast<O>(d);
    ParallelFor(0, n, [&](size_t i) {
        O* row = z + i * n;
        if (i > 0) spread_bits(lw + i * lstride, i, tl, row);
        row[i] = dv;
        const uint64_t nb = bits.row_bits(i);  // columns i + 1 ..
        if (nb) spread_bits(reinterpret_cast<const uint64_t*>(ub + bits.get_row_offset(i)), nb, tu, row + i + 1);
    });
    debug_trace::set_last("convert.closure_dense");
    return out;
}
// A packed class (triangular, diagonal, the symmetric family) between a half-precision dtype and a
// wider float / complex one, structure kept (review/features/TIERS.md: float16 / complex32 compute
// in float32 / complex64). Widening is exact, so the source's view (factor, conjugation, transpose)
// is kept as the result's view; narrowing rounds each stored value once, as the dense path does,
// and takes plain sources only (a transpose is a flag). Null: not this case.
template <typename To, typename From>
std::unique_ptr<MatrixBase> packed_cast(const MatrixBase& a) {
    const uint64_t n = a.rows();
    auto rows_of = [&](const auto& src, auto& dst, auto first_col) {
        const auto* sb = reinterpret_cast<const uint8_t*>(src.data());
        auto* db = reinterpret_cast<uint8_t*>(dst.data());
        ParallelFor(0, n, [&](size_t i) {
            const uint64_t j0 = first_col(i);
            if (j0 >= n) return;
            const From* x = reinterpret_cast<const From*>(sb + src.get_row_offset(i));
            To* z = reinterpret_cast<To*>(db + dst.get_row_offset(i));
            for (uint64_t k = 0; k < n - j0; ++k) z[k] = To(x[k]);
        });
    };
    std::unique_ptr<MatrixBase> out;
    if (const auto* t = dynamic_cast<const TriangularMatrix<From>*>(&a)) {
        auto r = std::make_unique<TriangularMatrix<To>>(n, std::string(), t->has_diagonal());
        const bool d = t->has_diagonal();
        rows_of(*t, *r, [d](uint64_t i) { return d ? i : i + 1; });
        out = std::move(r);
    } else if (const auto* sm = dynamic_cast<const SymmetricMatrix<From>*>(&a)) {
        auto r = std::make_unique<SymmetricMatrix<To>>(n, std::string(), sm->kind());
        rows_of(*sm, *r, [](uint64_t i) { return i; });
        out = std::move(r);
    } else if (const auto* dg = dynamic_cast<const DiagonalMatrix<From>*>(&a); dg && a.get_structure() == Structure::DIAGONAL) {
        auto r = std::make_unique<DiagonalMatrix<To>>(n, std::string());
        const From* x = dg->data();
        To* z = r->data();
        ParallelForRange(0, n, [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) z[k] = To(x[k]);
        });
        out = std::move(r);
    } else {
        return nullptr;
    }
    out->set_scalar(a.get_scalar());
    out->set_conjugated(a.is_conjugated());
    out->set_transposed(a.is_transposed());
    debug_trace::set_last("convert.packed_cast");
    return out;
}

// A packed class (a triangle or the symmetric family; no factor, no conjugation, no window, any
// orientation) in its own dtype, written out dense. The symmetric family: each stored row copied
// into its result row (through the mirror when transposed: (S^T)(i, j) = S(j, i) is the mirror of
// the stored (i, j); the diagonal as stored), then the half below the diagonal from the packed
// rows, 32 x 32 tiles of the result (through the mirror, -v, conj v, -conj v, when not
// transposed). A triangle: its rows, or transposed its packed rows read a tile at a time, and
// zeros elsewhere. The general path (the
// scalar kernel's row reader, A * 1) gathered each mirrored element from its own packed row and
// made a second pass: a 384 x 384 float32 symmetric 85 us against NumPy's 14 us copy, twice for
// every structured matmul.
template <typename T, Structure K>
void packed_dense_rows(const TriangularMatrixBase& src, bool tri, uint64_t skip, bool tr, T* dst, uint64_t n) {
    using Sym = SymmetricMatrix<T>;
    const char* base = static_cast<const char*>(src.require_mapper()->get_data());
    auto row = [&](uint64_t r) { return reinterpret_cast<const T*>(base + src.get_row_offset(r)); };  // columns r + skip ..
    // On one thread below 2 MiB: a 384 x 384 float32 (576 KiB) took 55 us on one, 140-270 on
    // four (each worker's wake-up, the lines it writes moved to the next reader).
    const bool parallel = n * n * sizeof(T) >= (size_t{2} << 20);
    auto loop = [&](size_t count, auto&& f) {
        if (parallel) ParallelFor(0, count, f);
        else for (size_t k = 0; k < count; ++k) f(k);
    };
    constexpr uint64_t B = 32;
    const uint64_t nb = (n + B - 1) / B;
    // Tile t of the nb (nb + 1) / 2 on and below the diagonal: (bi, bj), bj <= bi, row by row.
    auto lower_tile = [](uint64_t t) {
        uint64_t bi = static_cast<uint64_t>((std::sqrt(8.0 * static_cast<double>(t) + 1.0) - 1.0) / 2.0);
        while (bi * (bi + 1) / 2 > t) --bi;
        while ((bi + 1) * (bi + 2) / 2 <= t) ++bi;
        return std::pair<uint64_t, uint64_t>{bi, t - bi * (bi + 1) / 2};
    };
    // The lower half's elements (i, j), i >= j + lo, of every tile: packed row j holds them in a
    // run (i - j - skip from its start), read whole into a buffer, the buffer written out by result
    // rows. Either directly would walk a stride of a row: 4 KiB at n = 1024 float32, every line
    // of a tile in one L1 set (2.4 ms against a 0.3 ms copy).
    auto lower_tiles = [&](uint64_t lo, bool mirror) {
        loop(nb * (nb + 1) / 2, [&](size_t t) {
            const auto [bi, bj] = lower_tile(t);
            const uint64_t i0 = bi * B, i1 = std::min(n, i0 + B), j0 = bj * B, j1 = std::min(n, j0 + B);
            alignas(64) unsigned char raw[B * (B + 1) * sizeof(T)];
            T* buf = reinterpret_cast<T*>(raw);  // buf[(j - j0) (B + 1) + i - i0]
            for (uint64_t j = j0; j < j1; ++j) {
                const uint64_t from = std::max(i0, j + lo);
                if (from >= i1) continue;
                const T* sp = row(j) + (from - j - skip);
                T* b = buf + (j - j0) * (B + 1) + (from - i0);
                if (mirror) for (uint64_t k = 0; k < i1 - from; ++k) b[k] = Sym::template mirror_as<K>(sp[k]);
                else std::copy(sp, sp + (i1 - from), b);
            }
            for (uint64_t i = i0; i < i1; ++i) {
                T* d = dst + i * n;
                const uint64_t jend = std::min(j1, i + 1 - lo);  // j <= i - lo
                for (uint64_t j = j0; j < jend; ++j) d[j] = buf[(j - j0) * (B + 1) + (i - i0)];
            }
        });
    };
    if (tri && tr) {
        // (i, j) = T(j, i): row i holds columns j <= i - skip, read from packed rows j.
        loop(n, [&](size_t i) {
            const uint64_t z = i + 1 >= skip ? i + 1 - skip : 0;  // first column past the stored part
            std::fill(dst + i * n + z, dst + (i + 1) * n, T(0));
        });
        lower_tiles(skip, false);
        return;
    }
    loop(n, [&](size_t r) {
        T* d = dst + r * n;
        const uint64_t first = std::min<uint64_t>(r + skip, n);
        if (tri) std::fill(d, d + first, T(0));
        if (first == n) return;
        const T* sp = row(r);
        if (!tr) std::copy(sp, sp + (n - first), d + first);
        else for (uint64_t k = 0; k < n - first; ++k) d[first + k] = Sym::template mirror_as<K>(sp[k]);
        if (!tri) d[r] = K == Structure::ANTISYMMETRIC ? T(0) : sp[0];  // the diagonal as stored
    });
    // (i, j) below the diagonal: the mirror of the stored (j, i), or transposed the stored value.
    if (!tri) lower_tiles(1, !tr);
}

// The view (factor, conjugation) applied to n complex values in place: the rule's span form.
template <typename T>
void view_in_place(T* p, uint64_t n, std::complex<double> f, bool conj) {
    ParallelForRange(0, n, [&](size_t q0, size_t q1) { view_values(p + q0, 1, q1 - q0, f, conj, p + q0); });
}

template <typename T>
std::unique_ptr<MatrixBase> packed_dense_copy(const MatrixBase& a) {
    const auto* tm = dynamic_cast<const TriangularMatrix<T>*>(&a);
    const auto* sm = dynamic_cast<const SymmetricMatrix<T>*>(&a);
    if (!tm && !sm) return nullptr;
    const uint64_t n = a.rows();
    const TriangularMatrixBase& src = tm ? static_cast<const TriangularMatrixBase&>(*tm) : *sm;
    const uint64_t skip = tm && !tm->has_diagonal() ? 1 : 0;  // row r stores columns r + skip ..
    std::unique_ptr<DenseMatrix<T>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseMatrix<T>>(n, n, std::string());
    }
    T* dst = out->data();
    const bool tr = a.is_transposed();
    switch (sm ? sm->kind() : Structure::SYMMETRIC) {
        case Structure::ANTISYMMETRIC: packed_dense_rows<T, Structure::ANTISYMMETRIC>(src, !sm, skip, tr, dst, n); break;
        case Structure::HERMITIAN: packed_dense_rows<T, Structure::HERMITIAN>(src, !sm, skip, tr, dst, n); break;
        case Structure::SKEW_HERMITIAN: packed_dense_rows<T, Structure::SKEW_HERMITIAN>(src, !sm, skip, tr, dst, n); break;
        default: packed_dense_rows<T, Structure::SYMMETRIC>(src, !sm, skip, tr, dst, n); break;
    }
    debug_trace::set_last("convert.packed_dense");
    return out;
}

std::unique_ptr<MatrixBase> packed_half_cast(const MatrixBase& a, DataType dt) {
    if (a.is_subview() || a.rows() != a.cols() || a.rows() == 0) return nullptr;
    const Structure st = a.get_structure();
    if (st == Structure::DENSE || st == Structure::IDENTITY) return nullptr;
    const DataType in = a.get_data_type();
    if (dt == DataType::FLOAT32 && in == DataType::FLOAT16) return packed_cast<float, float16_t>(a);
    if (dt == DataType::COMPLEX_FLOAT32 && in == DataType::COMPLEX_FLOAT16) return packed_cast<std::complex<float>, complex_half>(a);
    if (!is_plain(a)) return nullptr;  // narrowing: plain sources only
    if (dt == DataType::FLOAT16) {
        if (in == DataType::FLOAT32) return packed_cast<float16_t, float>(a);
        if (in == DataType::FLOAT64) return packed_cast<float16_t, double>(a);
    } else if (dt == DataType::COMPLEX_FLOAT16) {
        if (in == DataType::COMPLEX_FLOAT32) return packed_cast<complex_half, std::complex<float>>(a);
        if (in == DataType::COMPLEX_FLOAT64) return packed_cast<complex_half, std::complex<double>>(a);
    }
    return nullptr;
}
}  // namespace

// One real element into O as convert()'s rules (the real-source cast loop): see there.
static bool is_real_dtype_no_bit(DataType d) {
    return d != DataType::BIT && (is_int_dtype(d) || is_real_float_dtype(d));
}
template <typename O, typename I>
static inline O real_cast(I v) {
    if constexpr (std::is_same_v<O, I>) {
        return v;
    } else if constexpr (std::is_same_v<I, float16_t>) {
        return real_cast<O>(static_cast<float>(v));  // exact
    } else if constexpr (std::is_same_v<O, float16_t>) {
        return float16_t(static_cast<double>(v));  // one rounding (round-odd to float first)
    } else if constexpr (std::is_integral_v<I>) {
        if constexpr (std::is_arithmetic_v<O>) return static_cast<O>(v);
        else return O(static_cast<typename O::value_type>(v), 0);
    } else {  // float / double
        if constexpr (std::is_floating_point_v<O>) {
            return static_cast<O>(v);
        } else if constexpr (std::is_integral_v<O>) {
            if constexpr (sizeof(O) < 4) return static_cast<O>(static_cast<int32_t>(v));
            else if constexpr (std::is_same_v<O, uint32_t>) return static_cast<O>(static_cast<int64_t>(v));
            else return static_cast<O>(v);
        } else {
            return O(static_cast<typename O::value_type>(v), 0);
        }
    }
}

// The loop over n elements, in a function template: a lambda nested in generic lambdas must not
// take their type aliases (MSVC resolves them from another instantiation; CLAUDE.md).
template <typename O, typename I>
static void real_cast_loop(const I* x, O* z, uint64_t n) {
    ParallelForRange(0, n, [x, z](size_t k0, size_t k1) {
        const I* __restrict xr = x;  // (no aliasing: the loop vectorizes)
        O* __restrict zr = z;
        for (size_t k = k0; k < k1; ++k) zr[k] = real_cast<O>(xr[k]);
    });
}

// The same with an integer factor k (|k| <= 2^20) on integers of at most 32 bits: each value
// k x exact in int64 (and in double), then the one cast real_cast gives an integer.
template <typename O, typename I>
static void real_cast_scaled_loop(const I* x, O* z, uint64_t n, int64_t k) {
    ParallelForRange(0, n, [x, z, k](size_t k0, size_t k1) {
        const I* __restrict xr = x;
        O* __restrict zr = z;
        for (size_t q = k0; q < k1; ++q) zr[q] = real_cast<O>(static_cast<int64_t>(xr[q]) * k);
    });
}

// A window (rows x cols of a storage row stride `stride`, starting at x): the same loop per row.
template <typename O, typename I>
static void real_cast_rows(const I* x, uint64_t stride, O* z, uint64_t rows, uint64_t cols) {
    const uint64_t per = std::max<uint64_t>(1, (uint64_t{1} << 16) / std::max<uint64_t>(cols, 1));
    ParallelForRange(0, rows, [x, z, stride, cols](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const I* __restrict xr = x + i * stride;
            O* __restrict zr = z + i * cols;
            for (uint64_t k = 0; k < cols; ++k) zr[k] = real_cast<O>(xr[k]);
        }
    }, per);
}

// A float or complex matrix into uint64, element by element as NumPy's astype on x86: below 2^63
// through int64 (negative values wrap; nan, -inf and values below -2^63 give 2^63), from 2^63 as
// int64(x - 2^63) with the top bit flipped ([2^63, 2^64) exact); inf and values from 2^64 give
// what NumPy's build gives there: 0 with GCC / Clang (Linux), 2^63 with MSVC (Windows); a complex
// value by its real part. The integer kernels compute uint64 in int64, which saturated
// every value from 2^63 (VERIFY 164). Dense: convert() packs the class back.
static std::unique_ptr<MatrixBase> float_to_uint64(const MatrixBase& a) {
    const bool cplx = is_complex_dtype(a.get_data_type());
    auto wide = convert(a, cplx ? DataType::COMPLEX_FLOAT64 : DataType::FLOAT64, Keep::Dense);
    const uint64_t n = a.rows() * a.cols();
    auto out = make_matrix(Structure::DENSE, DataType::UINT64, a.rows(), a.cols(), "", MatrixOptions{});
    uint64_t* dst = static_cast<DenseMatrix<uint64_t>&>(*out).data();
    auto cast = [](double x) -> uint64_t {
        constexpr double two63 = 9223372036854775808.0;
        constexpr uint64_t top = uint64_t{1} << 63;
        if (x >= two63) {
            const double y = x - two63;
#ifdef _WIN32
            constexpr uint64_t past = top;
#else
            constexpr uint64_t past = 0;
#endif
            return y < two63 ? static_cast<uint64_t>(static_cast<int64_t>(y)) ^ top : past;
        }
        return x > -two63 ? static_cast<uint64_t>(static_cast<int64_t>(x)) : top;
    };
    if (cplx) {
        const auto* src = static_cast<const DenseMatrix<std::complex<double>>&>(*wide).data();
        ParallelFor(0, n, [&](size_t i) { dst[i] = cast(src[i].real()); });
    } else {
        const double* src = static_cast<const DenseMatrix<double>&>(*wide).data();
        ParallelFor(0, n, [&](size_t i) { dst[i] = cast(src[i]); });
    }
    return out;
}

static std::unique_ptr<MatrixBase> convert_body(const MatrixBase& a, DataType dt, Keep keep) {
    if (dt == DataType::UINT64 && (is_real_float_dtype(a.get_data_type()) || is_complex_dtype(a.get_data_type())))
        return float_to_uint64(a);  // not through int64 (VERIFY 164)
    const uint64_t rows = a.rows(), cols = a.cols();
    // A real (integer or float) plain dense matrix into a real or complex dtype: one cast loop.
    // The general path read every element as a complex double: int16 -> float32 0.49 ms for
    // 90,000 elements, NumPy 0.008; float16 -> float16 0.73 ms, NumPy 0.005 (VERIFY 362). The
    // values are the general path's: a float into a signed integer, uint8 or uint16 through
    // int32 and into uint32 through int64 (NumPy on x86; the explicit integer step keeps the
    // compiler from a saturating vector pack), integers into floats rounded once. A float into
    // uint64 keeps its own rule (float_to_uint64).
    // An integer factor on integers of at most 32 bits (2 * M of uint8: 9 ms at n = 2000 through
    // the general path, 0.6 unscaled; the storage tier's comparisons convert first): k x in int64.
    const std::complex<double> fk = a.get_scalar();
    const bool int_factor = fk.imag() == 0.0 && fk.real() == std::nearbyint(fk.real()) && std::abs(fk.real()) <= 1048576.0;
    const DataType in0 = a.get_data_type();
    const bool narrow_int = in0 == DataType::INT8 || in0 == DataType::UINT8 || in0 == DataType::INT16 ||
                            in0 == DataType::UINT16 || in0 == DataType::INT32 || in0 == DataType::UINT32;
    const bool scaled_ok = int_factor && narrow_int && dt != DataType::UINT64 && !a.is_subview() && !a.is_conjugated();
    if (const DataType in = a.get_data_type(); is_real_dtype_no_bit(in) && dt != DataType::BIT && dt != DataType::COMPLEX_FLOAT16 &&
        !(dt == DataType::UINT64 && !is_int_dtype(in)) && a.get_structure() == Structure::DENSE && !a.is_transposed() &&
        (fk == std::complex<double>(1.0, 0.0) || scaled_ok)) {
        std::unique_ptr<MatrixBase> out;
        visit_dtype(in, [&](auto itag) {
            using I = typename decltype(itag)::type;
            if constexpr ((std::is_arithmetic_v<I> && !std::is_same_v<I, bool>) || std::is_same_v<I, float16_t>) {
                visit_dtype(dt, [&](auto otag) {
                    using O = typename decltype(otag)::type;
                    if constexpr (!std::is_same_v<O, bool> && !std::is_same_v<O, complex_half>) {
                        // (Checked: a factor's view may report a wider dtype than its storage.)
                        const auto* dp = dynamic_cast<const DenseMatrix<I>*>(&a);
                        if (!dp) return;
                        std::unique_ptr<DenseMatrix<O>> res;
                        {
                            UninitializedStorage u;  // every element is written below
                            res = std::make_unique<DenseMatrix<O>>(rows, cols, std::string());
                        }
                        const auto& d = *dp;
                        O* z = res->data();
                        debug_trace::set_last("convert.real_cast");
                        // A window (a.T[...] is excluded above) is read a stored row at a time
                        // (through the general path, 18x the whole matrix's time).
                        if (fk != std::complex<double>(1.0, 0.0)) {
                            if constexpr (std::is_integral_v<I> && sizeof(I) <= 4)
                                real_cast_scaled_loop(d.data(), z, rows * cols, static_cast<int64_t>(fk.real()));
                        } else if (a.is_subview())
                            real_cast_rows(d.data() + a.row_offset() * a.base_cols() + a.col_offset(), a.base_cols(), z, rows, cols);
                        else
                            real_cast_loop(d.data(), z, rows * cols);
                        out = std::move(res);
                    }
                });
            }
        });
        if (out) return out;
    }
    // An unmaterialized real closure into a dense real result: from the bits (closure_dense).
    if (const auto* cl = dynamic_cast<const BitClosureMatrix*>(&a);
        cl && !cl->is_materialized() && keep == Keep::Dense && !a.is_subview() && is_real_float_dtype(dt) &&
        !is_complex_dtype(a.get_data_type()) && a.rows() > 0) {
        // The logical values: upper cells `one` / `zero` through the view, the mirror below (negated
        // for C - C^T), the diagonal `zero` (0 for C - C^T). Integer cells with an integer
        // factor wrap as the view rule does (view_value).
        std::optional<std::array<double, 5>> vals;
        auto take = [&](const auto* c) -> bool {
            if (!c) return false;
            const std::complex<double> f = a.get_scalar();
            const bool anti = c->sign() < 0;
            vals = std::array<double, 5>{view_value(c->one(), f, false).real(), view_value(c->zero(), f, false).real(),
                                         view_value(c->mirrored(c->one()), f, false).real(),
                                         view_value(c->mirrored(c->zero()), f, false).real(),
                                         anti ? 0.0 : view_value(c->zero(), f, false).real()};
            return true;
        };
        if (a.get_scalar().imag() == 0.0 && !a.is_transposed() &&
            (with_int_cells<BitClosure>(a, take) || take(dynamic_cast<const BitClosure<double>*>(&a)))) {
            const auto& v = *vals;
            std::unique_ptr<MatrixBase> r = dt == DataType::FLOAT64 ? closure_dense<double>(*cl, v[0], v[1], v[2], v[3], v[4])
                                          : dt == DataType::FLOAT32 ? closure_dense<float>(*cl, v[0], v[1], v[2], v[3], v[4])
                                                                    : nullptr;
            if (r) return r;
        }
    }
    if (dt == DataType::BIT) {
        if (a.get_data_type() != DataType::BIT)
            throw std::invalid_argument("convert: no conversion to bool (compare with != 0 instead)");
        // Keep::Structure: bits without a factor are their own stored values. A causal matrix keeps
        // its class (a transpose stays a flag, as the other dtypes' triangles: C.T.copy()); a dense
        // view is written out below. (Both went to the scalar kernel, which has no bool result:
        // C.T.copy() raised ValueError.)
        const bool unit = a.get_scalar() == std::complex<double>(1.0, 0.0);
        // (Every structured bool class: a transposed diagonal's .copy() raised the same way; found
        // by the session-11 differential fuzz.)
        if (keep == Keep::Structure && unit && !a.is_subview() && a.get_structure() != Structure::DENSE) {
            auto c = a.clone();  // the storage shared copy-on-write: a write to either copies it
            return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
        }
        if (keep == Keep::Structure && !(unit && a.get_structure() == Structure::DENSE))
            return run_exact(a, dt, ScalarOpKind::Mul, ScalarArg::from_int64(1));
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
            if (n == 0 || read_diagonal(a, d.data())) {
                debug_trace::set_last("convert.bit_diagonal");
                for (uint64_t i = 0; i < n; ++i)
                    if (d[i] != 0) words[i * stride + i / 64] |= uint64_t{1} << (i % 64);
                return out;
            }
        }
        // A transposed bit matrix (C.T, D.T): the stored matrix as dense bits, then 64 x 64 blocks
        // transposed in registers. (Through int64 rows: n = 4000 C.T took ~30 ms.)
        if (a.is_transposed() && !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) &&
            (dynamic_cast<const DenseMatrix<bool>*>(&a) || dynamic_cast<const TriangularMatrix<bool>*>(&a))) {
            const auto u = a.transposed_clone();  // the stored orientation, plain
            // A causal matrix (bit triangle): 64 x 64 blocks gathered straight from its packed rows,
            // only those below the diagonal (the rest stay zero). Written out dense first it was
            // two passes and an n^2 / 8 buffer: 0.17 ms at n = 1024.
            if (const auto* tt = dynamic_cast<const TriangularMatrix<bool>*>(u.get()); tt && is_plain(*u)) {
                const auto* src8 = reinterpret_cast<const uint8_t*>(tt->data());
                const uint64_t srows = tt->rows();
                debug_trace::set_last("convert.bit_transpose");
                ParallelFor(0, (rows + 63) / 64, [&](size_t bi) {
                    uint64_t blk[64];
                    const uint64_t c0 = 64 * bi;  // the source's columns c0 .. c0 + 63: output rows
                    for (uint64_t bj = 0; bj <= bi; ++bj) {
                        for (uint64_t r = 0; r < 64; ++r) {
                            const uint64_t sr = 64 * bj + r;
                            uint64_t v = 0;
                            if (sr < srows) {
                                if (const uint64_t nb = tt->row_bits(sr)) {
                                    const auto* w = reinterpret_cast<const uint64_t*>(src8 + tt->get_row_offset(sr));
                                    const uint64_t nw = (nb + 63) / 64, fc = tt->first_col(sr);
                                    v = c0 >= fc ? bits64_at(w, nw, c0 - fc) : (fc - c0 < 64 ? bits64_at(w, nw, 0) << (fc - c0) : 0);
                                }
                            }
                            blk[r] = v;
                        }
                        transpose_bits64(blk);
                        for (uint64_t r = 0; r < 64 && c0 + r < rows; ++r) words[(c0 + r) * stride + bj] = blk[r];
                    }
                });
                return out;
            }
            std::unique_ptr<MatrixBase> h;
            const auto* d = dynamic_cast<const DenseMatrix<bool>*>(u.get());
            if (!(d && u->rows() == u->base_rows() && u->cols() == u->base_cols())) {
                h = convert(*u, DataType::BIT, Keep::Dense);
                d = static_cast<const DenseMatrix<bool>*>(h.get());
            }
            const uint64_t* src = d->data();
            const uint64_t ss = d->stride_bytes() / 8;
            const uint64_t srows = d->rows();  // = cols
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
        bool typed = true;
        for (uint64_t i0 = 0; i0 < rows && typed; i0 += block) {
            const uint64_t i1 = std::min(rows, i0 + block);
            if (!(typed = read_rows(a, i0, i1, buf.data()))) break;
            ParallelFor(i0, i1, [&](size_t i) {
                const int64_t* v = buf.data() + (i - i0) * cols;
                uint64_t* w = words + i * stride;
                for (uint64_t j = 0; j < cols; ++j)
                    if (v[j] != 0) w[j / 64] |= uint64_t{1} << (j % 64);
            });
        }
        if (typed) return out;
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < cols; ++j) out->set(i, j, a.get_element_as_double(i, j) != 0.0);
        }
        return out;
    }
    // A view over causal bits (k * C, C +- C.T, ...) in its own dtype, structure kept: its packed
    // result (the scalar kernel read it element by element: 0.5 * C at n = 2000 took 130 ms,
    // the packed copy 12; it is the K_R product's operand).
    // Into another dtype: that packed result, converted (the general path below writes a view over
    // bits out dense, so (C - C.T).astype(complex64) lost its antisymmetric class).
    if (keep == Keep::Structure)
        if (const auto* v = dynamic_cast<const BitView*>(&a)) {
            auto packed = v->materialized_copy();
            if (dt == a.get_data_type()) return packed;
            return convert(*packed, dt, keep);
        }
    // A view over half storage (a factor or a conjugation) into another dtype: first written out
    // in its own dtype, so the cast holds the rounded values every other route reads (VERIFY 38),
    // not a float32 or float64 product.
    {
        const DataType hin = a.get_data_type();
        const bool half_in = hin == DataType::FLOAT16 || hin == DataType::COMPLEX_FLOAT16;
        const bool viewed = a.get_scalar() != std::complex<double>(1.0, 0.0) || a.is_conjugated();
        if (half_in && viewed && dt != hin) return convert(*convert(a, hin, keep), dt, keep);
    }
    // Half-precision targets: the typed float64 / complex128 conversion (exact for every
    // source the old per-element path read exactly), then one rounding to half precision.
    if (keep == Keep::Structure && dt != a.get_data_type())
        if (auto r = packed_half_cast(a, dt)) return r;
    // Other pairs with a half-precision end, structured: through float32 / complex64 (the packed
    // casts above), as for the unsigned integers below.
    if (keep == Keep::Structure && dt != a.get_data_type() && a.get_structure() != Structure::DENSE &&
        a.get_structure() != Structure::IDENTITY) {
        const DataType hin = a.get_data_type();
        const bool half_in = hin == DataType::FLOAT16 || hin == DataType::COMPLEX_FLOAT16;
        const bool half_out = dt == DataType::FLOAT16 || dt == DataType::COMPLEX_FLOAT16;
        if (half_in && dt != compute_dtype(hin)) return convert(*convert(a, compute_dtype(hin), keep), dt, keep);
        if (half_out && hin != compute_dtype(dt) && !(dt == DataType::FLOAT16 && hin == DataType::FLOAT64) &&
            !(dt == DataType::COMPLEX_FLOAT16 && hin == DataType::COMPLEX_FLOAT64) && is_plain(a))
            return convert(*convert(a, compute_dtype(dt), keep), dt, keep);
    }
    if (dt == DataType::FLOAT16) {
        auto wide = run_exact(a, DataType::FLOAT64, ScalarOpKind::Mul, ScalarArg::from_int64(1), false);
        const double* src = static_cast<const DenseMatrix<double>&>(*wide).data();
        auto out = std::make_unique<DenseMatrix<pycauset::float16_t>>(rows, cols, std::string());
        pycauset::float16_t* dst = out->data();
        // Flat 16K-element blocks (rows in parallel ran a vector, one row, on one thread).
        ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) dst[k] = pycauset::float16_t(src[k]);
        });
        return out;
    }
    if (dt == DataType::COMPLEX_FLOAT16) {
        // A plain dense complex64 / complex128 source (the usual one: a complex32 operation
        // computes in complex64) converts straight into complex_half, without the complex128
        // copy; anything else through the exact complex128 conversion, then one rounding.
        auto direct = [&](auto tag) -> std::unique_ptr<MatrixBase> {
            using C = typename decltype(tag)::type;
            const auto* d = dynamic_cast<const DenseMatrix<C>*>(&a);
            if (!d || !is_plain(a) || a.is_subview() || a.cols() != a.base_cols()) return nullptr;
            const C* src = d->data();
            std::unique_ptr<DenseMatrix<complex_half>> out;
            {
                UninitializedStorage u;  // every element is written below
                out = std::make_unique<DenseMatrix<complex_half>>(rows, cols, std::string());
            }
            complex_half* dst = out->data();
            ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
                for (size_t k = k0; k < k1; ++k) dst[k] = complex_half(src[k]);
            });
            return out;
        };
        if (auto r = direct(type_tag<std::complex<float>>{})) return r;
        if (auto r = direct(type_tag<std::complex<double>>{})) return r;
        auto wide = run_exact(a, DataType::COMPLEX_FLOAT64, ScalarOpKind::Mul, ScalarArg::from_int64(1), false);
        const std::complex<double>* src = static_cast<const DenseMatrix<std::complex<double>>&>(*wide).data();
        std::unique_ptr<DenseMatrix<complex_half>> out;
        {
            UninitializedStorage u;
            out = std::make_unique<DenseMatrix<complex_half>>(rows, cols, std::string());
        }
        complex_half* dst = out->data();
        ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) dst[k] = complex_half(src[k]);
        });
        return out;
    }
    const DataType in = a.get_data_type();
    // Unsigned integers are storage-tier dtypes (review/features/TIERS.md): the typed conversions
    // that keep a structure exist only between each and its compute dtype (uint8 <-> int16,
    // uint16 <-> int32, uint32 / uint64 <-> int64); any other pair goes through them. The integer
    // casts are modular (NumPy's astype), so the detour gives the same values. A uint64 source from
    // 2^63 into a float dtype must not pass through int64: it takes the general path below. A view
    // written out in its own unsigned dtype (write_out) takes the same detour.
    if (keep == Keep::Structure && (in != dt || !is_plain(a))) {
        if (is_unsigned_int_dtype(in) && dt != compute_dtype(in)) {
            bool through = true;
            if (in == DataType::UINT64 && !is_int_dtype(dt)) {
                const auto r = int_range(a);
                through = r && r->hi <= std::numeric_limits<int64_t>::max();
            }
            if (through) return convert(*convert(a, compute_dtype(in), keep), dt, keep);
        }
        if (is_unsigned_int_dtype(dt) && in != compute_dtype(dt)) return convert(*convert(a, compute_dtype(dt), keep), dt, keep);
    }
    // A window of a dense matrix in its own dtype: its rows in bulk (window_copy).
    if (dt == in && keep == Keep::Dense && a.is_subview() && !a.is_transposed()) {
        std::vector<uint64_t> all(rows);
        for (uint64_t i = 0; i < rows; ++i) all[i] = i;
        if (auto w = window_copy(a, all, 0, cols)) return w;
    }
    // A packed class written out in its own dtype (write_out, export, a structured matmul operand,
    // a comparison's operand): its stored values copied out dense. A complex class under a finite
    // factor or a conjugation too, the view applied to the copy in place (it is element-wise on
    // the logical values; a structural zero has the rule's value of a stored zero for a finite
    // factor, ViewValue.hpp). The general path below gathers every mirrored element from its own
    // packed row: complex128 `H.conj() >= k` at n = 1024 took 4.9 ms, NumPy 1.4.
    if (dt == in && keep == Keep::Dense && dt != DataType::BIT && !a.is_subview() && a.rows() == a.cols() &&
        (a.get_structure() == Structure::TRIANGULAR || is_symmetric_family(a.get_structure()))) {
        const std::complex<double> f = a.get_scalar();
        const bool conj = a.is_conjugated() && is_complex_dtype(in);
        const bool viewed = f != std::complex<double>(1.0, 0.0) || conj;
        std::unique_ptr<MatrixBase> r;
        visit_dtype(in, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
                if (viewed && !(std::isfinite(f.real()) && std::isfinite(f.imag()))) return;
                r = packed_dense_copy<T>(a);
                if (!r || !viewed) return;
                T* p = static_cast<DenseMatrix<T>&>(*r).data();
                view_in_place(p, rows * cols, f, conj);
                // An antisymmetric diagonal is +0 under every view (the readers' rule), not the
                // view of a stored zero (-0 under a negative factor or a conjugation).
                if (a.get_structure() == Structure::ANTISYMMETRIC)
                    for (uint64_t i = 0; i < rows; ++i) p[i * cols + i] = T(0);
                // A Hermitian diagonal is real (skew: imaginary) under the view (hermitian_diagonal).
                if (a.get_structure() == Structure::HERMITIAN || a.get_structure() == Structure::SKEW_HERMITIAN)
                    for (uint64_t i = 0; i < rows; ++i)
                        p[i * cols + i] = hermitian_diagonal(p[i * cols + i], f,
                                                             a.get_structure() == Structure::SKEW_HERMITIAN);
            } else if constexpr (!std::is_same_v<T, bool>) {
                if (!viewed) r = packed_dense_copy<T>(a);
            }
        });
        if (r) return r;
    }
    // Multiplying by one in the target type is an exact conversion (ints, floats, complex).
    return run_exact(a, dt, ScalarOpKind::Mul, ScalarArg::from_int64(1), keep == Keep::Structure);
}

// Whether an antisymmetric integer matrix stores its dtype's most negative value, which has no
// mirror (-(-128) is not an int8). An integer cast keeps antisymmetry otherwise (it is modular:
// cast(-x) = -cast(x) whenever cast(x) is not the most negative value), and that value is where
// it breaks: an int16 antisymmetric matrix holding 128 cast to int8 stored -128 on both sides,
// and the widening negation -r read the stored value's mirror as +2^31 (VERIFY 22, 201).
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
        if constexpr (std::is_integral_v<T> && std::is_signed_v<T> && !std::is_same_v<T, bool>) {
            if (const auto* p = dynamic_cast<const SymmetricMatrix<T>*>(&m)) found = stores_lowest<T>(*p);
        }
    });
    return found;
}

// Keep::Structure keeps the class of a packed source (a triangle, the symmetric family, a
// diagonal; not a window, whose values need not have it, nor an identity, which stores nothing).
// The conversions above without a typed structured kernel wrote it out dense: every
// half-precision target, and the complex views of the packed classes (2 * D of a complex
// diagonal, T.T of a complex_float16 triangle, every view of a Hermitian matrix), so copy(),
// materialize() and astype() lost the class. A packed class's logical values have its structure
// (the class invariant), and an element-wise cast keeps it: equal elements stay equal and zeros
// stay zero, so a triangle, a diagonal and a symmetric matrix keep their class in every dtype;
// the real part of a Hermitian (skew-Hermitian) matrix is symmetric (antisymmetric). A negated
// pair survives a cast to a float or complex dtype (rounding is odd), not to an integer one
// (-128.0 and 128.0 both become -128 in int8), so the antisymmetric kinds keep their class only
// there. The dense result is packed back into the class (a transposed triangle as the upper one
// of its transpose, then the flag). (It was only the source's dtype, complex to complex and real
// float to real float: complex to real, and every integer target, came back dense: VERIFY 127.)
// A float or complex identity into another float or complex dtype, its class kept, when the
// target holds its value exactly: an identity with that value (VERIFY 192: a float16 identity
// became a dense float32 matrix on the way to float16 I * M, whose off-diagonal zeros then read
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
    // inf is inf + 0i (round 21): written out instead (convert's identity rule).
    if (is_complex_dtype(dt) && !is_complex_dtype(in) && (!std::isfinite(v.real()) || !std::isfinite(v.imag())))
        return nullptr;
    auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), dt, Structure::IDENTITY, "");
    out->set_scalar(v);
    debug_trace::set_last("convert.identity");
    return out;
}

// A square float or complex identity into its own dtype (a fold written out: (I * 65504) * 1e30
// of float16): the diagonal of the value its elements read, O(n), and structural zeros off it.
// Through the general path a float16 one came back dense, and 0 * inf read nan off the
// diagonal (round 27). Null: not this case.
static std::unique_ptr<MatrixBase> identity_as_diagonal(const MatrixBase& a, DataType dt) {
    if (a.get_structure() != Structure::IDENTITY || a.is_subview() || a.rows() != a.cols() || dt != a.get_data_type() ||
        !(is_real_float_dtype(dt) || is_complex_dtype(dt)))
        return nullptr;
    const uint64_t n = a.rows();
    const std::complex<double> z = n > 0 ? a.get_element_as_complex(0, 0) : std::complex<double>(0.0, 0.0);
    auto out = ObjectFactory::create_matrix(n, n, dt, Structure::DIAGONAL, "");
    bool done = false;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float> || std::is_same_v<T, pycauset::float16_t> ||
                      std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>> ||
                      std::is_same_v<T, pycauset::complex_half>) {
            T v;
            if constexpr (std::is_same_v<T, pycauset::complex_half>)
                v = T(z);  // the element as it reads: already a half value (round 28)
            else if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>)
                v = T(static_cast<typename T::value_type>(z.real()), static_cast<typename T::value_type>(z.imag()));
            else
                v = T(z.real());
            T* d = static_cast<DiagonalMatrix<T>&>(*out).data();
            for (uint64_t i = 0; i < n; ++i) d[i] = v;
            done = true;
        }
    });
    if (!done) return nullptr;
    debug_trace::set_last("convert.identity_diagonal");
    return out;
}

// A diagonal or identity (not a window) written out dense in its own dtype: zeroed storage and
// the n diagonal values as they read (export, np.asarray: uint8 identity(3000) 7.8 ms, np.eye
// 0.5; float16 49 ms through the double-precision pass). Only where the off-diagonal zeros read
// +0 (a negated float view reads -0.0 there) and a double holds every value (not int64 / uint64).
// Null: not this case.
template <typename T>
static bool fill_diagonal_dense(const MatrixBase& a, MatrixBase& out) {
    auto* d = dynamic_cast<DenseMatrix<T>*>(&out);
    if (!d) return false;
    T* p = d->data();
    const uint64_t k = std::min(a.rows(), a.cols()), cols = a.cols();
    std::vector<std::complex<double>> v(k);
    if (!read_diagonal(a, v.data()))
        for (uint64_t i = 0; i < k; ++i) v[i] = a.get_element_as_complex(i, i);
    for (uint64_t i = 0; i < k; ++i) {
        const std::complex<double> z = v[i];
        if constexpr (std::is_same_v<T, complex_half>) p[i * cols + i] = T(z);
        else if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) p[i * cols + i] = T(static_cast<typename T::value_type>(z.real()), static_cast<typename T::value_type>(z.imag()));
        else if constexpr (std::is_same_v<T, float16_t>) p[i * cols + i] = float16_t(z.real());
        else p[i * cols + i] = static_cast<T>(z.real());
    }
    return true;
}

static std::unique_ptr<MatrixBase> diagonal_dense(const MatrixBase& a, DataType dt) {
    const Structure st = a.get_structure();
    if ((st != Structure::DIAGONAL && st != Structure::IDENTITY) || a.is_subview() || dt != a.get_data_type() ||
        dt == DataType::BIT || dt == DataType::INT64 || dt == DataType::UINT64)
        return nullptr;
    if (a.rows() > 1 && a.cols() > 1) {
        const std::complex<double> z = a.get_element_as_complex(0, 1);
        if (std::signbit(z.real()) || std::signbit(z.imag()) || z.real() != 0.0 || z.imag() != 0.0) return nullptr;
    }
    auto out = ObjectFactory::create_matrix(a.rows(), a.cols(), dt, Structure::DENSE, "");  // zeroed
    bool done = false;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!std::is_same_v<T, bool> && !std::is_same_v<T, int64_t> && !std::is_same_v<T, uint64_t>)
            done = fill_diagonal_dense<T>(a, *out);
    });
    if (!done) return nullptr;
    debug_trace::set_last("convert.diagonal_dense");
    return out;
}

// A diagonal (not a window) cast to a dtype, its own included, kept diagonal: its n stored
// values as a 1 x n dense row carrying the view's factor and conjugation, cast by the one dense
// conversion and stored back. Complex to real, float to uint64, views of complex and half
// diagonals and the unsigned and half detours in their own dtype went through an n x n dense
// copy packed again: astype("float32") of a complex128 diagonal at n = 10^5 asked for an 80 GB
// file. Null: not this case.
static std::unique_ptr<MatrixBase> diagonal_values_as(const MatrixBase& a, DataType dt) {
    const DataType in = a.get_data_type();
    if (a.get_structure() != Structure::DIAGONAL || a.is_subview() || a.rows() != a.cols() ||
        dt == DataType::BIT || in == DataType::BIT)
        return nullptr;
    const MatrixBase* src = &a;
    const uint64_t n = a.rows();
    auto row = ObjectFactory::create_matrix(1, n, in, Structure::DENSE, "");
    bool copied = false;
    visit_dtype(in, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!std::is_same_v<T, bool>) {
            const auto* d = dynamic_cast<const DiagonalMatrix<T>*>(src);
            auto* r = dynamic_cast<DenseMatrix<T>*>(row.get());
            if (d && r) {
                if (n) std::copy(d->data(), d->data() + n, r->data());
                copied = true;
            }
        }
    });
    if (!copied) return nullptr;
    row->set_scalar(a.get_scalar());  // the view's factor and conjugation, on the row
    row->set_conjugated(a.is_conjugated());
    auto cast = convert(*row, dt, Keep::Dense);
    if (!cast || cast->get_data_type() != dt || cast->get_structure() != Structure::DENSE || !is_plain(*cast)) return nullptr;
    auto out = ObjectFactory::create_matrix(n, n, dt, Structure::DIAGONAL, "");
    bool stored = false;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!std::is_same_v<T, bool>) {
            const auto* r = dynamic_cast<const DenseMatrix<T>*>(cast.get());
            auto* d = dynamic_cast<DiagonalMatrix<T>*>(out.get());
            if (d && r) {
                if (n) std::copy(r->data(), r->data() + n, d->data());
                stored = true;
            }
        }
    });
    if (!stored) return nullptr;
    debug_trace::set_last("convert.diagonal_values");
    return out;
}

std::unique_ptr<MatrixBase> convert(const MatrixBase& a, DataType dt, Keep keep) {
    if (keep == Keep::Structure) {
        if (auto r = identity_as(a, dt)) return r;
        if (auto r = identity_as_diagonal(a, dt)) return r;
        if (auto r = diagonal_values_as(a, dt)) return r;
    }
    if (keep == Keep::Dense) {
        if (auto r = diagonal_dense(a, dt)) return r;
        // A half-precision packed class without a factor, dense in its own dtype: its values are
        // halves, exact in single precision, so through float32 / complex64 (the typed packed
        // readers) and back, exactly, where the double-precision pass rounded each element in
        // software (float16 symmetric n = 3000 43 ms, complex_float16 142).
        const DataType in = a.get_data_type();
        // (Only a plain dense result is taken: the caller reads it as dense storage. Not a
        // conjugated view: its conversion to another dtype goes through its own dtype first,
        // which came back here, without end.)
        if ((in == DataType::FLOAT16 || in == DataType::COMPLEX_FLOAT16) && dt == in && a.get_structure() != Structure::DENSE &&
            a.get_structure() != Structure::IDENTITY && a.get_scalar() == std::complex<double>(1.0, 0.0) &&
            !a.is_conjugated() && dynamic_cast<const BitView*>(&a) == nullptr && dynamic_cast<const BitClosureMatrix*>(&a) == nullptr) {
            auto r = convert(*convert(a, compute_dtype(in), Keep::Dense), dt, Keep::Dense);
            if (r && r->get_structure() == Structure::DENSE && is_plain(*r) && r->get_data_type() == dt) return r;
        }
    }
    const Structure source_st = a.get_structure();
    // A real identity with a non-finite factor (I * inf, I * nan), written out: the factor on the
    // diagonal and 0 at every other place, a structural zero whatever the factor (its reads and
    // the export give that), then cast as plain values. Through the factor, a rectangular one
    // read 0 * inf = nan off the diagonal (materialize, X + 0; astype("int32") gave INT_MIN
    // everywhere), and a real one into a complex dtype inf + nan i on it (round 21).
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
    // A view (a factor, conjugation) of a Hermitian or skew-Hermitian matrix into a real dtype: its
    // values in its own dtype first (the packed copy applies the structural rule of the diagonal,
    // a skew-Hermitian's real part 0 under any real factor: 24b), then the cast. The direct cast
    // read 0 * inf = nan there, and packing that as antisymmetric raised "Diagonal of an
    // antisymmetric matrix must be zero" for (inf * S).astype("float32") (VERIFY 201).
    if ((source_st == Structure::HERMITIAN || source_st == Structure::SKEW_HERMITIAN) && !is_complex_dtype(dt) &&
        dt != a.get_data_type() && !a.is_subview() &&
        (a.get_scalar() != std::complex<double>(1.0, 0.0) || a.is_conjugated()))
        return convert(*convert(a, a.get_data_type(), Keep::Structure), dt, keep);
    // A class the target dtype does not have (antisymmetric in uint8, Hermitian in a real dtype):
    // the cast is computed dense (keeping the class raised "antisymmetric matrices need a signed
    // dtype" for an antisymmetric astype("uint8")); the packing below gives the class it can.
    const bool offered_there = source_st == Structure::DENSE || source_st == Structure::IDENTITY ||
                               dt == DataType::BIT || is_offered(source_st, dt);
    // Floats of the negated-pair and Hermitian classes into an integer dtype: their values
    // dense first, then the dense cast (NumPy's x86 values past the target's range: float64
    // 2.5e10 to uint16 is 0, as the dense, triangular and diagonal classes give; these classes
    // cast through int64 and gave 47616; round 23).
    const bool via_dense = (source_st == Structure::ANTISYMMETRIC || source_st == Structure::HERMITIAN ||
                            source_st == Structure::SKEW_HERMITIAN) &&
                           (is_real_float_dtype(a.get_data_type()) || is_complex_dtype(a.get_data_type())) &&
                           is_int_dtype(dt) && dt != DataType::UINT64 && dynamic_cast<const BitView*>(&a) == nullptr &&
                           dynamic_cast<const BitClosureMatrix*>(&a) == nullptr;  // (views over bits: small values, class kept)
    std::unique_ptr<MatrixBase> dense_src;
    if (via_dense) dense_src = write_out(a);
    // (A dense source's cast is the same with either keep; Structure takes the unsigned detour
    // through the compute dtype, as a dense matrix's astype does.)
    auto out = via_dense ? convert_body(*dense_src, dt, Keep::Structure)
                         : convert_body(a, dt, keep == Keep::Structure && !offered_there ? Keep::Dense : keep);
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
    const DataType in = a.get_data_type();
    // An integer cast that reached the most negative value: the class cannot hold it, the values
    // (NumPy's: the value on both sides) are written out dense.
    if (out && dt != in && antisymmetric_stores_lowest(*out)) return write_out(*out);
    Structure st = source_st;
    if (!is_complex_dtype(dt) && st == Structure::HERMITIAN) st = Structure::SYMMETRIC;
    if (!is_complex_dtype(dt) && st == Structure::SKEW_HERMITIAN) st = Structure::ANTISYMMETRIC;
    const bool negated_pairs = st == Structure::ANTISYMMETRIC || st == Structure::SKEW_HERMITIAN;
    const bool has_class = dt == in || (dt != DataType::BIT && is_offered(st, dt) &&
                                        (!negated_pairs || is_real_float_dtype(dt) || is_complex_dtype(dt)));
    // Views over causal bits keep their class in convert_body, except into uint64 from a float
    // (float_to_uint64 is dense for every source): those are packed here too ((C * 0.5) and
    // 0.5 * (C + C.T) astype("uint64") were dense, every other dtype kept the class; VERIFY 201).
    const bool float_to_u64 = dt == DataType::UINT64 && (is_real_float_dtype(in) || is_complex_dtype(in));
    const bool bit_source = dynamic_cast<const BitView*>(&a) != nullptr || dynamic_cast<const BitClosureMatrix*>(&a) != nullptr;
    if (keep != Keep::Structure || !out || !has_class || dt == DataType::BIT || out->get_structure() == st ||
        source_st == Structure::DENSE || source_st == Structure::IDENTITY || a.is_subview() ||
        (bit_source && !float_to_u64))
        return out;
    const auto* tri = dynamic_cast<const TriangularMatrixBase*>(&a);
    const bool hd = st == Structure::TRIANGULAR && tri && tri->has_diagonal();
    if (st == Structure::TRIANGULAR && a.is_transposed()) {
        auto packed = pack_as(*out->transpose(), st, hd);
        packed->set_transposed(true);
        return packed;
    }
    return pack_as(*out, st, hd);
}

std::unique_ptr<MatrixBase> write_out(const MatrixBase& a) {
    debug_trace::set_last("write_out");
    return convert(a, a.get_data_type(), Keep::Dense);
}


namespace {

// Logical rows of a, a block at a time: f(i0, i1, const W* rows) with rows [i0, i1) row-major
// (a.cols() wide), typed and view-applied (read_rows). Where the typed reader cannot read
// (windows of structured classes, closures) the values are written out once into a plain
// dense copy, which it can.
template <typename W, typename F>
bool for_row_blocks(const MatrixBase& a, F&& f) {
    const uint64_t rows = a.rows(), cols = std::max<uint64_t>(a.cols(), 1);
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 17) / cols);
    std::vector<W> buf(std::min(block, std::max<uint64_t>(rows, 1)) * cols);
    if (rows > 0 && !read_rows(a, 0, std::min(block, rows), buf.data())) {
        auto d = write_out(a);
        return for_row_blocks<W>(*d, std::forward<F>(f));
    }
    for (uint64_t i0 = 0; i0 < rows; i0 += block) {
        const uint64_t i1 = std::min(rows, i0 + block);
        if (i0 > 0 && !read_rows(a, i0, i1, buf.data())) throw std::runtime_error("row reader failed mid-matrix");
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
    if (n > 0 && !(read_rows(a, 0, 1, r.data()) && read_rows(*t, 0, 1, c.data()))) {
        auto d = write_out(a);
        return for_row_and_column_blocks<W>(*d, std::forward<F>(f));
    }
    for (uint64_t i0 = 0; i0 < n; i0 += block) {
        const uint64_t i1 = std::min(n, i0 + block);
        if (!read_rows(a, i0, i1, r.data()) || !read_rows(*t, i0, i1, c.data()))
            throw std::runtime_error("row reader failed mid-matrix");
        if (!f(i0, i1, static_cast<const W*>(r.data()), static_cast<const W*>(c.data()))) return false;
    }
    return true;
}

// NumPy's isclose(x, y, rtol, atol, equal_nan=True): |x - y| <= atol + rtol * |y| for
// finite operands, x == y otherwise (inf matches the same inf), and NaN matches NaN (a complex
// value is NaN when either part is): a nan and its mirror are as symmetric as NumPy's
// array_equal(a, a.T, equal_nan=True) finds them (VERIFY 129: [[nan, 2], [2, 1]] was refused).
template <typename W>
bool numpy_isclose(const W& x, const W& y, double rtol, double atol) {
    auto finite = [](const W& v) {
        if constexpr (std::is_same_v<W, std::complex<double>>) return std::isfinite(v.real()) && std::isfinite(v.imag());
        else return std::isfinite(v);
    };
    auto nan = [](const W& v) {
        if constexpr (std::is_same_v<W, std::complex<double>>) return std::isnan(v.real()) || std::isnan(v.imag());
        else return std::isnan(v);
    };
    if (nan(x) && nan(y)) return true;
    if (!finite(x) || !finite(y)) return x == y;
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
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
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
                        if constexpr (std::is_same_v<W, std::complex<double>>) good = numpy_isclose(x[j], std::conj(y[j]), rtol, atol);
                        else good = numpy_isclose(x[j], y[j], rtol, atol);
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
    // element by element, it took 5 s at n = 30,000 and made loading a causal set of 100,000
    // elements take a minute (its constructor checks the matrix).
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

// `x`, as an expression that depends on `tag`: inside a generic lambda nested in another, a branch
// that names only the outer lambda's types is checked by Clang for every outer instantiation,
// though `if constexpr` on the inner parameter discards it (GCC defers it). Naming `x` through the
// inner parameter defers it on both.
template <typename Tag, typename X>
const X& dependent_on(Tag, const X& x) { return x; }

// window_copy's rows of a non-bit dtype T, into z (rows.size() x width): groups of 16 output
// rows, the source rows read whole in T by the class's row reader (as one tile when they are
// consecutive: a transposed matrix's rows are gathers), into one pooled buffer a block (a
// std::vector a group: S[idx] of a 200 symmetric matrix 14-25 us, NumPy 3). ParallelBlocks' rule:
// inline below 2^17 elements read. False when the reader declines. (A function template, not a
// lambda in window_copy's generic one: CLAUDE.md's MSVC rule.)
template <typename T>
bool window_rows(const MatrixBase& a, const std::vector<uint64_t>& rows, uint64_t c0, uint64_t width, T* z) {
    const uint64_t nr = rows.size(), cols = a.cols();
    std::atomic<bool> ok{true};
    const size_t groups = static_cast<size_t>((nr + 15) / 16);
    ParallelBlocks(groups, 16 * cols, [&](size_t g0, size_t g1) {
        const core::PoolScratch<T> buf(16 * cols);
        for (size_t g = g0; g < g1; ++g) {
            const uint64_t k0 = 16 * g, k1 = std::min<uint64_t>(nr, k0 + 16);
            bool run = true;
            for (uint64_t k = k0 + 1; k < k1; ++k) run = run && rows[k] == rows[k0] + (k - k0);
            if (run && !tile::read_tile<T>(a, rows[k0], rows[k0] + (k1 - k0), buf.get())) {
                ok = false;
                return;
            }
            for (uint64_t k = k0; k < k1; ++k) {
                if (!run && !tile::read_tile<T>(a, rows[k], rows[k] + 1, buf.get())) {
                    ok = false;
                    return;
                }
                std::memcpy(z + k * width, buf.get() + (run ? (k - k0) * cols : 0) + c0, width * sizeof(T));
            }
        }
    });
    return ok;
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
    std::unique_ptr<MatrixBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!std::is_same_v<T, bool>) {
            if (!tile::bulk_readable<T>(a)) return;
            std::unique_ptr<DenseMatrix<T>> res;
            {
                UninitializedStorage u;  // every element is written below
                res = std::make_unique<DenseMatrix<T>>(nr, width, std::string());
            }
            if (window_rows<T>(a, rows, c0, width, res->data())) out = std::move(res);
        }
    });
    return out;
}

namespace {

// An antisymmetric integer element needs a negative in its dtype: the most negative value has
// none (-(-128) is not an int8), and SymmetricMatrix::set refuses it. pack_as copies stored
// rows without set(), so it checks them here: p row-major, `cols` wide, the strict upper
// triangle of its first n rows.
template <typename T>
void require_negatable_upper(const T* p, uint64_t n, uint64_t cols) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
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
    // copied. It was written out dense and packed again: 0.49 ms for an int16 triangle at
    // n = 1024. Not a view over bits (another storage behind the same structure).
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
                } else if constexpr (S == Structure::TRIANGULAR && std::is_same_v<T, bool>) {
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
                } else if constexpr (packed_rows && std::is_same_v<T, bool>) {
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
                } else if constexpr (packed_rows && !std::is_same_v<T, bool>) {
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
    if (n && !read_diagonal(m, v.data())) return nullptr;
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

