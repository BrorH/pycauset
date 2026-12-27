// NumPy -> engine import helpers and binding warnings shared by bind_matrix.cpp and
// bind_vector.cpp. Internal to src/bindings.
#pragma once

#include <bit>

#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "numpy_dtypes.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include "pycauset/core/ObjectFactory.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include "pycauset/core/MemoryMapper.hpp"
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <stdexcept>
#include <string>

namespace pycauset_bindings {

// Emit a warning of a category from pycauset._internal.warnings (a wrong name is an error, not
// a silent UserWarning: the module ships with the package). Deduplication is Python's job: the
// default warnings filter shows each warning once per call site, and users control it with
// warnings.simplefilter (a C++ "seen" set would override that). Issued through
// `_internal/warnings.warn`, which attributes it to the first frame outside the package (a fixed
// stacklevel pointed into pycauset whenever the call went through one more pycauset frame, such
// as the operation-name wrapper).
inline void warn_with_category(const std::string& message, const char* category_name) {
    const py::module_ module = py::module_::import("pycauset._internal.warnings");
    module.attr("warn")(py::str(message), module.attr(category_name));
}

}  // namespace pycauset_bindings

namespace pycauset_bindings::numpy_import {
using namespace pycauset;

// One normalisation of NumPy input for every importer: native byte order, aligned, and strides
// that are whole items (a big-endian dtype or a struct-field view with a 9-byte stride would
// otherwise read the wrong memory). Arrays already in that form are returned as they are (no
// copy).
inline py::array normalize_numpy(const py::array& a) {
    // (The array's own fields, not Python attribute reads: those were half of a small import.)
    const char bo = a.dtype().byteorder();
    const bool swapped = (std::endian::native == std::endian::little) ? bo == '>' : bo == '<';
    bool odd = false;
    const py::ssize_t item = a.itemsize();
    for (py::ssize_t d = 0; d < a.ndim(); ++d) {
        if (item > 0 && a.strides(d) % item != 0) odd = true;
    }
    const bool aligned = (a.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) != 0;
    if (!swapped && !odd && aligned) return a;
    py::module_ np = py::module_::import("numpy");
    return np.attr("ascontiguousarray")(a, a.dtype().attr("newbyteorder")("=")).cast<py::array>();
}

// A float or complex result narrower than one of its float / complex operands differs from
// NumPy (which widens): say so once per call site. Every operand kind comes here (matrices,
// vectors, NumPy scalars, matrix-vector products), either order.
inline void maybe_warn_float_underpromotion(const char* op_name, promotion::BinaryOp op, DataType da, DataType db) {
    const int pa = rules::float_part_bits(da), pb = rules::float_part_bits(db);
    if (pa == 0 || pb == 0 || pa == pb) return;  // only a mix of float / complex widths
    const DataType r = promotion::resolve(op, da, db).result_dtype;
    if (rules::float_part_bits(r) >= std::max(pa, pb)) return;

    std::string message = std::string("pycauset ") + op_name + ": " + pycauset::dtype_name(da) + " with " + pycauset::dtype_name(db) +
                          " gives " + pycauset::dtype_name(r) + " (computed and stored in it; NumPy would widen). " +
                          "Cast the narrower operand first to compute in the wider dtype.";
    warn_with_category(message, "PyCausetDTypeWarning");
}

// Integer (or bool) divided by integer gives the smallest float that holds both (DType System):
// float32 for 8 / 16-bit operands, where NumPy gives float64. A result narrower than
// NumPy's is announced once (DType System 9: "whenever a result is narrower than NumPy's").
inline void maybe_warn_narrow_division(DataType da, bool b_is_integer, DataType result) {
    if (!pycauset::is_integer_or_bit(da) || !b_is_integer || result != DataType::FLOAT32) return;
    const std::string message = std::string("pycauset divide: ") + pycauset::dtype_name(da) +
                                " division gives float32, which holds both operands exactly (NumPy gives float64). "
                                "Cast an operand to float64 first for NumPy's precision.";
    warn_with_category(message, "PyCausetDTypeWarning");
}

inline void maybe_warn_float_underpromotion(const char* op_name, promotion::BinaryOp op, const MatrixBase& a, const MatrixBase& b) {
    maybe_warn_float_underpromotion(op_name, op, a.get_data_type(), b.get_data_type());
}

// vector @ matrix, the one binding path: the vector classes' `__matmul__` and the matrix
// classes' `__rmatmul__` for a 1-D ndarray, with the dtype warning.
inline std::shared_ptr<VectorBase> vecmat(const VectorBase& a, const MatrixBase& m) {
    pycauset::core::OperationName name("vector-matrix product");
    maybe_warn_float_underpromotion("matmul", promotion::BinaryOp::VectorMatrixMultiply, a.get_data_type(), m.get_data_type());
    return without_gil([](auto& a, auto& m) { return std::shared_ptr<VectorBase>(pycauset::vector_matrix_multiply(a, m).release()); }, a, m);
}

// --- NumPy -> engine: one importer -------------------------------------
// Every path (pc.asarray, operands of arithmetic, comparisons, bitwise and matmul, vectors,
// rows) comes here: one normalisation (normalize_numpy), one dtype table, one templated
// strided copy and one bool packer.

// rows x cols elements at src (strides s0, s1 in items) into the row-major dst, parallel from
// 1 MB (a band of the writer's runs inline).
template <typename E>
void copy_strided_body(const E* src, ptrdiff_t s0, ptrdiff_t s1, uint64_t rows, uint64_t cols, E* dst) {
    const bool parallel = rows * cols * sizeof(E) >= (size_t{1} << 20);
    if (s1 == 1 && (rows == 1 || s0 == static_cast<ptrdiff_t>(cols))) {  // contiguous
        // ParallelCopy: workers by size (all of them on an 8 MiB copy is 1.8x slower than 4).
        pycauset::ParallelCopy(dst, src, rows * cols * sizeof(E));
        return;
    }
    if (s1 == 1) {  // rows contiguous, padding between them
        auto row = [&](size_t i) { std::memcpy(dst + i * cols, src + static_cast<ptrdiff_t>(i) * s0, cols * sizeof(E)); };
        if (parallel) pycauset::ParallelFor(0, rows, row); else for (uint64_t i = 0; i < rows; ++i) row(i);
        return;
    }
    if (rows > 1 && (s0 == 1 || s0 == -1)) {  // columns contiguous (a transpose): 32 x 32 tiles
        constexpr uint64_t B = 32;
        auto tiles = [&](size_t jt) {
            alignas(64) E tile[B * B];
            const uint64_t j0 = jt * B, jb = std::min<uint64_t>(B, cols - j0);
            for (uint64_t i0 = 0; i0 < rows; i0 += B) {
                const uint64_t ib = std::min<uint64_t>(B, rows - i0);
                for (uint64_t j = 0; j < jb; ++j) {
                    const E* col = src + static_cast<ptrdiff_t>(i0) * s0 + static_cast<ptrdiff_t>(j0 + j) * s1;
                    for (uint64_t i = 0; i < ib; ++i) tile[i * B + j] = col[static_cast<ptrdiff_t>(i) * s0];
                }
                for (uint64_t i = 0; i < ib; ++i) std::memcpy(dst + (i0 + i) * cols + j0, tile + i * B, jb * sizeof(E));
            }
        };
        const uint64_t nt = (cols + B - 1) / B;
        if (parallel) pycauset::ParallelFor(0, nt, tiles); else for (uint64_t t = 0; t < nt; ++t) tiles(t);
        return;
    }
    // General strides, in pieces of up to 16384 elements of a row: a vector (one row: v[::-1],
    // v[::2]) was copied by one thread, at 0.5x NumPy's time for 10^6 float64.
    constexpr uint64_t piece = 16384;
    const uint64_t per_row = (cols + piece - 1) / piece;
    auto run = [&](size_t t) {
        const uint64_t i = t / per_row, j0 = (t % per_row) * piece, j1 = std::min(cols, j0 + piece);
        const E* p = src + static_cast<ptrdiff_t>(i) * s0;
        for (uint64_t j = j0; j < j1; ++j) dst[i * cols + j] = p[static_cast<ptrdiff_t>(j) * s1];
    };
    if (parallel) pycauset::ParallelFor(0, rows * per_row, run); else for (uint64_t t = 0; t < rows * per_row; ++t) run(t);
}

// NumPy bools (one byte each, 0 or 1) into packed rows of 64-bit words (stride in words), on the
// calling thread's pool (a band of the writer's runs inline).
inline void pack_bool_rows(const bool* src, ptrdiff_t s0, ptrdiff_t s1, uint64_t rows, uint64_t cols, uint64_t* words,
                           uint64_t stride_words) {
    auto row = [&](size_t i) {
        const bool* r = src + static_cast<ptrdiff_t>(i) * s0;
        uint64_t* out = words + i * stride_words;
        for (uint64_t j = 0; j < cols; j += 64) {
            const uint64_t limit = std::min<uint64_t>(cols - j, 64);
            uint64_t word = 0, k = 0;
            if (s1 == 1) {
                const bool* chunk = r + j;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
                const __m128i zero = _mm_setzero_si128();
                for (; k + 16 <= limit; k += 16) {
                    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunk + k));
                    word |= static_cast<uint64_t>(static_cast<uint16_t>(~_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)))) << k;
                }
#endif
                for (; k < limit; ++k) word |= static_cast<uint64_t>(chunk[k] != 0) << k;
            } else {
                for (; k < limit; ++k) word |= static_cast<uint64_t>(r[static_cast<ptrdiff_t>(j + k) * s1] != 0) << k;
            }
            out[j / 64] = word;
        }
    };
    if (rows * cols >= (uint64_t{1} << 20)) pycauset::ParallelFor(0, rows, row);
    else for (uint64_t i = 0; i < rows; ++i) row(i);
}

// The same into an existing matrix's words (assignment): without the GIL from without_gil's watch size.
inline void pack_bools(const bool* src, ptrdiff_t s0, ptrdiff_t s1, uint64_t rows, uint64_t cols, uint64_t* words,
                       uint64_t stride_words) {
    without_gil(sized(static_cast<double>(rows) * static_cast<double>(cols)), [](auto... a) { pack_bool_rows(a...); }, src, s0, s1, rows, cols,
                words, stride_words);
}

// Copies a normalised array's elements into `out`, a dense matrix or vector of the array's dtype
// the import made: through the shared band writer (io::write_rows), each band of stored rows
// copied from the array (a bool matrix's rows packed into words), so a file past the memory gets
// explicit writes of whole stripes. From 1 MiB without the GIL, watched (Ctrl-C, progress). (A
// bool vector's words are written in place: the writer takes no bit vector.)
template <typename Obj>
void fill_from_numpy(const void* src, ptrdiff_t s0, ptrdiff_t s1, uint64_t rows, uint64_t cols, DataType dt, Obj& out) {
    static constexpr bool matrix = std::is_base_of_v<MatrixBase, Obj>;
    pycauset::visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        using Target = std::conditional_t<matrix, typename pycauset::DenseMatrixOf<T>::type, typename pycauset::DenseVectorOf<T>::type>;
        auto& o = pycauset::cls::expect<Target>(out);
        if (rows == 0 || cols == 0) return;
        without_gil(sized(static_cast<double>(rows) * static_cast<double>(cols)),  // (it keeps the GIL below its watch size)
                    [](auto to, const void* src, ptrdiff_t s0, ptrdiff_t s1, uint64_t rows, uint64_t cols) {
            auto& o = *to;
            if constexpr (pycauset::rules::Rules<T>::is_bool) {
                const bool* b = static_cast<const bool*>(src);
                if constexpr (matrix) {
                    const uint64_t stride_words = o.stride_bytes() / 8;
                    pycauset::io::write_rows<uint64_t>(o, stride_words, [&](uint64_t i0, uint64_t i1, uint64_t* dst) {
                        pack_bool_rows(b + static_cast<ptrdiff_t>(i0) * s0, s0, s1, i1 - i0, cols, dst, stride_words);
                    });
                } else {
                    pack_bool_rows(b, s0, s1, 1, cols, o.data(PYCAUSET_RAW), words_of(cols));
                }
            } else {  // (NumPy float16: the bits)
                using Wire = typename NumpyWire<T>::type;
                const Wire* w = static_cast<const Wire*>(src);
                pycauset::io::write_rows<Wire>(o, matrix ? cols : 1, [&](uint64_t i0, uint64_t i1, Wire* dst) {
                    if constexpr (matrix) copy_strided_body(w + static_cast<ptrdiff_t>(i0) * s0, s0, s1, i1 - i0, cols, dst);
                    else copy_strided_body(w + static_cast<ptrdiff_t>(i0) * s1, 0, s1, 1, i1 - i0, dst);
                });
            }
        }, own(o), src, s0, s1, rows, cols);
    });
}

enum class ImportAs { Vector, Matrix };

// Hidden like the pybind11 types it holds (-Wattributes: a struct with default visibility and
// hidden-visibility members).
struct PYCAUSET_BINDINGS_HIDDEN NumpyLayout {
    py::array array;  // normalised (kept alive while the copy reads it)
    const void* data;
    DataType dt;
    uint64_t rows, cols;
    ptrdiff_t s0, s1;
};

inline NumpyLayout numpy_layout(const py::array& array_in, ImportAs as) {
    NumpyLayout l{normalize_numpy(array_in), nullptr, DataType::UNKNOWN, 0, 0, 0, 0};
    // The dtype first: a datetime64 array has no buffer, so the dtype check gives the TypeError.
    l.dt = pycauset_bindings::dtype_from_numpy(l.array.dtype());
    if (l.dt == DataType::UNKNOWN) {
        throw py::type_error("Unsupported NumPy dtype " + py::str(l.array.dtype()).cast<std::string>() + " for a pycauset object");
    }
    l.data = l.array.data();
    const int want = as == ImportAs::Matrix ? 2 : 1;
    if (l.array.ndim() != want) {
        throw py::value_error(want == 2 ? "Number of dimensions must be 2" : "Expected a 1D array");
    }
    const py::ssize_t item = l.array.itemsize();
    l.rows = want == 2 ? static_cast<uint64_t>(l.array.shape(0)) : 1;
    l.cols = static_cast<uint64_t>(l.array.shape(want - 1));
    l.s0 = want == 2 ? static_cast<ptrdiff_t>(l.array.strides(0) / item) : static_cast<ptrdiff_t>(l.cols);
    l.s1 = static_cast<ptrdiff_t>(l.array.strides(want - 1) / item);
    return l;
}

inline std::shared_ptr<MatrixBase> matrix_from_numpy(const py::array& array) {
    const NumpyLayout l = numpy_layout(array, ImportAs::Matrix);
    // No RAM check: allocation puts an object the memory budget has no room for in a file.
    // Every element is written by fill_from_numpy, so RAM storage is not zeroed first (it was
    // zeroed, then overwritten: pc.matrix(ndarray) 0.8x NumPy's copy). Bool
    // rows are packed into words that may leave stride padding unwritten: those stay zeroed.
    std::shared_ptr<MatrixBase> out;
    {
        std::optional<pycauset::UninitializedStorage> u;
        if (l.dt != DataType::BIT) u.emplace();
        out = pycauset::ObjectFactory::create_matrix(l.rows, l.cols, l.dt, pycauset::Structure::DENSE);
    }
    fill_from_numpy(l.data, l.s0, l.s1, l.rows, l.cols, l.dt, *out);
    return out;
}

inline std::shared_ptr<VectorBase> vector_from_numpy(const py::array& array) {
    const NumpyLayout l = numpy_layout(array, ImportAs::Vector);
    std::shared_ptr<VectorBase> out;
    {
        std::optional<pycauset::UninitializedStorage> u;  // as matrix_from_numpy
        if (l.dt != DataType::BIT) u.emplace();
        out = pycauset::ObjectFactory::create_vector(l.cols, l.dt, pycauset::Structure::VECTOR);
    }
    fill_from_numpy(l.data, l.s0, l.s1, l.rows, l.cols, l.dt, *out);
    return out;
}

}  // namespace pycauset_bindings::numpy_import
