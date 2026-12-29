#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"
// One place that turns a runtime (Structure, DataType) pair into the concrete C++ type.
//
// Replaces the per-dtype dynamic_cast ladders that used to be copy-pasted through the
// bindings. Usage:
//
//     pycauset::visit_matrix(m, [&](auto& typed) { ... typed.get(i, j) ... });
//
// `typed` is the concrete object (DenseMatrix<int8_t>&, TriangularMatrix<bool>&,
// DenseMatrix<std::complex<float>>&, ...). Which (structure, dtype) pairs exist is decided once, by the
// catalogue below (`offered`, `ClassOf`); pairs it does not offer are never instantiated.

#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

namespace pycauset {

template <typename T>
struct type_tag {
    using type = T;
};

inline const char* structure_name(Structure s) {
    switch (s) {
        case Structure::DENSE: return "dense";
        case Structure::TRIANGULAR: return "triangular";
        case Structure::DIAGONAL: return "diagonal";
        case Structure::IDENTITY: return "identity";
        case Structure::SYMMETRIC: return "symmetric";
        case Structure::ANTISYMMETRIC: return "antisymmetric";
        case Structure::VECTOR: return "vector";
        case Structure::HERMITIAN: return "hermitian";
        case Structure::SKEW_HERMITIAN: return "skew_hermitian";
        case Structure::BLOCK: return "block";
        default: return "unknown";
    }
}

inline Structure parse_structure(const std::string& s) {
    if (s == "dense") return Structure::DENSE;
    if (s == "triangular") return Structure::TRIANGULAR;
    if (s == "diagonal") return Structure::DIAGONAL;
    if (s == "identity") return Structure::IDENTITY;
    if (s == "symmetric") return Structure::SYMMETRIC;
    if (s == "antisymmetric") return Structure::ANTISYMMETRIC;
    if (s == "vector") return Structure::VECTOR;
    if (s == "hermitian") return Structure::HERMITIAN;
    if (s == "skew_hermitian") return Structure::SKEW_HERMITIAN;
    if (s == "block") return Structure::BLOCK;
    throw std::invalid_argument("unknown structure: " + s);
}

inline DataType parse_dtype_name(const std::string& s) {
    for (DataType dt : {DataType::BIT, DataType::INT8, DataType::INT16, DataType::INT32, DataType::INT64,
                        DataType::UINT8, DataType::UINT16, DataType::UINT32, DataType::UINT64,
                        DataType::FLOAT16, DataType::FLOAT32, DataType::FLOAT64,
                        DataType::COMPLEX64, DataType::COMPLEX128}) {
        if (s == dtype_name(dt)) return dt;
    }
    throw std::invalid_argument("unknown dtype: " + s);
}

// Calls f(type_tag<T>{}) with T the element type of `dt`.
template <typename F>
decltype(auto) visit_dtype(DataType dt, F&& f) {
    switch (dt) {
        case DataType::BIT: return f(type_tag<bool>{});
        case DataType::INT8: return f(type_tag<int8_t>{});
        case DataType::INT16: return f(type_tag<int16_t>{});
        case DataType::INT32: return f(type_tag<int32_t>{});
        case DataType::INT64: return f(type_tag<int64_t>{});
        case DataType::UINT8: return f(type_tag<uint8_t>{});
        case DataType::UINT16: return f(type_tag<uint16_t>{});
        case DataType::UINT32: return f(type_tag<uint32_t>{});
        case DataType::UINT64: return f(type_tag<uint64_t>{});
        case DataType::FLOAT16: return f(type_tag<float16_t>{});
        case DataType::FLOAT32: return f(type_tag<float>{});
        case DataType::FLOAT64: return f(type_tag<double>{});
        case DataType::COMPLEX64: return f(type_tag<std::complex<float>>{});
        case DataType::COMPLEX128: return f(type_tag<std::complex<double>>{});
        default: throw std::invalid_argument("unsupported dtype");
    }
}

// Calls f(type_tag<T>{}) when `dt` is the dtype of one of Ts; whether it did. For a kernel that
// exists for a few dtypes only: it is instantiated for those, and the caller's other dtypes fall
// through (no `if constexpr` per type in the caller).
template <typename... Ts, typename F>
bool visit_dtype_in(DataType dt, F&& f) {
    return ((dt == MatrixTraits<Ts>::data_type ? (f(type_tag<Ts>{}), true) : false) || ...);
}

// Every element type (visit_dtype's).
using element_types = std::tuple<bool, int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t, float16_t,
                                 float, double, std::complex<float>, std::complex<double>>;

namespace detail {
template <promotion::Compute... Kinds>
constexpr bool computed_in(DataType compute, DataType out, DataType operand) {
    return ((promotion::compute_dtype_for(out, operand, Kinds) == compute) || ...);
}
template <typename C, typename Out, promotion::Compute... Kinds, typename... Operands>
constexpr bool stores(std::tuple<Operands...>*) {
    return std::is_same_v<C, Out> ||
           (computed_in<Kinds...>(MatrixTraits<C>::data_type, MatrixTraits<Out>::data_type, MatrixTraits<Operands>::data_type) || ...);
}
template <typename C, promotion::Compute... Kinds, typename... Outs>
auto stored_types(std::tuple<Outs...>*)
    -> decltype(std::tuple_cat(std::declval<std::conditional_t<
                    stores<C, Outs, Kinds...>(static_cast<element_types*>(nullptr)), std::tuple<Outs>, std::tuple<>>>()...));
}  // namespace detail

// The element types a loop computing in C may store its results as: C itself, and every one that
// promotion::compute_dtype_for computes in C for some operand, for the kinds of computation a
// family does (half precision in single, uint16 in int32, ...). A family compiles a kernel for
// these pairs only: each is a whole kernel, and every integer dtype for every integer C was half of
// the compile time of the element-wise units (Build System.md).
template <typename C, promotion::Compute... Kinds>
using stored_as = decltype(detail::stored_types<C, Kinds...>(static_cast<element_types*>(nullptr)));

template <typename T>
inline constexpr bool is_complex_element_v =
    std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

// Storage-tier element types (Types.hpp's is_storage_tier, documentation/dev/design/TIERS.md): no typed
// kernels; operations read them through the generic bulk readers.
template <typename T>
inline constexpr bool is_storage_tier_element_v =
    std::is_same_v<T, uint8_t> || std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t> ||
    std::is_same_v<T, uint64_t> || std::is_same_v<T, float16_t>;

// Concrete classes per structure and element type.
template <typename T> struct DenseMatrixOf { using type = DenseMatrix<T>; };
template <typename T> struct DenseVectorOf { using type = DenseVector<T>; };

[[noreturn]] inline void throw_unsupported(Structure s, DataType dt) {
    // Say why: the catalogue's reasons (see `offered` below).
    std::string why;
    const bool cplx = is_complex_dtype(dt);
    if (s == Structure::HERMITIAN || s == Structure::SKEW_HERMITIAN) {
        if (!cplx) why = ": Hermitian matrices need a complex dtype (for real dtypes use SymmetricMatrix / AntiSymmetricMatrix)";
    } else if (s == Structure::ANTISYMMETRIC) {
        if (dt == DataType::BIT || dt == DataType::UINT8 || dt == DataType::UINT16 || dt == DataType::UINT32 ||
            dt == DataType::UINT64)
            why = ": antisymmetric matrices need a signed dtype";
    }
    throw std::invalid_argument(std::string("no ") + structure_name(s) + " matrix of dtype " + dtype_name(dt) + why);
}

namespace detail {
template <typename Concrete, typename Base, typename F>
decltype(auto) call_as(Base& obj, F&& f) {
    return f(cls::expect<Concrete>(obj));
}
}  // namespace detail

// ------------------------------------------------------------------ the catalogue
// Which (structure, element type) pairs exist, and which class holds each. This is the ONLY
// place that decides: ObjectFactory, visit_matrix, loading (open_matrix) and
// the constructor bindings all go through it. To offer a new pair, change `offered` (and make
// the class template work for the element type); see protocols/Adding Types.md.
template <Structure S, typename T>
constexpr bool offered() {
    constexpr bool cplx = is_complex_element_v<T>;
    constexpr bool signed_like = !(std::is_unsigned_v<T> || std::is_same_v<T, bool>);
    if constexpr (S == Structure::DENSE) {
        return true;
    } else if constexpr (S == Structure::TRIANGULAR || S == Structure::DIAGONAL || S == Structure::IDENTITY ||
                         S == Structure::SYMMETRIC) {
        return true;
    } else if constexpr (S == Structure::ANTISYMMETRIC) {
        return signed_like;  // A(j,i) = -A(i,j) needs negation
    } else if constexpr (S == Structure::HERMITIAN || S == Structure::SKEW_HERMITIAN) {
        return cplx;  // for real dtypes these are symmetric / antisymmetric
    } else {
        return false;
    }
}


template <Structure S, typename T> struct ClassOf { using type = void; };
template <typename T> struct ClassOf<Structure::DENSE, T> { using type = typename DenseMatrixOf<T>::type; };
template <typename T> struct ClassOf<Structure::TRIANGULAR, T> { using type = TriangularMatrix<T>; };
template <typename T> struct ClassOf<Structure::DIAGONAL, T> { using type = DiagonalMatrix<T>; };
template <typename T> struct ClassOf<Structure::IDENTITY, T> { using type = IdentityMatrix<T>; };
template <typename T> struct ClassOf<Structure::SYMMETRIC, T> { using type = SymmetricMatrix<T>; };
template <typename T> struct ClassOf<Structure::ANTISYMMETRIC, T> { using type = SymmetricMatrix<T>; };
template <typename T> struct ClassOf<Structure::HERMITIAN, T> { using type = SymmetricMatrix<T>; };
template <typename T> struct ClassOf<Structure::SKEW_HERMITIAN, T> { using type = SymmetricMatrix<T>; };

template <Structure S>
using structure_tag = std::integral_constant<Structure, S>;

// Calls f(structure_tag<S>{}) for a matrix structure.
template <typename F>
decltype(auto) visit_structure(Structure s, F&& f) {
    switch (s) {
        case Structure::DENSE: return f(structure_tag<Structure::DENSE>{});
        case Structure::TRIANGULAR: return f(structure_tag<Structure::TRIANGULAR>{});
        case Structure::DIAGONAL: return f(structure_tag<Structure::DIAGONAL>{});
        case Structure::IDENTITY: return f(structure_tag<Structure::IDENTITY>{});
        case Structure::SYMMETRIC: return f(structure_tag<Structure::SYMMETRIC>{});
        case Structure::ANTISYMMETRIC: return f(structure_tag<Structure::ANTISYMMETRIC>{});
        case Structure::HERMITIAN: return f(structure_tag<Structure::HERMITIAN>{});
        case Structure::SKEW_HERMITIAN: return f(structure_tag<Structure::SKEW_HERMITIAN>{});
        default: throw std::invalid_argument(std::string("not a matrix structure: ") + structure_name(s));
    }
}

// Is the (structure, dtype) pair offered (runtime form of `offered`)?
inline bool is_offered(Structure s, DataType dt) {
    if (s == Structure::VECTOR || s == Structure::UNKNOWN) return false;
    return visit_structure(s, [&](auto st) {
        return visit_dtype(dt, [&](auto tag) { return offered<decltype(st)::value, typename decltype(tag)::type>(); });
    });
}

// Structure-specific construction options (one struct, so nothing is dropped on the way:
// a lost has_diagonal read shifted values).
struct MatrixOptions {
    bool has_diagonal = false;  // TRIANGULAR only
};

namespace detail {
inline void require_square(Structure s, uint64_t rows, uint64_t cols) {
    if (s != Structure::DENSE && s != Structure::IDENTITY && rows != cols) {
        throw std::invalid_argument("Structure requires square dimensions");
    }
}

// One builder for the three constructor shapes every class has. Mode::Create: new storage
// (`file` may be empty); Mode::Open: existing storage at `offset` with a view; Mode::Adopt:
// share a mapper (clone).
enum class Build { Create, Open, Adopt };

struct BuildArgs {
    uint64_t rows = 0, cols = 0;
    std::string file;
    size_t offset = 0;
    uint64_t seed = 0;
    std::complex<double> scalar = 1.0;
    bool transposed = false;
    std::shared_ptr<MemoryMapper> mapper;
    MatrixOptions opts;
};

template <Build B>
std::unique_ptr<MatrixBase> build_matrix(Structure s, DataType dt, const BuildArgs& a) {
    require_square(s, a.rows, a.cols);
    return visit_structure(s, [&](auto st) -> std::unique_ptr<MatrixBase> {
        constexpr Structure S = decltype(st)::value;
        return visit_dtype(dt, [&](auto tag) -> std::unique_ptr<MatrixBase> {
            using T = typename decltype(tag)::type;
            if constexpr (!offered<S, T>()) {
                throw_unsupported(S, dt);
            } else {
                using C = typename ClassOf<S, T>::type;
                const uint64_t n = a.rows;
                if constexpr (S == Structure::DENSE || S == Structure::IDENTITY) {
                    if constexpr (B == Build::Create) return std::make_unique<C>(a.rows, a.cols, a.file);
                    else if constexpr (B == Build::Open)
                        return std::make_unique<C>(a.rows, a.cols, a.file, a.offset, a.seed, a.scalar, a.transposed);
                    else return std::make_unique<C>(a.rows, a.cols, a.mapper);
                } else if constexpr (S == Structure::TRIANGULAR) {
                    const bool d = a.opts.has_diagonal;
                    if constexpr (B == Build::Create) return std::make_unique<C>(n, a.file, d);
                    else if constexpr (B == Build::Open)
                        return std::make_unique<C>(n, a.file, a.offset, a.seed, a.scalar, a.transposed, d);
                    else return std::make_unique<C>(n, a.mapper, d);
                } else if constexpr (S == Structure::DIAGONAL) {
                    if constexpr (B == Build::Create) return std::make_unique<C>(n, a.file);
                    else if constexpr (B == Build::Open)
                        return std::make_unique<C>(n, a.file, a.offset, a.seed, a.scalar, a.transposed);
                    else return std::make_unique<C>(n, a.mapper);
                } else {  // the symmetric family: the structure is the kind
                    if constexpr (B == Build::Create) return std::make_unique<C>(n, a.file, S);
                    else if constexpr (B == Build::Open)
                        return std::make_unique<C>(n, a.file, a.offset, a.seed, a.scalar, a.transposed, S);
                    else return std::make_unique<C>(n, a.mapper, S);
                }
            }
        });
    });
}
}  // namespace detail

// New storage for a (structure, dtype) pair.
inline std::unique_ptr<MatrixBase> make_matrix(Structure s, DataType dt, uint64_t rows, uint64_t cols,
                                               const std::string& file = "", MatrixOptions opts = {}) {
    detail::BuildArgs a;
    a.rows = rows; a.cols = cols; a.file = file; a.opts = opts;
    return detail::build_matrix<detail::Build::Create>(s, dt, a);
}

// Existing storage (persistence): `rows` x `cols` is the storage shape, the view is applied.
inline std::unique_ptr<MatrixBase> open_matrix(Structure s, DataType dt, uint64_t rows, uint64_t cols,
                                               const std::string& file, size_t offset, uint64_t seed,
                                               std::complex<double> scalar, bool transposed, MatrixOptions opts = {}) {
    detail::BuildArgs a;
    a.rows = rows; a.cols = cols; a.file = file; a.offset = offset; a.seed = seed; a.scalar = scalar;
    a.transposed = transposed; a.opts = opts;
    return detail::build_matrix<detail::Build::Open>(s, dt, a);
}

// A new object sharing `mapper` (clone); the caller sets the view.
inline std::unique_ptr<MatrixBase> adopt_matrix(Structure s, DataType dt, std::shared_ptr<MemoryMapper> mapper,
                                                uint64_t rows, uint64_t cols, MatrixOptions opts = {}) {
    detail::BuildArgs a;
    a.rows = rows; a.cols = cols; a.mapper = std::move(mapper); a.opts = opts;
    return detail::build_matrix<detail::Build::Adopt>(s, dt, a);
}

// Calls f(concrete&) for a matrix. Works for const and non-const MatrixBase.
// Every branch must return the same type (use void or py::object in callers).
template <typename M, typename F>
decltype(auto) visit_matrix(M& m, F&& f) {
    static_assert(std::is_base_of_v<MatrixBase, std::remove_const_t<M>>);
    const Structure s = m.get_structure();
    const DataType dt = m.get_data_type();
    // The views over a causal matrix's bits (LAZY.md L2b): closures C +- C^T, symmetric /
    // antisymmetric int8 / int16 / int32, float64 or complex128, and cast views k * C,
    // triangular int8 / int16 / int32 or float64.
    if (m.as_bit_view() != nullptr) {
        // (Every dtype's branch returns f's type; the dtypes no view has only throw.)
        using R = decltype(f(std::declval<cls::detail::like_t<DenseMatrix<double>, M>&>()));
        return visit_dtype(dt, [&](auto tag) -> R {
            using T = typename decltype(tag)::type;
            constexpr bool scaled = std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ||
                                    std::is_same_v<T, int32_t> || std::is_same_v<T, double>;
            if constexpr (scaled) {
                if (s == Structure::TRIANGULAR) return f(cls::expect<BitScaledMatrix<T>>(m));
            }
            if constexpr (scaled || std::is_same_v<T, std::complex<double>>) {
                if (s == Structure::SYMMETRIC || s == Structure::ANTISYMMETRIC) return f(cls::expect<BitClosure<T>>(m));
            }
            throw std::logic_error("object does not match its (structure, dtype) tag");
        });
    }
    return visit_dtype(dt, [&](auto tag) -> decltype(auto) {
        using T = typename decltype(tag)::type;
#define PYCAUSET_VISIT_CASE(S)                                                                \
        case S:                                                                               \
            if constexpr (offered<S, T>()) return detail::call_as<typename ClassOf<S, T>::type>(m, f); \
            break;
        switch (s) {
            case Structure::DENSE: return detail::call_as<typename ClassOf<Structure::DENSE, T>::type>(m, f);
            PYCAUSET_VISIT_CASE(Structure::TRIANGULAR)
            PYCAUSET_VISIT_CASE(Structure::DIAGONAL)
            PYCAUSET_VISIT_CASE(Structure::IDENTITY)
            PYCAUSET_VISIT_CASE(Structure::SYMMETRIC)
            PYCAUSET_VISIT_CASE(Structure::ANTISYMMETRIC)
            PYCAUSET_VISIT_CASE(Structure::HERMITIAN)
            PYCAUSET_VISIT_CASE(Structure::SKEW_HERMITIAN)
            default: break;
        }
#undef PYCAUSET_VISIT_CASE
        throw_unsupported(s, dt);
    });
}

// Calls f(DenseVector<T>&) for a dense vector; std::logic_error for a unit vector (the caller
// answers it first: it stores no elements).
template <typename V, typename F>
decltype(auto) visit_dense_vector(V& v, F&& f) {
    static_assert(std::is_base_of_v<VectorBase, std::remove_const_t<V>>);
    return visit_dtype(v.get_data_type(), [&](auto tag) -> decltype(auto) {
        using T = typename decltype(tag)::type;
        return detail::call_as<typename DenseVectorOf<T>::type>(v, f);
    });
}


// f(T* data) with the storage of a dense matrix or vector (`o`) whose dtype is a BLAS / LAPACK
// type T (float32, float64, complex64, complex128): the results the solvers write. False, f not
// called, for another dtype or class. The caller's key (PYCAUSET_RAW): the pointer is writable.
template <typename B, typename F>
PYCAUSET_DOOR(raw_write) bool with_blas_data(B& o, key::Raw k, F&& f) {
    if (o.get_structure() != Structure::DENSE && o.get_structure() != Structure::VECTOR) return false;
    bool done = false;
    visit_dtype(o.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            if constexpr (std::is_base_of_v<VectorBase, B>) f(cls::expect<DenseVector<T>>(o).data(k));
            else f(cls::expect<DenseMatrix<T>>(o).data(k));
            done = true;
        }
    });
    return done;
}

// Whether every class question (core/ClassQuestions.hpp) about `m` / `v` gets RTTI's answer, for
// every class the catalogue offers, the bit views and the bases asked about. Tests only
// (`_class_tags_agree`): the questions themselves never use RTTI.
namespace detail {
template <typename C, typename B>
bool tag_agrees(B& o) {
    return cls::as<C>(o) == dynamic_cast<cls::detail::like_t<C, B>*>(&o);
}
}  // namespace detail

inline bool class_tags_agree(const MatrixBase& m) {
    bool ok = detail::tag_agrees<BitClosureMatrix>(m) && detail::tag_agrees<TriangularMatrixBase>(m) &&
              detail::tag_agrees<SymmetricMatrixBase>(m) && detail::tag_agrees<AntiSymmetricMatrixBase>(m) &&
              detail::tag_agrees<HermitianMatrixBase>(m) && detail::tag_agrees<SkewHermitianMatrixBase>(m) &&
              detail::tag_agrees<DenseMatrixBase>(m) && detail::tag_agrees<DiagonalMatrixBase>(m) &&
              detail::tag_agrees<IdentityMatrixBase>(m) && (cls::bit_view(m) == dynamic_cast<const BitView*>(&m));
    for (DataType dt : {DataType::BIT, DataType::INT8, DataType::INT16, DataType::INT32, DataType::INT64,
                        DataType::UINT8, DataType::UINT16, DataType::UINT32, DataType::UINT64, DataType::FLOAT16,
                        DataType::FLOAT32, DataType::FLOAT64, DataType::COMPLEX64,
                        DataType::COMPLEX128}) {
        visit_dtype(dt, [&](auto tag) {
            using T = typename decltype(tag)::type;
            ok = ok && detail::tag_agrees<typename DenseMatrixOf<T>::type>(m);
            if constexpr (offered<Structure::TRIANGULAR, T>()) ok = ok && detail::tag_agrees<TriangularMatrix<T>>(m);
            if constexpr (offered<Structure::DIAGONAL, T>()) ok = ok && detail::tag_agrees<DiagonalMatrix<T>>(m);
            if constexpr (offered<Structure::IDENTITY, T>()) ok = ok && detail::tag_agrees<IdentityMatrix<T>>(m);
            if constexpr (offered<Structure::SYMMETRIC, T>() || offered<Structure::HERMITIAN, T>())
                ok = ok && detail::tag_agrees<SymmetricMatrix<T>>(m);
            if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
                          std::is_same_v<T, double>)
                ok = ok && detail::tag_agrees<BitScaledMatrix<T>>(m) && detail::tag_agrees<BitClosure<T>>(m);
            if constexpr (std::is_same_v<T, std::complex<double>>) ok = ok && detail::tag_agrees<BitClosure<T>>(m);
        });
    }
    return ok;
}

inline bool class_tags_agree(const VectorBase& v) {
    bool ok = detail::tag_agrees<DenseVectorBase>(v);
    for (DataType dt : {DataType::BIT, DataType::INT8, DataType::INT16, DataType::INT32, DataType::INT64,
                        DataType::UINT8, DataType::UINT16, DataType::UINT32, DataType::UINT64, DataType::FLOAT16,
                        DataType::FLOAT32, DataType::FLOAT64, DataType::COMPLEX64,
                        DataType::COMPLEX128}) {
        visit_dtype(dt, [&](auto tag) {
            ok = ok && detail::tag_agrees<typename DenseVectorOf<typename decltype(tag)::type>::type>(v);
        });
    }
    return ok;
}

}  // namespace pycauset
