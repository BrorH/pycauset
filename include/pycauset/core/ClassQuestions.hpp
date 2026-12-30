#pragma once
#include <complex>
#include <optional>
// The one place that answers "which class is this operand?" (the operator layer,
// documentation/dev/design/OPERATOR_LAYER.md; Dtype Exceptions.md, "Class questions").
//
// Every concrete matrix and vector class is named by its tag, (structure, dtype), plus whether
// it is a view over a causal matrix's bits (BitView: the closures C +- C^T and the cast views
// k * C). The catalogue (DTypeDispatch.hpp, `ClassOf`) holds one class per tag, so a class
// question is a tag comparison and a static_cast, not RTTI:
//
//     cls::as<DenseMatrix<T>>(m)       pointer or nullptr (a question: the caller branches on it)
//     cls::expect<DenseMatrix<T>>(m)   reference, std::logic_error when it is not (an assertion:
//                                      the caller made the object, or dispatched on its tag)
//
// and the questions that kernels kept asking with ladders of casts are named here, once:
// `bit_view`, `closure`, `lazy_closure`, `causal`, `bit_triangle`, `dense_bits`, `unit`, `view_bits`,
// `plain_bits`, `typed_window`, `stored_diagonal`, `data<T>`, `with_view`. Only questions are counted by
// tools/check_dispatch.py (class_questions); an assertion is not a branch.
//
// The tags are checked against RTTI: in a debug build on every call, and by
// tests/engine/test_class_questions.py on every class the catalogue offers (`_class_tags_agree`).

#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/BlockMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

namespace pycauset::cls {

namespace detail {
inline bool mirrored(Structure s) { return is_symmetric_family(s); }  // SymmetricMatrix's kinds, the closures'
template <typename T>
bool dtype_is(const PersistentObject& o) {
    return o.get_data_type() == MatrixTraits<T>::data_type;
}

// Tag<C>::of(object): whether the object is a C (or derives from it).
template <typename C>
struct Tag {
    static_assert(sizeof(C) == 0, "no tag for this class: add it to ClassQuestions.hpp");
};
template <typename T>
struct Tag<DenseMatrix<T>> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::DENSE && dtype_is<T>(m); }
};
template <typename T>
struct Tag<TriangularMatrix<T>> {
    static bool of(const MatrixBase& m) {
        return m.get_structure() == Structure::TRIANGULAR && dtype_is<T>(m) && m.as_bit_view() == nullptr;
    }
};
template <typename T>
struct Tag<SymmetricMatrix<T>> {
    static bool of(const MatrixBase& m) {
        return mirrored(m.get_structure()) && dtype_is<T>(m) && m.as_bit_view() == nullptr;
    }
};
template <typename T>
struct Tag<DiagonalMatrix<T>> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::DIAGONAL && dtype_is<T>(m); }
};
template <typename T>
struct Tag<IdentityMatrix<T>> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::IDENTITY && dtype_is<T>(m); }
};
template <typename T>
struct Tag<BitScaledMatrix<T>> {
    static bool of(const MatrixBase& m) {
        return m.get_structure() == Structure::TRIANGULAR && dtype_is<T>(m) && m.as_bit_view() != nullptr;
    }
};
template <typename T>
struct Tag<BitClosure<T>> {
    static bool of(const MatrixBase& m) {
        return mirrored(m.get_structure()) && dtype_is<T>(m) && m.as_bit_view() != nullptr;
    }
};
template <>
struct Tag<BitClosureMatrix> {
    static bool of(const MatrixBase& m) { return mirrored(m.get_structure()) && m.as_bit_view() != nullptr; }
};
template <>
struct Tag<TriangularMatrixBase> {  // packed upper triangles: triangular and every mirrored kind
    static bool of(const MatrixBase& m) {
        return is_packed_triangle(m.get_structure());
    }
};
template <>
struct Tag<SymmetricMatrixBase> {
    static bool of(const MatrixBase& m) { return mirrored(m.get_structure()); }
};
// The per-structure bases the bindings expose as Python classes (one class per structure). Every
// mirrored class derives from AntiSymmetricMatrixBase; only SymmetricMatrix<T> from the two below it.
template <>
struct Tag<AntiSymmetricMatrixBase> {
    static bool of(const MatrixBase& m) { return mirrored(m.get_structure()); }
};
template <>
struct Tag<HermitianMatrixBase> {
    static bool of(const MatrixBase& m) { return mirrored(m.get_structure()) && m.as_bit_view() == nullptr; }
};
template <>
struct Tag<SkewHermitianMatrixBase> {
    static bool of(const MatrixBase& m) { return mirrored(m.get_structure()) && m.as_bit_view() == nullptr; }
};
template <>
struct Tag<DenseMatrixBase> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::DENSE; }
};
template <>
struct Tag<DiagonalMatrixBase> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::DIAGONAL; }
};
template <>
struct Tag<IdentityMatrixBase> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::IDENTITY; }
};
template <>
struct Tag<BlockMatrix> {
    static bool of(const MatrixBase& m) { return m.get_structure() == Structure::BLOCK; }
};
template <>
struct Tag<DenseVectorBase> {
    static bool of(const VectorBase& v) { return v.get_structure() == Structure::VECTOR; }
};
template <typename T>
struct Tag<DenseVector<T>> {
    static bool of(const VectorBase& v) { return v.get_structure() == Structure::VECTOR && dtype_is<T>(v); }
};

template <typename C, typename B>
using like_t = std::conditional_t<std::is_const_v<B>, const C, C>;

template <typename C, typename B>
like_t<C, B>* answer(B& o) {
    using P = like_t<C, B>*;
    // (Through the root class: `o` may be typed as a sibling base, DenseMatrixBase&.)
    using Root = std::conditional_t<std::is_base_of_v<MatrixBase, std::remove_const_t<B>>, MatrixBase, VectorBase>;
    like_t<Root, B>& root = o;
    P out = Tag<C>::of(root) ? static_cast<P>(&root) : nullptr;
    assert(out == dynamic_cast<P>(&o) && "a class's tag does not name it (ClassQuestions.hpp)");
    return out;
}
}  // namespace detail

// Whether `o` is a C: the object as a C, or nullptr. (B: MatrixBase or VectorBase, const or not.)
template <typename C, typename B>
detail::like_t<C, B>* as(B& o) {
    static_assert(std::is_base_of_v<MatrixBase, std::remove_const_t<B>> ||
                  std::is_base_of_v<VectorBase, std::remove_const_t<B>>);
    return detail::answer<C>(o);
}

// `o` as a C, which the caller knows it is (it made `o`, or dispatched on its tag);
// std::logic_error when it is not.
template <typename C, typename B>
detail::like_t<C, B>& expect(B& o) {
    auto* out = detail::answer<C>(o);
    if (out == nullptr) throw std::logic_error("object does not match its (structure, dtype) tag");
    return *out;
}

// ------------------------------------------------------------------ the class of a static type
// What a visitor's or a class-generic reader's static type is (RawRows.hpp, ViewReadKernels.hpp):
// `if constexpr cls::kind_v<Src> == cls::Kind::Dense`, not a ladder of is_same_v. The bit
// storage classes are kinds of their own (DenseMatrix<bool> and TriangularMatrix<bool> hold bits).
enum class Kind { Dense, DenseBits, Triangle, TriangleBits, Mirrored, Diagonal, Identity, BitScaled, Closure, Other };
template <typename C>
inline constexpr Kind kind_v = Kind::Other;
template <typename T>
inline constexpr Kind kind_v<DenseMatrix<T>> = Kind::Dense;
template <>
inline constexpr Kind kind_v<DenseMatrix<bool>> = Kind::DenseBits;
template <typename T>
inline constexpr Kind kind_v<TriangularMatrix<T>> = Kind::Triangle;
template <>
inline constexpr Kind kind_v<TriangularMatrix<bool>> = Kind::TriangleBits;
template <typename T>
inline constexpr Kind kind_v<SymmetricMatrix<T>> = Kind::Mirrored;  // every mirrored kind's packed class
template <typename T>
inline constexpr Kind kind_v<DiagonalMatrix<T>> = Kind::Diagonal;
template <typename T>
inline constexpr Kind kind_v<IdentityMatrix<T>> = Kind::Identity;
template <typename T>
inline constexpr Kind kind_v<BitScaledMatrix<T>> = Kind::BitScaled;
template <typename T>
inline constexpr Kind kind_v<BitClosure<T>> = Kind::Closure;

// The element type of a visitor's or a reader's static type: every class is C<T>. Read off the type, never
// by asking what get(0, 0) returns: that names a single value's read (key::Element) where none is made, and
// VS 2022 fails on the key's default argument in a generic lambda.
template <typename C>
struct ElementOf;
template <template <typename> class C, typename T>
struct ElementOf<C<T>> {
    using type = T;
};
template <typename C>
using element_t = typename ElementOf<std::remove_cvref_t<C>>::type;

// ------------------------------------------------------------------ the named questions

// A view over a causal matrix's bits (a closure C +- C^T or a cast view k * C), any dtype.
inline const BitView* bit_view(const MatrixBase& m) { return m.as_bit_view(); }

// A closure C +- C^T, written out by a write or not (BitClosureMatrix), or nullptr.
inline const BitClosureMatrix* closure(const MatrixBase& m) { return as<BitClosureMatrix>(m); }

// A closure C +- C^T not yet written out (its products and reductions read the bits).
inline const BitClosureMatrix* lazy_closure(const MatrixBase& m) {
    const BitClosureMatrix* c = closure(m);
    return c != nullptr && !c->is_materialized() ? c : nullptr;
}

// Whether `m` is a packed upper triangle (triangular, or a mirrored kind's stored half) that
// stores its diagonal; false for every other class.
inline bool stored_diagonal(const MatrixBase& m) {
    const auto* t = as<TriangularMatrixBase>(m);
    return t != nullptr && t->has_diagonal();
}

// Bit storage as a packed upper triangle (a causal matrix, any view or diagonal), or nullptr.
inline const TriangularMatrix<bool>* bit_triangle(const MatrixBase& m) { return as<TriangularMatrix<bool>>(m); }

// Bit storage as dense rows of words (fixed stride), or nullptr.
inline const DenseMatrix<bool>* dense_bits(const MatrixBase& m) { return as<DenseMatrix<bool>>(m); }

// A causal matrix as the order layer reads it: a strictly upper bool triangle (no diagonal) with
// no view (not transposed, no window, the factor 1); nullptr for anything else.
inline const TriangularMatrix<bool>* causal(const MatrixBase& m) {
    const auto* t = bit_triangle(m);
    return t != nullptr && !t->has_diagonal() && !m.is_transposed() && !m.is_subview() &&
                   m.get_scalar() == std::complex<double>(1.0, 0.0)
               ? t
               : nullptr;
}

// The causal matrix whose bits a view reads (whatever the view's dtype), or nullptr.
inline const TriangularMatrix<bool>* view_bits(const MatrixBase& m) {
    const BitView* b = m.as_bit_view();
    return b != nullptr ? &b->bits() : nullptr;
}

// The stored elements of a dense vector of T (its storage: the window, factor and conjugation are the
// caller's to apply), or nullptr when `v` is another class or dtype. The caller's own read key
// (Keys.hpp): a storage's bytes are never handed out without one.
template <typename T>
PYCAUSET_DOOR(raw_read) auto data(const VectorBase& v, key::Read read) {  // const T* (const uint64_t*, the words, for bool)
    const auto* d = as<DenseVector<T>>(v);
    return d != nullptr ? d->data(read) : nullptr;
}

namespace detail {
template <template <typename> class V, typename T, typename F>
bool view_as(const MatrixBase& m, F& f) {
    const auto* v = as<V<T>>(m);
    if (v != nullptr) f(*v);
    return v != nullptr;
}
}  // namespace detail

// f(view) with `m` as the typed view class V<T> it is, whatever its cell type T, and whether it
// is one. V is BitScaledMatrix (a cast view k * C: int8, int16, int32 or float64 cells) or
// BitClosure (a closure C +- C^T: those and complex128). For what reads the typed cells, where
// the view rule depends on the type (integer cells wrap: ViewValue.hpp); BitView::cells() has
// the stored cells in complex128 without a class.
template <template <typename> class V, typename F>
bool with_view(const MatrixBase& m, F&& f) {
    if (m.as_bit_view() == nullptr) return false;
    if (detail::view_as<V, int8_t>(m, f) || detail::view_as<V, int16_t>(m, f) || detail::view_as<V, int32_t>(m, f) ||
        detail::view_as<V, double>(m, f))
        return true;
    if constexpr (kind_v<V<int8_t>> != Kind::BitScaled) return detail::view_as<V, std::complex<double>>(m, f);
    return false;
}

// Whether the typed readers read a window of `m` (windowed_clone) as a typed operand: dense storage
// of a byte-addressed dtype. Every other class's window, bits included, reads through the virtual
// accessor (or is copied: block::cut).
inline bool typed_window(const MatrixBase& m) {
    return m.get_structure() == Structure::DENSE && m.get_data_type() != DataType::BIT;
}

// Bit storage the bit kernels read whole: a causal (triangular) or dense bool matrix.
inline bool plain_bits(const MatrixBase& m) {
    return m.get_data_type() == DataType::BIT &&
           (m.get_structure() == Structure::TRIANGULAR || m.get_structure() == Structure::DENSE);
}

// Whether m's class holds structure s by construction, exactly, with no value read: a real
// symmetric, identity or diagonal matrix (any view) is symmetric; a real antisymmetric matrix (no
// window) is antisymmetric. False means only "not by its class". The top-k solvers' first question,
// and a grid's diagonal tiles' in has_exact_structure.
// `finite`: and every value is known finite without a read, so a value test (nan fails it) holds
// too: a closure C +- C^T whose two cells are finite under its view (a stored class may hold nan).
// The structure checks ask so (has_exact_structure, has_structure): eigvals_skew(P, 10) at
// n = 1,000,000 read P's C - C^T element by element for 3 h 45 min of its 4 h 13 min to learn it
// was antisymmetric.
inline bool holds_structure(const MatrixBase& m, Structure s, bool finite = false) {
    if (m.rows() != m.cols() || is_complex_dtype(m.get_data_type())) return false;
    const Structure st = m.get_structure();
    const bool held = s == Structure::SYMMETRIC
                          ? st == Structure::SYMMETRIC || is_diagonal_family(st)
                          : s == Structure::ANTISYMMETRIC && st == Structure::ANTISYMMETRIC && !m.is_subview();
    if (!held || !finite) return held;
    const BitClosureMatrix* c = as<BitClosureMatrix>(m);
    if (!c) return false;
    const BitView::Cells cells = c->cells();
    auto known = [&](std::complex<double> v) {
        const std::complex<double> x = view_value(v, m.get_scalar(), m.is_conjugated());
        return std::isfinite(x.real()) && std::isfinite(x.imag());
    };
    return known(cells.one) && known(cells.zero);
}

// An identity matrix, square or rectangular, under any view (no window): its one value, on its
// diagonal (m(0, 0) as the view gives it; 1 for an empty one); nullopt for every other class.
inline std::optional<std::complex<double>> identity_value(const MatrixBase& m) {
    if (m.get_structure() != Structure::IDENTITY || m.is_subview()) return std::nullopt;
    return m.rows() > 0 && m.cols() > 0 ? m.get_element_as_complex(0, 0) : std::complex<double>(1.0, 0.0);
}

// The zero matrix held as an identity scaled by 0 (a zero block: identity_matrix with factor 0): every
// element of it is a structural zero, so 0 times anything (inf and nan too) is 0 there.
inline bool zero_identity(const MatrixBase& m) {
    const auto v = identity_value(m);
    return v && *v == std::complex<double>(0.0, 0.0);
}
// Whether either operand of a product is one (its result is then 0: dispatch_matmul, the
// element-wise product).
inline bool zero_identity(const MatrixBase& a, const MatrixBase& b) { return zero_identity(a) || zero_identity(b); }

}  // namespace pycauset::cls

