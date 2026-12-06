// Result-structure rules for element-wise binary ops. See StructureResolver.hpp.
#include "pycauset/core/StructureResolver.hpp"

#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"

#include <cmath>

namespace pycauset::structure {

namespace {

bool is_diagonal_like(const MatrixBase& m) {
    const Structure t = m.get_structure();
    return t == Structure::DIAGONAL || t == Structure::IDENTITY;
}
bool is_symmetric_like(const MatrixBase& m) {
    return m.get_structure() == Structure::SYMMETRIC || is_diagonal_like(m);
}
bool is_antisymmetric(const MatrixBase& m) { return m.get_structure() == Structure::ANTISYMMETRIC; }

// B is the transpose view of A: same storage, opposite transpose flag, same factor and
// conjugation, full square span. Then A + B is exactly symmetric and A - B exactly
// antisymmetric (LAZY.md L2a).
bool is_transpose_pair(const MatrixBase& a, const MatrixBase& b) {
    if (a.get_structure() != b.get_structure()) return false;
    if (!a.shared_mapper() || a.shared_mapper() != b.shared_mapper()) return false;
    if (a.is_transposed() == b.is_transposed()) return false;
    if (a.get_scalar() != b.get_scalar() || a.is_conjugated() != b.is_conjugated()) return false;
    if (a.is_subview() || b.is_subview()) return false;
    // Two lazy views of one source share its storage; they are one matrix only when they come
    // from one evaluation (two eager results are separate storages; PersistentObject::view_origin).
    if (a.view_origin() != b.view_origin()) return false;
    return a.rows() == a.cols() && a.rows() == a.base_rows() && a.cols() == a.base_cols();
}

// A - A^T has an exactly zero diagonal unless A's diagonal holds inf/NaN (inf - inf = NaN),
// which packed antisymmetric storage can't represent. Integers: always zero. O(n) check of the
// viewed values (a non-finite factor makes them non-finite too); complex values by both parts
// (complex inf - inf was packed with a 0 diagonal where NumPy has nan).
bool diagonal_is_finite(const MatrixBase& a) {
    const DataType dt = a.get_data_type();
    const bool complex_dt = dt == DataType::COMPLEX_FLOAT16 || dt == DataType::COMPLEX_FLOAT32 ||
                            dt == DataType::COMPLEX_FLOAT64;
    if (!complex_dt && dt != DataType::FLOAT16 && dt != DataType::FLOAT32 && dt != DataType::FLOAT64) return true;
    for (uint64_t i = 0; i < a.rows(); ++i) {
        if (complex_dt) {
            const std::complex<double> z = a.get_element_as_complex(i, i);
            if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return false;
        } else if (!std::isfinite(a.get_element_as_double(i, i))) {
            return false;
        }
    }
    return true;
}

// Can an element-wise result keep structure t in dtype dt? The pair must exist (the catalogue,
// DTypeDispatch.hpp) and the element-wise kernels must be able to write it: every dtype but bit
// (the word kernels, math/Bitwise.cpp) and complex_float16 (its kernel writes dense results).
// Complex32 / complex64 structured results (they were dense): the
// zero-pattern and symmetry rules hold for complex values (Hermitian has its own rules below).
bool can_make(Structure t, DataType dt) {
    if (t == Structure::DENSE) return true;
    const bool writable = dt != DataType::BIT && dt != DataType::COMPLEX_FLOAT16 && dt != DataType::UNKNOWN;
    return writable && is_offered(t, dt);
}

Structure or_dense(Structure t, DataType dt) { return can_make(t, dt) ? t : Structure::DENSE; }

// An upper triangle as stored (not viewed transposed), with or without its diagonal.
bool is_upper(const MatrixBase& m) {
    return m.get_structure() == Structure::TRIANGULAR && !m.is_transposed() &&
           dynamic_cast<const TriangularMatrixBase*>(&m) != nullptr;
}
// Whether m's diagonal is not a structural zero: a triangle without its diagonal and an
// antisymmetric matrix have structural zeros there; every other class holds values (a symmetric
// closure C + C^T stores no diagonal but its 0s there are values: (C + C^T) * T was a strict
// triangle, 0 where NumPy's 0 * inf is nan; VERIFY 214). (Symmetric classes derive from the
// packed triangle, so its has_diagonal is asked of triangles only.)
bool stores_diagonal(const MatrixBase& m) {
    if (m.get_structure() == Structure::ANTISYMMETRIC) return false;
    if (m.get_structure() != Structure::TRIANGULAR) return true;
    const auto* tri = dynamic_cast<const TriangularMatrixBase*>(&m);
    return tri == nullptr || tri->has_diagonal();
}
bool is_lower(const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR && m.is_transposed(); }

ResultStructure triangular_or_dense(bool has_diagonal, DataType dt) {
    if (!can_make(Structure::TRIANGULAR, dt)) return {};
    return {Structure::TRIANGULAR, has_diagonal};
}
ResultStructure of(Structure t, DataType dt) { return {or_dense(t, dt), false}; }

// Both operands are stored as structure t in the result dtype, with no view: the packed
// element-wise kernel computes the result over the stored elements. That is the only way a
// complex structured result is written (the per-element structured paths are real-only), so
// the Hermitian rules below require it.
// The packed kernel also reads views of float / complex storage element by
// element (a finite factor, conjugation; no window, not transposed: CpuElementwiseKernels'
// `stored_view`, the same conditions): a Hermitian kind times a real factor, or conjugated, is
// still that kind (its class carries real factors only). H * 2.5 + H * 2.5 was dense.
bool packed_operand(const MatrixBase& m, Structure t, DataType dt) {
    if (m.get_structure() != t || m.get_data_type() != dt) return false;
    if (is_plain(m)) return true;
    const std::complex<double> f = m.get_scalar();
    return !m.is_subview() && !m.is_transposed() && !is_integer_or_bit(dt) && std::isfinite(f.real()) &&
           std::isfinite(f.imag());
}
bool packed_pair(const MatrixBase& a, Structure ta, const MatrixBase& b, Structure tb, DataType dt) {
    return dt != DataType::COMPLEX_FLOAT16 &&  // its element-wise kernel writes dense results only
           packed_operand(a, ta, dt) && packed_operand(b, tb, dt) && is_offered(ta, dt) && is_offered(tb, dt);
}
bool packed_same(const MatrixBase& a, const MatrixBase& b, Structure t, DataType dt) {
    return packed_pair(a, t, b, t, dt);
}

}  // namespace

ResultStructure resolve_result_structure(promotion::BinaryOp op, const MatrixBase& a, const MatrixBase& b,
                                          DataType dt) {
    using promotion::BinaryOp;
    // Structured results only for equal square shapes: a 1 x 1 operand is square too but
    // broadcasts, and the n x n operand's structure does not survive that (Diagonal(3) +
    // Diagonal(1) lost its off-diagonal values).
    if (a.rows() != a.cols() || b.rows() != b.cols() || a.rows() != b.rows()) return {};

    // complex_float16: its only structured writer is the packed complex32 kernel
    // (CpuElementwiseKernels' packed_complex16), so a structure is kept only when both operands
    // are that structure in one packed layout (the same class and triangle; read as stored, or a
    // view of a finite factor / conjugation, not transposed except symmetric / diagonal, not an
    // antisymmetric view: the kernel's stored_view) and the rules below would keep it. X + Y of
    // two complex32 symmetric matrices was dense, through the general kernel (5 ms at n = 1024,
    // NumPy's complex64 1.0).
    if (dt == DataType::COMPLEX_FLOAT16) {
        const Structure t = a.get_structure();
        if (b.get_structure() != t || a.get_data_type() != dt || b.get_data_type() != dt || !is_offered(t, dt)) return {};
        auto stored = [&](const MatrixBase& m) {
            if (is_plain(m)) return true;
            const std::complex<double> f = m.get_scalar();
            if (m.is_subview() || !std::isfinite(f.real()) || !std::isfinite(f.imag())) return false;
            if (t == Structure::DIAGONAL || t == Structure::SYMMETRIC) return true;
            return (t == Structure::TRIANGULAR || t == Structure::HERMITIAN || t == Structure::SKEW_HERMITIAN) &&
                   !m.is_transposed();
        };
        if (!stored(a) || !stored(b)) return {};
        bool diag = false;
        if (t == Structure::TRIANGULAR) {
            const auto* ta = dynamic_cast<const TriangularMatrixBase*>(&a);
            const auto* tb = dynamic_cast<const TriangularMatrixBase*>(&b);
            if (!ta || !tb || ta->has_diagonal() != tb->has_diagonal()) return {};
            diag = ta->has_diagonal();
        } else if (t != Structure::DIAGONAL && t != Structure::SYMMETRIC && t != Structure::ANTISYMMETRIC &&
                   t != Structure::HERMITIAN && t != Structure::SKEW_HERMITIAN) {
            return {};  // identity (no storage), dense
        }
        const bool keep = (op == BinaryOp::Add || op == BinaryOp::Subtract) ||
                          (op == BinaryOp::ElementwiseMultiply &&
                           (t == Structure::DIAGONAL || t == Structure::TRIANGULAR || t == Structure::SYMMETRIC ||
                            t == Structure::HERMITIAN));
        return keep ? ResultStructure{t, diag} : ResultStructure{};
    }

    if (op == BinaryOp::Add || op == BinaryOp::Subtract) {
        // A + A^T / A - A^T (e.g. the comparability matrix C + C^T, Pauli-Jordan-like C - C^T).
        if (is_transpose_pair(a, b)) {
            if (op == BinaryOp::Add) return of(Structure::SYMMETRIC, dt);
            if (diagonal_is_finite(a)) return of(Structure::ANTISYMMETRIC, dt);
        }
        // Non-zero pattern is the union of the operands' patterns.
        if (is_diagonal_like(a) && is_diagonal_like(b)) return of(Structure::DIAGONAL, dt);
        if (is_symmetric_like(a) && is_symmetric_like(b)) return of(Structure::SYMMETRIC, dt);
        if (is_antisymmetric(a) && is_antisymmetric(b)) return of(Structure::ANTISYMMETRIC, dt);
        // Upper + upper stays upper (with a diagonal if either has one); upper + diagonal is
        // upper with a diagonal. Upper + lower (e.g. C + C.T) is a full matrix.
        if (is_upper(a) && is_upper(b)) return triangular_or_dense(stores_diagonal(a) || stores_diagonal(b), dt);
        if ((is_upper(a) && is_diagonal_like(b)) || (is_diagonal_like(a) && is_upper(b))) {
            return triangular_or_dense(true, dt);
        }
        // Hermitian +- Hermitian is Hermitian; skew-Hermitian +- skew-Hermitian is skew-Hermitian.
        for (Structure t : {Structure::HERMITIAN, Structure::SKEW_HERMITIAN}) {
            if (packed_same(a, b, t, dt)) return {t, false};
        }
        return {};
    }
    if (op == BinaryOp::ElementwiseMultiply) {
        // Non-zero pattern is the intersection. A structural zero times inf / nan is 0 here
        // (NumPy: nan); documented on the class pages and in the User Guide.
        if (is_diagonal_like(a) || is_diagonal_like(b)) return of(Structure::DIAGONAL, dt);
        // Upper * (anything but lower) is upper; the diagonal survives where both can be
        // non-zero on it.
        if ((is_upper(a) && !is_lower(b)) || (is_upper(b) && !is_lower(a))) {
            return triangular_or_dense(stores_diagonal(a) && stores_diagonal(b), dt);
        }
        if ((is_symmetric_like(a) && is_symmetric_like(b)) || (is_antisymmetric(a) && is_antisymmetric(b))) {
            return of(Structure::SYMMETRIC, dt);
        }
        if ((is_symmetric_like(a) && is_antisymmetric(b)) || (is_antisymmetric(a) && is_symmetric_like(b))) {
            return of(Structure::ANTISYMMETRIC, dt);
        }
        // The element-wise product of Hermitian matrices is Hermitian (conj(x) conj(y) = conj(xy)),
        // of skew-Hermitian ones too ((-conj x)(-conj y)), and a Hermitian times a skew-Hermitian
        // one is skew-Hermitian (the packed kernel writes either class from the stored triangles).
        // S1 * S2 was dense, every element through the row reader (complex64 at n = 1024 3.1 ms,
        // NumPy 0.92).
        constexpr Structure H = Structure::HERMITIAN, SH = Structure::SKEW_HERMITIAN;
        if (packed_same(a, b, H, dt) || packed_same(a, b, SH, dt)) return of(H, dt);
        if (packed_pair(a, H, b, SH, dt) || packed_pair(a, SH, b, H, dt)) return of(SH, dt);
        return {};
    }
    // Division of symmetric by symmetric is symmetric: the same quotient below the diagonal (0 / 0
    // = nan where both are zero too). Real dtypes (the symmetric-rows kernel). Dense before: twice
    // the work, the lower triangle gathered (X / Y of int8 closures at n = 1024 5.6 ms, NumPy 1.2).
    // Not antisymmetric by antisymmetric: (-a) / 0 is -(a / 0) where the zero
    // has no sign to flip (integers, NumPy's +0.0 of k - k.T).
    if (op == BinaryOp::Divide && !is_complex_dtype(dt) && is_symmetric_like(a) && is_symmetric_like(b) &&
        !(is_diagonal_like(a) && is_diagonal_like(b))) {
        return of(Structure::SYMMETRIC, dt);
    }
    // Other division (0/0 = NaN breaks every zero pattern) and anything else: dense.
    return {};
}

}  // namespace pycauset::structure
