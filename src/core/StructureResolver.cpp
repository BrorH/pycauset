// The class of an element-wise result of two operands, from the operation's algebra. See
// StructureResolver.hpp.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/StructureResolver.hpp"

#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pycauset::structure {

namespace {

bool is_diagonal_like(const MatrixBase& m) {
    const Structure t = m.get_structure();
    return t == Structure::DIAGONAL || t == Structure::IDENTITY;
}

// An upper triangle as stored (not viewed transposed).
bool is_upper(const MatrixBase& m) {
    return m.get_structure() == Structure::TRIANGULAR && !m.is_transposed();
}
bool is_lower(const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR && m.is_transposed(); }

// Whether m's diagonal is not a structural zero: a triangle without its diagonal and an
// antisymmetric matrix have structural zeros there; every other class holds values (a symmetric
// closure C + C^T stores no diagonal but its 0s there are values: (C + C^T) * T must give
// 0 * inf = nan there). (Symmetric classes derive from the packed triangle, so its
// has_diagonal is asked of triangles only.)
bool stores_diagonal(const MatrixBase& m) {
    if (m.get_structure() == Structure::ANTISYMMETRIC) return false;
    return m.get_structure() != Structure::TRIANGULAR || cls::stored_diagonal(m);
}

// The sign of a mirrored class, m(j, i) = sign * m(i, j) (conjugated for the Hermitian kinds): +1
// for the symmetric kinds (a diagonal one too), -1 for the antisymmetric ones, 0 for the rest.
int mirror_sign(const MatrixBase& m) {
    switch (m.get_structure()) {
        case Structure::SYMMETRIC:
        case Structure::HERMITIAN:
        case Structure::DIAGONAL:
        case Structure::IDENTITY: return 1;
        case Structure::ANTISYMMETRIC:
        case Structure::SKEW_HERMITIAN: return -1;
        default: return 0;
    }
}
bool hermitian_kind(const MatrixBase& m) {
    return m.get_structure() == Structure::HERMITIAN || m.get_structure() == Structure::SKEW_HERMITIAN;
}

// B is the transpose view of A: same storage, opposite transpose flag, same factor, full square
// span, and the same conjugation (B = A^T) or the opposite one (B = A^H, a conjugated pair; for a
// real dtype the flag changes nothing, so it is a plain pair). Then f(A, B) is exactly symmetric
// (Hermitian, for a conjugated pair and f commuting with conjugation) for a commuting f and
// antisymmetric (skew-Hermitian) for an anticommuting one (LAZY.md L2a).
enum class Pair { None, Transpose, Conjugate };
Pair transpose_pair(const MatrixBase& a, const MatrixBase& b) {
    if (a.get_structure() != b.get_structure()) return Pair::None;
    if (!a.shared_mapper() || a.shared_mapper() != b.shared_mapper()) return Pair::None;
    if (a.is_transposed() == b.is_transposed() || a.get_scalar() != b.get_scalar()) return Pair::None;
    // Two lazy views of one source share its storage; they are one matrix only when they come
    // from one evaluation (two eager results are separate storages; PersistentObject::view_origin).
    if (a.view_origin() != b.view_origin()) return Pair::None;
    if (a.is_subview() || b.is_subview()) return Pair::None;
    if (a.is_conjugated() == b.is_conjugated() || !is_complex_dtype(a.get_data_type())) return Pair::Transpose;
    return Pair::Conjugate;
}

// f(x, x) = -f(x, x) is 0 unless x is inf / nan (inf - inf = nan), which packed antisymmetric
// storage can't represent. Integers: always zero. O(n) check of the viewed values (a non-finite
// factor makes them non-finite too); complex values by both parts. Read by the diagonal reader
// (its pages asked for together): an element at a time, each fault on a mapped file read around
// it, and `A + A.H` of a 2 GB complex64 file read 3.9 GB for its 16,000 diagonal values
// (catalog 578, 551's rule).
bool diagonal_is_finite(const MatrixBase& a) {
    const DataType dt = a.get_data_type();
    if (!is_complex_dtype(dt) && !is_real_float_dtype(dt)) return true;
    std::vector<std::complex<double>> d(std::min(a.rows(), a.cols()));
    read_diagonal(a, d.data());
    return std::all_of(d.begin(), d.end(), [](const std::complex<double>& z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); });
}

// A Hermitian-kind operand stored as its class in the result dtype, read as stored or through a
// finite factor or conjugation (not transposed): its class carries real factors only, and these
// conditions keep a Hermitian kind times a real factor, or conjugated, that kind.
bool packed_operand(const MatrixBase& m, DataType dt) {
    if (m.get_data_type() != dt || !is_offered(m.get_structure(), dt)) return false;
    if (is_plain(m)) return true;
    const std::complex<double> f = m.get_scalar();
    return !m.is_transposed() && !is_integer_or_bit(dt) && std::isfinite(f.real()) && std::isfinite(f.imag());
}

ResultStructure of(Structure t, DataType dt, bool has_diagonal = false) {
    if (!writable(t, dt)) return {};
    return {t, has_diagonal};
}

}  // namespace

bool writable(Structure t, DataType dt) {
    if (t == Structure::DENSE) return true;
    if (dt == DataType::UNKNOWN || !is_offered(t, dt)) return false;
    return dt != DataType::BIT || t == Structure::TRIANGULAR || t == Structure::DIAGONAL;
}

ResultStructure resolve_result_structure(const BinaryAlgebra& f, const MatrixBase& a, const MatrixBase& b,
                                         DataType dt) {
    if (a.rows() != a.cols() || b.rows() != b.cols() || a.rows() != b.rows()) return {};
    if (a.is_subview() || b.is_subview()) return {};

    // The zero patterns: where f takes zeros to zero, the intersection of the operands' patterns
    // (absorbing f: a diagonal against anything, an upper triangle against anything but a lower
    // one) or their union (a diagonal with a diagonal, a triangle with a triangle or a diagonal).
    // A structural zero times inf / nan is 0 here (NumPy: nan); documented on the class pages.
    if (f.absorbs) {
        if (is_diagonal_like(a) || is_diagonal_like(b)) return of(Structure::DIAGONAL, dt);
        if ((is_upper(a) && !is_lower(b)) || (is_upper(b) && !is_lower(a)))
            return of(Structure::TRIANGULAR, dt, stores_diagonal(a) && stores_diagonal(b));
    } else if (f.zero) {
        if (is_diagonal_like(a) && is_diagonal_like(b)) return of(Structure::DIAGONAL, dt);
        if ((is_upper(a) || is_diagonal_like(a)) && (is_upper(b) || is_diagonal_like(b)))
            return of(Structure::TRIANGULAR, dt, stores_diagonal(a) || stores_diagonal(b));
    }
    // f(A, A^T), A with its own transpose (the comparability matrix C + C^T, the Pauli-Jordan-like
    // C - C^T): symmetric for a commuting f, antisymmetric for an anticommuting one.
    // f(A, A^H) with f commuting with conjugation: Hermitian or skew-Hermitian, where the diagonal
    // f(a, conj a) is real or imaginary (finite: inf - inf is nan in both parts).
    if (const Pair p = f.swap != 0 ? transpose_pair(a, b) : Pair::None; p == Pair::Transpose) {
        if (f.swap > 0) return of(Structure::SYMMETRIC, dt);
        if (diagonal_is_finite(a)) return of(Structure::ANTISYMMETRIC, dt);
    } else if (p == Pair::Conjugate && f.conj && is_complex_dtype(dt) && diagonal_is_finite(a)) {
        return of(f.swap > 0 ? Structure::HERMITIAN : Structure::SKEW_HERMITIAN, dt);
    }
    // The mirrored classes: f of two mirrored operands is mirrored with the sign f gives their
    // signs (any f keeps two symmetric operands symmetric; the Hermitian kinds by f's conjugation).
    const int sa = mirror_sign(a), sb = mirror_sign(b);
    if (sa == 0 || sb == 0) return {};
    const int s = sa > 0 && sb > 0 ? 1 : sa == sb ? -f.negate : f.negate == -1 ? -1 : 0;
    if (s == 0) return {};
    const bool ha = hermitian_kind(a), hb = hermitian_kind(b);
    if (!ha && !hb) return of(s > 0 ? Structure::SYMMETRIC : Structure::ANTISYMMETRIC, dt);
    if (ha && hb && f.conj && packed_operand(a, dt) && packed_operand(b, dt))
        return of(s > 0 ? Structure::HERMITIAN : Structure::SKEW_HERMITIAN, dt);
    return {};
}

ResultStructure resolve_result_structure(const BinaryAlgebra& f, std::span<const MatrixBase* const> values,
                                         std::span<const MatrixBase* const> selectors, bool constant, DataType dt) {
    if (values.empty() && selectors.empty()) return {};
    const uint64_t n = (values.empty() ? selectors : values)[0]->rows();
    for (const auto& list : {values, selectors})
        for (const MatrixBase* m : list)
            if (m->rows() != n || m->cols() != n || m->is_subview()) return {};
    const auto all = [&](auto pred) { return std::all_of(values.begin(), values.end(), [&](const MatrixBase* m) { return pred(*m); }); };
    if (f.zero && !values.empty()) {
        if (all(is_diagonal_like)) return of(Structure::DIAGONAL, dt);
        if (all([](const MatrixBase& m) { return is_upper(m) || is_diagonal_like(m); }))
            return of(Structure::TRIANGULAR, dt, std::any_of(values.begin(), values.end(), [](const MatrixBase* m) { return stores_diagonal(*m); }));
    }
    for (const MatrixBase* m : selectors)
        if (mirror_sign(*m) != 1 || hermitian_kind(*m)) return {};
    const int s = values.empty() ? 1 : mirror_sign(*values[0]);
    if (s == 0 || !all([s](const MatrixBase& m) { return mirror_sign(m) == s; })) return {};
    if (s < 0 && (constant || f.negate != 1)) return {};
    if (all([](const MatrixBase& m) { return !hermitian_kind(m); })) return of(s > 0 ? Structure::SYMMETRIC : Structure::ANTISYMMETRIC, dt);
    if (!constant && f.conj && is_complex_dtype(dt) && all([dt](const MatrixBase& m) { return hermitian_kind(m) && packed_operand(m, dt); }))
        return of(s > 0 ? Structure::HERMITIAN : Structure::SKEW_HERMITIAN, dt);
    return {};
}

ResultStructure resolve_product_structure(const MatrixBase& a, const MatrixBase& b, DataType dt) {
    if (a.rows() != b.cols() || a.is_subview() || b.is_subview()) return {};
    switch (transpose_pair(a, b)) {
        case Pair::Transpose: return of(Structure::SYMMETRIC, dt);
        case Pair::Conjugate: return of(Structure::HERMITIAN, dt);
        case Pair::None: break;
    }
    // One matrix twice (the same storage read the same way): M M = (+-M^T)(+-M^T) = (M M)^T.
    const bool same = a.shared_mapper() && a.shared_mapper() == b.shared_mapper() &&
                      a.get_structure() == b.get_structure() && a.is_transposed() == b.is_transposed() &&
                      a.is_conjugated() == b.is_conjugated() && a.get_scalar() == b.get_scalar() &&
                      a.view_origin() == b.view_origin() && a.rows() == a.cols();
    if (!same || mirror_sign(a) == 0) return {};
    return of(hermitian_kind(a) ? Structure::HERMITIAN : Structure::SYMMETRIC, dt);
}

}  // namespace pycauset::structure
