#include "pycauset/math/Normaliser.hpp"

#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"

namespace pycauset {

Operand rows_operand(const MatrixBase& m, bool keep_bit_views) {
    std::unique_ptr<MatrixBase> held;
    if (!keep_bit_views && m.get_structure() != Structure::DENSE)  // (a view over bits is never dense)
        if (const auto* v = dynamic_cast<const BitView*>(&m); v && !v->is_materialized()) held = v->materialized_copy();
    return Operand(m, std::move(held));
}

bool runs_transposed(const MatrixBase& a, const MatrixBase& b, bool absorbs) {
    if (a.is_subview() || b.is_subview()) return false;
    auto tri = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR; };
    auto neutral = [](const MatrixBase& m) {
        const Structure s = m.get_structure();
        return s == Structure::DIAGONAL || s == Structure::IDENTITY ||
               (s == Structure::DENSE && (m.rows() == 1 || m.cols() == 1));
    };
    auto flips = [&](const MatrixBase& m) {
        return !neutral(m) && m.is_transposed() && (m.get_structure() == Structure::DENSE || tri(m));
    };
    if (!flips(a) && !flips(b)) return false;
    const bool lower = (flips(a) && tri(a)) || (flips(b) && tri(b));
    auto ok = [&](const MatrixBase& m) { return neutral(m) || m.is_transposed() || (!tri(m) && absorbs && lower); };
    return ok(a) && ok(b);
}

}  // namespace pycauset
