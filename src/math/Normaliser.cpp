#include "pycauset/math/Normaliser.hpp"

#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"

namespace pycauset {

Operand rows_operand(const MatrixBase& m, bool keep_bit_views) {
    std::unique_ptr<MatrixBase> held;
    if (!keep_bit_views && m.get_structure() != Structure::DENSE)  // (a view over bits is never dense)
        if (const auto* v = dynamic_cast<const BitView*>(&m); v && !v->is_materialized()) held = v->materialized_copy();
    const MatrixBase& cur = held ? *held : m;
    if (!rows_readable(cur)) held = write_out(cur);
    return Operand(m, std::move(held));
}

}  // namespace pycauset
