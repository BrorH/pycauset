// The plan at a family's entry; see EntryPlan.hpp.
#include "pycauset/math/EntryPlan.hpp"

#include <algorithm>
#include <vector>

#include "pycauset/math/DtypeRules.hpp"  // element_bits
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // elementwise_rows
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

uint64_t result_bytes_of(uint64_t rows, uint64_t cols, DataType dtype, Structure structure) {
    // The rulebook's stored width: one bit for bool, kept as bits by the dense and triangular
    // classes (a byte each in the others).
    const uint64_t width = static_cast<uint64_t>(rules::element_bits(dtype));
    const bool bits = width == 1 && (structure == Structure::DENSE || structure == Structure::TRIANGULAR);
    uint64_t values = rows * cols;
    switch (structure) {
        case Structure::IDENTITY: return 0;
        case Structure::DIAGONAL: values = std::min(rows, cols); break;
        case Structure::DENSE: break;
        default: values = rows * (rows + 1) / 2; break;  // packed-ok (the size of a new triangle or symmetric result)
    }
    return bits ? (values + 7) / 8 : values * std::max<uint64_t>(width / 8, 1);
}

namespace {
// The storages m is read from: its own, or a pending element-wise result's operands' (its
// made rows: core::Plan never computes a pending result to ask about it).
void storages_of(const MatrixBase& m, std::vector<core::Operand>& out) {
    const auto mp = m.shared_mapper();
    if (!mp) return;
    if (mp->is_pending()) {
        if (const auto rows = elementwise_rows(m))
            for (const MatrixBase* x : {rows->a.get(), rows->b.get()})
                if (x) storages_of(*x, out);
        return;
    }
    out.push_back({mp.get(), mp->get_data_size()});
}
}  // namespace

core::Plan entry_plan(const char* op, std::span<const MatrixBase* const> in, uint64_t result, bool result_file) {
    std::vector<core::Operand> ops;
    ops.reserve(in.size());
    for (const MatrixBase* m : in)
        if (m) storages_of(*m, ops);
    bool tiny = result < core::budget::kSmallBytes;
    for (const core::Operand& o : ops) tiny = tiny && o.bytes < core::budget::kSmallBytes;
    if (tiny) return core::Plan();
    core::Cost cost;
    cost.op = op;
    cost.result_bytes = result;
    cost.routes[0] = core::Route{"rows"};
    // (The families' temporaries, an operand's bits or a packed copy of a view over them, are not
    // declared: the storage they make is not bounded by the plan.)
    cost.bound_storage = false;
    cost.result_file = result_file;
    cost.operands = ops.data();
    cost.n_operands = static_cast<int>(ops.size());
    return core::Plan(cost);
}

}  // namespace pycauset
