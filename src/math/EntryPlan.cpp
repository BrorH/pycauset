// The plan at a family's entry; see EntryPlan.hpp.
#include "pycauset/math/EntryPlan.hpp"

#include <algorithm>
#include <vector>

#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/LazyRecipe.hpp"
#include "pycauset/core/ObjectFactory.hpp"  // storage_bytes
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // elementwise_rows
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

uint64_t result_bytes_of(uint64_t rows, uint64_t cols, DataType dtype, Structure structure) {
    // The class's own size (padding included: the claim must cover the storage it places). A
    // triangle with its diagonal: at least the result's, whichever it keeps.
    return ObjectFactory::storage_bytes(rows, cols, dtype, structure, MatrixOptions{true});
}

uint64_t band_walk_bytes(const MatrixBase& a) {
    if (computed_when_read(a.shared_mapper()) || !core::detail::in_file(&a)) return 0;
    return std::min(a.shared_mapper()->get_data_size() / 16, 2 * io::kStreamPieceBytes);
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

core::Plan entry_plan(const char* op, std::span<const MatrixBase* const> in, uint64_t result, bool result_file,
                      uint64_t work, Work need) {
    std::vector<core::Operand> ops;
    ops.reserve(in.size());
    for (const MatrixBase* m : in)
        if (m) storages_of(*m, ops);
    return entry_plan(op, std::span<const core::Operand>(ops), result, result_file, work, 1.0, need);
}

core::Plan entry_plan(const char* op, std::span<const core::Operand> ops, uint64_t result, bool result_file,
                      uint64_t work, double passes, Work need) {
    bool tiny = result < core::budget::kSmallBytes && work < core::budget::kSmallBytes;
    for (const core::Operand& o : ops) tiny = tiny && o.bytes < core::budget::kSmallBytes;
    if (tiny) return core::Plan();
    core::Cost cost;
    cost.op = op;
    cost.result_bytes = result;
    cost.routes[0] = core::Route{"rows"};
    cost.routes[0].work_want = work;
    cost.routes[0].work_min = need == Work::wanted ? 0 : work;
    cost.routes[0].passes = passes;
    // (The families' temporaries, an operand's bits or a packed copy of a view over them, are not
    // declared: the storage they make is not bounded by the plan.)
    cost.bound_storage = false;
    cost.result_file = result_file;
    cost.operands = ops.data();
    cost.n_operands = static_cast<int>(ops.size());
    return core::Plan(cost);
}

core::Plan entry_plan(std::initializer_list<const MatrixBase*> reads, core::Cost cost) {
    std::vector<core::Operand> ops;
    for (int i = 0; i < cost.n_operands; ++i) ops.push_back(cost.operand(i));
    if (cost.n_parts == 0) {
        std::vector<core::Operand> read;
        for (const MatrixBase* m : reads)
            if (m) storages_of(*m, read);
        const auto named = [&](const core::Operand& o) {
            return std::any_of(ops.begin(), ops.end(), [&](const core::Operand& x) { return x.storage == o.storage; });
        };
        for (const core::Operand& o : read)
            if (!named(o)) ops.push_back(o);
    }
    const int had = cost.n_operands, added = static_cast<int>(ops.size()) - had;
    if (added == 0) return core::Plan(cost);
    // (A route's sweeps are by storage index, operands first: the cost's own keep their numbers.)
    for (core::Route& r : std::span(cost.routes).first(static_cast<size_t>(cost.n_routes)))
        if (r.sweeps)
            r.sweeps = [own = std::move(r.sweeps), had, added](int i, uint64_t work) {
                return i < had ? own(i, work) : i < had + added ? core::Sweeps{1, 0} : own(i - added, work);
            };
    cost.operands = ops.data();
    cost.n_operands = had + added;
    return core::Plan(cost);
}

}  // namespace pycauset
