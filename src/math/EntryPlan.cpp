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
// f(operand) for each storage m is read from: its own, or a pending element-wise result's operands' (its
// made rows: core::Plan never computes a pending result to ask about it).
template <typename F>
void storages_of(const MatrixBase& m, const F& f) {
    const auto mp = m.shared_mapper();
    if (!mp) return;
    if (mp->is_pending()) {
        if (const auto rows = elementwise_rows(m))
            for (const MatrixBase* x : {rows->a.get(), rows->b.get()})
                if (x) storages_of(*x, f);
        return;
    }
    f(core::Operand{mp.get(), mp->get_data_size()});
}
void operands_of(std::span<const MatrixBase* const> in, std::vector<core::Operand>& out) {
    for (const MatrixBase* m : in)
        if (m) storages_of(*m, [&](const core::Operand& o) { out.push_back(o); });
}

// A family's one route over its operands.
core::Route rows_route(uint64_t work, Work need, double passes) {
    core::Route r{"rows"};
    r.work_want = work;
    r.work_min = need == Work::wanted ? 0 : work;
    r.passes = passes;
    return r;
}

// Whether all a call makes, holds (`work`) and reads (`in`, and the `n` storages `named(i)`) is small: below
// budget::kSmallBytes each, in memory and resident whatever the room, so its plan is the trivial one. (In a preview, a call
// that reads what an earlier step would have made is a step too, whatever its size: the preview goes on past it.)
template <typename In, typename Named>
bool small_call(const core::Stores& makes, uint64_t work, const In& in, const Named& named, int n) {
    bool tiny = std::max(makes.largest(), work) < core::budget::kSmallBytes;
    const auto read = [&](const core::Operand& o) { tiny = tiny && o.bytes < core::budget::kSmallBytes && !core::Plan::only_imagined(o); };
    for (int i = 0; tiny && i < n; ++i) read(named(i));
    for (const MatrixBase* m : in)
        if (tiny && m) storages_of(*m, read);
    return tiny;
}
// The largest of what a routine's route in memory (its first) holds beside its results, each part's of a composed one.
uint64_t held_in_memory(const core::Cost& c) {
    uint64_t most = c.largest();
    for (int p = 0; p < c.n_parts; ++p) most = std::max(most, held_in_memory(*c.parts[p].cost));
    if (c.n_parts) return most;
    const core::Route& r = c.routes[0];
    return std::max({most, r.work_want, r.work_min, r.temp_bytes});
}
}  // namespace

core::Plan entry_plan(const EntryCost& c) {
    if (small_call(c, c.work, c.in, [&](int i) { return c.storages[static_cast<size_t>(i)]; }, static_cast<int>(c.storages.size())))
        return core::Plan(c, c.work);
    std::vector<core::Operand> ops;
    operands_of(c.in, ops);
    ops.insert(ops.end(), c.storages.begin(), c.storages.end());
    core::Cost cost;
    static_cast<core::Stores&>(cost) = c;
    cost.result_file = c.result_file;
    cost.routes[0] = rows_route(c.work, c.need, c.passes);
    cost.operands = ops.data();
    cost.n_operands = static_cast<int>(ops.size());
    return core::Plan(cost);
}

Made<MatrixBase> new_matrix(const core::Shape& shape, core::How how, std::span<const MatrixBase* const> reads) {
    EntryCost cost(reads);
    const core::StoreId id = cost.returned("result", shape, how);
    core::Plan plan = entry_plan(cost);
    auto out = plan.make(id);
    return {std::move(plan), std::move(out)};
}

Made<VectorBase> new_vector(uint64_t n, DataType dtype, core::How how, std::span<const MatrixBase* const> reads) {
    EntryCost cost(reads);
    const core::StoreId id = cost.returned("result", core::Shape::vector(n, dtype), how);
    core::Plan plan = entry_plan(cost);
    auto out = plan.make_vector(id);
    return {std::move(plan), std::move(out)};
}

std::unique_ptr<MatrixBase> made_matrix(const core::Shape& shape, core::How how) {
    EntryCost cost({});
    const core::StoreId id = cost.result(shape, how, {});
    core::Plan plan = entry_plan(cost);
    return plan.make(id);
}

std::unique_ptr<VectorBase> made_vector(uint64_t n, DataType dtype, core::How how) { return new_vector(n, dtype, how).out; }

core::Plan entry_plan(std::initializer_list<const MatrixBase*> reads, core::Cost&& cost, core::Plan::Handed part) {
    // (A part handed its decision has one to take; the parts of a small composed call are small calls. Where a request puts
    // small storages in files too, a routine has a route to choose; a family's one route it has not.)
    if (!part && !core::Plan::small_in_files() && small_call(cost, held_in_memory(cost), reads, [&](int i) { return cost.operand(i); }, cost.n_operands))
        return core::Plan(cost, cost.n_parts ? 0 : std::max(cost.routes[0].work_want, cost.routes[0].work_min));
    std::vector<core::Operand> ops;
    for (int i = 0; i < cost.n_operands; ++i) ops.push_back(cost.operand(i));
    if (cost.n_parts == 0) {
        std::vector<core::Operand> read;
        operands_of(reads, read);
        const auto named = [&](const core::Operand& o) {
            return std::any_of(ops.begin(), ops.end(), [&](const core::Operand& x) { return x.storage == o.storage; });
        };
        for (const core::Operand& o : read)
            if (!named(o)) ops.push_back(o);
    }
    const int had = cost.n_operands, added = static_cast<int>(ops.size()) - had;
    if (added == 0) return core::Plan(cost, part);
    // (A route's sweeps are by storage index, operands first: the cost's own keep their numbers.)
    for (core::Route& r : std::span(cost.routes).first(static_cast<size_t>(cost.n_routes)))
        if (r.sweeps)
            r.sweeps = [own = std::move(r.sweeps), had, added](int i, uint64_t work) {
                return i < had ? own(i, work) : i < had + added ? core::Sweeps{1, 0} : own(i - added, work);
            };
    cost.operands = ops.data();
    cost.n_operands = had + added;
    return core::Plan(cost, part);
}

}  // namespace pycauset
