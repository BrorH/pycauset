// The causal matrix of a relation without stored bits: RelationMatrix.hpp.
#include "pycauset/order/RelationMatrix.hpp"

#include <atomic>
#include <stdexcept>

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/StoredBits.hpp"

namespace pycauset::order {

namespace {
std::atomic<BuildNotice> g_notice{nullptr};
thread_local int t_planned = 0;  // open PlannedBuild scopes on this thread
}  // namespace

void set_build_notice(BuildNotice notice) { g_notice.store(notice, std::memory_order_release); }

PlannedBuild::PlannedBuild() { ++t_planned; }
PlannedBuild::~PlannedBuild() { --t_planned; }

uint64_t bits_bytes(const Relation& r) {
    const BitRows& L = r.layout();
    return L.rows ? L.row_end(L.rows - 1) : 0;
}

void RelationRecipe::before_realize() const {
    if (t_planned > 0 || noticed_.load(std::memory_order_acquire)) return;
    if (const BuildNotice notice = g_notice.load(std::memory_order_acquire))
        notice(relation->rows(), bits_bytes(*relation));  // may throw: no build, noticed again next time
    noticed_.store(true, std::memory_order_release);
}

std::unique_ptr<TriangularMatrix<bool>> relation_matrix(std::shared_ptr<const Relation> r) {
    if (!r) throw std::invalid_argument("relation_matrix: no relation");
    const BitRows& L = r->layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::invalid_argument("relation_matrix: a strict upper triangle (natural labelling) only");
    const uint64_t n = L.rows;
    auto recipe = std::make_shared<const RelationRecipe>(r);
    // The producer holds the relation, not the recipe (the recipe is dropped once built).
    MemoryMapper::Producer produce = [r]() {
        std::shared_ptr<MemoryMapper> mp = materialise(*r)->shared_mapper();  // the matrix goes here
        return mp;
    };
    auto out = std::make_unique<TriangularMatrix<bool>>(n, MemoryMapper::pending(std::move(produce), recipe));
    out->set_read_only(true);  // a causal set's matrix (its views and copies write to their own storage)
    // The layouts must agree: the relation's rows are written into this storage as they are.
    for (uint64_t i = 0; i < n; ++i)
        if (out->get_row_offset(i) != L.offset(i))
            throw std::logic_error("relation_matrix: the row layouts differ");
    return out;
}

std::shared_ptr<const Relation> pending_relation(const MatrixBase& m) {
    if (!dynamic_cast<const TriangularMatrix<bool>*>(&m)) return nullptr;
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending()) return nullptr;
    const auto r = std::dynamic_pointer_cast<const RelationRecipe>(mp->recipe());
    return r ? r->relation : nullptr;
}

std::shared_ptr<const Relation> relation_of(const MatrixBase& m) {
    if (auto r = pending_relation(m)) return r;
    auto s = StoredBits::of(m);
    if (!s) return nullptr;
    return std::make_shared<const StoredBits>(std::move(*s));
}

// A pass over rows made from points costs 1.6-3.2 passes over stored bits (n = 40,000; 2D
// without its chart to 4D) and building the bits about one pass over the points: from this many
// passes the bits pay (passes > r / (r - 1) for r = 1.6).
constexpr uint64_t kPaysFromPasses = 4;

bool build_planned(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending() || !std::dynamic_pointer_cast<const RelationRecipe>(mp->recipe())) return false;
    const PlannedBuild planned;
    mp->ensure();
    return true;
}

bool build_for_passes(const MatrixBase& m, uint64_t passes, uint64_t budget_bytes) {
    const auto r = pending_relation(m);
    if (!r || r->resident() || r->dominance() || passes < kPaysFromPasses || bits_bytes(*r) > budget_bytes) return false;
    return build_planned(m);
}

}  // namespace pycauset::order
