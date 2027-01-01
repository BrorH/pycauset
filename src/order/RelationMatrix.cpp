// The causal matrix of a relation without stored bits: RelationMatrix.hpp.
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/order/RelationMatrix.hpp"

#include <algorithm>
#include <any>
#include <atomic>
#include <bit>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/StoredBits.hpp"

namespace pycauset::order {

namespace {
std::atomic<BuildNotice> g_notice{nullptr};
std::atomic<Route> g_route{Route::Auto};
thread_local int t_planned = 0;  // open PlannedBuild scopes on this thread

// A relation without its dominance chart or lists (Route::PointsRows): every family takes its
// rows route.
class WithoutChart final : public Relation {
public:
    explicit WithoutChart(std::shared_ptr<const Relation> r) : r_(std::move(r)) { layout_ = r_->layout(); }
    PYCAUSET_DOOR(element) bool pair(uint64_t i, uint64_t j) const override { return r_->pair(i, j); }
    std::unique_ptr<RowPass> pass() const override { return r_->pass(); }
    std::unique_ptr<RowCursor> cursor() const override { return r_->cursor(); }
    const BitRows* resident() const override { return r_->resident(); }
    const MemoryMapper* storage() const override { return r_->storage(); }

private:
    std::shared_ptr<const Relation> r_;
};

// Stored bits built from a relation with shortcuts: rows from the bits, the pair test, chart and
// lists from the relation (both in RAM; the bits may be a file past the memory).
class BuiltWithShortcuts final : public Relation {
public:
    BuiltWithShortcuts(StoredBits bits, std::shared_ptr<const Relation> r) : bits_(std::move(bits)), r_(std::move(r)) {
        layout_ = bits_.layout();
    }
    PYCAUSET_DOOR(element) bool pair(uint64_t i, uint64_t j) const override { return r_->pair(i, j); }
    std::unique_ptr<RowPass> pass() const override { return bits_.pass(); }
    std::unique_ptr<RowCursor> cursor() const override { return bits_.cursor(); }
    const BitRows* resident() const override { return bits_.resident(); }
    const DominanceChart* dominance() const override { return r_->dominance(); }
    const SparseRows* sparse() const override { return r_->sparse(); }
    const SparseRows* sparse_transposed() const override { return r_->sparse_transposed(); }
    const MemoryMapper* storage() const override { return bits_.storage(); }

private:
    StoredBits bits_;
    std::shared_ptr<const Relation> r_;
};

// The relation a built causal matrix's bits were made from (RelationRecipe::realized), while the
// storage is unwritten; null otherwise.
std::shared_ptr<const Relation> kept_relation(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || mp->is_pending()) return nullptr;
    std::any v;
    if (!mp->cache_get(RelationRecipe::kKeptKey, v)) return nullptr;
    const auto* r = std::any_cast<std::shared_ptr<const Relation>>(&v);
    return r ? *r : nullptr;
}
}  // namespace

void RelationRecipe::realized(MemoryMapper& storage) const {
    if (relation->dominance() || relation->sparse())
        storage.cache_put(kKeptKey, storage.version(), std::shared_ptr<const Relation>(relation));
}

void Relation::strict_triangle(uint64_t n) {
    static const uint64_t kNoRows = 0;  // an empty triangle is still a triangle (offsets set)
    table_ = triangular_layout(n, false, 1, 64);
    layout_.rows = layout_.cols = n;
    layout_.offsets = n ? table_->row_offsets.data() : &kNoRows;
}

void set_build_notice(BuildNotice notice) { g_notice.store(notice, std::memory_order_release); }
void set_route(Route r) { g_route.store(r, std::memory_order_relaxed); }
Route route() { return g_route.load(std::memory_order_relaxed); }

PlannedBuild::PlannedBuild() { ++t_planned; }
PlannedBuild::~PlannedBuild() { --t_planned; }

namespace {
// f(cost) with the cost of a family that reads `reads`, each one's storage once.
template <typename F>
auto with_family_cost(std::initializer_list<const Relation*> reads, double passes, const F& f) {
    core::Operand o[2];
    size_t k = 0;
    for (const Relation* r : reads)
        if (const MemoryMapper* mp = r->storage(); mp && !(k == 1 && o[0].storage == mp)) o[k++] = {mp, bits_bytes(*r)};
    EntryCost cost({});
    cost.storages = {o, k};
    cost.passes = passes;
    return f(cost);
}
}  // namespace

core::Plan family_plan(std::initializer_list<const Relation*> reads, double passes) {
    return with_family_cost(reads, passes, [](const EntryCost& cost) { return entry_plan(cost); });
}

Made<TriangularMatrix<bool>> family_triangle(uint64_t n, std::initializer_list<const Relation*> reads) {
    return with_family_cost(reads, 1.0, [n](EntryCost& cost) {
        const core::StoreId id = cost.result(core::Shape::of<bool>(n, n, Structure::TRIANGULAR), core::How::Placed, {});
        core::Plan plan = entry_plan(cost);
        auto out = as_class<TriangularMatrix<bool>>(plan.make(id));
        return Made<TriangularMatrix<bool>>{std::move(plan), std::move(out)};
    });
}

core::Plan made_pieces_plan(const BitRows& L, uint64_t piece) {
    if (L.rows == 0) return {};
    constexpr uint64_t kBlock = 128;  // (the most rows a family asks a source for at least: Products.cpp)
    const uint64_t row = L.row_end(0) - L.offset(0), all = L.row_end(L.rows - 1) - L.offset(0);  // (row 0: the widest)
    const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
    return scratch_plan<char>(std::min(all, threads * std::max(piece + row, kBlock * row)));  // (sources of rows apart)
}

std::vector<uint64_t> row_ranges(const RowPass& pass, const BitRows& b, uint64_t parts, double (*weight)(uint64_t, uint64_t)) {
    const uint64_t n = b.rows;
    std::vector<uint64_t> cut{0};
    if (n == 0) return cut;
    auto bytes_to = [&](uint64_t i) { return b.row_end(i) - b.offset(0); };  // rows [0, i]'s stored bytes
    auto w = [&](uint64_t i) { return weight ? weight(i, n) : double(b.row_end(i) - b.offset(i)); };
    const uint64_t least = pass.explicit_reads() ? io::kScanPieceBytes : 0;
    parts = std::max<uint64_t>(1, std::min<uint64_t>(parts, n));
    if (least) parts = std::clamp<uint64_t>(bytes_to(n - 1) / least, 1, parts);
    double total = 0.0;
    for (uint64_t i = 0; i < n; ++i) total += w(i);
    double acc = 0.0;
    uint64_t k = 1;
    for (uint64_t i = 0; i + 1 < n && k < parts; ++i) {
        acc += w(i);
        const uint64_t since = bytes_to(i) - (cut.back() ? bytes_to(cut.back() - 1) : 0);
        if (acc * double(parts) >= total * double(k) && since >= least) {
            cut.push_back(i + 1);
            while (k < parts && acc * double(parts) >= total * double(k)) ++k;
        }
    }
    cut.push_back(n);
    return cut;
}

uint64_t bits_bytes(const Relation& r) {
    const BitRows& L = r.layout();
    return L.rows ? L.row_end(L.rows - 1) : 0;
}

void RelationRecipe::before_realize() const {
    debug_trace::log_only(t_planned > 0 ? "order.build: bits, planned" : "order.build: bits, on read");
    if (t_planned > 0 || noticed_.load(std::memory_order_acquire)) return;
    if (const BuildNotice notice = g_notice.load(std::memory_order_acquire))
        notice(relation->rows(), bits_bytes(*relation),
               relation->sparse() ? "a relation held as lists (the links)" : "the causal matrix, from its points");  // may throw: no build, noticed again next time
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
    out->set_write_policy(PersistentObject::WritePolicy::ReadOnly);  // a causal set's matrix (its views and copies write to their own storage)
    return out;  // (the relation's rows are this storage's as they are: Relation::strict_triangle)
}

std::shared_ptr<const Relation> pending_relation(const MatrixBase& m) {
    if (!cls::bit_triangle(m)) return nullptr;
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending()) return nullptr;
    const auto r = std::dynamic_pointer_cast<const RelationRecipe>(mp->recipe());
    return r ? r->relation : nullptr;
}

std::shared_ptr<const Relation> relation_of(const MatrixBase& m) {
    if (auto r = pending_relation(m)) {
        switch (route()) {
            case Route::Bits:
                debug_trace::log_only("order.route: bits (forced)");
                build_planned(m);
                break;  // the stored bits, below
            case Route::PointsRows:
                debug_trace::log_only(r->sparse() ? "order.route: edges, rows (forced)" : "order.route: points, rows (forced)");
                return r->dominance() || r->sparse() ? std::make_shared<const WithoutChart>(std::move(r)) : r;
            default:
                debug_trace::log_only(r->sparse()      ? "order.route: edges, lists"
                                      : r->dominance() ? "order.route: points, dominance chart"
                                                       : "order.route: points, rows");
                return r;
        }
    }
    auto s = StoredBits::of(m);
    if (!s) return nullptr;
    if (route() == Route::Auto)
        if (auto kept = kept_relation(m)) {
            debug_trace::log_only(kept->sparse() ? "order.route: built bits, with the lists"
                                                 : "order.route: built bits, with the dominance chart");
            return std::make_shared<const BuiltWithShortcuts>(std::move(*s), std::move(kept));
        }
    return std::make_shared<const StoredBits>(std::move(*s));
}

// A pass over rows made from points costs 1.6-3.2 passes over stored bits (n = 40,000; 2D
// without its chart to 4D) and building the bits about one pass over the points: from this many
// passes the bits pay (passes > r / (r - 1) for r = 1.6).
constexpr uint64_t kPaysFromPasses = 4;

namespace {
}  // namespace

std::string edit_violation(const MatrixBase& c, uint64_t i, uint64_t j, bool related) {
    const auto r = relation_of(c);
    if (!r) throw std::invalid_argument("edit_violation: a causal matrix (bool triangle)");
    const uint64_t n = r->rows();
    const auto pair = [&](uint64_t a, uint64_t b) { return a < b && r->pair(a, b); };
    const auto name = [](uint64_t a, uint64_t b) { return std::to_string(a) + " < " + std::to_string(b); };
    if (i >= n || j >= n) throw std::out_of_range("edit_violation: element out of range");
    if (!related) {
        if (!pair(i, j)) return {};
        for (uint64_t k = i + 1; k < j; ++k)
            if (pair(i, k) && pair(k, j))
                return "unrelating " + name(i, j) + " would break transitivity: " + std::to_string(k) +
                       " lies between them (" + name(i, k) + " and " + name(k, j) + "); unrelate one of those first";
        return {};
    }
    if (i >= j)
        return "relating " + std::to_string(i) + " < " + std::to_string(j) +
               ": relations go above the diagonal (the elements are labelled in time order, i < j)";
    if (pair(i, j)) return {};
    // F: j and its future, as bits over columns [0, n).
    const uint64_t nw = words_of(n);
    std::vector<uint64_t> F(nw, 0);
    set_bit(F.data(), j);
    const auto cur = r->cursor();
    {
        const uint64_t* w = cur->words(j);
        const uint64_t nb = n - j - 1;  // row j: columns j + 1 ..
        or_bits(F.data(), j + 1, w, nb);
    }
    // Every a in past(i) and i itself must reach all of F ((i, j) is the pair being set).
    for (uint64_t a = 0; a <= i; ++a) {
        if (a != i && !pair(a, i)) continue;
        const uint64_t* w = cur->words(a);
        const uint64_t nb = n - a - 1;
        for (uint64_t q = j / 64; q < nw; ++q) {
            uint64_t need = F[q];
            if (a == i && q == j / 64) need &= ~(uint64_t{1} << (j % 64));
            const uint64_t have = bits_from(w, words_of(nb), a + 1, q * 64);
            if (const uint64_t miss = need & ~have) {
                const uint64_t b = q * 64 + static_cast<uint64_t>(std::countr_zero(miss));
                return "relating " + name(i, j) + " needs " + name(a, b) + " too (transitivity: " +
                       (a == i ? std::to_string(a) : std::to_string(a) + " precedes " + std::to_string(i)) + ", " +
                       (b == j ? std::to_string(b) : std::to_string(b) + " follows " + std::to_string(j)) +
                       "); relate it first";
            }
        }
    }
    return {};
}

std::unique_ptr<TriangularMatrix<bool>> moved_matrix(const MatrixBase& before, std::shared_ptr<const Relation> moved,
                                                     const std::vector<uint64_t>& changed) {
    if (!moved) throw std::invalid_argument("moved_matrix: no relation");
    const auto* t = cls::causal(before);
    if (!t)
        throw std::invalid_argument("moved_matrix: a causal matrix (strict upper bool triangle, no view)");
    const uint64_t n = moved->rows();
    if (before.rows() != n) throw std::invalid_argument("moved_matrix: the sizes differ");
    for (const uint64_t m : changed)
        if (m >= n) throw std::out_of_range("moved_matrix: element out of range");
    if (pending_relation(before) || n < 2) return relation_matrix(std::move(moved));
    const BitRows& L = moved->layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::invalid_argument("moved_matrix: a strict upper triangle (natural labelling) only");
    const auto old = relation_of(before);
    auto [plan, out] = family_triangle(n, {old.get()});  // (rows laid out as L's and t's: one formula)
    std::vector<uint64_t> moved_ones(changed);
    std::sort(moved_ones.begin(), moved_ones.end());
    moved_ones.erase(std::unique(moved_ones.begin(), moved_ones.end()), moved_ones.end());
    // Each row whole, once, through the shared row writer (io::write_each_row; explicit
    // writes past the memory): row k is the moved relation's own row where k moved, else the old
    // matrix's row with its bits at the moved columns m > k (column m: bit m - k - 1) set from the
    // moved relation. The old copy (the whole matrix through the mapping, then the moved rows and
    // columns patched over it) wrote the result's pages twice, out of order on Windows.
    io::write_each_row<uint64_t>(*out, n, [&](uint64_t k, uint64_t* w) {
        const bool is_moved = std::binary_search(moved_ones.begin(), moved_ones.end(), k);
        if (const uint64_t nb = L.nbits(k)) {
            const std::unique_ptr<RowCursor> rows = (is_moved ? *moved : *old).cursor();
            std::copy_n(rows->words(k), words_of(nb), w);
        }
        if (is_moved) return;
        for (auto m = std::upper_bound(moved_ones.begin(), moved_ones.end(), k); m != moved_ones.end(); ++m)
            put_bit(w, *m - k - 1, moved->pair(k, *m));
    });
    out->set_write_policy(PersistentObject::WritePolicy::ReadOnly);
    return std::move(out);
}

bool unbuilt(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    return mp && mp->is_pending() && std::dynamic_pointer_cast<const RelationRecipe>(mp->recipe());
}

bool build_planned(const MatrixBase& m) {
    if (!unbuilt(m)) return false;
    const PlannedBuild planned;
    m.shared_mapper()->ensure();
    return true;
}

bool build_for_passes(const MatrixBase& m, uint64_t passes) {
    const auto r = pending_relation(m);
    if (!r || route() != Route::Auto || r->resident() || r->dominance() || r->sparse() || passes < kPaysFromPasses ||
        !core::Plan::derived_fits(bits_bytes(*r)))
        return false;
    debug_trace::log_only("order.plan: build the bits (rows from points, no chart, 4 or more passes)");
    return build_planned(m);
}

bool build_for_rows_on_demand(const MatrixBase& m) {
    const auto r = pending_relation(m);
    if (!r || route() != Route::Auto || r->resident() || r->sparse() || !core::Plan::derived_fits(bits_bytes(*r))) return false;
    debug_trace::log_only("order.plan: build the bits (rows on demand from points)");
    return build_planned(m);
}

}  // namespace pycauset::order
