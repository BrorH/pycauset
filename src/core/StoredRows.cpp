// The stored-rows source; see include/pycauset/core/StoredRows.hpp.
#include "pycauset/core/StoredRows.hpp"

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/core/MemoryPlan.hpp"  // Plan::keep

#include <algorithm>
#include <stdexcept>

namespace pycauset::io {

BandAsk ask_band(const access::Layout& L, const access::Region& g, bool ask) {
    BandAsk out;
    if (!L.file || (L.transposed && !L.packed()) || g.i0 >= g.i1 || g.j0 >= g.j1) return out;
    const uint64_t r1 = std::min(g.i1, L.stored_rows());
    if (g.i0 >= r1) return out;
    const char* lo = L.base + (L.offset(g.i0) - L.origin);
    const char* hi = L.base + (L.offset(r1) - L.origin);
    if (ask) {
        if (L.packed() || (g.j0 == 0 && g.j1 == L.cols)) core::read_soon(lo, static_cast<size_t>(hi - lo));
        else core::read_soon_runs(L.at(g.i0, g.j0), static_cast<int64_t>(L.stride), (g.j1 - g.j0) * L.elem, r1 - g.i0);
    }
    out.scope = std::make_unique<core::AskedScope>(lo, static_cast<size_t>(hi - lo));
    return out;
}


namespace {
// I/O sizes (never value boundaries): the bytes in memory beside the kept part while a piece is
// computed on (it and the next one asked for: two of ooc::kPanelBytes' 64 MB), and the slack
// under which a range counts as in memory already (a request for it would only cost: Windows'
// PrefetchVirtualMemory checks every page).
constexpr uint64_t kPieceBytes = uint64_t{64} << 20;
constexpr uint64_t kInFlight = 2 * kPieceBytes;
}  // namespace

std::optional<core::ReadRoute> explicit_route(const MatrixBase* m, const void* first) {
    if (!m || !first || !m->shared_mapper()) return std::nullopt;
    core::ReadRoute r = core::choose_read_route(*m->shared_mapper());
    if (!r.explicit_route() || r.data != static_cast<const char*>(first)) return std::nullopt;
    return r;
}

std::optional<access::Layout> dense_file_rows(const MatrixBase& m) {
    if (m.get_structure() != Structure::DENSE || m.is_transposed() || m.is_subview() || !m.is_file_backed() ||
        !m.shared_mapper() || m.shared_mapper()->is_pending() || m.rows() == 0)
        return std::nullopt;
    const MemoryMapper& mp = *m.shared_mapper();
    return pitched_rows(mp.get_data(), m.rows(), mp.get_data_size() / m.rows(), true);
}

StoredRows::StoredRows(const access::Layout& layout, Pieces pieces, Passes passes, MadeRows made,
                       const core::ReadRoute* route)
    : layout_(layout), pieces_(std::move(pieces)), passes_(passes), made_(made) {
    if (route) route_ = *route;
    const auto& s = pieces_.starts;
    if (s.empty()) throw std::logic_error("StoredRows: a walk has at least one start (one start: no pieces)");
    if (!std::is_sorted(s.begin(), s.end()) || s.back() > layout_.stored_rows())
        throw std::logic_error("StoredRows: piece starts must rise and end within the stored rows");
    if (made_.make && (pieces_.backward || layout_.file || route_))
        throw std::logic_error("StoredRows: made rows are walked forward and are no file");
    // The explicit route holds two buffers of the widest piece (a cursor's): a walk whose widest
    // piece is more than an eighth of its bytes is read in the mapping, so the buffers never hold a
    // quarter of the storage in anonymous memory (sum(A) of a 72 MB file past the memory read it as
    // one 64 MB piece and one of 8: +68 MB; tests/scale/test_no_quadratic_ram.py).
    if (route_ && s.size() > 1 && widest() * 8 > end_of(s.front(), s.back()) - begin_of(s.front())) route_.reset();
    // Its two buffers are claimed from the plan for the walk's length; a walk the room cannot give
    // them is read in the mapping (sum of the 18.4 GB file under a 100 MB limit held 138 MB of
    // buffers no claim counted), unless explicit reads are forced (ExplicitReads::Always: the
    // route's tests and probes).
    // The walk's own pages in memory (its kept part, from the walk before: clean, given up first)
    // make up a short claim when no memory limit is set: they are what the room lacks (a walk
    // made again on 15 GB, its 1.8 GB kept part in memory, found 10 MB for 137 MB of buffers and
    // read in the mapping: 10 s against 4.6).
    if (explicit_walk()) {
        claim_ = std::make_shared<core::budget::Claim>(0, 2 * widest(), "explicit reads");
        auto own = [&] {
            const uint64_t b0 = begin_of(s.front());
            return core::budget::limit() || !layout_.base
                       ? 0 : core::resident_bytes(layout_.base + (b0 - layout_.origin), end_of(s.front(), s.back()) - b0);
        };
        if (claim_->bytes() < 2 * widest() && claim_->bytes() + own() < 2 * widest() &&
            core::explicit_reads_mode() != core::ExplicitReads::Always) {
            claim_.reset(), route_.reset();
            debug_trace::log_only("io.mapped: no room for the read buffers");  // (after the route's io.explicit)
        }
    }
    choose_kept();
    if (made_.inputs) {
        std::vector<uint64_t> at{begin_of(s.front())};
        for (size_t p = 0; p + 1 < s.size(); ++p) at.push_back(end_of(s[p], s[p + 1]));
        for (MadeInput& in : made_.inputs(made_.ctx, at))
            inputs_.emplace_back(in.bytes, Pieces{std::move(in.starts)}, Passes::again, MadeRows{}, &in.route);
    }
}

uint64_t StoredRows::widest() const {
    uint64_t most = 0;
    for (size_t p = 0; p + 1 < pieces_.starts.size(); ++p)
        most = std::max(most, end_of(pieces_.starts[p], pieces_.starts[p + 1]) - begin_of(pieces_.starts[p]));
    return most;
}

// A walk made again keeps pieces in memory for the next walk, on either route (the explicit one
// reads them through the mapping, whose pages the budget counts as the process's, and lets go
// what its reads bring in: Cursor); the rest are read again each walk. Kept: the pieces in
// bit-reversed order of their index while their bytes fit the plan's keep (core::Plan::keep), so
// they are spread evenly over the walk and the reads of the others overlap the work on them, and
// a smaller keep is a part of a larger one (the same pieces stay from walk to walk). The kept
// part had been the first rows: computed on with the disk idle (S @ X, X 16 wide, of the 8.5 GB
// packed n = 46,000 on 15 GB with 10 GiB held elsewhere: 1.4 s of a 4.4 s pass), and every piece
// at its edge faulted in from the disk whenever the keep moved (100-150 ms each, against 20).
// Read whole with every pass, eigvalsh(S, k=4) of that file read 1,027 GB in 616 s.
void StoredRows::choose_kept() {
    const auto& s = pieces_.starts;
    const size_t np = s.size() - 1;
    if (!layout_.file || np <= 1) {  // (one piece: nothing to let go before its use)
        keep_all_ = true;
        return;
    }
    if (passes_ == Passes::once) return;  // (nothing is read again: all let go)
    const uint64_t b0 = begin_of(s.front()), total = end_of(s.front(), s.back()) - b0;
    uint64_t room = core::Plan::keep(layout_.base + (b0 - layout_.origin), total, kInFlight);
    if (room >= total) {  // the walk's rows stay in memory whole
        keep_all_ = true;
        return;
    }
    kept_.assign(np, 0);
    unsigned bits = 0;
    while ((size_t{1} << bits) < np) ++bits;
    for (size_t q = 0; q < (size_t{1} << bits); ++q) {
        size_t p = 0;
        for (unsigned b = 0; b < bits; ++b) p |= (q >> b & 1) << (bits - 1 - b);
        if (p >= np) continue;
        const uint64_t bytes = end_of(s[p], s[p + 1]) - begin_of(s[p]);
        if (bytes > room) break;
        room -= bytes;
        kept_[p] = 1;
    }
}

Pieces pieces_by_bytes(const access::Layout& L, uint64_t r0, uint64_t r1, uint64_t min_rows, uint64_t bytes, uint64_t run) {
    Pieces out{{r0}, run, false};
    const uint64_t least = std::max<uint64_t>(min_rows, 1);
    for (uint64_t a = r0, b; a < r1; a = b) {
        if (!L.packed()) {  // rows a stride apart: by arithmetic (a payload's byte rows are billions)
            const uint64_t first = run ? run : L.stride;
            b = a + std::max(least, bytes >= first && L.stride ? (bytes - first) / L.stride + 1 : 1);
        } else {  // row b joins while the piece's bytes, b's included, fit
            for (b = a + 1; b < r1 && (b - a < least || L.offset(b + 1) - L.offset(a) <= bytes);) ++b;
        }
        out.starts.push_back(b = std::min(b, r1));
    }
    return out;
}

bool read_by_pieces(bool file, const void* p, uint64_t bytes) {
    return file && core::Plan::keep(p, bytes, kInFlight) < bytes;
}

bool read_by_pieces(const MatrixBase& m, const void* p, uint64_t bytes) {
    return read_by_pieces(m.is_file_backed(), p, bytes);
}

std::optional<Walk> walk_of(const MatrixBase& m, const void* first, uint64_t at, uint64_t bytes) {
    if (!first || !m.shared_mapper()) return std::nullopt;
    const core::ReadRoute r = core::choose_read_route(*m.shared_mapper());
    if (r.data != static_cast<const char*>(first)) return std::nullopt;
    if (r.explicit_route() || read_by_pieces(m, static_cast<const char*>(first) + at, bytes)) return Walk{r};
    return std::nullopt;
}

void StoredRows::reached(size_t p, uint64_t b0, uint64_t b1) const {
    const size_t np = pieces_.starts.size() - 1;
    if (!layout_.file || p >= np) return;
    if (b1 > b0) {  // (a part of each row: the next piece's part is not known yet, so this piece's is asked for)
        if (layout_.packed()) throw std::logic_error("StoredRows: a part of each row needs rows a stride apart");
        return ask(p, b0, b1);
    }
    if (p == (pieces_.backward ? np - 1 : 0)) ask_first(p);
    if (pieces_.backward ? p > 0 : p + 1 < np) ask(pieces_.backward ? p - 1 : p + 1, 0, 0);
}

void StoredRows::ask(size_t p, uint64_t b0, uint64_t b1) const {
    const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1];
    const char* at = layout_.base + (layout_.offset(r0) - layout_.origin) + b0;
    const uint64_t run = b1 > b0 ? b1 - b0 : pieces_.run;
    if (run && r1 > r0)
        core::read_soon_runs(at, static_cast<int64_t>(layout_.offset(r0 + 1) - layout_.offset(r0)), run, r1 - r0);
    else
        core::read_soon(at, layout_.offset(r1) - layout_.offset(r0));
}

void StoredRows::ask_first(size_t p) const {
    const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1];
    const uint64_t a = begin_of(r0), z = end_of(r0, r1);
    if (core::resident_bytes(layout_.base + (a - layout_.origin), z - a) + kPieceBytes < z - a) ask(p, 0, 0);
}

void StoredRows::let_go(size_t p) const {
    if (!layout_.file || kept(p)) return;
    const uint64_t b0 = begin_of(pieces_.starts[p]), b1 = end_of(pieces_.starts[p], pieces_.starts[p + 1]);
    if (b1 > b0) core::read_done(layout_.base + (b0 - layout_.origin), b1 - b0);
}

}  // namespace pycauset::io
