// The stored-rows source (core/StoredRows.hpp): the routine's pieces, in its order, at their
// stored rows' addresses, for dense and packed layouts, windows (a run), backward walks and empty
// ones, in RAM and flagged as a file, whatever it says of its passes.
#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../src/compute/ooc/Panels.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/StoredRows.hpp"

using namespace pycauset;

namespace {

using Seen = std::vector<std::tuple<size_t, uint64_t, uint64_t, const char*>>;

void expect_walk(const access::Layout& L, const std::vector<uint64_t>& starts, uint64_t run, bool backward) {
    Seen want;
    const size_t np = starts.size() - 1;
    for (size_t k = 0; k < np; ++k) {
        const size_t p = backward ? np - 1 - k : k;
        want.emplace_back(p, starts[p], starts[p + 1], L.base + L.offset(starts[p]));
    }
    for (const io::Passes passes : {io::Passes::once, io::Passes::again}) {
        Seen got;
        io::StoredRows(L, io::Pieces{starts, run, backward}, passes).for_each([&](const io::RowPiece& q) {
            got.emplace_back(q.index, q.r0, q.r1, q.data);
        });
        EXPECT_EQ(got, want);
    }
}

access::Layout dense(const std::vector<char>& buf, uint64_t rows, uint64_t cols, uint64_t elem, uint64_t stride, bool file) {
    access::Layout L;
    L.base = buf.data(), L.elem = elem, L.rows = rows, L.cols = cols, L.stride = stride;
    L.bytes = rows * stride, L.file = file;
    return L;
}

}  // namespace

TEST(StoredRows, DenseWalks) {
    const uint64_t rows = 1000, cols = 37, elem = 8, stride = cols * elem;
    const std::vector<char> buf(rows * stride);
    for (const bool file : {false, true}) {
        const access::Layout L = dense(buf, rows, cols, elem, stride, file);
        for (const bool backward : {false, true}) {
            expect_walk(L, {0, 100, 250, 999, 1000}, 0, backward);  // several pieces
            expect_walk(L, {0, 1000}, 0, backward);                 // one piece
            expect_walk(L, {300, 700}, 0, backward);                // rows from a start on
            expect_walk(L, {0, 10, 20}, 5 * elem, backward);        // a window's runs
        }
    }
}

TEST(StoredRows, PackedWalks) {
    // A packed upper triangle of order n: stored row r holds columns [r, n).
    const uint64_t n = 300, elem = 4;
    std::vector<uint64_t> offsets(n);
    uint64_t at = 0;
    for (uint64_t r = 0; r < n; ++r) offsets[r] = at, at += (n - r) * elem;
    const std::vector<char> buf(at);
    for (const bool file : {false, true}) {
        access::Layout L;
        L.base = buf.data(), L.elem = elem, L.rows = L.cols = n, L.offsets = offsets.data(), L.bytes = at;
        L.zeros = true, L.file = file;
        const std::vector<uint64_t> starts = ooc::panel_starts(n, 4, [&](uint64_t r) { return L.offset(r); });
        for (const bool backward : {false, true}) {
            expect_walk(L, starts, 0, backward);
            expect_walk(L, {0, 4, 64, 200, 300}, 0, backward);
        }
    }
}

TEST(StoredRows, AnEmptyWalkCallsNothing) {
    const std::vector<char> buf(64);
    const access::Layout L = dense(buf, 8, 1, 8, 8, true);
    for (const std::vector<uint64_t>& starts : {std::vector<uint64_t>{0}, std::vector<uint64_t>{8}}) {
        int calls = 0;
        io::StoredRows(L, io::Pieces{starts}, io::Passes::again).for_each([&](const io::RowPiece&) { ++calls; });
        EXPECT_EQ(calls, 0);
    }
    // (No start at all, or starts that fall or pass the stored rows, are the caller's bug.)
    EXPECT_THROW(io::StoredRows(L, io::Pieces{}, io::Passes::once), std::logic_error);
    EXPECT_THROW(io::StoredRows(L, io::Pieces{{0, 5, 3}}, io::Passes::once), std::logic_error);
    EXPECT_THROW(io::StoredRows(L, io::Pieces{{0, 9}}, io::Passes::once), std::logic_error);
}

TEST(StoredRows, AWindowEndsAtItsLastRowsRun) {
    // Every other row of 10, 16 bytes used of each 64: the walk's end is the last row's run, not
    // a stride past it (past the storage: x @ A[::-2] read its own resident pages as 0).
    const std::vector<char> buf(640);
    const access::Layout L = dense(buf, 10, 8, 8, 64, true);
    const io::StoredRows s(L, io::Pieces{{0, 4, 10}, 16, false}, io::Passes::again);
    EXPECT_EQ(s.end_of(4, 10), 9 * 64 + 16);
    EXPECT_EQ(s.end_of(0, 4), 3 * 64 + 16);
    EXPECT_EQ(s.begin_of(4), 4 * 64);
    EXPECT_EQ(s.end_of(4, 4), s.begin_of(4));  // an empty piece ends where it begins
}

TEST(StoredRows, PitchedRowsAreADenseLayout) {
    // A BLAS operand's rows (no class's storage): rows `pitch` bytes apart, the end at rows * pitch.
    const std::vector<char> buf(7 * 24);
    const access::Layout L = io::pitched_rows(buf.data(), 7, 24, false);
    EXPECT_EQ(L.stored_rows(), 7u);
    EXPECT_EQ(L.offset(3), 72u);
    EXPECT_EQ(L.offset(7), 7u * 24);
    expect_walk(L, {0, 2, 7}, 0, false);
    expect_walk(L, {0, 2, 7}, 8, true);
}

TEST(StoredRows, ReadByPiecesOnlyForAFileThatDoesNotStay) {
    const std::vector<char> buf(4096);
    EXPECT_FALSE(io::read_by_pieces(false, buf.data(), buf.size()));  // RAM: one piece
    core::MemoryGovernor& g = core::MemoryGovernor::instance();
    g.set_available_override(1);  // a full machine: nothing stays
    const bool full = io::read_by_pieces(true, buf.data(), uint64_t{1} << 30);
    g.set_available_override(0);
    EXPECT_TRUE(full);
}
