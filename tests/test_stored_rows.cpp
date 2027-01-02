// The stored-rows source (core/StoredRows.hpp): the routine's pieces, in its order, at their
// stored rows' addresses, for dense and packed layouts, windows (a run), backward walks and empty
// ones, in RAM and flagged as a file, whatever its style.
#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <tuple>
#include <vector>

#include "../src/compute/ooc/Panels.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/vector/DenseVector.hpp"

using namespace pycauset;

namespace {

using Seen = std::vector<std::tuple<size_t, uint64_t, uint64_t, const char*>>;

// The path of bytes of no storage (the mapped half of the table).
io::Path path(const access::Layout& L, io::Style style) { return io::path_of(static_cast<const MemoryMapper*>(nullptr), L, style); }

void expect_walk(const access::Layout& L, const std::vector<uint64_t>& starts, uint64_t run, bool backward) {
    Seen want;
    const size_t np = starts.size() - 1;
    for (size_t k = 0; k < np; ++k) {
        const size_t p = backward ? np - 1 - k : k;
        want.emplace_back(p, starts[p], starts[p + 1], L.base + L.offset(starts[p]));
    }
    for (const io::Style style : {io::Style::Once, io::Style::Stream, io::Style::Sweeps, io::Style::Rewritten, io::Style::Mapped}) {
        Seen got;
        io::StoredRows(L, io::Pieces{starts, run, backward}, path(L, style)).for_each([&](const io::RowPiece& q) {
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
        io::StoredRows(L, io::Pieces{starts}, path(L, io::Style::Sweeps)).for_each([&](const io::RowPiece&) { ++calls; });
        EXPECT_EQ(calls, 0);
    }
    // (No start at all, or starts that fall or pass the stored rows, are the caller's bug.)
    EXPECT_THROW(io::StoredRows(L, io::Pieces{}), std::logic_error);
    EXPECT_THROW(io::StoredRows(L, io::Pieces{{0, 5, 3}}), std::logic_error);
    EXPECT_THROW(io::StoredRows(L, io::Pieces{{0, 9}}), std::logic_error);
}

TEST(StoredRows, AWindowEndsAtItsLastRowsRun) {
    // Every other row of 10, 16 bytes used of each 64: the walk's end is the last row's run, not
    // a stride past it (past the storage: x @ A[::-2] read its own resident pages as 0).
    const std::vector<char> buf(640);
    const access::Layout L = dense(buf, 10, 8, 8, 64, true);
    const io::StoredRows s(L, io::Pieces{{0, 4, 10}, 16, false}, path(L, io::Style::Sweeps));
    EXPECT_EQ(s.end_of(4, 10), 9 * 64 + 16);
    EXPECT_EQ(s.end_of(0, 4), 3 * 64 + 16);
    EXPECT_EQ(s.begin_of(4), 4 * 64);
    EXPECT_EQ(s.end_of(4, 4), s.begin_of(4));  // an empty piece ends where it begins
}

TEST(StoredRows, ARoutineThatOwnsItsLoopSaysWhereItIs) {
    // reached(p): asks only (no piece is handed over): any piece, any order, a part of each row,
    // past the last piece, in RAM and as a file; a part of rows of a packed layout is the caller's bug.
    const std::vector<char> buf(1000 * 64);
    for (const bool file : {false, true}) {
        const access::Layout L = dense(buf, 1000, 8, 8, 64, file);
        for (const bool backward : {false, true}) {
            const io::StoredRows s(L, io::Pieces{{0, 100, 600, 1000}, 0, backward}, path(L, io::Style::Reached));
            for (size_t p : {0, 1, 2, 3, 2, 0}) {
                EXPECT_NO_THROW(s.reached(p));
                EXPECT_NO_THROW(s.reached(p, 16, 40));
            }
        }
    }
    std::vector<uint64_t> offsets{0, 32, 56, 72};
    access::Layout P;
    P.base = buf.data(), P.elem = 8, P.rows = P.cols = 4, P.offsets = offsets.data(), P.bytes = 80, P.file = true;
    const io::StoredRows packed(P, io::Pieces{{0, 2, 4}}, path(P, io::Style::Reached));
    EXPECT_NO_THROW(packed.reached(0));
    EXPECT_THROW(packed.reached(0, 0, 8), std::logic_error);
}

TEST(StoredRows, MadeRowsAreMadeAPieceAtATime) {
    // A made walk: each piece's bytes made into one buffer (the widest piece's), the rows at the
    // piece's offsets in it; its inputs' boundaries are the made boundaries, mapped.
    std::vector<uint64_t> offsets{0, 32, 56, 72};  // a packed triangle of order 4, float64
    access::Layout P;
    P.elem = 8, P.rows = P.cols = 4, P.offsets = offsets.data(), P.bytes = 80, P.zeros = true;
    struct Ctx {
        std::vector<std::pair<uint64_t, uint64_t>> made;
        std::vector<uint64_t> at;
        std::vector<char> file = std::vector<char>(40);
    } ctx;
    const io::MadeRows made{[](const void* c, uint64_t from, uint64_t to, void* out, const std::vector<io::HeldBytes>& held) {
                                EXPECT_TRUE(held.empty());  // (a mapped input: asked for, not held)
                                const_cast<Ctx*>(static_cast<const Ctx*>(c))->made.emplace_back(from, to);
                                for (uint64_t b = from; b < to; ++b) static_cast<char*>(out)[b - from] = static_cast<char>(b);
                            },
                            [](const void* c, const std::vector<uint64_t>& at) {
                                Ctx* x = const_cast<Ctx*>(static_cast<const Ctx*>(c));
                                x->at = at;
                                std::vector<uint64_t> half;  // (an input of half the element size)
                                for (uint64_t b : at) half.push_back(b / 2);
                                return std::vector<io::MadeInput>{{io::pitched_rows(x->file.data(), 40, 1, true), half, path(io::pitched_rows(x->file.data(), 40, 1, true), io::Style::Sweeps)}};
                            },
                            &ctx};
    std::vector<std::pair<uint64_t, uint64_t>> pieces;
    io::StoredRows(P, io::Pieces{{0, 1, 3, 4}}, made).for_each([&](const io::RowPiece& q) {
        pieces.emplace_back(q.r0, q.r1);
        for (uint64_t b = P.offset(q.r0); b < P.offset(q.r1); ++b) EXPECT_EQ(q.data[b - P.offset(q.r0)], static_cast<char>(b));
    });
    EXPECT_EQ(pieces, (std::vector<std::pair<uint64_t, uint64_t>>{{0, 1}, {1, 3}, {3, 4}}));
    EXPECT_EQ(ctx.made, (std::vector<std::pair<uint64_t, uint64_t>>{{0, 32}, {32, 72}, {72, 80}}));
    EXPECT_EQ(ctx.at, (std::vector<uint64_t>{0, 32, 72, 80}));
    EXPECT_THROW(io::StoredRows(P, io::Pieces{{0, 4}, 0, true}, made), std::logic_error);
    P.file = true;
    EXPECT_THROW(io::StoredRows(P, io::Pieces{{0, 4}}, made), std::logic_error);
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

TEST(StoredRows, AFilesRowsNeedAPath) {
    const std::vector<char> buf(640);
    const auto nothing = [](const io::RowPiece&) {};
    EXPECT_NO_THROW(io::StoredRows(dense(buf, 10, 8, 8, 64, false), io::Pieces{{0, 4, 10}}).for_each(nothing));
    EXPECT_THROW(io::StoredRows(dense(buf, 10, 8, 8, 64, true), io::Pieces{{0, 4, 10}}).for_each(nothing), std::logic_error);
}

namespace {

// The pull form's walk of `s` over `route`: its pieces' bytes end to end.
std::string pull(const io::StoredRows& s, const io::Path& path, uint64_t file_offset) {
    std::string got;
    io::StoredRows::Cursor c(s, path);
    for (size_t p = 0; p < s.pieces(); ++p) {
        const io::RowPiece q = c.get(p);
        if (p + 1 < s.pieces()) c.prefetch(p + 1);
        const uint64_t b0 = s.begin_of(q.r0), b1 = s.end_of(q.r0, q.r1);
        got.append(q.data, b1 - b0);
        if (!path.reads()) continue;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(q.data) % 4096, (file_offset + b0) % 4096);  // rule 5
        if (p + 1 == s.pieces()) {  // 64 readable bytes after a file's last piece (touched: a fault would show)
            volatile char sink = 0;
            for (int k = 0; k < 64; ++k) sink = static_cast<char>(sink ^ q.data[b1 - b0 + k]);
        }
    }
    return got;
}

// Bytes made by their position (a short read or a piece out of place shows).
std::string pattern(uint64_t n) {
    std::string s(n, '\0');
    for (uint64_t i = 0; i < n; ++i) s[i] = static_cast<char>((i * 2654435761u) >> 13);
    return s;
}

}  // namespace

TEST(StoredRows, PiecesByBytesAreWholeRowsThatFit) {
    // A dense bit layout (rows 64 bytes apart, 40 used: the run) and a packed one, against the
    // rule written out row by row: at least min_rows, then row b joins while the bytes fit.
    std::vector<uint64_t> offsets(50);
    for (uint64_t r = 0, at = 0; r < 50; ++r) offsets[r] = at, at += (50 - r) / 8 * 8 + 8;
    access::Layout D = io::pitched_rows(nullptr, 50, 64, false), P;
    P.rows = P.cols = 50, P.offsets = offsets.data(), P.bytes = offsets[49] + 8;
    for (const auto& [L, run] : {std::pair{D, uint64_t{40}}, std::pair{D, uint64_t{0}}, std::pair{P, uint64_t{0}}}) {
        auto end = [&](uint64_t a, uint64_t b) { return run ? L.offset(b - 1) + run : L.offset(b); };
        for (const uint64_t bytes : {1, 40, 64, 200, 1000, 100000})
            for (const uint64_t least : {0, 1, 3}) {
                std::vector<uint64_t> want{5};
                for (uint64_t a = 5, b; a < 47; a = b) {
                    for (b = a + 1; b < 47 && (b - a < least || end(a, b + 1) - L.offset(a) <= bytes);) ++b;
                    want.push_back(b);
                }
                const io::Pieces got = io::pieces_by_bytes(L, 5, 47, least, bytes, run);
                EXPECT_EQ(got.starts, want) << bytes << " " << least << " " << run;
                EXPECT_EQ(got.run, run);
            }
    }
    EXPECT_EQ(io::pieces_by_bytes(D, 7, 7, 1, 64).starts, std::vector<uint64_t>{7});  // no rows: no pieces
}

TEST(StoredRows, ACursorWalksBytesTheSameAtAnyPieceSize) {
    // Save's payload and load's checksum walk a storage as plain bytes: whatever the piece size,
    // the bytes end to end are the storage's (so the checksum, fed pieces of 32-byte blocks, is too).
    const std::string data = pattern((uint64_t{3} << 20) + 17);
    for (const uint64_t piece : {uint64_t{32}, uint64_t{4096}, (uint64_t{1} << 20) + 32, io::kStreamPieceBytes}) {
        const access::Layout L = io::pitched_rows(data.data(), data.size(), 1, false);
        const io::StoredRows s(L, io::pieces_by_bytes(L, 0, data.size(), 1, piece));
        EXPECT_EQ(pull(s, path(L, io::Style::Stream), 0), data) << piece;
    }
    const io::StoredRows none(io::pitched_rows(data.data(), 0, 1, false), io::Pieces{{0}});
    EXPECT_EQ(none.pieces(), 0u);
}

TEST(StoredRows, ACursorReadsExplicitlyTheSameBytes) {
#ifdef _WIN32
    GTEST_SKIP() << "the explicit route's Windows half is tested through Python (test_explicit_reads.py)";
#else
    // A file whose data starts 100 bytes in (off a sector), read by pread into the cursor's
    // buffers: the same bytes as the mapping's, each piece's address congruent to its file offset.
    const std::string data = pattern((uint64_t{2} << 20) + 4099), head = "PYCAUSET" + std::string(92, 'h');
    char path[] = "/tmp/stored_rows_XXXXXX";
    const int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(write(fd, head.data(), head.size()), static_cast<ssize_t>(head.size()));
    ASSERT_EQ(write(fd, data.data(), data.size()), static_cast<ssize_t>(data.size()));
    struct Always {  // (every file read explicitly, however small: a read handle is opened as the file is mapped)
        const core::ExplicitReads mode = core::explicit_reads_mode();
        const uint64_t least = core::explicit_read_min_bytes();
        Always() { core::set_explicit_reads(core::ExplicitReads::Always, 1); }
        ~Always() { core::set_explicit_reads(mode, least); }
    } always;
    const DenseVector<uint8_t> opened(data.size(), path, head.size(), 0, 1.0);
    const MemoryMapper& storage = *opened.require_mapper();
    const void* const mapped = storage.get_data(PYCAUSET_READ);
    const io::Path read = io::path_of(&storage, io::bytes_of(storage), io::Style::Stream);
    ASSERT_TRUE(read.reads());
    const uint64_t before = core::explicit_reads_issued();
    for (const uint64_t piece : {uint64_t{4096}, uint64_t{300000}, io::kScanPieceBytes}) {
        const access::Layout L = io::pitched_rows(mapped, data.size(), 1, true);
        const io::StoredRows s(L, io::pieces_by_bytes(L, 0, data.size(), 1, piece));
        EXPECT_EQ(pull(s, read, head.size()), data) << piece;
    }
    // Rows of a dense layout too: a window's runs, from row 3 on.
    const access::Layout R = io::pitched_rows(mapped, data.size() / 1000, 1000, true);
    const io::StoredRows w(R, io::pieces_by_bytes(R, 3, R.rows, 2, 50000, 600));
    io::StoredRows::Cursor c(w, read);
    for (size_t p = 0; p < w.pieces(); ++p) {
        const io::RowPiece q = c.get(p);
        for (uint64_t r = q.r0; r < q.r1; ++r)
            EXPECT_EQ(std::string(q.data + (r - q.r0) * 1000, 600), data.substr(r * 1000, 600)) << r;
    }
    EXPECT_GT(core::explicit_reads_issued(), before);
    close(fd);
    unlink(path);
#endif
}
