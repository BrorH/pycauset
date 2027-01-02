// The write sink's bound (core/RangeWriter.hpp; week-plan/shared-writer.md, rule 1): a producer that
// puts its pieces in any order (column blocks down every row, a shuffle) gets every byte right,
// the sink holds at most its bound in stripes, and nothing fails.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/StorageUtils.hpp"

using namespace pycauset::core;

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;

// A new storage file the test reads back through a handle of its own: not a temporary's name (a
// ".pycauset-tmp" file loses its name at open on Windows, and a second open then read nothing:
// every test here failed at its read there and checked nothing). Empty: opened as the section a save
// writes, which extends it and which the sink writes as a new file (new bytes take a key: key::NewBytes).
std::string test_file(const char* prefix) {
    std::filesystem::path p = pycauset::make_unique_storage_file(prefix);
    p.replace_extension(".bin");
    std::ofstream(p, std::ios::binary).close();
    return p.string();
}

// Byte `pos` of the result.
char value(uint64_t pos) { return static_cast<char>((pos * 2654435761u) >> 13); }

struct Piece {
    uint64_t pos, len;
};

// Writes `size` bytes in `pieces` (each once) from `workers` threads through a fresh file's sink
// under a bound of `bound` bytes; checks the file (bytes no piece covers are zeros), the sink's
// held peak and that every whole 4 KiB unit of the data went through the write handle, once (a
// spilled stripe and one no piece reached too: no hole for a write through the mapping on a sparse
// file, RangeWriter.hpp).
// read_back: each worker, after each piece, reads back a piece put before (RangeWriter::read: from
// its stripe while held, from the mapping once written through the cache or spilled) and checks it.
void write_and_check(uint64_t size, const std::vector<Piece>& pieces, uint64_t bound, int workers = 4,
                     bool spills = true, bool read_back = false) {
    set_explicit_reads(ExplicitReads::Always, kMiB);
    set_explicit_writes(ExplicitWrites::Always);
    set_explicit_write_bound(bound);
    const std::string file = test_file("range_writer");
    {
        MemoryMapper m(file, size, 0, MemoryMapper::Open::Section);
        const uint64_t spilled = explicit_write_spilled_stripes();
        const uint64_t written = explicit_write_bytes();
        explicit_write_held_peak();
        RangeWriter w(m, true, /*scattered=*/false, read_back);
        ASSERT_TRUE(w.explicit_route()) << w.route().reason;
        std::atomic<size_t> next{0};
        std::vector<std::atomic<uint8_t>> done(pieces.size());
        std::atomic<uint64_t> read_wrong{0}, reads{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < workers; ++t)
            threads.emplace_back([&, t] {
                std::mt19937_64 rng(t);
                std::vector<char> back;
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Piece& q = pieces[i];
                    char* p = w.get(q.pos, q.len);
                    for (uint64_t b = 0; b < q.len; ++b) p[b] = value(q.pos + b);
                    w.put(p, q.pos, q.len);
                    done[i].store(1, std::memory_order_release);
                    if (!read_back) continue;
                    const size_t j = rng() % (i + 1);  // (one put before, by any worker, or this one)
                    if (!done[j].load(std::memory_order_acquire)) continue;
                    const Piece& r = pieces[j];
                    back.resize(r.len);
                    w.read(r.pos, r.len, back.data());
                    reads.fetch_add(1);
                    for (uint64_t b = 0; b < r.len; ++b) read_wrong.fetch_add(back[b] != value(r.pos + b));
                }
            });
        for (auto& t : threads) t.join();
        EXPECT_EQ(read_wrong.load(), 0u);
        if (read_back) EXPECT_GT(reads.load(), pieces.size() / 4);
        w.finish();
        // At most the bound, and one stripe per worker past it (RangeWriter.hpp: the overshoot).
        EXPECT_LE(explicit_write_held_peak(), bound + workers * RangeWriter::kStripe);
        if (spills) EXPECT_GT(explicit_write_spilled_stripes(), spilled);  // (the order needed the bound)
        const uint64_t a = m.get_offset(), units = (a + size) / 4096 * 4096 - (a + 4095) / 4096 * 4096;
        EXPECT_EQ(explicit_write_bytes() - written, units);
        // Read back through the mapper's own view, which sees the explicit writes on every system
        // (a second open of the file, as an ifstream did, reads nothing on Windows while the
        // mapper holds it: every test failed there at that read, the checks below never reached).
        const char* got = static_cast<const char*>(m.get_data(PYCAUSET_READ));
        ASSERT_NE(got, nullptr);
        std::vector<char> want(size, 0);
        for (const Piece& q : pieces)
            for (uint64_t b = 0; b < q.len; ++b) want[q.pos + b] = value(q.pos + b);
        uint64_t wrong = 0;
        for (uint64_t pos = 0; pos < size; ++pos) wrong += got[pos] != want[pos];
        EXPECT_EQ(wrong, 0u);
    }
    set_explicit_write_bound(0);
    set_explicit_writes(ExplicitWrites::Auto);
    std::filesystem::remove(file);
}

}  // namespace

// A result of 96 rows of 1 MiB (and a tail), written in column blocks of 64 KiB down every row:
// each block touches every stripe, so in file order of blocks the whole result would be open.
TEST(RangeWriterBound, ColumnBlocksSucceedWithinTheBound) {
    const uint64_t rows = 96, row = kMiB, size = rows * row + 1234;
    std::vector<Piece> pieces;
    for (uint64_t c = 0; c < row; c += 64 * 1024)
        for (uint64_t r = 0; r < rows; ++r) pieces.push_back({r * row + c, 64 * 1024});
    pieces.push_back({rows * row, 1234});
    write_and_check(size, pieces, 4 * RangeWriter::kStripe);
}

// Pieces of 37 KiB (some across two stripes) in a shuffled order.
TEST(RangeWriterBound, ShuffledPiecesSucceedWithinTheBound) {
    const uint64_t size = 100 * kMiB + 4097, len = 37 * 1024;
    std::vector<Piece> pieces;
    for (uint64_t pos = 0; pos < size; pos += len) pieces.push_back({pos, std::min(len, size - pos)});
    std::mt19937_64 rng(20261222);
    std::shuffle(pieces.begin(), pieces.end(), rng);
    write_and_check(size, pieces, 4 * RangeWriter::kStripe);
}

// Whole rows of 1 MiB shuffled, from 8 workers (the review's probe, 2026-12-22: with the room made
// by one worker while the others skipped it and opened stripes, 1 GiB under a 64 MiB bound held
// 664-912 MiB).
TEST(RangeWriterBound, ShuffledRowsFromManyWorkersKeepTheBound) {
    const uint64_t rows = 256, row = kMiB, size = rows * row;
    std::vector<Piece> pieces;
    for (uint64_t r = 0; r < rows; ++r) pieces.push_back({r * row, row});
    std::mt19937_64 rng(1);
    std::shuffle(pieces.begin(), pieces.end(), rng);
    write_and_check(size, pieces, 4 * RangeWriter::kStripe, 8);
}

// Review stress: a 1-stripe bound, 4 KiB pieces shuffled, 16 threads, many rounds:
// spills race pins of other pieces of the same stripe.
TEST(RangeWriterBound, ReviewStressSpillsRacePins) {
    const uint64_t size = 64 * kMiB + 12345, len = 4096 + 17;
    for (int round = 0; round < 40; ++round) {
        std::vector<Piece> pieces;
        for (uint64_t pos = 0; pos < size; pos += len) pieces.push_back({pos, std::min(len, size - pos)});
        std::mt19937_64 rng(round);
        std::shuffle(pieces.begin(), pieces.end(), rng);
        write_and_check(size, pieces, RangeWriter::kStripe);
    }
}

// A builder that reads its own rows back (a closure: rows from the last up, each ORing rows above
// it): rows of 100 KiB put from the last, in any order between the workers, each worker reading
// back rows put before, under a 2-stripe bound (spills) and a wide one (written stripes).
TEST(RangeWriterBound, ReadBackSeesEveryPutPiece) {
    const uint64_t rows = 700, row = 100 * 1024 + 8, size = rows * row;
    std::vector<Piece> pieces;
    for (uint64_t r = rows; r-- > 0;) pieces.push_back({r * row, row});
    write_and_check(size, pieces, 2 * RangeWriter::kStripe, 8, false, true);
    write_and_check(size, pieces, 64 * RangeWriter::kStripe, 8, false, true);
    std::mt19937_64 rng(3);
    std::shuffle(pieces.begin(), pieces.end(), rng);
    write_and_check(size, pieces, 2 * RangeWriter::kStripe, 8, true, true);
}

// Pieces that leave two whole stripes and some of a third untouched (a producer that skips zeros):
// finish() writes them all, so the file has no hole (RangeWriter.hpp), and they read as zeros.
TEST(RangeWriterBound, StripesNoPieceReachedAreWritten) {
    const uint64_t size = 40 * kMiB + 777, len = 64 * 1024;
    std::vector<Piece> pieces;
    for (uint64_t pos = 0; pos < size; pos += len) {
        const uint64_t s = pos / RangeWriter::kStripe;
        if (s == 1 || s == 3 || (s == 2 && pos % (2 * len) == 0)) continue;
        pieces.push_back({pos, std::min(len, size - pos)});
    }
    write_and_check(size, pieces, 64 * RangeWriter::kStripe, 4, false);
}

// A stripe spilled while pages of it are in the mapping already (read as zeros before the call;
// a stripe the writers write direct has none: nothing reads a fresh result before it is written):
// its bytes go through the file cache, so those pages take them and the later pieces (into the
// mapping) keep them. Written direct, a resident page stays zeros and is read so, or written back
// over the bytes (the review of PR 626). One worker, a bound of one stripe: opening stripe 1 spills
// stripe 0 with half of its bytes put.
TEST(RangeWriterBound, ASpilledStripeKeepsItsBytesOverResidentPages) {
    set_explicit_reads(ExplicitReads::Always, kMiB);
    set_explicit_writes(ExplicitWrites::Always);
    const uint64_t S = RangeWriter::kStripe, size = 3 * S;
    const std::string file = test_file("range_writer_resident");
    uint64_t offset = 0;
    {
        MemoryMapper m(file, size, 0, MemoryMapper::Open::Section);
        offset = m.get_offset();
        const uint64_t s1 = S - offset % S;  // data position of stripe 1
        const volatile char* d = static_cast<const char*>(m.get_data(PYCAUSET_READ));
        char seen = 0;
        for (uint64_t pos = 0; pos < s1; pos += 4096) seen = static_cast<char>(seen | d[pos]);  // stripe 0 resident, zeros
        ASSERT_EQ(seen, 0);
        set_explicit_write_bound(S);
        const uint64_t spilled = explicit_write_spilled_stripes();
        RangeWriter w(m, true);
        ASSERT_TRUE(w.explicit_route()) << w.route().reason;
        const auto put = [&](uint64_t lo, uint64_t hi) {
            for (uint64_t at = lo; at < hi; at += 64 * 1024) {
                const uint64_t len = std::min<uint64_t>(64 * 1024, hi - at);
                char* p = w.get(at, len);
                for (uint64_t b = 0; b < len; ++b) p[b] = value(at + b);
                w.put(p, at, len);
            }
        };
        put(0, s1 / 2);
        put(s1, s1 + S / 2);  // opens stripe 1: stripe 0 is spilled
        put(s1 / 2, s1);      // into the mapping, over resident pages
        put(s1 + S / 2, size);
        w.finish();
        EXPECT_GT(explicit_write_spilled_stripes(), spilled);
        uint64_t wrong = 0;
        for (uint64_t pos = 0; pos < size; ++pos) wrong += d[pos] != value(pos);  // the mapping's view
        EXPECT_EQ(wrong, 0u);
    }
    {
        std::ifstream in(file, std::ios::binary);  // and the file's
        in.seekg(static_cast<std::streamoff>(offset));
        std::vector<char> got(size);
        in.read(got.data(), static_cast<std::streamsize>(size));
        uint64_t wrong = 0;
        for (uint64_t pos = 0; pos < size; ++pos) wrong += got[pos] != value(pos);
        EXPECT_EQ(wrong, 0u);
    }
    set_explicit_write_bound(0);
    set_explicit_writes(ExplicitWrites::Auto);
    std::filesystem::remove(file);
}

// Over a file that holds values (the second sink of a storage): pieces of 37 KiB in a shuffled order, every 50th left
// out. With and without the bound's spills the put bytes are the new ones and the rest keep theirs.
TEST(RangeWriterOver, PiecesReplaceTheirBytesOnly) {
    set_explicit_reads(ExplicitReads::Always, kMiB);
    set_explicit_writes(ExplicitWrites::Always);
    const uint64_t size = 60 * kMiB + 4097, len = 37 * 1024;
    const auto old = [](uint64_t pos) { return static_cast<char>(~value(pos)); };
    for (const uint64_t bound : {uint64_t{2} * RangeWriter::kStripe, uint64_t{1} << 30}) {
        const std::string file = test_file("range_writer_over");
        {
            MemoryMapper m(file, size, 0, MemoryMapper::Open::Section);
            const auto fill = [&](const auto& of, const std::vector<Piece>& pieces) {
                RangeWriter w(m, true);
                ASSERT_TRUE(w.explicit_route()) << w.route().reason;
                std::atomic<size_t> next{0};
                std::vector<std::thread> threads;
                for (int t = 0; t < 4; ++t)
                    threads.emplace_back([&] {
                        for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                            char* p = w.get(pieces[i].pos, pieces[i].len);
                            for (uint64_t b = 0; b < pieces[i].len; ++b) p[b] = of(pieces[i].pos + b);
                            w.put(p, pieces[i].pos, pieces[i].len);
                        }
                    });
                for (auto& t : threads) t.join();
                w.finish();
            };
            std::vector<Piece> all, some;
            for (uint64_t pos = 0; pos < size; pos += len) all.push_back({pos, std::min(len, size - pos)});
            fill(old, all);
            for (size_t i = 0; i < all.size(); ++i)
                if (i % 50 != 7) some.push_back(all[i]);
            std::mt19937_64 rng(20270102);
            std::shuffle(some.begin(), some.end(), rng);
            set_explicit_write_bound(bound);
            fill(value, some);
            set_explicit_write_bound(0);
            const char* got = static_cast<const char*>(m.get_data(PYCAUSET_READ));
            uint64_t wrong = 0;
            for (uint64_t pos = 0; pos < size; ++pos) wrong += got[pos] != (pos / len % 50 != 7 ? value(pos) : old(pos));
            EXPECT_EQ(wrong, 0u);
        }
        std::filesystem::remove(file);
    }
    set_explicit_writes(ExplicitWrites::Auto);
}
