// The write sink's bound (core/RangeWriter.hpp; week-plan/shared-writer.md, rule 1): a producer that
// puts its pieces in any order (column blocks down every row, a shuffle) gets every byte right,
// the sink holds at most its bound in stripes, and nothing fails.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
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

// Byte `pos` of the result.
char value(uint64_t pos) { return static_cast<char>((pos * 2654435761u) >> 13); }

struct Piece {
    uint64_t pos, len;
};

// Writes `size` bytes in `pieces` (each once) from `workers` threads through a fresh file's sink
// under a bound of `bound` bytes; checks the file and the sink's held peak.
void write_and_check(uint64_t size, const std::vector<Piece>& pieces, uint64_t bound, int workers = 4) {
    set_explicit_reads(ExplicitReads::Always, kMiB);
    set_explicit_writes(ExplicitWrites::Always);
    set_explicit_write_bound(bound);
    const std::string file = pycauset::make_unique_storage_file("range_writer");
    {
        MemoryMapper m(file, size, 0, true);
        const uint64_t spilled = explicit_write_spilled_stripes();
        explicit_write_held_peak();
        RangeWriter w(m, true);
        ASSERT_TRUE(w.explicit_route()) << w.route().reason;
        std::atomic<size_t> next{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < workers; ++t)
            threads.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Piece& q = pieces[i];
                    char* p = w.get(q.pos, q.len);
                    for (uint64_t b = 0; b < q.len; ++b) p[b] = value(q.pos + b);
                    w.put(p, q.pos, q.len);
                }
            });
        for (auto& t : threads) t.join();
        w.finish();
        // At most the bound, and one stripe per worker past it (RangeWriter.hpp: the overshoot).
        EXPECT_LE(explicit_write_held_peak(), bound + workers * RangeWriter::kStripe);
        EXPECT_GT(explicit_write_spilled_stripes(), spilled);  // (the order needed the bound)
        // Read back through the mapper's own view, which sees the explicit writes on every system
        // (a second open of the file, as an ifstream did, reads nothing on Windows while the
        // mapper holds it: every test failed there at that read, the checks below never reached).
        const char* got = static_cast<const char*>(m.get_data());
        ASSERT_NE(got, nullptr);
        uint64_t wrong = 0;
        for (uint64_t pos = 0; pos < size; ++pos) wrong += got[pos] != value(pos);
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
