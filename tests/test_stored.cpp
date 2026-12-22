// io::Stored's untyped write / done (core/Stored.hpp): every piece shape (whole rows, part of one
// row, a dense band of whole rows, a rectangle of parts of rows) over every kind of stored rows
// (dense, a packed triangle, bits, a diagonal), in a shuffled order from four threads, in RAM and
// with explicit writes forced on, gives the same bytes as a plain copy.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/RangeReader.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

using namespace pycauset;

namespace {

char value(uint64_t pos) { return static_cast<char>((pos * 2654435761u) >> 11); }

// Pieces covering every stored byte once, of every shape, shuffled.
std::vector<io::Piece> pieces_of(const access::Layout& L, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const uint64_t n = L.stored_rows();
    auto len = [&](uint64_t r) { return L.offset(r + 1) - L.offset(r); };
    std::vector<io::Piece> out;
    for (uint64_t r0 = 0; r0 < n;) {
        const uint64_t r1 = std::min(n, r0 + 1 + rng() % 7);
        const uint64_t shape = rng() % 4;
        if (shape == 0) {
            out.push_back({r0, r1});  // whole rows
        } else if (shape == 3 && !L.packed()) {
            out.push_back({r0, r1, 0, L.stride});  // a band of dense rows: contiguous
        } else if (shape == 2) {  // rectangles over the rows' common bytes, then each row's rest
            const uint64_t m = len(r1 - 1), c = m ? rng() % (m + 1) : 0;
            if (c) out.push_back({r0, r1, 0, c});
            if (m > c) out.push_back({r0, r1, c, m});
            for (uint64_t r = r0; r < r1; ++r)
                if (len(r) > m) out.push_back({r, r + 1, m, len(r)});
        } else {  // parts of single rows
            for (uint64_t r = r0; r < r1; ++r) {
                const uint64_t w = len(r), c = w ? rng() % (w + 1) : 0;
                if (c) out.push_back({r, r + 1, 0, c});
                if (w > c) out.push_back({r, r + 1, c, w});
            }
        }
        r0 = r1;
    }
    std::shuffle(out.begin(), out.end(), rng);
    return out;
}

template <class M>
void write_all(M& m, bool direct) {  // (the plain copy read by the class's own layout_of)
    const uint64_t written = core::explicit_write_bytes();
    {
        io::Stored s(m, true);
        const access::Layout& L = s.layout();
        const std::vector<io::Piece> pieces = pieces_of(L, 20261222 + L.bytes);
        std::atomic<size_t> next{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const io::Piece& q = pieces[i];
                    const io::Span sp = s.write(q);
                    if (q.b1 == io::kRowEnd) {
                        for (uint64_t b = 0; b < sp.bytes; ++b) sp.p[b] = value(L.offset(q.r0) + b);
                    } else {
                        const uint64_t w = q.b1 - q.b0;  // (row r at p + (r - r0) ld: the storage's stride in place)
                        EXPECT_EQ(sp.ld, sp.scattered || q.r1 - q.r0 == 1 ? w : L.stride);
                        for (uint64_t r = q.r0; r < q.r1; ++r)
                            for (uint64_t b = 0; b < w; ++b) sp.p[(r - q.r0) * sp.ld + b] = value(L.offset(r) + q.b0 + b);
                    }
                    s.done(sp);
                }
            });
        for (auto& t : threads) t.join();
        s.finish();
        EXPECT_THROW(s.write({L.stored_rows(), L.stored_rows() + 1, 0, 1}), std::logic_error);
        EXPECT_THROW(s.write({0, 1, 0, L.offset(1) - L.offset(0) + 1}), std::logic_error);
    }
    EXPECT_EQ(core::explicit_write_bytes() > written, direct);  // (the route the case is for)
    const access::Layout L = access::layout_of(m);
    const char* p = static_cast<const char*>(m.require_mapper()->get_data());
    uint64_t wrong = 0;
    for (uint64_t pos = 0; pos < L.bytes; ++pos) wrong += p[pos] != value(pos);
    EXPECT_EQ(wrong, 0u);
}

class StoredWrite : public ::testing::TestWithParam<bool> {  // explicit writes forced on (a file)
protected:
    void SetUp() override {
        if (GetParam()) {
            core::set_explicit_reads(core::ExplicitReads::Always, uint64_t{1} << 20);
            core::set_explicit_writes(core::ExplicitWrites::Always);
        }
    }
    void TearDown() override {
        core::set_explicit_writes(core::ExplicitWrites::Auto);
        core::set_explicit_reads(core::ExplicitReads::Auto, uint64_t{64} << 20);
        for (const auto& f : files_) std::filesystem::remove(f);
    }
    std::string file() {
        if (!GetParam()) return "";
        files_.push_back(make_unique_storage_file("stored_test"));
        return files_.back();
    }
    std::vector<std::string> files_;
};

TEST_P(StoredWrite, Dense) {
    DenseMatrix<double> m(600, 700, file());
    write_all(m, GetParam());
}

TEST_P(StoredWrite, PackedTriangle) {
    TriangularMatrix<float> m(1501, file(), true);
    write_all(m, GetParam());
}

TEST_P(StoredWrite, PackedStrictTriangle) {
    TriangularMatrix<int8_t> m(3001, file(), false);
    write_all(m, GetParam());
}

TEST_P(StoredWrite, BitTriangle) {
    TriangularMatrix<bool> m(6000, file());
    write_all(m, GetParam());
}

TEST_P(StoredWrite, Diagonal) {
    DiagonalMatrix<int32_t> m(400000, file());
    write_all(m, GetParam());
}

INSTANTIATE_TEST_SUITE_P(Routes, StoredWrite, ::testing::Values(false, true),
                         [](const auto& info) { return info.param ? std::string("Explicit") : std::string("Ram"); });

}  // namespace
