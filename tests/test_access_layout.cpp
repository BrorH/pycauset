// The access planner's layouts (math/Access.hpp) against the classes' own get(): every packed
// storage's layout says where each logical element is, and plan() + read() hand over each element
// of a region exactly once with its logical value. A triangle (bits too) is `zeros`, never folded:
// read as the symmetric family, its unstored half would be its mirror instead of zeros.
#include <gtest/gtest.h>

#include <memory>
#include <random>
#include <vector>

#include "made.hpp"
#include "pycauset/math/Access.hpp"

using namespace pycauset;

namespace {

// Each logical element of every region of L once, with the value want(i, j).
template <typename T, typename Want>
void expect_reads(const access::Layout& L, Want&& want, T (*mirror)(T)) {
    const uint64_t n = L.rows;
    const std::vector<access::Region> regions = {
        {0, n, 0, n}, {0, n / 2, n / 3, n}, {n / 3, n, 0, n / 2}, {5, n - 7, 3, n - 1}, {n - 1, n, 0, n}};
    for (const access::Region& g : regions)
        for (const uint64_t step : {uint64_t{1}, uint64_t{8}, access::kTile}) {
            std::vector<int> seen((g.i1 - g.i0) * (g.j1 - g.j0), 0);
            for (const access::Piece& p : access::plan(L, g, step)) {
                std::vector<T> scratch(access::scratch_values(L, g, p));
                access::read<T>(L, g, p, scratch.data(), [&](uint64_t i, uint64_t j0, uint64_t j1, const T* x, bool m) {
                    for (uint64_t j = j0; j < j1; ++j) {
                        ++seen[(i - g.i0) * (g.j1 - g.j0) + (j - g.j0)];
                        const T v = x ? x[j - j0] : T{};
                        EXPECT_EQ(m && L.folded() ? mirror(v) : v, want(i, j)) << "(" << i << ", " << j << ")";
                    }
                });
            }
            for (int s : seen) ASSERT_EQ(s, 1);
        }
}

double same(double v) { return v; }

}  // namespace

TEST(AccessLayout, ByteTriangleAndItsTransposeReadTheirZeros) {
    const uint64_t n = 77;
    std::mt19937_64 rng(5);
    for (const bool diag : {true, false}) {
        const auto made_u = made<TriangularMatrix<double>>(core::Shape::of<double>(n, n, Structure::TRIANGULAR, diag));
        TriangularMatrix<double>& U = *made_u;
        for (uint64_t i = 0; i < n; ++i)
            for (uint64_t j = i + (diag ? 0 : 1); j < n; ++j) U.set(i, j, static_cast<double>(rng() % 19) - 9.0);
        const std::unique_ptr<MatrixBase> t = U.transpose();
        for (const TriangularMatrix<double>* M : {static_cast<const TriangularMatrix<double>*>(&U), static_cast<const TriangularMatrix<double>*>(t.get())}) {
            const access::Layout L = access::layout_of(*M);
            EXPECT_TRUE(L.zeros);
            EXPECT_FALSE(L.folded());
            expect_reads<double>(L, [&](uint64_t i, uint64_t j) { return M->get(i, j); }, same);
        }
    }
}

TEST(AccessLayout, SymmetricMatrixIsFolded) {
    const uint64_t n = 70;
    const auto made_s = made<SymmetricMatrix<double>>(core::Shape::of<double>(n, n, Structure::SYMMETRIC));
    SymmetricMatrix<double>& S = *made_s;
    for (uint64_t i = 0; i < n; ++i)
        for (uint64_t j = i; j < n; ++j) S.set(i, j, static_cast<double>((i * 7 + j * 3) % 11) - 5.0);
    const access::Layout L = access::layout_of(S);
    EXPECT_FALSE(L.zeros);
    EXPECT_TRUE(L.folded());
    expect_reads<double>(L, [&](uint64_t i, uint64_t j) { return S.get(i, j); }, same);
}

TEST(AccessLayout, BitTriangleRowsAndItsTransposeAreNotMirrored) {
    const uint64_t n = 131;
    std::mt19937_64 rng(9);
    for (const bool diag : {true, false}) {
        const auto made_c = made<TriangularMatrix<bool>>(core::Shape::of<bool>(n, n, Structure::TRIANGULAR, diag));
        TriangularMatrix<bool>& C = *made_c;
        for (uint64_t i = 0; i < n; ++i)
            for (uint64_t j = i + (diag ? 0 : 1); j < n; ++j)
                if (rng() % 3 == 0) C.set(i, j, true);
        const std::unique_ptr<MatrixBase> t = C.transpose();
        const auto& T = static_cast<const TriangularMatrix<bool>&>(*t);
        for (const TriangularMatrix<bool>* M : {static_cast<const TriangularMatrix<bool>*>(&C), &T}) {
            const access::Layout L = access::layout_of(*M);
            EXPECT_TRUE(L.zeros);
            EXPECT_FALSE(L.folded());
            EXPECT_EQ(L.transposed, M == &T);
            for (uint64_t i = 0; i < n; ++i)
                for (uint64_t j = 0; j < n; ++j) {
                    EXPECT_EQ(L.mirrored(i, j), L.transposed);
                    // Logical (i, j) at stored (r, c): its bit in stored row r's words from first(r),
                    // a structural zero before them.
                    const uint64_t r = L.mirrored(i, j) ? j : i, c = L.mirrored(i, j) ? i : j;
                    const access::Layout::Row row = L.stored_row(r);
                    bool bit = false;
                    if (c >= row.first) {
                        const auto* w = reinterpret_cast<const uint64_t*>(row.ptr);
                        bit = (w[(c - row.first) / 64] >> ((c - row.first) % 64)) & 1;
                    }
                    ASSERT_EQ(bit, M->get(i, j)) << "(" << i << ", " << j << ")";
                }
        }
    }
}
