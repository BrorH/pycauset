// A matrix, a row, a vector held in memory for a routine (core/Ram.hpp, core/InMemory.hpp, math/Load.hpp): what a BLAS
// routine may be handed, a result and an operand that are files, and the limit of a line.
#include <gtest/gtest.h>

#include <complex>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "made.hpp"
#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/InMemory.hpp"
#include "pycauset/math/Load.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

using namespace pycauset;

namespace {

// The lock: no pointer becomes a place in memory, and a place that is only read does not become one to write.
static_assert(!std::is_constructible_v<core::Ram<double>, double*>);
static_assert(!std::is_constructible_v<core::Ram<const double>, const double*>);
static_assert(!std::is_convertible_v<core::Ram<const double>, core::Ram<double>>);
static_assert(std::is_convertible_v<core::Ram<double>, core::Ram<const double>>);
static_assert(std::is_convertible_v<const core::Line<double>&, core::Ram<const double>>);

constexpr uint64_t kRows = 37, kCols = 23;
double value(uint64_t i, uint64_t j) { return double(i * 1000 + j); }

std::unique_ptr<DenseMatrix<double>> matrix(bool file) {
    auto m = made<DenseMatrix<double>>(core::Shape::of<double>(kRows, kCols), file);
    EXPECT_EQ(m->is_file_backed(), file);
    return m;
}

TEST(InMemory, AResultIsWrittenOnceWhereverItLies) {
    for (const bool file : {false, true}) {
        auto m = matrix(file);
        {
            core::ResultInMemory<double> r(*m);
            EXPECT_EQ(bool(core::InMemory<double>::storage(*m)), !file);
            for (uint64_t i = 0; i < kRows; ++i)
                for (uint64_t j = 0; j < kCols; ++j) r[i * kCols + j] = value(i, j);
            r.finish();
        }
        for (uint64_t i = 0; i < kRows; ++i)
            for (uint64_t j = 0; j < kCols; ++j) ASSERT_EQ(m->get(i, j), value(i, j)) << file << " " << i << " " << j;
    }
}

TEST(InMemory, AnOperandIsUsedWhereItLiesInMemoryAndReadOnceFromAFile) {
    for (const bool file : {false, true}) {
        auto m = matrix(file);
        for (uint64_t i = 0; i < kRows; ++i)
            for (uint64_t j = 0; j < kCols; ++j) m->set(i, j, value(i, j));
        const MatrixBase& a = *m;
        const auto held = load<double>(a);
        EXPECT_EQ(held.get() == core::InMemory<const double>::storage(a).get(), !file);
        EXPECT_TRUE(lies_as(a, DataType::FLOAT64));
        EXPECT_EQ(load_staging(a, DataType::FLOAT64), 0u);
        EXPECT_FALSE(lies_as(a, DataType::FLOAT32));
        EXPECT_NE(load_staging(a, DataType::FLOAT32), 0u);  // (a band, where it is read by bands)
        const auto by_columns = load_copy<double>(a, Order::Columns);
        for (uint64_t i = 0; i < kRows; ++i)
            for (uint64_t j = 0; j < kCols; ++j) {
                ASSERT_EQ(held[i * kCols + j], value(i, j));
                ASSERT_EQ(by_columns[j * kRows + i], value(i, j));
            }
    }
}

TEST(InMemory, AnotherClassIsNoDenseStorage) {
    const auto t = made<TriangularMatrix<double>>(core::Shape::of<double>(kRows, kRows, Structure::TRIANGULAR));
    EXPECT_FALSE(lies_as(*t, DataType::FLOAT64));
}

TEST(InMemory, AnotherNumberTypeIsRefused) {
    auto m = matrix(false);
    EXPECT_THROW(core::InMemory<float>::storage(*m), std::logic_error);
}

// A vector of 400,000 values is a line like any other; the limit is bytes, whatever the shape.
TEST(InMemory, ALineIsLimitedByBytes) {
    const int64_t before = core::budget::set_thread_request(0);  // (in a file)
    const auto made_v = new_vector<double>(400000, core::How::Placed).out;
    core::budget::set_thread_request(before);
    auto& v = dynamic_cast<DenseVector<double>&>(*made_v);
    EXPECT_TRUE(v.is_file_backed());
    core::Line<double> line(v);
    for (uint64_t i = 0; i < line.size(); ++i) line[i] = double(i);
    line.finish();
    EXPECT_EQ(v.get(0), 0.0);
    EXPECT_EQ(v.get(399999), 399999.0);

    const uint64_t most = core::kMostLineBytes / sizeof(double);
    EXPECT_EQ(core::Line<double>::checked(most), most);
    EXPECT_THROW(core::Line<double>(most + 1), std::logic_error);
    EXPECT_THROW((core::Line<std::complex<double>>(most / 2 + 1)), std::logic_error);
}

}  // namespace
