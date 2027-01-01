// A matrix, a row, a vector held in memory for a routine (core/Ram.hpp, core/InMemory.hpp, math/Load.hpp): what a BLAS
// routine may be handed, a result and an operand that are files, and the limit of a line.
#include <gtest/gtest.h>

#include <complex>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/InMemory.hpp"
#include "pycauset/core/StorageUtils.hpp"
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

class InMemory : public ::testing::Test {
protected:
    void TearDown() override {
        for (const auto& f : files_) std::filesystem::remove(f);
    }
    std::string path(bool file) {
        if (!file) return "";
        files_.push_back(make_unique_storage_file("in_memory_test"));
        return files_.back();
    }
    std::unique_ptr<DenseMatrix<double>> matrix(bool file);
    std::vector<std::string> files_;
};

std::unique_ptr<DenseMatrix<double>> InMemory::matrix(bool file) {
    auto m = std::make_unique<DenseMatrix<double>>(kRows, kCols, path(file));
    EXPECT_EQ(m->is_file_backed(), file);
    return m;
}

TEST_F(InMemory, AResultIsWrittenOnceWhereverItLies) {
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

TEST_F(InMemory, AnOperandIsUsedWhereItLiesInMemoryAndReadOnceFromAFile) {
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
        EXPECT_NE(load_staging(a, DataType::FLOAT32), 0u);  // (converted a band at a time)
        const auto by_columns = load_copy<double>(a, Order::Columns);
        for (uint64_t i = 0; i < kRows; ++i)
            for (uint64_t j = 0; j < kCols; ++j) {
                ASSERT_EQ(held[i * kCols + j], value(i, j));
                ASSERT_EQ(by_columns[j * kRows + i], value(i, j));
            }
    }
}

TEST_F(InMemory, AnotherClassIsNoDenseStorage) {
    const TriangularMatrix<double> t(kRows);
    EXPECT_FALSE(lies_as(t, DataType::FLOAT64));
}

TEST_F(InMemory, AnotherNumberTypeIsRefused) {
    auto m = matrix(false);
    EXPECT_THROW(core::InMemory<float>::storage(*m), std::logic_error);
}

// A vector of 400,000 values is a line like any other; the limit is bytes, whatever the shape.
TEST_F(InMemory, ALineIsLimitedByBytes) {
    DenseVector<double> v(400000, path(true));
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
