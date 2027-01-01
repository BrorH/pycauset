#include <gtest/gtest.h>
#include "made.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/core/PersistentObject.hpp"
#include <memory>

using namespace pycauset;

TEST(CoWTest, DenseMatrixLazyCopy) {
    uint64_t n = 10;
    auto mat1 = made<DenseMatrix<double>>(core::Shape::of<double>(n, n)); // RAM-backed
    mat1->set(0, 0, 1.0);

    // Clone
    auto mat2_base = mat1->clone();
    auto mat2 = std::unique_ptr<DenseMatrix<double>>(static_cast<DenseMatrix<double>*>(mat2_base.release()));

    // Check they share data
    EXPECT_EQ(mat1->data(PYCAUSET_READ), mat2->data(PYCAUSET_READ));
    EXPECT_EQ(mat1->get(0, 0), 1.0);
    EXPECT_EQ(mat2->get(0, 0), 1.0);

    // Modify mat2
    mat2->set(0, 0, 2.0);

    // Check they no longer share data
    EXPECT_NE(mat1->data(PYCAUSET_READ), mat2->data(PYCAUSET_READ));

    // Check values
    EXPECT_EQ(mat1->get(0, 0), 1.0); // Should be unchanged
    EXPECT_EQ(mat2->get(0, 0), 2.0); // Should be changed
}

TEST(CoWTest, DenseMatrixLazyCopyWriteOriginal) {
    uint64_t n = 10;
    auto mat1 = made<DenseMatrix<double>>(core::Shape::of<double>(n, n));
    mat1->set(0, 0, 1.0);

    auto mat2_base = mat1->clone();
    auto mat2 = std::unique_ptr<DenseMatrix<double>>(static_cast<DenseMatrix<double>*>(mat2_base.release()));

    EXPECT_EQ(mat1->data(PYCAUSET_READ), mat2->data(PYCAUSET_READ));

    // Modify mat1
    mat1->set(0, 0, 3.0);

    EXPECT_NE(mat1->data(PYCAUSET_READ), mat2->data(PYCAUSET_READ));
    EXPECT_EQ(mat1->get(0, 0), 3.0);
    EXPECT_EQ(mat2->get(0, 0), 1.0);
}

// ":memory:" names no file: neither a class nor a mapper makes RAM by opening it (new bytes take a key: core/Keys.hpp).
TEST(CoWTest, OpeningMemoryIsRefused) {
    EXPECT_THROW(DenseMatrix<double>(2, 2, ":memory:", 0, 0, 1.0, false), std::invalid_argument);
    EXPECT_THROW(open_matrix(Structure::DENSE, DataType::FLOAT64, 2, 2, ":memory:", 0, 0, 1.0, false, {}), std::invalid_argument);
    EXPECT_THROW(MemoryMapper(":memory:", 32), std::invalid_argument);
}
