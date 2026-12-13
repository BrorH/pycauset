#pragma once
// Anything the block eigensolver can multiply: a square real operator applied to w float64
// vectors at a time (R2's operator layer starts here, review/R2.md §3.2). A stored matrix is one
// (MatrixBlockOperator: matrix_block_multiply), and so is an operator computed from points with
// no stored matrix at all (CoordinateOperator.hpp).

#include <complex>
#include <cstdint>
#include <vector>

namespace pycauset {

class MatrixBase;

class BlockOperator {
public:
    virtual ~BlockOperator() = default;
    // The order n of the n x n operator.
    virtual uint64_t size() const = 0;
    // The number of vectors one product takes for about the cost of one (the solver's block width).
    virtual uint64_t block_width() const = 0;
    // Y = A X for w vectors: X and Y n x w, row-major.
    virtual void multiply(const double* x, uint64_t w, double* y) const = 0;
    // Row i of A as float64 (n values): the solver's start when every start vector is in A's null
    // space.
    virtual void row(uint64_t i, double* out) const = 0;
    // True where the values are float32 (the solver's advice on a failed check says so).
    virtual bool single_precision() const { return false; }
};

// A stored matrix (or a lazy closure of one) as a BlockOperator.
class MatrixBlockOperator final : public BlockOperator {
public:
    explicit MatrixBlockOperator(const MatrixBase& m) : m_(m) {}
    uint64_t size() const override;
    uint64_t block_width() const override;
    void multiply(const double* x, uint64_t w, double* y) const override;
    void row(uint64_t i, double* out) const override;
    bool single_precision() const override;
    const MatrixBase& matrix() const { return m_; }

private:
    const MatrixBase& m_;
};

// The k eigenvalues of largest magnitude of a real symmetric (skew = false) or antisymmetric
// operator, by |value| descending, from block Krylov-Schur (CpuBlockKrylov.cpp), each checked by a
// fresh product: the values i mu for an antisymmetric one, both of a pair +-i mu that k cuts
// (k + 1 values). m: the basis size (0: the default); tol: the residual tolerance.
std::vector<std::complex<double>> block_operator_eigvals(const BlockOperator& a, bool skew, int k, int m, double tol,
                                                         const char* op = "eigvals");

}  // namespace pycauset
