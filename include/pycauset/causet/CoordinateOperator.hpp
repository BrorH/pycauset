#pragma once
// The causal matrix of points in 2D Minkowski space as an operator computed from the points,
// with no n x n matrix stored (review/R2.md §2, §3.1). In light-cone coordinates u = t - x,
// v = t + x, point i precedes point j iff u_i < u_j and v_i < v_j (MinkowskiDiamond::causality()
// for d = 2, the same rounding per point), so a product C X is a dominance sum: the points swept
// in order of u, a Fenwick tree over the ranks of v. O(n log n) a product and O(n) memory, for w
// vectors at once.
//
// C[i][j] = 1 iff i precedes j, in the labels of the points given (any labelling: a sprinkle's is
// its time order).

#include "pycauset/math/BlockOperator.hpp"

#include <cstdint>
#include <vector>

namespace pycauset {

class LightConeOrder2D {
public:
    // The four products: C X (y_i sums x_j over the future of i), C^T X (over the past),
    // (C - C^T) X and (C + C^T) X.
    enum class Form { Causal, Transpose, Antisymmetric, Symmetric };

    // n points (t[i], x[i]); copied. Every coordinate must be finite.
    LightConeOrder2D(const double* t, const double* x, uint64_t n);

    uint64_t size() const { return n_; }
    // True when point i precedes point j.
    bool precedes(uint64_t i, uint64_t j) const { return u_[i] < u_[j] && v_[i] < v_[j]; }
    // Y = F X for w vectors (X, Y n x w, row-major). Polls Ctrl-C.
    void multiply(Form form, const double* x, uint64_t w, double* y) const;
    // Row i of F as float64 (n values).
    void row(Form form, uint64_t i, double* out) const;

private:
    // Y += sign * (sums over the future (future = true) or the past of each point).
    void sweep(bool future, double sign, const double* x, uint64_t w, double* y) const;

    uint64_t n_;
    std::vector<double> u_, v_;
    std::vector<uint64_t> by_u_;  // the points by u ascending
    std::vector<uint64_t> vrank_; // v's rank among the distinct values of v, from 0
    uint64_t vranks_ = 0;         // the number of distinct values of v
};

// One of LightConeOrder2D's forms as a BlockOperator (the block eigensolver's input): the
// antisymmetric C - C^T (the Pauli-Jordan matrix up to a constant factor) or the symmetric
// C + C^T.
class LightConeOperator2D final : public BlockOperator {
public:
    LightConeOperator2D(const LightConeOrder2D& order, LightConeOrder2D::Form form) : order_(order), form_(form) {}
    uint64_t size() const override { return order_.size(); }
    // A sweep's cost grows with w (no pass over stored data to share): 4, the solver's usual width.
    uint64_t block_width() const override { return 4; }
    void multiply(const double* x, uint64_t w, double* y) const override { order_.multiply(form_, x, w, y); }
    void row(uint64_t i, double* out) const override { order_.row(form_, i, out); }

private:
    const LightConeOrder2D& order_;
    LightConeOrder2D::Form form_;
};

}  // namespace pycauset
