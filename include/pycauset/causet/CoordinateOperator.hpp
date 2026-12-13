#pragma once
// The causal matrix of points in Minkowski space as an operator computed from the points, with
// no n x n matrix stored (review/R2.md §2, §3.1; review/features/CAUSAL_SETS_R2.md).
//
// - 2D (LightConeOrder2D): in light-cone coordinates u = t - x, v = t + x, point i precedes
//   point j iff u_i < u_j and v_i < v_j (MinkowskiDiamond::causality() for d = 2, the same
//   rounding per point), so a product C X is a dominance sum: the points swept in order of u, a
//   Fenwick tree over the ranks of v. O(n log n) a product and O(n) memory.
// - 3D and up (MinkowskiPointsOrder): no such sweep; every pair is tested on the fly into bits by
//   the sprinkler's own kernel (MinkowskiDiamond::causal_row), O(n^2) tests a product, threaded;
//   O(n d) memory, and O(16 n w) for C^T's scatter.
//
// C[i][j] = 1 iff i precedes j, in the labels of the points given (any labelling: a sprinkle's is
// its time order).

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/math/BlockOperator.hpp"

#include <cstdint>
#include <vector>

namespace pycauset {

// The four products of an order: C X (y_i sums x_j over the future of i), C^T X (over the past),
// (C - C^T) X and (C + C^T) X.
enum class OrderForm { Causal, Transpose, Antisymmetric, Symmetric };

// A causal order computed from its points.
class PointsOrder {
public:
    virtual ~PointsOrder() = default;
    virtual uint64_t size() const = 0;
    // True when point i precedes point j.
    virtual bool precedes(uint64_t i, uint64_t j) const = 0;
    // Y = F X for w vectors (X, Y n x w, row-major). Polls Ctrl-C.
    virtual void multiply(OrderForm form, const double* x, uint64_t w, double* y) const = 0;
    // Row i of F as float64 (n values).
    void row(OrderForm form, uint64_t i, double* out) const;
};

class LightConeOrder2D final : public PointsOrder {
public:
    // n points (t[i], x[i]); copied. Every coordinate must be finite.
    LightConeOrder2D(const double* t, const double* x, uint64_t n);

    uint64_t size() const override { return n_; }
    bool precedes(uint64_t i, uint64_t j) const override { return u_[i] < u_[j] && v_[i] < v_[j]; }
    void multiply(OrderForm form, const double* x, uint64_t w, double* y) const override;

private:
    // Y += sign * (sums over the future (future = true) or the past of each point).
    void sweep(bool future, double sign, const double* x, uint64_t w, double* y) const;

    uint64_t n_;
    std::vector<double> u_, v_;
    std::vector<uint64_t> by_u_;  // the points by u ascending
    std::vector<uint64_t> vrank_; // v's rank among the distinct values of v, from 0
    uint64_t vranks_ = 0;         // the number of distinct values of v
};

class MinkowskiPointsOrder final : public PointsOrder {
public:
    // n points of dimension d >= 3, row-major (points[k * d + c] is coordinate c of point k,
    // coordinate 0 time); copied. Every coordinate must be finite.
    MinkowskiPointsOrder(const double* points, uint64_t n, int d);

    uint64_t size() const override { return n_; }
    int dimension() const { return d_; }
    bool precedes(uint64_t i, uint64_t j) const override;
    void multiply(OrderForm form, const double* x, uint64_t w, double* y) const override;

private:
    uint64_t n_;
    int d_;
    std::vector<double> c_;        // in time order, coordinate-major: c_[q * n + k]
    std::vector<uint64_t> order_;  // order_[k]: the caller's label of the k-th point in time
    std::vector<uint64_t> rank_;   // its inverse
    MinkowskiDiamond spacetime_;   // its causal_row: the sprinkler's test
};

// A symmetric or antisymmetric form of an order as a BlockOperator (the block eigensolver's
// input): C - C^T (the Pauli-Jordan matrix up to a constant factor) or C + C^T.
class OrderOperator final : public BlockOperator {
public:
    OrderOperator(const PointsOrder& order, OrderForm form) : order_(order), form_(form) {}
    uint64_t size() const override { return order_.size(); }
    // No stored data whose reading several vectors share: 4, the solver's usual width.
    uint64_t block_width() const override { return 4; }
    void multiply(const double* x, uint64_t w, double* y) const override { order_.multiply(form_, x, w, y); }
    void row(uint64_t i, double* out) const override { order_.row(form_, i, out); }

private:
    const PointsOrder& order_;
    OrderForm form_;
};

}  // namespace pycauset
