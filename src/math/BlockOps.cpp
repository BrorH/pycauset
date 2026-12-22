// Operations that keep a block matrix's grid (math/BlockOps.hpp): the one place that lowers an
// operation onto the leaves.
#include "pycauset/math/BlockOps.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <string>

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/Determinant.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/BlockMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

namespace pycauset::block {

const BlockMatrix* grid_of(const MatrixBase& m) {
    return m.get_structure() == Structure::BLOCK ? &cls::expect<BlockMatrix>(m) : nullptr;
}

BlockMatrix* grid_of(MatrixBase& m) {
    return m.get_structure() == Structure::BLOCK ? &cls::expect<BlockMatrix>(m) : nullptr;
}

namespace {

std::shared_ptr<MatrixBase> shared(std::unique_ptr<MatrixBase> m) { return std::shared_ptr<MatrixBase>(m.release()); }

// An operand's partition of one axis: a grid's (resolved), anything else one block.
std::vector<uint64_t> parts_of(const MatrixBase& m, bool rows) {
    if (const auto* g = grid_of(m)) {
        const auto r = g->resolved();
        return rows ? r->row_partitions() : r->col_partitions();
    }
    return {0, rows ? m.rows() : m.cols()};
}

// The common refinement of the partitions of one axis: one grid's as it is (its empty blocks
// kept), several grids' boundaries merged.
std::vector<uint64_t> refine(const std::vector<std::vector<uint64_t>>& parts, uint64_t length) {
    if (parts.empty()) return {0, length};
    if (std::all_of(parts.begin(), parts.end(), [&](const auto& p) { return p == parts[0]; })) return parts[0];
    std::vector<uint64_t> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// A tile of an operand, in its grid's dtype when it is a grid's leaf of another (class kept).
std::shared_ptr<MatrixBase> tile_of(const MatrixBase& x, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1) {
    auto t = cut(x, r0, r1, c0, c1);
    if (grid_of(x) && t->get_data_type() != x.get_data_type())
        t = shared(convert(*t, x.get_data_type(), Keep::Structure));
    return t;
}

// Whether rows [r0, r1) x columns [c0, c1) of m (non-empty) hold only structural zeros of its
// class: m a structural zero; wholly below a triangle's stored part (above it for a transposed
// one); off the diagonal of a diagonal or identity. Its view keeps them 0 (a finite factor).
bool in_zero_region(const MatrixBase& m, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1) {
    if (cls::structural_zero(m)) return true;
    if (m.is_subview() || view_value(0.0, m.get_scalar(), m.is_conjugated()) != std::complex<double>(0.0, 0.0)) return false;
    const Structure st = m.get_structure();
    if (st == Structure::DIAGONAL || st == Structure::IDENTITY) return r1 <= c0 || c1 <= r0;
    if (st != Structure::TRIANGULAR) return false;
    // Upper: (i, j) is zero for i > j (i >= j without a stored diagonal); lower: its transpose.
    const uint64_t strict = cls::stored_diagonal(m) ? 0 : 1;
    return m.is_transposed() ? c0 + strict >= r1 : r0 + strict >= c1;
}

uint64_t broadcast_axis(const std::vector<const MatrixBase*>& ops, bool rows) {
    uint64_t n = 1;
    for (const auto* m : ops) {
        const uint64_t k = rows ? m->rows() : m->cols();
        if (k == 1) continue;
        if (n != 1 && n != k) {
            std::string shapes;
            for (const auto* o : ops)
                shapes += (shapes.empty() ? "(" : " (") + std::to_string(o->rows()) + "," + std::to_string(o->cols()) + ")";
            throw std::invalid_argument("operands could not be broadcast together with shapes " + shapes);
        }
        n = k;
    }
    return n;
}

// The dtype of a result grid. An integer result is widened by its values (ValueBounds.hpp), so the
// leaves of one operation can differ: a signed leaf beside a uint64 one whose values all fit int64
// is the operation's int64 on the whole matrix (no dtype holds int64 and uint64 in general).
DataType result_dtype(const std::vector<BlockMatrix::Leaf>& leaves) {
    const bool has_signed = std::any_of(leaves.begin(), leaves.end(), [](const auto& l) {
        return is_signed_int_dtype(l->get_data_type());
    });
    // (a uint64 leaf's values are scanned only beside a signed one)
    std::vector<DataType> dts;
    for (const auto& l : leaves) {
        const bool fits = has_signed && l->get_data_type() == DataType::UINT64 &&
                          (l->rows() * l->cols() == 0 || extremes(*l).hi.i <= static_cast<int128>(INT64_MAX));
        dts.push_back(fits ? DataType::INT64 : l->get_data_type());
    }
    return promote_dtypes(dts);
}

std::unique_ptr<MatrixBase> result_grid(std::vector<uint64_t> rp, std::vector<uint64_t> cp, std::vector<BlockMatrix::Leaf> leaves) {
    const DataType dt = result_dtype(leaves);
    return BlockMatrix::of_leaves(std::move(rp), std::move(cp), std::move(leaves), dt);
}

// One leaf pair's product: a column (a grid times a vector) or a row (a vector times a grid)
// with a float result through the leaf's matrix-vector product (its own route: a causal leaf's
// bits, a dense integer leaf a panel of rows at a time; no operand converted for ?gemm), else
// the matrix product.
std::unique_ptr<MatrixBase> leaf_product(const MatrixBase& a, const MatrixBase& b, bool float_result) {
    if (float_result && b.cols() == 1 && b.rows() > 1 && !grid_of(b)) {
        auto out = as_row_matrix(*matrix_vector_multiply(a, *as_vector(b.view_clone(), false)));
        out->set_transposed(true);  // the n x 1 column
        return out;
    }
    if (float_result && a.rows() == 1 && a.cols() > 1 && !grid_of(a))
        return as_row_matrix(*vector_matrix_multiply(*as_vector(a.view_clone(), false), b));
    return dispatch_matmul(a, b);
}

// Whether every value of m is finite (so a zero block times it is zero, as NumPy's product of the
// assembled matrices gives: 0 * inf is nan): an integer or bool class with a finite factor, or
// float storage whose kept magnitudes (one scan a version) stay finite under its factor. False
// where that is not known (a window, a grid): the product is then computed.
bool finite_values(const MatrixBase& m) {
    const std::complex<double> f = m.get_scalar();
    const double k = std::abs(f.real()) + std::abs(f.imag());
    if (!std::isfinite(k)) return false;
    const DataType dt = m.get_data_type();
    if (is_integer_or_bit(dt) && !grid_of(m)) return true;
    const auto mags = stored_magnitudes(m, true);
    return mags && !mags->nonfinite && std::isfinite(mags->hi * k);
}

// acc + p, written over acc's storage where the sum has acc's class, dtype and shape (one tile
// for a whole sum of products, not one a term: Destination.hpp), else the sum's own storage.
std::unique_ptr<MatrixBase> added(std::unique_ptr<MatrixBase> acc, const MatrixBase& p) {
    core::Destination into(*acc);
    auto sum = add(*acc, p);
    if (core::assign(*acc, *sum, into.taken())) return acc;
    return sum;
}

}  // namespace

std::shared_ptr<MatrixBase> zero_block(uint64_t rows, uint64_t cols, DataType dtype) {
    auto z = ObjectFactory::create_matrix(rows, cols, dtype, Structure::IDENTITY);
    z->set_scalar(0.0);
    return shared(std::move(z));
}

bool any_grid(const std::vector<const MatrixBase*>& operands) {
    return std::any_of(operands.begin(), operands.end(), [](const MatrixBase* m) { return grid_of(*m) != nullptr; });
}

std::shared_ptr<MatrixBase> cut(const MatrixBase& m, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1) {
    if (const auto* g = grid_of(m)) {
        auto w = g->window(r0, r1, c0, c1);
        if (w->block_rows() == 1 && w->block_cols() == 1) return w->leaf(0, 0);  // inside one leaf
        return w;
    }
    if (r0 == 0 && c0 == 0 && r1 == m.rows() && c1 == m.cols()) return shared(m.view_clone());
    const Structure st = m.get_structure();
    const uint64_t rows = r1 - r0, cols = c1 - c0;
    if (st == Structure::DENSE && m.get_data_type() != DataType::BIT) return shared(m.windowed_clone(r0, rows, c0, cols));
    // A principal window of a structured class is one of that class (a diagonal block of a
    // triangle is a triangle; of a causal matrix, a causal matrix).
    const bool principal = r0 == c0 && r1 == c1 && rows > 0;
    if (rows > 0 && cols > 0 && in_zero_region(m, r0, r1, c0, c1)) return zero_block(rows, cols, m.get_data_type());
    if (principal && st == Structure::IDENTITY) {
        auto id = ObjectFactory::create_matrix(rows, rows, m.get_data_type(), Structure::IDENTITY);
        id->set_scalar(m.get_scalar());
        id->set_conjugated(m.is_conjugated());
        return shared(std::move(id));
    }
    std::vector<uint64_t> rs(rows);
    for (uint64_t i = 0; i < rows; ++i) rs[i] = r0 + i;
    std::unique_ptr<MatrixBase> dense = window_copy(m, rs, c0, cols);
    if (!dense) {
        std::vector<uint64_t> cs(cols);
        for (uint64_t j = 0; j < cols; ++j) cs[j] = c0 + j;
        dense = gather_rows(m, rs, cs);
    }
    const bool packs = (st == Structure::TRIANGULAR && !m.is_transposed()) || is_symmetric_family(st) ||
                       st == Structure::DIAGONAL;
    if (principal && packs) return shared(pack_as(*dense, st, cls::stored_diagonal(m)));
    return shared(std::move(dense));
}

bool mirrored_tiles(const MatrixBase& a, const MirrorFn& f) {
    if (!grid_of(a) || a.rows() != a.cols()) return false;
    const auto p = refine({parts_of(a, true), parts_of(a, false)}, a.rows());
    for (size_t I = 0; I + 1 < p.size(); ++I)
        for (size_t J = I; J + 1 < p.size(); ++J) {
            if (p[I] == p[I + 1] || p[J] == p[J + 1]) continue;  // (an empty block)
            const auto x = cut(a, p[I], p[I + 1], p[J], p[J + 1]);
            if (I == J) {
                if (!f(*x, *x, true)) return true;
                continue;
            }
            const auto y = cut(a, p[J], p[J + 1], p[I], p[I + 1]);
            if (!f(*x, *y, false)) return true;
        }
    return true;
}

std::unique_ptr<MatrixBase> tilewise(const std::vector<const MatrixBase*>& operands, const TileFn& fn) {
    if (!any_grid(operands)) return nullptr;
    const uint64_t R = broadcast_axis(operands, true), C = broadcast_axis(operands, false);
    std::vector<std::vector<uint64_t>> rparts, cparts;
    for (const auto* m : operands)
        if (grid_of(*m)) {
            if (m->rows() == R) rparts.push_back(parts_of(*m, true));
            if (m->cols() == C) cparts.push_back(parts_of(*m, false));
        }
    const auto rp = refine(rparts, R), cp = refine(cparts, C);
    std::vector<BlockMatrix::Leaf> leaves;
    std::vector<const MatrixBase*> args(operands.size());
    std::vector<std::shared_ptr<MatrixBase>> tiles(operands.size());
    for (uint64_t bi = 0; bi + 1 < rp.size(); ++bi)
        for (uint64_t bj = 0; bj + 1 < cp.size(); ++bj) {
            for (size_t k = 0; k < operands.size(); ++k) {
                const MatrixBase& x = *operands[k];
                const bool br = x.rows() != R, bc = x.cols() != C;  // broadcast along this axis
                tiles[k] = tile_of(x, br ? 0 : rp[bi], br ? x.rows() : rp[bi + 1], bc ? 0 : cp[bj], bc ? x.cols() : cp[bj + 1]);
                args[k] = tiles[k].get();
            }
            leaves.push_back(shared(fn(args)));
        }
    return result_grid(rp, cp, std::move(leaves));
}

std::unique_ptr<MatrixBase> tilewise(const MatrixBase& a, const std::function<std::unique_ptr<MatrixBase>(const MatrixBase&)>& fn) {
    if (!grid_of(a)) return nullptr;
    return tilewise(std::vector<const MatrixBase*>{&a}, [&](const std::vector<const MatrixBase*>& t) { return fn(*t[0]); });
}

std::unique_ptr<MatrixBase> matmul(const MatrixBase& a, const MatrixBase& b) {
    if (!grid_of(a) && !grid_of(b)) return nullptr;
    if (a.cols() != b.rows()) throw std::invalid_argument("Dimension mismatch");
    const auto rp = parts_of(a, true), cp = parts_of(b, false);
    auto kp = refine({parts_of(a, false), parts_of(b, true)}, a.cols());
    if (kp.size() < 2) kp = {0, 0};
    auto mm = [](DataType x, DataType y) { return promotion::resolve(promotion::BinaryOp::Matmul, x, y).result_dtype; };
    const DataType want = mm(a.get_data_type(), b.get_data_type());
    const bool float_result = is_real_float_dtype(want) || is_complex_dtype(want);
    std::vector<BlockMatrix::Leaf> leaves;
    for (uint64_t bi = 0; bi + 1 < rp.size(); ++bi)
        for (uint64_t bj = 0; bj + 1 < cp.size(); ++bj) {
            // A fixed k order: the same sum on every call. Dense terms wait for one sum of
            // products (dense_product_sum: each term's ?gemm adds into one tile); any other
            // term's product is added into the tile where the sum keeps its class and dtype.
            std::unique_ptr<MatrixBase> acc;
            std::vector<std::pair<std::shared_ptr<MatrixBase>, std::shared_ptr<MatrixBase>>> waiting;
            auto product = [&](const MatrixBase& x, const MatrixBase& y) {
                auto p = leaf_product(x, y, float_result);
                acc = acc ? added(std::move(acc), *p) : std::move(p);
            };
            for (uint64_t k = 0; k + 1 < kp.size(); ++k) {
                if (kp[k] == kp[k + 1] && a.cols() > 0) continue;  // an empty inner block adds nothing
                auto ta = cut(a, rp[bi], rp[bi + 1], kp[k], kp[k + 1]);
                auto tb = cut(b, kp[k], kp[k + 1], cp[bj], cp[bj + 1]);
                // The leaves in their own class where their product has the grids' float dtype
                // (a causal leaf of an int8 grid times a float64 vector: its bits, not an int8
                // triangle written out, 486); otherwise in the grid's dtype (an integer product's
                // dtype follows its operands' values).
                if (!float_result || mm(ta->get_data_type(), tb->get_data_type()) != want) {
                    ta = tile_of(a, rp[bi], rp[bi + 1], kp[k], kp[k + 1]);
                    tb = tile_of(b, kp[k], kp[k + 1], cp[bj], cp[bj + 1]);
                }
                // A zero block times finite values adds nothing (the result's zero block below).
                if ((cls::structural_zero(*ta) && finite_values(*tb)) || (cls::structural_zero(*tb) && finite_values(*ta)))
                    continue;
                if (float_result && !acc && ta->get_structure() == Structure::DENSE && tb->get_structure() == Structure::DENSE) {
                    waiting.emplace_back(std::move(ta), std::move(tb));
                    continue;
                }
                for (const auto& [x, y] : waiting) product(*x, *y);
                waiting.clear();
                product(*ta, *tb);
            }
            std::vector<std::pair<const MatrixBase*, const MatrixBase*>> terms;  // (all of them, or none)
            for (const auto& [x, y] : waiting) terms.emplace_back(x.get(), y.get());
            if (!acc && !terms.empty() && !(acc = dense_product_sum(terms)))
                for (const auto& [x, y] : waiting) product(*x, *y);
            if (!acc) {  // every term a zero block's
                leaves.push_back(zero_block(rp[bi + 1] - rp[bi], cp[bj + 1] - cp[bj], want));
                continue;
            }
            leaves.push_back(shared(std::move(acc)));
        }
    return result_grid(rp, cp, std::move(leaves));
}

bool block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y, BlockSums sums) {
    const BlockMatrix* grid = grid_of(m);
    // (Exact: each column bit for bit as the grid's matrix-vector product, which sums in its own order.)
    if (!grid || sums == BlockSums::Exact || m.rows() != m.cols()) return false;
    const auto g = grid->resolved();
    const auto& rp = g->row_partitions();
    const auto& cp = g->col_partitions();
    const uint64_t n = m.rows();
    const bool finite_x = std::all_of(x, x + n * w, [](double v) { return std::isfinite(v); });
    std::fill(y, y + n * w, 0.0);
    std::vector<double> part;
    for (uint64_t I = 0; I < g->block_rows(); ++I) {
        const uint64_t r0 = rp[I], h = rp[I + 1] - r0;
        if (h == 0) continue;
        for (uint64_t J = 0; J < g->block_cols(); ++J) {  // a fixed order: the same sum on every call
            const uint64_t c0 = cp[J], k = cp[J + 1] - c0;
            const MatrixBase& leaf = *g->leaf(I, J);
            if (k == 0 || (finite_x && cls::structural_zero(leaf))) continue;
            part.assign(h * w, 0.0);
            if (h == k) {
                // A square leaf through its own block product (a closure's bit pass, a stored class's panels).
                matrix_block_multiply(leaf, x + c0 * w, w, part.data(), sums);
            } else {
                DenseMatrix<double> xj(k, w, std::string());
                std::copy(x + c0 * w, x + (c0 + k) * w, xj.data());
                read_rows(*dispatch_matmul(leaf, xj), 0, h, part.data());
            }
            double* yi = y + r0 * w;
            for (uint64_t q = 0; q < h * w; ++q) yi[q] += part[q];
        }
    }
    return true;
}

namespace {

// A square grid as a block triangle: the rows and columns cut at the union of its partitions (so
// every diagonal tile is square), and the tiles on one side of the diagonal all structural zeros
// (decided by class: never by reading values). tile(I, J) is in the grid's dtype (class kept),
// null where it is a zero block.
struct Triangle {
    std::vector<uint64_t> p;
    bool upper = false;  // the tiles below the diagonal are zero
    bool lower = false;  // the tiles above it are zero (both: block-diagonal)
    std::vector<std::shared_ptr<MatrixBase>> t;
    uint64_t blocks() const { return p.size() - 1; }
    const std::shared_ptr<MatrixBase>& tile(uint64_t I, uint64_t J) const { return t[I * blocks() + J]; }
};

std::optional<Triangle> triangle_of(const MatrixBase& a) {
    if (!grid_of(a) || a.rows() != a.cols() || a.rows() == 0) return std::nullopt;
    Triangle tr;
    tr.p = refine({parts_of(a, true), parts_of(a, false)}, a.rows());
    tr.p.erase(std::unique(tr.p.begin(), tr.p.end()), tr.p.end());
    const uint64_t N = tr.blocks();
    if (N < 2) return std::nullopt;
    tr.t.resize(N * N);
    bool below = true, above = true;
    for (uint64_t I = 0; I < N; ++I)
        for (uint64_t J = 0; J < N; ++J) {
            auto x = cut(a, tr.p[I], tr.p[I + 1], tr.p[J], tr.p[J + 1]);
            if (I != J && cls::structural_zero(*x)) continue;
            (I > J ? below : above) &= I == J;
            tr.t[I * N + J] = x->get_data_type() == a.get_data_type() ? x : shared(convert(*x, a.get_data_type(), Keep::Structure));
        }
    tr.upper = below;
    tr.lower = above;
    if (!tr.upper && !tr.lower) return std::nullopt;
    return tr;
}

}  // namespace

std::optional<std::complex<double>> determinant(const MatrixBase& a) {
    const auto tr = triangle_of(a);
    if (!tr) return std::nullopt;
    std::complex<double> d(1.0, 0.0);
    bool nan = false;
    for (uint64_t I = 0; I < tr->blocks(); ++I) {
        const auto di = pycauset::determinant(*tr->tile(I, I));
        nan |= std::isnan(di.real()) || std::isnan(di.imag());
        d *= di;
    }
    if (nan || (std::isfinite(d.real()) && std::isfinite(d.imag()) && d != std::complex<double>(0.0, 0.0))) return d;
    // The running product left double range (or reached 0): sign * exp(sum of logs), as the
    // determinant of one matrix does.
    const auto [sign, logabs] = *block::slogdet(a);
    const double magnitude = std::exp(logabs);
    return std::complex<double>(sign.real() == 0.0 ? 0.0 : sign.real() * magnitude, sign.imag() == 0.0 ? 0.0 : sign.imag() * magnitude);
}

std::optional<std::pair<std::complex<double>, double>> slogdet(const MatrixBase& a) {
    const auto tr = triangle_of(a);
    if (!tr) return std::nullopt;
    std::complex<double> sign(1.0, 0.0);
    double logabs = 0.0;
    for (uint64_t I = 0; I < tr->blocks(); ++I) {
        const auto [s, l] = pycauset::slogdet(*tr->tile(I, I));
        if (s == std::complex<double>(0.0, 0.0)) return std::make_pair(std::complex<double>(0.0, 0.0), -INFINITY);
        sign *= s;
        logabs += l;
    }
    return std::make_pair(sign, logabs);
}

std::unique_ptr<MatrixBase> solve(const MatrixBase& a, const MatrixBase& b) {
    const auto tr = triangle_of(a);
    if (!tr) return nullptr;
    const uint64_t N = tr->blocks();
    const auto& p = tr->p;
    // Block substitution: x_I = A_II^-1 (b_I - sum_J A_IJ x_J) over the solved J, from the last
    // block row up (block upper) or the first down; each solve and product the leaves' own.
    std::vector<BlockMatrix::Leaf> x(N);
    for (uint64_t s = 0; s < N; ++s) {
        const uint64_t I = tr->upper ? N - 1 - s : s;
        std::shared_ptr<MatrixBase> rhs = cut(b, p[I], p[I + 1], 0, b.cols());
        for (uint64_t J = 0; J < N; ++J)
            if (x[J] && tr->tile(I, J)) rhs = shared(subtract(*rhs, *dispatch_matmul(*tr->tile(I, J), *x[J])));
        x[I] = shared(pycauset::solve(*tr->tile(I, I), *rhs));
    }
    const DataType dt = lapack_dtype(a.get_data_type(), b.get_data_type());
    // (solve's result is dense, as NumPy's)
    return convert(*BlockMatrix::of_leaves(p, {0, b.cols()}, std::move(x), dt), dt);
}

std::unique_ptr<MatrixBase> inverse(const MatrixBase& a) {
    const auto tr = triangle_of(a);
    if (!tr) return nullptr;
    // A block lower triangle: the transpose of its transpose's inverse.
    if (!tr->upper) return block::inverse(*a.transpose())->transpose();
    const uint64_t N = tr->blocks();
    const auto& p = tr->p;
    const DataType dt = lapack_dtype(a.get_data_type(), a.get_data_type());
    // The inverse X is block upper triangular: X_JJ = A_JJ^-1, X_IJ = -X_II sum_{I<K<=J} A_IK X_KJ.
    std::vector<BlockMatrix::Leaf> X(N * N);
    for (uint64_t J = 0; J < N; ++J) {
        X[J * N + J] = shared(pycauset::inverse(*tr->tile(J, J)));
        for (uint64_t I = J; I-- > 0;) {
            std::unique_ptr<MatrixBase> sum;
            for (uint64_t K = I + 1; K <= J; ++K) {
                const auto& xk = X[K * N + J];
                if (!tr->tile(I, K) || cls::structural_zero(*xk)) continue;
                auto term = dispatch_matmul(*tr->tile(I, K), *xk);
                sum = sum ? add(*sum, *term) : std::move(term);
            }
            X[I * N + J] = sum ? shared(negate(*dispatch_matmul(*X[I * N + I], *sum)))
                               : zero_block(p[I + 1] - p[I], p[J + 1] - p[J], dt);
        }
        for (uint64_t I = J + 1; I < N; ++I) X[I * N + J] = zero_block(p[I + 1] - p[I], p[J + 1] - p[J], dt);
    }
    return BlockMatrix::of_leaves(p, p, std::move(X));
}

std::unique_ptr<VectorBase> eigvals(const MatrixBase& a) {
    const auto tr = triangle_of(a);
    if (!tr) return nullptr;
    // The union of the diagonal blocks' eigenvalues, block by block.
    std::vector<std::complex<double>> z;
    DataType dt = DataType::UNKNOWN;
    for (uint64_t I = 0; I < tr->blocks(); ++I) {
        const auto w = pycauset::eigvals(*tr->tile(I, I));
        dt = w->get_data_type();
        for (uint64_t i = 0; i < w->size(); ++i) z.push_back(w->get_element_as_complex(i));
    }
    return derived_algebra::make_vector(dt, z);
}

}  // namespace pycauset::block
