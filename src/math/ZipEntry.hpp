// Internal to src/math: the steps every operation of two operands on the zip family (ZipFamily.hpp:
// + - * /, comparisons, & | ^) takes the same way: NumPy's broadcast, the orientation rule, the
// result's class from the operation's algebra (StructureResolver.hpp), the result created and the
// operands as the family reads them. An entry adds only its dtype and its O(1) rules.
#pragma once

#include "pycauset/core/ClassQuestions.hpp"
#include <array>
#include <complex>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycauset/math/EntryPlan.hpp"
#include "Pattern.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset::zip {

// NumPy's broadcast of 2-D shapes: equal axes, or some of them 1 (then the others', 0 included);
// none where they do not broadcast.
template <size_t N>
std::optional<std::pair<uint64_t, uint64_t>> broadcast_shape(const std::array<const MatrixBase*, N>& in) {
    uint64_t r = 1, c = 1;
    bool ok = true;
    auto dim = [&ok](uint64_t x, uint64_t y) -> uint64_t {
        if (x == y || y == 1) return x;
        if (x == 1) return y;
        ok = false;
        return x;
    };
    for (const MatrixBase* m : in) r = dim(r, m->rows()), c = dim(c, m->cols());
    if (!ok) return std::nullopt;
    return std::pair{r, c};
}
template <typename... M>
bool broadcasts(const M&... m) {
    return broadcast_shape(std::array<const MatrixBase*, sizeof...(M)>{&m...}).has_value();
}
// NumPy's ValueError text for operands that do not broadcast (the entry puts its name before it).
template <typename... M>
std::string broadcast_error(const M&... m) {
    const std::array<const MatrixBase*, sizeof...(M)> in{&m...};
    std::string shapes;
    for (size_t q = 0; q < in.size(); ++q)
        shapes += std::string(q == 0 ? "" : q + 1 == in.size() ? " and " : ", ") + "(" + std::to_string(in[q]->rows()) + "," +
                  std::to_string(in[q]->cols()) + ")";
    return ": operands could not be broadcast together with shapes " + shapes;
}

// The orientation rule: f(A^T, B^T) = f(A, B)^T. True when the entry should run on the transposes
// and return the result transposed (an O(1) view): some operand is a transposed dense or triangular
// matrix (read in storage order once flipped; a lower triangle becomes the upper one the structure
// rule knows) and no operand loses by the flip: an upper triangle (its structure) or another
// untransposed matrix (read across its rows). Diagonals, identities and dense rows, columns and
// 1 x 1 operands read the same either way. `absorbs` (f(0, y) = f(x, 0) = 0): a lower triangle
// keeps the result lower whatever the other operand is. No windows. Any number of operands (where,
// clip: a condition y != 0 of a transposed y is a transposed bool matrix, read across its bits).
template <size_t N>
bool runs_transposed(const std::array<const MatrixBase*, N>& in, bool absorbs) {
    auto tri = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR; };
    auto neutral = [](const MatrixBase& m) {
        const Structure s = m.get_structure();
        return is_diagonal_family(s) ||
               (s == Structure::DENSE && (m.rows() == 1 || m.cols() == 1));
    };
    auto flips = [&](const MatrixBase& m) {
        return !neutral(m) && m.is_transposed() && (m.get_structure() == Structure::DENSE || tri(m));
    };
    bool any = false, lower = false;
    for (const MatrixBase* m : in) {
        if (m->is_subview()) return false;
        any = any || flips(*m), lower = lower || (flips(*m) && tri(*m));
    }
    if (!any) return false;
    for (const MatrixBase* m : in)
        if (!(neutral(*m) || m->is_transposed() || (!tri(*m) && absorbs && lower))) return false;
    return true;
}
inline bool runs_transposed(const MatrixBase& a, const MatrixBase& b, bool absorbs) {
    return runs_transposed(std::array<const MatrixBase*, 2>{&a, &b}, absorbs);
}

// The class of f(a, b) as `result`. Operands of one square shape: by f's algebra. A 1 x 1 operand k
// against a square x: f(x, k) is a map of x alone (Pattern.hpp's unary rule), which keeps x's
// zeros (a triangle, a diagonal) where f(0, k) = 0 and a symmetric x symmetric; x op 0 for an f with
// 0 as its unit is x, every class kept. `at` runs the operation on two 1 x 1 operands (f(0, k)
// from a 1 x 1 zero).
template <typename At>
structure::ResultStructure result_class(const structure::BinaryAlgebra& f, const MatrixBase& a, const MatrixBase& b,
                                        DataType result, At at) {
    auto scalar = [](const MatrixBase& m) { return m.rows() == 1 && m.cols() == 1 && m.get_structure() == Structure::DENSE; };
    const bool sa = scalar(a), sb = scalar(b);
    if (sa == sb) return structure::resolve_result_structure(f, a, b, result);
    const MatrixBase& x = sa ? b : a;
    if (x.get_structure() == Structure::DENSE || x.is_subview() || x.rows() != x.cols() ||
        (x.is_transposed() && x.get_structure() == Structure::TRIANGULAR))
        return {};  // (a dense x: nothing to keep, and no f(0, k) to compute)
    constexpr std::complex<double> z0(0.0, 0.0);
    const Structure xs = x.get_structure();
    const bool zero_pattern = xs == Structure::TRIANGULAR || is_diagonal_family(xs);
    pattern::Algebra g{};  // (f(0, k) decides only a zero pattern's class: a symmetric x stays symmetric)
    if (sb && f.unit && b.get_element_as_complex(0, 0) == z0) {
        g = {.zero = true, .parity = 1, .conj = true};  // x op 0 is x
    } else if (f.absorbs) {
        g = {.zero = true};  // f(0, k) = 0 for every k
    } else if (zero_pattern && x.rows() > 1) {  // (a 1 x 1 x has no zeros beside its value: 0 - k is not in the result, and may not fit it)
        const auto zero = ObjectFactory::create_matrix(1, 1, x.get_data_type(), Structure::DENSE, std::string());
        // (A question, not the call's result: a 1 x 1 destination (D += T of 1 x 1 operands, a
        // grid product's 1 x 1 sum) is not written by it. It took D and the call's own result
        // was another object: catalog 626.)
        const core::Destination::Aside not_the_result;
        g = {.zero = (sa ? at(a, *zero) : at(*zero, b))->get_element_as_complex(0, 0) == z0};
    }
    const Structure st = pattern::unary_result(x, g, result);
    if (!structure::writable(st, result)) return {};
    return {st, st == Structure::TRIANGULAR && cls::stored_diagonal(x)};
}

// An operand as the kernels see it: the original, or a copy it owns.
class ReadOperand {
public:
    ReadOperand(const MatrixBase& original, std::unique_ptr<MatrixBase> copy)
        : m_(copy ? copy.get() : &original), held_(std::move(copy)) {}
    const MatrixBase& operator*() const { return *m_; }

private:
    const MatrixBase* m_;
    std::unique_ptr<MatrixBase> held_;
};

// An operand as the family reads it, anything as it is (the reader applies windows, transposition,
// factors, conjugation) but two kinds of bool storage, packed first in one parallel pass:
// - a transposed view over causal bits not materialized (k * C^T, (C + C^T)^T ...): the family
//   reads a view's bits along its own rows;
// - a whole bool symmetric matrix (a byte an element) under a dense result, the other operand not
//   symmetric (no mirrored result): its bits (values::bit_words, 0.5 ms at n = 2000) under its
//   view, so the family reads two values picked by a bit. Read as bytes, the lower half gathered
//   down columns, S | row took 3 ms at n = 2000, NumPy 0.4.
// (`mirrored`: every other operand is a whole symmetric matrix or a 1 x 1 constant.)
inline ReadOperand operand(const MatrixBase& m, bool mirrored, Structure result) {
    std::unique_ptr<MatrixBase> held;
    if (m.is_transposed() && m.get_structure() != Structure::DENSE)  // (a view over bits is never dense)
        if (const auto* v = cls::bit_view(m); v && !v->is_materialized()) held = v->materialized_copy();
    if (result == Structure::DENSE && m.get_structure() == Structure::SYMMETRIC && m.get_data_type() == DataType::BIT &&
        !m.is_subview() && !mirrored) {
        auto plain = m.view_clone();  // the stored values: the view goes on the bits
        plain->set_scalar(1.0);
        plain->set_conjugated(false);
        auto bits = std::make_unique<DenseMatrix<bool>>(m.rows(), m.cols(), std::string());
        values::bit_words(*plain, *bits);
        bits->set_scalar(m.get_scalar());
        bits->set_conjugated(m.is_conjugated());
        held = std::move(bits);
    }
    return ReadOperand(m, std::move(held));
}

// The result created (the broadcast shape, `result` dtype, class rs, in new storage) and
// the family run into it: kernel(operands, out) with the operands as it reads them. The family
// writes every class but an identity completely (a bool result's dense or triangular words with
// their padding; not its bool diagonal's bytes): those are not zeroed first. `may_fail`: the kernel may find
// that the result fits no dtype, so it writes beside an out= matrix, not into it.
template <size_t N, typename Kernel>
std::unique_ptr<MatrixBase> run(const std::array<const MatrixBase*, N>& in, DataType result,
                                structure::ResultStructure rs, Kernel&& kernel, bool may_fail = false) {
    const auto shape = broadcast_shape(in);
    if (!shape) throw std::logic_error("zip::run: operands that do not broadcast (the entry checks them)");
    const auto [rows, cols] = *shape;
    uint64_t work = 0;  // what the walk holds of the operands' files
    for (const MatrixBase* m : in) work += band_walk_bytes(*m);
    const core::Plan plan = entry_plan(in, result_bytes_of(rows, cols, result, rs.structure), true, work, Work::wanted);
    std::optional<core::Destination::Aside> aside;
    if (may_fail) aside.emplace();
    std::unique_ptr<MatrixBase> out;
    {
        const Structure st = rs.structure;
        const bool whole = result == DataType::BIT ? st == Structure::DENSE || st == Structure::TRIANGULAR
                                                   : st != Structure::IDENTITY;
        out = core::Destination::take(rows, cols, result, st, rs.has_diagonal, whole, in);  // A += x, out=
        std::optional<UninitializedStorage> u;
        if (whole) u.emplace();
        if (!out) out = ObjectFactory::create_matrix(rows, cols, result, st, "", MatrixOptions{rs.has_diagonal});
    }
    // (A 1 x 1 constant is symmetric too: the family mirrors `~S`, `S ^ True` as it mirrors `S & S`,
    // ZipFamily.hpp's `symmetric`. Not counted, ~S wrote S out as bits first: catalog 599.)
    auto whole_symmetric = [](const MatrixBase* m) {
        return (m->rows() == 1 && m->cols() == 1) || (m->get_structure() == Structure::SYMMETRIC && !m->is_subview());
    };
    std::vector<ReadOperand> ops;
    ops.reserve(N);
    std::array<const MatrixBase*, N> read;
    for (size_t q = 0; q < N; ++q) {
        bool mirrored = true;
        for (size_t p = 0; p < N; ++p) mirrored = mirrored && (p == q || whole_symmetric(in[p]));
        ops.push_back(operand(*in[q], mirrored, rs.structure));
        read[q] = &*ops.back();
    }
    kernel(read, *out);
    return out;
}
template <typename Kernel>
std::unique_ptr<MatrixBase> run(const MatrixBase& a, const MatrixBase& b, DataType result,
                                structure::ResultStructure rs, Kernel&& kernel, bool may_fail = false) {
    return run(std::array<const MatrixBase*, 2>{&a, &b}, result, rs,
               [&](const std::array<const MatrixBase*, 2>& x, MatrixBase& out) { kernel(*x[0], *x[1], out); }, may_fail);
}

}  // namespace pycauset::zip
