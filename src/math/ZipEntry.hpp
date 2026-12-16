// Internal to src/math: the steps every operation of two operands on the zip family (ZipFamily.hpp:
// + - * /, comparisons, & | ^) takes the same way: NumPy's broadcast, the orientation rule, the
// result's class from the operation's algebra (StructureResolver.hpp), the result created and the
// operands as the family reads them. An entry adds only its dtype and its O(1) rules.
#pragma once

#include "pycauset/core/ClassQuestions.hpp"
#include <complex>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "Pattern.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset::zip {

// NumPy's broadcast of two 2-D shapes: equal axes, or one of them 1 (then the other, 0 included).
// Its ValueError otherwise, after the operation's name.
inline std::pair<uint64_t, uint64_t> broadcast_shape(const MatrixBase& a, const MatrixBase& b, const char* name) {
    const uint64_t ar = a.rows(), ac = a.cols(), br = b.rows(), bc = b.cols();
    bool ok = true;
    auto dim = [&ok](uint64_t x, uint64_t y) -> uint64_t {
        if (x == y || y == 1) return x;
        if (x == 1) return y;
        ok = false;
        return 0;
    };
    const uint64_t rr = dim(ar, br), rc = dim(ac, bc);
    if (!ok)
        throw std::invalid_argument(std::string(name) + ": operands could not be broadcast together with shapes (" +
                                    std::to_string(ar) + "," + std::to_string(ac) + ") and (" + std::to_string(br) +
                                    "," + std::to_string(bc) + ")");
    return {rr, rc};
}

// The orientation rule: f(A^T, B^T) = f(A, B)^T. True when the entry should run on the transposes
// and return the result transposed (an O(1) view): some operand is a transposed dense or triangular
// matrix (read in storage order once flipped; a lower triangle becomes the upper one the structure
// rule knows) and no operand loses by the flip: an upper triangle (its structure) or another
// untransposed matrix (read across its rows). Diagonals, identities and dense rows, columns and
// 1 x 1 operands read the same either way. `absorbs` (f(0, y) = f(x, 0) = 0): a lower triangle
// keeps the result lower whatever the other operand is. No windows.
inline bool runs_transposed(const MatrixBase& a, const MatrixBase& b, bool absorbs) {
    if (a.is_subview() || b.is_subview()) return false;
    auto tri = [](const MatrixBase& m) { return m.get_structure() == Structure::TRIANGULAR; };
    auto neutral = [](const MatrixBase& m) {
        const Structure s = m.get_structure();
        return s == Structure::DIAGONAL || s == Structure::IDENTITY ||
               (s == Structure::DENSE && (m.rows() == 1 || m.cols() == 1));
    };
    auto flips = [&](const MatrixBase& m) {
        return !neutral(m) && m.is_transposed() && (m.get_structure() == Structure::DENSE || tri(m));
    };
    if (!flips(a) && !flips(b)) return false;
    const bool lower = (flips(a) && tri(a)) || (flips(b) && tri(b));
    auto ok = [&](const MatrixBase& m) { return neutral(m) || m.is_transposed() || (!tri(m) && absorbs && lower); };
    return ok(a) && ok(b);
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
    const bool zero_pattern = xs == Structure::TRIANGULAR || xs == Structure::DIAGONAL || xs == Structure::IDENTITY;
    pattern::Algebra g{};  // (f(0, k) decides only a zero pattern's class: a symmetric x stays symmetric)
    if (sb && f.unit && b.get_element_as_complex(0, 0) == z0) {
        g = {.zero = true, .parity = 1, .conj = true};  // x op 0 is x
    } else if (f.absorbs) {
        g = {.zero = true};  // f(0, k) = 0 for every k
    } else if (zero_pattern) {
        const auto zero = ObjectFactory::create_matrix(1, 1, x.get_data_type(), Structure::DENSE, std::string());
        g = {.zero = (sa ? at(a, *zero) : at(*zero, b))->get_element_as_complex(0, 0) == z0};
    }
    const Structure st = pattern::unary_result(x, g, result);
    if (!structure::writable(st, result)) return {};
    return {st, st == Structure::TRIANGULAR && static_cast<const TriangularMatrixBase&>(x).has_diagonal()};
}

// An operand as the kernels see it: the original, or a copy it owns.
class Operand {
public:
    Operand(const MatrixBase& original, std::unique_ptr<MatrixBase> copy)
        : m_(copy ? copy.get() : &original), held_(std::move(copy)) {}
    const MatrixBase& operator*() const { return *m_; }

private:
    const MatrixBase* m_;
    std::unique_ptr<MatrixBase> held_;
};

// An operand as the family reads it: a transposed view over causal bits not materialized (k * C^T,
// (C + C^T)^T ...) packed first, one parallel pass (the family reads a view's bits along its own
// rows); anything else as it is (the reader applies windows, transposition, factors, conjugation).
inline Operand operand(const MatrixBase& m) {
    std::unique_ptr<MatrixBase> held;
    if (m.is_transposed() && m.get_structure() != Structure::DENSE)  // (a view over bits is never dense)
        if (const auto* v = cls::bit_view(m); v && !v->is_materialized()) held = v->materialized_copy();
    return Operand(m, std::move(held));
}

// The result of `name` created (the broadcast shape, `result` dtype, class rs, in `file` or new
// storage) and the family run into it: kernel(a, b, out) with the operands as it reads them. The
// family writes every class but an identity completely (a bool result's dense or triangular words
// with their padding; not its bool diagonal's bytes): those are not zeroed first.
template <typename Kernel>
std::unique_ptr<MatrixBase> run(const char* name, const MatrixBase& a, const MatrixBase& b, DataType result,
                                structure::ResultStructure rs, const std::string& file, Kernel&& kernel) {
    const auto [rows, cols] = broadcast_shape(a, b, name);
    std::unique_ptr<MatrixBase> out;
    {
        const Structure st = rs.structure;
        const bool whole = result == DataType::BIT ? st == Structure::DENSE || st == Structure::TRIANGULAR
                                                   : st != Structure::IDENTITY;
        std::optional<UninitializedStorage> u;
        if (whole && file.empty()) u.emplace();
        out = ObjectFactory::create_matrix(rows, cols, result, st, file, MatrixOptions{rs.has_diagonal});
    }
    const Operand oa = operand(a), ob = operand(b);
    kernel(*oa, *ob, *out);
    return out;
}

}  // namespace pycauset::zip
