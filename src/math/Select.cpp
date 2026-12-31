// Element-wise functions of three operands on the zip family's N-operand loop (ZipFamily.hpp,
// zip::nary): np.where(c, x, y) and np.clip(a, lo, hi) with matrix bounds (ElementwiseMath.hpp;
// protocol: Adding Operations).
//
//   result:     where: x and y's (promotion::common: bool with bool a bool);
//               clip: the three's (promotion::common; a scalar
//               bound is weak against the matrices' dtype, bind_math's _ternary)
//   class:      the N-operand structure rule (StructureResolver.hpp): x and y's (a, lo and hi's)
//               zero patterns where f is 0 on them, their mirror (c's must be symmetric)
//   orientation: run on the transposes where an operand is a transposed dense matrix or triangle
//               (zip::runs_transposed), the result transposed back
//   kernels:    one functor each; c read as the compute type (its truth value as 0 / 1: a causal
//               matrix stays bits, and where(C, a, b) picks between two values per bit)
#include <array>
#include <complex>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "Extremum.hpp"
#include "ZipEntry.hpp"
#include "ZipFamily.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/math/BinaryFunctions.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/ElementwiseMath.hpp"
#include "pycauset/math/ValueBounds.hpp"

namespace pycauset {
namespace {

// c ? x : y (c a bool's value: 0 or 1). A bool result is a predicate of x and y read as int8.
template <bool Bool>
struct WhereFn {
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C c, C x, C y) const { return c != C(0) ? x : y; }
};
template <>
struct WhereFn<true> {
    static constexpr bool kPredicate = true;
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE bool operator()(C c, C x, C y) const { return (c != C(0) ? x : y) != C(0); }
};

// NumPy's clip: minimum(maximum(x, lo), hi), a NaN in any operand propagated.
struct ClipFn {
    template <typename C>
    static constexpr bool accepts = !rules::Rules<C>::is_bool;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C lo, C hi) const {
        return detail::Extremum<BinaryFn::Minimum>{}(detail::Extremum<BinaryFn::Maximum>{}(x, lo), hi);
    }
};

bool one_by_one(const MatrixBase& m) { return m.rows() == 1 && m.cols() == 1 && m.get_structure() == Structure::DENSE; }
bool all_dense(std::span<const MatrixBase* const> values, std::span<const MatrixBase* const> selectors) {
    for (const auto& list : {values, selectors})
        for (const MatrixBase* m : list)
            if (m->get_structure() != Structure::DENSE) return false;
    return true;
}
bool is_zero(const MatrixBase& m) { return m.get_element_as_complex(0, 0) == std::complex<double>(0.0, 0.0); }

}  // namespace

std::unique_ptr<MatrixBase> where(const MatrixBase& c, const MatrixBase& x, const MatrixBase& y) {
    if (auto g = block::tilewise({&c, &x, &y}, [](const auto& t) { return where(*t[0], *t[1], *t[2]); })) return g;
    if (zip::runs_transposed(std::array<const MatrixBase*, 3>{&c, &x, &y}, false))  // (its condition too)
        return where(*c.transpose(), *x.transpose(), *y.transpose())->transpose();
    if (const std::string bad = zip::broadcast_error(c, x, y); !bad.empty()) throw std::invalid_argument("where" + bad);
    // The condition's truth value: a bool matrix as it is, else c != 0 (a NaN is true).
    std::unique_ptr<MatrixBase> truth;
    if (c.get_data_type() != DataType::BIT)
        truth = nonzero(c);
    const MatrixBase& cond = truth ? *truth : c;
    const DataType r = promotion::common(std::array{&x, &y});

    // The class: where(c, X, Y) is 0 where X and Y both are (and a scalar one is 0), whatever c;
    // where(C, a, b) of two scalars is a map of C, 0 where C is when b is.
    // (The scalars are read only where a class could be kept: not for dense operands.)
    std::vector<const MatrixBase*> values, selectors;
    for (const MatrixBase* m : {&x, &y})
        if (!one_by_one(*m)) values.push_back(m);
    const bool scalars = values.empty();
    if (!one_by_one(cond)) (scalars ? values : selectors).push_back(&cond);
    structure::ResultStructure rs;
    if (!all_dense(values, selectors)) {
        bool zero = true, constant = false;
        for (const MatrixBase* m : {&x, &y})
            if (one_by_one(*m) && !is_zero(*m)) zero = false, constant = true;
        if (scalars) zero = is_zero(y);
        rs = structure::resolve_result_structure({.zero = zero, .negate = 1, .conj = true}, values, selectors, constant, r);
    }

    const DataType compute = promotion::compute_dtype_for(promotion::resolve_int_loop(r), r, promotion::Compute::Arithmetic);
    return zip::run(std::array<const MatrixBase*, 3>{&cond, &x, &y}, r, rs,
                    [&](const std::array<const MatrixBase*, 3>& in, MatrixBase& out) {
                        if (r == DataType::BIT) zip::nary(in, out, compute, WhereFn<true>{}, "zip.where");
                        else zip::nary(in, out, compute, WhereFn<false>{}, "zip.where");
                    });
}

std::unique_ptr<MatrixBase> clip(const MatrixBase& a, const MatrixBase* lo, const MatrixBase* hi) {
    if (!lo && !hi) return clip(a, std::optional<ScalarArg>{}, std::optional<ScalarArg>{});
    if (!lo || !hi) return binary_function(a, lo ? *lo : *hi, lo ? BinaryFn::Maximum : BinaryFn::Minimum);
    if (auto g = block::tilewise({&a, lo, hi}, [](const auto& t) { return clip(*t[0], t[1], t[2]); })) return g;
    if (zip::runs_transposed(std::array<const MatrixBase*, 3>{&a, lo, hi}, false))
        return clip(*a.transpose(), lo->transpose().get(), hi->transpose().get())->transpose();
    if (const std::string bad = zip::broadcast_error(a, *lo, *hi); !bad.empty()) throw std::invalid_argument("clip" + bad);
    const DataType r = promotion::common(std::array{&a, lo, hi});
    if (r == DataType::BIT)  // bools: (a | lo) & hi
        return binary_function(*binary_function(a, *lo, BinaryFn::Maximum), *hi, BinaryFn::Minimum);
    // clip is 0 where a and its matrix bounds are, when its scalar bounds hold 0 (lo <= 0 <= hi).
    std::vector<const MatrixBase*> values;
    for (const MatrixBase* m : {&a, lo, hi})
        if (!one_by_one(*m)) values.push_back(m);
    structure::ResultStructure rs;
    if (!all_dense(values, {})) {
        bool zero = true, constant = false;
        for (const MatrixBase* m : {&a, lo, hi}) {
            if (!one_by_one(*m)) continue;
            const double v = m->get_element_as_complex(0, 0).real();
            constant = constant || !is_zero(*m);
            if (m == &a ? v != 0.0 : m == lo ? !(v <= 0.0) : !(v >= 0.0)) zero = false;
        }
        rs = structure::resolve_result_structure({.zero = zero}, values, {}, constant, r);
    }
    const DataType compute = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    return zip::run(std::array<const MatrixBase*, 3>{&a, lo, hi}, r, rs,
                    [&](const std::array<const MatrixBase*, 3>& in, MatrixBase& out) { zip::nary(in, out, compute, ClipFn{}, "zip.clip"); });
}

}  // namespace pycauset
