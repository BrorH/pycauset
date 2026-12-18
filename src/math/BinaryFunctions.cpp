// Element-wise functions of two operands (BinaryFunctions.hpp): one entry for every function of the
// table below (protocol: Adding Operations).
//
//   entry:      binary_function(a, b, f); a scalar operand is scalar_operand(a, s), a 1 x 1 matrix
//   result:     NumPy's promotion (promotion::resolve); an integer result widened by value bounds
//               where its exact values need it (INT_MIN // -1, 1 << 40, 3 ** 50), never wrapping
//   class:      the function's algebra (StructureResolver.hpp), which for the divisions depends on
//               the result's kind (0 // 0 is 0 for integers, nan for floats)
//   kernels:    the zip family (ZipDivision.cpp, ZipShiftPower.cpp)
#include "pycauset/math/BinaryFunctions.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "ZipArithmetic.hpp"
#include "ZipEntry.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

namespace pycauset {
namespace {

// How a function's dtype and class are decided: the divisions (no complex loop), the shifts
// (integers only), the power (every dtype).
enum class Rule { Division, Shift, Power };

struct FnInfo {
    BinaryFn fn;
    const char* name;
    Rule rule;
};

constexpr FnInfo kFns[] = {
    {BinaryFn::FloorDivide, "floor_divide", Rule::Division}, {BinaryFn::Remainder, "remainder", Rule::Division},
    {BinaryFn::Fmod, "fmod", Rule::Division},                {BinaryFn::LeftShift, "left_shift", Rule::Shift},
    {BinaryFn::RightShift, "right_shift", Rule::Shift},      {BinaryFn::Power, "power", Rule::Power},
};

const FnInfo& info(BinaryFn f) {
    for (const auto& x : kFns)
        if (x.fn == f) return x;
    throw std::logic_error("binary_function: unknown function");
}

[[noreturn]] void no_loop(BinaryFn f, DataType a, DataType b) {
    throw dtype_error(std::string("ufunc '") + binary_fn_name(f) + "' not supported for the input types (" +
                      dtype_name(a) + ", " + dtype_name(b) + ")");
}

IntRange hull(IntRange x, IntRange y) { return {std::min(x.lo, y.lo), std::max(x.hi, y.hi)}; }

// The exact values f(x, y) takes for x in a, y in b (integer operands); none where the promoted
// dtype holds every result (remainders, right shifts).
std::optional<IntRange> int_result_range(BinaryFn f, IntRange a, IntRange b) {
    switch (f) {
        case BinaryFn::FloorDivide: {
            // y >= 1: between min(lo, 0) and max(hi, 0); y <= -1: between -hi and -lo (and 0);
            // y = 0: 0. INT_MIN // -1 is the one value past the operands' dtype.
            IntRange r{0, 0};
            if (b.hi >= 1) r = hull(r, {std::min<int128>(a.lo, 0), std::max<int128>(a.hi, 0)});
            if (b.lo <= -1) r = hull(r, {std::min<int128>(-a.hi, 0), std::max<int128>(-a.lo, 0)});
            return r;
        }
        case BinaryFn::LeftShift: {
            // x * 2^k for the counts 0..63; others give 0 (NumPy's: the bits shift out).
            IntRange r{0, 0};
            const int128 k0 = std::max<int128>(b.lo, 0), k1 = std::min<int128>(b.hi, 63);
            if (k0 <= k1) {
                const int128 p0 = int128(1) << static_cast<int>(k0), p1 = int128(1) << static_cast<int>(k1);
                r = range_mul(a, {p0, p1});
                if (b.lo < 0 || b.hi > 63) r = hull(r, {0, 0});
            }
            return r;
        }
        case BinaryFn::Power:
            if (b.lo < 0) throw std::invalid_argument("Integers to negative integer powers are not allowed.");
            return range_power(a, b);
        default: return std::nullopt;
    }
}

// The function's algebra for a result of this kind (StructureResolver.hpp).
structure::BinaryAlgebra algebra_of(BinaryFn f, DataType result) {
    const bool exact = is_integer_or_bit(result);
    switch (info(f).rule) {
        // x // 0, x % 0, fmod(x, 0) and 0 // y are 0 for integers; 0 // 0 is nan for floats.
        case Rule::Division: return {.zero = exact, .absorbs = exact};
        // 0 << k is 0, x << 0 is x.
        case Rule::Shift: return {.zero = true, .unit = true};
        default: return {};  // 0 ** 0 is 1
    }
}

void run_kernel(BinaryFn f, const MatrixBase& x, const MatrixBase& y, MatrixBase& out, DataType compute) {
    if (info(f).rule == Rule::Division) detail::zip_division(f, x, y, out, compute);
    else detail::zip_shift_power(f, x, y, out, compute);
}

}  // namespace

std::optional<BinaryFn> binary_fn_by_name(std::string_view name) {
    if (name == "mod") return BinaryFn::Remainder;
    for (const auto& x : kFns)
        if (name == x.name) return x.fn;
    return std::nullopt;
}

const char* binary_fn_name(BinaryFn f) { return info(f).name; }

std::unique_ptr<MatrixBase> binary_function(const MatrixBase& a, const MatrixBase& b, BinaryFn f) {
    if (auto g = block::tilewise({&a, &b}, [&](const auto& t) { return binary_function(*t[0], *t[1], f); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const FnInfo& fi = info(f);
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool exact = is_integer_or_bit(da) && is_integer_or_bit(db);
    if (fi.rule == Rule::Division && (is_complex_dtype(da) || is_complex_dtype(db))) no_loop(f, da, db);
    if (fi.rule == Rule::Shift && !exact) no_loop(f, da, db);
    // Signed with uint64: no dtype of NumPy's holds both (its float64 rounds); as for `+`, the
    // values decide: int64 when both operands' values fit it (DType System.md §5.1).
    const bool mixed = exact && ((da == DataType::UINT64 && is_signed_int_dtype(db)) ||
                                 (db == DataType::UINT64 && is_signed_int_dtype(da)));
    (void)zip::broadcast_shape(a, b, fi.name);

    // NumPy's dtype: the promoted one (bool with bool is int8: NumPy has no bool loop for these).
    DataType r = mixed ? DataType::INT64
                       : promotion::resolve(fi.rule == Rule::Power ? promotion::BinaryOp::ElementwiseMultiply
                                                                   : promotion::BinaryOp::Add,
                                            da, db).result_dtype;
    if (r == DataType::BIT) r = DataType::INT8;
    if (exact && a.rows() * a.cols() > 0 && b.rows() * b.cols() > 0) {
        const auto ra = int_range(a), rb = int_range(b);
        if (!ra || !rb) throw std::logic_error("binary_function: integer range");
        if (mixed && (ra->hi > static_cast<int128>(std::numeric_limits<int64_t>::max()) ||
                      rb->hi > static_cast<int128>(std::numeric_limits<int64_t>::max())))
            throw std::overflow_error(std::string(fi.name) + ": a uint64 value past int64 with a signed operand (convert one operand first)");
        if (const auto range = int_result_range(f, *ra, *rb)) {
            const auto dt = bounded_int_dtype(*range, r);
            // (A uint64 result of signed operands: the loop would read them modulo 2^64.)
            if (!dt || (*dt == DataType::UINT64 && (is_signed_int_dtype(da) || is_signed_int_dtype(db))))
                throw std::overflow_error(std::string(fi.name) + ": integer result does not fit int64 (PyCauset does not wrap)");
            r = *dt;
        }
    }
    const structure::BinaryAlgebra alg = algebra_of(f, r);
    if (zip::runs_transposed(a, b, alg.absorbs)) return binary_function(*a.transpose(), *b.transpose(), f)->transpose();
    const auto rs = zip::result_class(alg, a, b, r, [f](const MatrixBase& x, const MatrixBase& y) { return binary_function(x, y, f); });
    const DataType compute = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    return zip::run(fi.name, a, b, r, rs, [&](const MatrixBase& x, const MatrixBase& y, MatrixBase& out) {
        run_kernel(f, x, y, out, compute);
    });
}

std::unique_ptr<MatrixBase> scalar_operand(const MatrixBase& a, const ScalarArg& s) {
    const DataType ad = a.get_data_type();
    if (s.beyond_64_bits && is_integer_or_bit(ad))
        throw std::overflow_error("Python integer out of bounds for " + std::string(dtype_name(ad)));
    DataType d = promotion::scalar_dtype(ad, s);
    if (s.kind == ScalarArg::Kind::Int && !s.strong && is_integer_or_bit(d)) {
        const auto r = int_range(s);
        const auto w = r ? bounded_int_dtype(*r, d) : std::nullopt;
        if (!w) throw std::overflow_error("Python integer out of bounds for int64 / uint64");
        d = *w;
    }
    auto m = ObjectFactory::create_matrix(1, 1, d, Structure::DENSE, std::string());
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        using R = rules::Rules<T>;
        if constexpr (R::is_bool) {
            static_cast<DenseMatrix<bool>&>(*m).set(0, 0, s.as_complex() != std::complex<double>(0.0, 0.0));
        } else if constexpr (R::is_int) {
            T v{};
            if (s.kind == ScalarArg::Kind::Int) v = s.negative ? static_cast<T>(s.i) : static_cast<T>(s.u);
            else v = static_cast<T>(s.as_complex().real());
            static_cast<DenseMatrix<T>&>(*m).data()[0] = v;
        } else {
            static_cast<DenseMatrix<T>&>(*m).data()[0] = R::from_complex(s.as_complex());
        }
    });
    return m;
}

}  // namespace pycauset
