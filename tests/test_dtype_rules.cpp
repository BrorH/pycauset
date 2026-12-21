// The dtype rulebook (include/pycauset/math/DtypeRules.hpp), once per dtype: each entry against
// the value NumPy gives (numpy 2.x, x86-64), written out here.
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

using pycauset::rules::Kind;
using pycauset::rules::Rules;

namespace {

template <typename T>
class IntRules : public ::testing::Test {};
using IntTypes = ::testing::Types<int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t>;
TYPED_TEST_SUITE(IntRules, IntTypes);

// np.array([max], T) + 1 wraps to min; min - 1 to max; max * 2 is -2 (signed) / max - 1 (unsigned).
TYPED_TEST(IntRules, ArithmeticWraps) {
    using T = TypeParam;
    using R = Rules<T>;
    constexpr T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
    EXPECT_TRUE(R::is_int);
    EXPECT_FALSE(R::is_float);
    EXPECT_EQ(R::add(hi, T(1)), lo);
    EXPECT_EQ(R::sub(lo, T(1)), hi);
    EXPECT_EQ(R::mul(hi, T(2)), std::is_signed_v<T> ? static_cast<T>(-2) : static_cast<T>(hi - 1));
    EXPECT_EQ(R::add(T(3), T(4)), T(7));
    EXPECT_EQ(R::scale_int(hi, 2), R::mul(hi, T(2)));  // a view factor wraps as the product
    EXPECT_FALSE(R::isnan(T(0)));
    EXPECT_TRUE(R::isfinite(hi));
    EXPECT_EQ(R::abs2(T(3)), 9.0);
    EXPECT_TRUE(R::less(T(1), T(2)));
    EXPECT_FALSE(R::less(T(2), T(2)));
    EXPECT_TRUE(R::less_no_nan(T(1), T(2)));
    EXPECT_TRUE(R::less_equal(T(2), T(2)));
    EXPECT_EQ(R::to_complex(T(5)), std::complex<double>(5.0, 0.0));
    EXPECT_THROW(R::div(T(1), T(1)), std::logic_error);  // an integer quotient is not a rule
}

template <typename T>
class RealRules : public ::testing::Test {};
using RealTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RealRules, RealTypes);

TYPED_TEST(RealRules, IeeeAndOrder) {
    using T = TypeParam;
    using R = Rules<T>;
    const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
    EXPECT_TRUE(R::is_real && R::is_float && R::scaled_reads);
    EXPECT_EQ(R::kind, Kind::Real);
    EXPECT_TRUE(R::isnan(nan));
    EXPECT_FALSE(R::isnan(inf));
    EXPECT_EQ(R::div(T(1), T(0)), inf);
    EXPECT_TRUE(std::isnan(R::mul(inf, T(0))));
    EXPECT_FALSE(R::less(nan, T(1)));  // np.float64(nan) < 1 is False
    EXPECT_FALSE(R::isfinite(nan));
    EXPECT_FALSE(R::isfinite(std::numeric_limits<T>::infinity()));
    EXPECT_TRUE(R::isfinite(T(1)));
    EXPECT_FALSE(R::less(T(1), nan));
    EXPECT_EQ(R::abs2(T(-3)), 9.0);
    // The reader's rounding of a scaled view: float32(3e38) * 2 is inf, float64 stays finite.
    EXPECT_EQ(std::isinf(R::scaled(T(3e38), 2.0)), sizeof(T) == 4);
    EXPECT_EQ(R::hermitian_diagonal(T(2), true), T(2));
}

template <typename T>
class ComplexRules : public ::testing::Test {};
using ComplexTypes = ::testing::Types<std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(ComplexRules, ComplexTypes);

TYPED_TEST(ComplexRules, NumpyProductsAndOrder) {
    using T = TypeParam;
    using V = typename T::value_type;
    using R = Rules<T>;
    const V inf = std::numeric_limits<V>::infinity(), nan = std::numeric_limits<V>::quiet_NaN();
    static_assert(std::is_same_v<typename R::Real, V>);
    EXPECT_EQ(R::kind, Kind::Complex);
    EXPECT_FALSE(R::scaled_reads);
    EXPECT_EQ(R::parts, 2u);
    // (inf + 0j) * (2 + 0j) is inf + nan j in NumPy (the plain formula, no Annex G recovery).
    const T p = R::mul(T(inf, 0), T(2, 0));
    EXPECT_EQ(p.real(), inf);
    EXPECT_TRUE(std::isnan(p.imag()));
    // 1 / (-0 + 0j): NumPy's zero-denominator branch, each part over |Re y|: inf + nan j.
    const T q = R::div(T(1, 0), T(-0.0, 0.0));
    EXPECT_EQ(q.real(), inf);
    EXPECT_TRUE(std::isnan(q.imag()));
    EXPECT_EQ(R::div(T(4, 2), T(2, 0)), T(2, 1));
    // Lexicographic order; a nan imaginary part makes the real parts not decide.
    EXPECT_TRUE(R::less(T(1, 5), T(2, 0)));
    EXPECT_TRUE(R::less(T(1, 0), T(1, 1)));
    EXPECT_FALSE(R::less(T(1, nan), T(2, 0)));  // (1 + nan j) < 2 is False
    EXPECT_FALSE(R::isfinite(T(1, std::numeric_limits<typename T::value_type>::infinity())));  // np.isfinite(1 + inf j)
    EXPECT_TRUE(R::isfinite(T(1, 2)));
    EXPECT_TRUE(R::less_equal(T(1, 1), T(1, 1)));
    EXPECT_TRUE(R::less_no_nan(T(1, 5), T(2, 0)));
    EXPECT_FALSE(R::less_no_nan(T(1, 1), T(1, 1)));
    EXPECT_TRUE(R::isnan(T(0, nan)));
    EXPECT_EQ(R::abs2(T(3, 4)), 25.0);
    EXPECT_EQ(R::hermitian_diagonal(T(3, 4), false), T(3, 0));
    EXPECT_EQ(R::hermitian_diagonal(T(3, 4), true), T(0, 4));
    EXPECT_EQ(R::real(T(3, 4)), V(3));
}

TEST(BoolRules, Kind) {
    using R = Rules<bool>;
    EXPECT_TRUE(R::is_bool);
    EXPECT_FALSE(R::is_int || R::is_float);
    EXPECT_EQ(R::abs2(true), 1.0);
    EXPECT_EQ(R::scale_int(true, 5), true);  // bits carry no integer factor
}

TEST(HalfRules, StorageKinds) {
    EXPECT_EQ(Rules<pycauset::float16_t>::kind, Kind::Real);
    EXPECT_EQ(Rules<pycauset::complex_half>::kind, Kind::Complex);
    static_assert(std::is_same_v<Rules<pycauset::complex_half>::Real, pycauset::float16_t>);
}

}  // namespace

// The element width the rulebook states for each dtype (the size check of a new storage,
// PersistentObject.cpp) is the width of the element type visit_dtype gives it: a dtype added to
// one and not the other fails here.
TEST(DtypeRules, ElementBitsMatchTheElementTypes) {
    using pycauset::DataType;
    for (DataType d : {DataType::BIT, DataType::INT8, DataType::INT16, DataType::INT32, DataType::INT64,
                       DataType::UINT8, DataType::UINT16, DataType::UINT32, DataType::UINT64,
                       DataType::FLOAT16, DataType::FLOAT32, DataType::FLOAT64, DataType::COMPLEX_FLOAT16,
                       DataType::COMPLEX_FLOAT32, DataType::COMPLEX_FLOAT64}) {
        const int stored = pycauset::visit_dtype(d, [](auto tag) {
            using T = typename decltype(tag)::type;
            return std::is_same_v<T, bool> ? 1 : static_cast<int>(8 * sizeof(T));
        });
        EXPECT_EQ(pycauset::rules::element_bits(d), stored) << pycauset::dtype_name(d);
    }
    EXPECT_EQ(pycauset::rules::element_bits(DataType::UNKNOWN), 0);
}
