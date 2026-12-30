#pragma once

#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/Float16.hpp"
#include <complex>
#include <cstdint>
#include <type_traits>

template <typename T>
struct MatrixTraits;

template <>
struct MatrixTraits<double> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::FLOAT64;
};

template <>
struct MatrixTraits<float> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::FLOAT32;
};

template <>
struct MatrixTraits<pycauset::float16_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::FLOAT16;
};

template <>
struct MatrixTraits<std::complex<float>> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::COMPLEX64;
};

template <>
struct MatrixTraits<std::complex<double>> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::COMPLEX128;
};

template <>
struct MatrixTraits<int32_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::INT32;
};

template <>
struct MatrixTraits<int16_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::INT16;
};

template <>
struct MatrixTraits<int8_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::INT8;
};

template <>
struct MatrixTraits<int64_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::INT64;
};

template <>
struct MatrixTraits<uint8_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::UINT8;
};

template <>
struct MatrixTraits<uint16_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::UINT16;
};

template <>
struct MatrixTraits<uint32_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::UINT32;
};

template <>
struct MatrixTraits<uint64_t> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::UINT64;
};

template <>
struct MatrixTraits<bool> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::BIT;
};

namespace pycauset {

// The element type of a visitor's or a reader's static type: every class is C<T>. Read off the type, never
// by asking what get(0, 0) returns: that names a single value's read (key::Element) where none is made, and
// VS 2022 fails on the key's default argument in a generic lambda.
template <typename C>
struct ElementOf;
template <template <typename> class C, typename T>
struct ElementOf<C<T>> {
    using type = T;
};
template <typename C>
using element_t = typename ElementOf<std::remove_cvref_t<C>>::type;

}  // namespace pycauset
