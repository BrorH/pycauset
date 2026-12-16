#pragma once

#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/Float16.hpp"
#include <complex>
#include <cstdint>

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
    static constexpr pycauset::DataType data_type = pycauset::DataType::COMPLEX_FLOAT32;
};

template <>
struct MatrixTraits<std::complex<double>> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::COMPLEX_FLOAT64;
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
struct MatrixTraits<pycauset::complex_half> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::COMPLEX_FLOAT16;
};

template <>
struct MatrixTraits<bool> {
    static constexpr pycauset::DataType data_type = pycauset::DataType::BIT;
};

