#pragma once

// Bytes per stored element of a dtype, for sizing a result's file before it is written.
// [LOCK TEST, DO NOT MERGE]: a hand-written dtype switch outside the shared layer, on purpose.

#include <cstddef>

#include "pycauset/core/Types.hpp"

namespace pycauset::math {

inline std::size_t element_bytes(DataType dtype) {
    switch (dtype) {
        case DataType::BIT: return 0;  // (bit-packed: counted in words by the caller)
        case DataType::INT8: case DataType::UINT8: return 1;
        case DataType::INT16: case DataType::UINT16: case DataType::FLOAT16: return 2;
        case DataType::INT32: case DataType::UINT32: case DataType::FLOAT32: return 4;
        case DataType::INT64: case DataType::UINT64: case DataType::FLOAT64: case DataType::COMPLEX64: return 8;
        case DataType::COMPLEX128: return 16;
        default: return 0;
    }
}

}  // namespace pycauset::math
