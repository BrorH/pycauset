#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"

#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cmath>
#include <vector>
#include <type_traits>

namespace pycauset {

template <typename T>
class DiagonalMatrix : public DiagonalMatrixBase {
public:
    // The bytes of a new storage of this class (ObjectFactory::storage_bytes; the constructors' size).
    static uint64_t storage_bytes(uint64_t n, uint64_t, bool = false) { return n * sizeof(T); }
    DiagonalMatrix(uint64_t n, const std::string& backing_file = "")
        : DiagonalMatrixBase(n, pycauset::Structure::DIAGONAL, MatrixTraits<T>::data_type) {
        uint64_t size_in_bytes = storage_bytes(n, n);
        initialize_storage(size_in_bytes, backing_file, 
                         std::string("diagonal_") + pycauset::dtype_name(MatrixTraits<T>::data_type), 
                         sizeof(T),
                         pycauset::Structure::DIAGONAL, 
                         MatrixTraits<T>::data_type,
                         n, n);
    }

    // Constructor for loading with explicit metadata
    DiagonalMatrix(uint64_t n, 
                const std::string& backing_file,
                size_t offset,
                uint64_t seed,
                std::complex<double> scalar,
                bool is_transposed)
        : DiagonalMatrixBase(n, pycauset::Structure::DIAGONAL, MatrixTraits<T>::data_type) {
        
        uint64_t size_in_bytes = storage_bytes(n, n);
        initialize_storage(size_in_bytes, backing_file, 
                         "", 
                         sizeof(T),
                         pycauset::Structure::DIAGONAL, 
                         MatrixTraits<T>::data_type,
                         n, n,
                         offset,
                         false);
        
        set_seed(seed);
        set_scalar(scalar);
        set_transposed(is_transposed);
    }

    DiagonalMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper)
        : DiagonalMatrixBase(n, std::move(mapper), pycauset::Structure::DIAGONAL, MatrixTraits<T>::data_type) {}

    PYCAUSET_DOOR(element) void set(uint64_t i, uint64_t j, T value, key::Element = PYCAUSET_CALLER_ELEMENT) {
        ensure_unique();
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        if (i != j) {
            if (value != T(0)) throw std::invalid_argument("Cannot set off-diagonal element to non-zero");
            return;
        }
        data(PYCAUSET_RAW)[i] = value;
    }

    T get_diagonal(uint64_t i) const {
        if (i >= rows()) throw std::out_of_range("Index out of bounds");
        return data()[i];
    }

    PYCAUSET_DOOR(element) T get(uint64_t i, uint64_t j, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        if (i != j) return T(0);
        return data(PYCAUSET_READ)[i];
    }

    // The view rule lives in math/ViewValue.hpp (one definition).
    PYCAUSET_DOOR(element) double element_as_double(uint64_t i, uint64_t j) const override {
        if constexpr (rules::Rules<T>::kind == rules::Kind::Complex) {
            throw std::runtime_error("Complex matrix does not support get_element_as_double; use get_element_as_complex");
        } else {
            return element_as_complex(i, j).real();
        }
    }

    PYCAUSET_DOOR(element) std::complex<double> element_as_complex(uint64_t i, uint64_t j) const override {
        if (i != j && i < rows() && j < cols()) return {};  // (ViewValue.hpp)
        return view_value(get(i, j), scalar_, is_conjugated());
    }

    PYCAUSET_DOOR(element) void set_element_double(uint64_t i, uint64_t j, double value) override {
        set(i, j, static_cast<T>(value));
    }

    PYCAUSET_DOOR(raw_write) T* data(key::Raw) { return static_cast<T*>(require_mapper()->get_data(PYCAUSET_RAW)); }
    PYCAUSET_DOOR(raw_read) const T* data(key::Read) const { return static_cast<const T*>(require_mapper()->get_data(PYCAUSET_READ)); }

    std::unique_ptr<MatrixBase> multiply_scalar(double factor) const override {
        return scaled_clone(factor);
    }

    std::unique_ptr<MatrixBase> multiply_scalar(int64_t factor) const override {
        return scaled_clone(static_cast<double>(factor));
    }

    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> factor) const override {
        return scaled_clone(factor);
    }



    std::unique_ptr<MatrixBase> transpose() const override {
        // Shares storage (copy-on-write), O(1); the flag matters for windows.
        return transposed_clone();
    }
};

} // namespace pycauset
