#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"
#include "pycauset/core/BitWords.hpp"

#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cmath>
#include <vector>
#include <type_traits>
#include <bit>

namespace pycauset::io {
// Values [0, n) of `v` (numbers, not bits; each written once): put(f, out, i0, i1) writes those of [i0, i1) at out, on
// any thread, through v's stored-data object (core/Stored.hpp; defined in Stored.cpp).
void fill_values(VectorBase& v, const void* f, void (*put)(const void* f, char* out, uint64_t i0, uint64_t i1));
}  // namespace pycauset::io

namespace pycauset {

template <typename T>
class DenseVector : public DenseVectorBase {
public:
    // The bytes of a new storage of this class (ObjectFactory::storage_bytes; the constructors' size).
    static uint64_t storage_bytes(uint64_t n) { return n * sizeof(T); }

    // New storage (the plan's to make: key::New).
    DenseVector(key::New made, uint64_t n) : DenseVectorBase(n) {
        new_storage(made, storage_bytes(n), std::string("vector_") + pycauset::dtype_name(MatrixTraits<T>::data_type), sizeof(T),
                    pycauset::Structure::VECTOR, MatrixTraits<T>::data_type, n, 1);
    }

    // The storage in a file, with the view saved beside it.
    DenseVector(uint64_t n, const std::string& file, size_t offset, uint64_t seed, std::complex<double> scalar)
        : DenseVectorBase(n) {
        open_storage(storage_bytes(n), file, sizeof(T), pycauset::Structure::VECTOR, MatrixTraits<T>::data_type, n, 1, offset);
        set_seed(seed);
        set_scalar(scalar);
    }

    DenseVector(uint64_t n, std::shared_ptr<MemoryMapper> mapper)
        : DenseVectorBase(n, std::move(mapper), pycauset::Structure::VECTOR, MatrixTraits<T>::data_type) {}

    PYCAUSET_DOOR(element) void set(uint64_t i, T value, key::Element = PYCAUSET_CALLER_ELEMENT) {
        ensure_unique();
        if (i >= n_) throw std::out_of_range("Index out of bounds");
        data(PYCAUSET_RAW)[i] = value;
    }

    // Every element i = f(i) as a T, through the sink (core/Stored.hpp) in chunks, several threads at once:
    // f keeps no state between elements (converted here: in a
    // visitor's lambda, a lambda that names the visitor's T is read wrongly by MSVC).
    template <typename F>
    void fill(const F& f) {
        io::fill_values(*this, &f, [](const void* g, char* out, uint64_t i0, uint64_t i1) {
            for (uint64_t i = i0; i < i1; ++i) reinterpret_cast<T*>(out)[i - i0] = static_cast<T>((*static_cast<const F*>(g))(i));
        });
    }

    PYCAUSET_DOOR(element) T get(uint64_t i, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        if (i >= n_) throw std::out_of_range("Index out of bounds");
        return data(PYCAUSET_READ)[i];
    }

    PYCAUSET_DOOR(element) double element_as_double(uint64_t i) const override {
        if constexpr (rules::Rules<T>::kind == rules::Kind::Complex) {
            throw std::runtime_error("Complex vector does not support get_element_as_double; use get_element_as_complex");
        }
        return view_value(get(i), scalar_, is_conjugated()).real();  // the one view rule (ViewValue.hpp)
    }

    PYCAUSET_DOOR(element) std::complex<double> element_as_complex(uint64_t i) const override {
        return view_value(get(i), scalar_, is_conjugated());  // the one view rule (ViewValue.hpp)
    }

    PYCAUSET_DOOR(raw_write) T* data(key::Raw) { return static_cast<T*>(require_mapper()->get_data(PYCAUSET_RAW)); }
    PYCAUSET_DOOR(raw_read) const T* data(key::Read) const { return static_cast<const T*>(require_mapper()->get_data(PYCAUSET_READ)); }




};

template <>
class DenseVector<bool> : public DenseVectorBase {
public:
    // The bytes of a new storage of this class: padded to 64 bytes like a bit-matrix row, so the vector is also a
    // 1 x n bit matrix over the same storage (math/VectorOps.hpp).
    static uint64_t storage_bytes(uint64_t n) { return (words_of(n) * 8 + 63) & ~63ULL; }

    // New storage (the plan's to make: key::New).
    DenseVector(key::New made, uint64_t n);

    // The storage in a file, with the view saved beside it.
    DenseVector(uint64_t n, const std::string& file, size_t offset, uint64_t seed, std::complex<double> scalar);

    DenseVector(uint64_t n, std::shared_ptr<MemoryMapper> mapper);

    PYCAUSET_DOOR(element) void set(uint64_t i, bool value, key::Element = PYCAUSET_CALLER_ELEMENT);
    // (f: the value of each place, or all of them, a byte each.)
    template <typename F>
    void fill(const F& f) {
        ensure_unique();
        uint64_t* const w = data(PYCAUSET_RAW);
        bool x[64];
        for (uint64_t q = 0; q < words_of(n_); ++q) {
            const uint64_t m = std::min<uint64_t>(64, n_ - 64 * q);
            if constexpr (std::is_convertible_v<F, const bool*>) {
                w[q] = pack_bytes(f + 64 * q, m);
            } else {
                for (uint64_t k = 0; k < m; ++k) x[k] = f(64 * q + k);
                w[q] = pack_bytes(x, m);
            }
        }
    }
    PYCAUSET_DOOR(element) bool get(uint64_t i, key::Element = PYCAUSET_CALLER_ELEMENT) const;
    PYCAUSET_DOOR(element) double element_as_double(uint64_t i) const override;

    PYCAUSET_DOOR(raw_read) const uint64_t* data(key::Read) const { return static_cast<const uint64_t*>(require_mapper()->get_data(PYCAUSET_READ)); }
    PYCAUSET_DOOR(raw_write) uint64_t* data(key::Raw) { return static_cast<uint64_t*>(require_mapper()->get_data(PYCAUSET_RAW)); }

    
};

} // namespace pycauset
