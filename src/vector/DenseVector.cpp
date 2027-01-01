#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/core/BitWords.hpp"
#include <cstring>
#include <memory>
#include <filesystem>
#include <algorithm>

namespace pycauset {

DenseVector<bool>::DenseVector(key::New made, uint64_t n) : DenseVectorBase(n) {
    new_storage(made, storage_bytes(n), "vector_bit", 8, pycauset::Structure::VECTOR, pycauset::DataType::BIT, n, 1);
}

DenseVector<bool>::DenseVector(uint64_t n, const std::string& file, size_t offset, uint64_t seed, std::complex<double> scalar)
    : DenseVectorBase(n) {
    open_storage(storage_bytes(n), file, 8, pycauset::Structure::VECTOR, pycauset::DataType::BIT, n, 1, offset);
    set_seed(seed);
    set_scalar(scalar);
}

DenseVector<bool>::DenseVector(uint64_t n, std::shared_ptr<MemoryMapper> mapper)
    : DenseVectorBase(n, std::move(mapper), pycauset::Structure::VECTOR, pycauset::DataType::BIT) {}

void DenseVector<bool>::set(uint64_t i, bool value, key::Element) {
    if (i >= n_) throw std::out_of_range("Index out of bounds");
    ensure_unique();  // copy-on-write (and the derived-value cache's invalidation gate)

    put_bit(data(PYCAUSET_RAW), i, value);
}

bool DenseVector<bool>::get(uint64_t i, key::Element) const {
    if (i >= n_) throw std::out_of_range("Index out of bounds");
    return bit_at(data(PYCAUSET_READ), i);
}

double DenseVector<bool>::element_as_double(uint64_t i) const {
    return get(i) ? scalar_.real() : 0.0;
}




} // namespace pycauset
