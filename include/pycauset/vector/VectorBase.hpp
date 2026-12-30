#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/AccessCounter.hpp"

#include <cstdint>
#include <complex>
#include <memory>
#include <stdexcept>
#include <string>

#include "pycauset/core/PersistentObject.hpp"

namespace pycauset {

class VectorBase : public PersistentObject {
public:
    explicit VectorBase(uint64_t n);

    VectorBase(uint64_t n, 
               std::shared_ptr<::MemoryMapper> mapper,
               pycauset::Structure structure,
               pycauset::DataType data_type);

    VectorBase(uint64_t n, 
               uint64_t size_in_bytes, 
               const std::string& backing_file, 
               const std::string& default_prefix, 
               pycauset::Structure structure, 
               pycauset::DataType data_type);

    VectorBase(uint64_t n, 
               uint64_t size_in_bytes, 
               const std::string& backing_file, 
               size_t offset,
               uint64_t seed,
               std::complex<double> scalar,
               pycauset::Structure structure, 
               pycauset::DataType data_type);

    virtual ~VectorBase() = default;

    std::unique_ptr<PersistentObject> clone() const override;

    uint64_t size() const { return n_; }

    // A vector has no orientation, as NumPy's 1-d arrays (v.T is v; a row is a 1 x n matrix).
    // Hides PersistentObject's setter: every vector is made through it, so a transposed one (from
    // a file or pickle saved before, or a kernel that would make one) is refused, not read.
    void set_transposed(bool transposed) {
        if (transposed)
            throw std::invalid_argument("a vector has no orientation (v.T is v, as NumPy's): a transposed vector, "
                                        "saved before this change, is not read; a row is a 1 x n matrix");
    }

    // Generic per-element access; see MatrixBase (counted wrappers over element_* virtuals).
    PYCAUSET_DOOR(element) double get_element_as_double(uint64_t i, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        access_counter::hit();
        return element_as_double(i);
    }
    PYCAUSET_DOOR(element) std::complex<double> get_element_as_complex(uint64_t i, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        access_counter::hit();
        return element_as_complex(i);
    }

protected:
    PYCAUSET_DOOR(element) virtual double element_as_double(uint64_t i) const = 0;
    PYCAUSET_DOOR(element) virtual std::complex<double> element_as_complex(uint64_t i) const {
        return std::complex<double>(element_as_double(i), 0.0);
    }

protected:
    uint64_t n_;
};

// Structure base for dense vectors of every dtype (see the note in MatrixBase.hpp).
class DenseVectorBase : public VectorBase {
public:
    using VectorBase::VectorBase;
};

} // namespace pycauset
