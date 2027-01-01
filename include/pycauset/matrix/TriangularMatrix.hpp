#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"

#include "pycauset/core/Targets.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include <memory>
#include <utility>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <type_traits>
#include <cstring>

namespace pycauset {

// The packed layout of a triangle: every row's byte offset and the size of the whole, for
// (rows, row 0's elements, element bits, row alignment). Immutable: an object made over another's
// storage (a clone, view or transpose) shares its table instead of computing it (C.T was O(n)).
struct TriangularLayout {
    uint64_t first = 0;  // row 0's elements: rows, or rows - 1 without the diagonal
    uint64_t element_bits = 0;
    uint64_t alignment_bits = 0;
    std::vector<uint64_t> row_offsets;
    uint64_t size_in_bytes = 0;
};

// The layout of an n-row triangle (with or without its diagonal) of element_bits values, each row
// padded to alignment_bits (a power of two): the one formula, also of the order layer's
// producers' bit rows (order/Edges.cpp, EmbeddedPoints.cpp), which are then a causal matrix's.
std::shared_ptr<const TriangularLayout> triangular_layout(uint64_t n, bool has_diagonal, uint64_t element_bits,
                                                         uint64_t alignment_bits);
// The same layout's size in bytes (its size_in_bytes), in O(alignment) and no table: the size of a
// storage before it is made (a plan's result, ObjectFactory::storage_bytes).
uint64_t triangular_bytes(uint64_t n, bool has_diagonal, uint64_t element_bits, uint64_t alignment_bits);

// Non-template base class for shared logic (offsets)
class TriangularMatrixBase : public MatrixBase {
public:
    using MatrixBase::MatrixBase;
    // Every packed class pads its rows to 64 bits (the triangles, bit ones too, and the symmetric family).
    static constexpr uint64_t kRowAlignmentBits = 64;

    // 0 for a class without packed rows of its own (the bit views of BitClosureMatrix.hpp).
    uint64_t get_row_offset(uint64_t i) const {
        if (!layout_ || i >= layout_->row_offsets.size()) return 0;
        return layout_->row_offsets[i];
    }

    bool has_diagonal() const { return has_diagonal_; }
    // Every row's byte offset (rows() entries): the layout as a table (order/Relation.hpp's tiles).
    const uint64_t* row_offsets_data() const { return layout_ ? layout_->row_offsets.data() : nullptr; }
    // The layout, for an object made over this one's storage (null for the bit views).
    const std::shared_ptr<const TriangularLayout>& layout() const { return layout_; }

protected:
    std::shared_ptr<const TriangularLayout> layout_;
    bool has_diagonal_ = false;

    // Sets layout_ for base_rows() rows and has_diagonal_; returns the storage size in bytes.
    // `shared`: the layout of an object over the same storage, taken instead of computed; it
    // must be the one computed here (std::logic_error otherwise).
    uint64_t init_layout(uint64_t element_bits, uint64_t alignment_bits,
                         std::shared_ptr<const TriangularLayout> shared = nullptr);
};

template <typename T>
class TriangularMatrix : public TriangularMatrixBase {
public:
    // The bytes of a new storage of this class (ObjectFactory::storage_bytes; the constructors' size).
    static uint64_t storage_bytes(uint64_t n, uint64_t, bool has_diagonal) {
        return triangular_bytes(n, has_diagonal, sizeof(T) * 8, kRowAlignmentBits);
    }
    TriangularMatrix(uint64_t n, const std::string& backing_file = "", bool has_diagonal = false)
        : TriangularMatrixBase(n, pycauset::Structure::TRIANGULAR, MatrixTraits<T>::data_type) {
        has_diagonal_ = has_diagonal;
        // Calculate offsets for T (sizeof(T)*8 bits per element), aligned to 64 bits
        uint64_t size_in_bytes = init_layout(sizeof(T) * 8, kRowAlignmentBits);
        initialize_storage(size_in_bytes, backing_file, 
                         std::string("triangular_") + pycauset::dtype_name(MatrixTraits<T>::data_type), 
                         8,
                         pycauset::Structure::TRIANGULAR, 
                         MatrixTraits<T>::data_type,
                         n, n);
    }

    // Constructor for loading with explicit metadata
    TriangularMatrix(uint64_t n, 
                     const std::string& backing_file,
                     size_t offset,
                     uint64_t seed,
                     std::complex<double> scalar,
                     bool is_transposed,
                     bool has_diagonal = false)
        : TriangularMatrixBase(n, pycauset::Structure::TRIANGULAR, MatrixTraits<T>::data_type) {
        has_diagonal_ = has_diagonal;
        uint64_t size_in_bytes = init_layout(sizeof(T) * 8, kRowAlignmentBits);
        initialize_storage(size_in_bytes, backing_file, 
                         "", 
                         8,
                         pycauset::Structure::TRIANGULAR, 
                         MatrixTraits<T>::data_type,
                         n, n,
                         offset,
                         false);
        
        set_seed(seed);
        set_scalar(scalar);
        set_transposed(is_transposed);
    }

    // The generic MatrixBase::clone rebuilds through the factory, which does not know
    // has_diagonal (and the packed row offsets depend on it): conj() of a triangular matrix
    // with a diagonal used to read shifted values.
    std::unique_ptr<PersistentObject> clone() const override {
        auto out = std::make_unique<TriangularMatrix<T>>(base_rows(), mapper_, has_diagonal_, layout_);
        out->set_scalar(this->get_scalar());
        out->set_conjugated(this->is_conjugated());
        out->set_transposed(this->is_transposed());
        out->set_seed(this->get_seed());
        out->set_view_origin(this->view_origin());
        out->set_view(logical_rows_, logical_cols_, row_offset_, col_offset_);
        return out;
    }

    // Over existing storage; `layout`: the storage's layout, when an object over it has one.
    TriangularMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper, bool has_diagonal = false,
                     std::shared_ptr<const TriangularLayout> layout = nullptr)
        : TriangularMatrixBase(n, std::move(mapper), pycauset::Structure::TRIANGULAR, MatrixTraits<T>::data_type) {
        has_diagonal_ = has_diagonal;
        init_layout(sizeof(T) * 8, kRowAlignmentBits, std::move(layout));
    }

    // A zero outside the triangle is what is there already: accepted, as the bit triangle and
    // DiagonalMatrix do (`T[:, :] = 0` raised).
    PYCAUSET_DOOR(element) void set(uint64_t i, uint64_t j, T value, key::Element = PYCAUSET_CALLER_ELEMENT) { set_many(Targets{{&i, 1}, {&j, 1}}, &value, 0); }

    // set() for n elements, all or nothing: every position and value is checked before the
    // first write (a nonzero outside the triangle throws set's error), and the storage is made
    // unique once (a block write). Value k is values[k * step] (step 0: one for all).
    PYCAUSET_DOOR(element) void set_many(const Targets& targets, const T* values, size_t step) {
        const bool t = is_transposed();
        auto outside = [&](uint64_t i, uint64_t j) { return t ? (has_diagonal_ ? i < j : i <= j) : (has_diagonal_ ? i > j : i >= j); };
        size_t inside = 0;
        targets.each([&](size_t k, uint64_t i, uint64_t j) {
            if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
            if (!outside(i, j)) ++inside;
            else if (!(values[k * step] == T{}))
                throw std::invalid_argument(t ? (has_diagonal_ ? "Lower triangular (transposed)" : "Strictly lower triangular (transposed)")
                                              : (has_diagonal_ ? "Upper triangular" : "Strictly upper triangular"));
        });
        if (inside == 0) return;
        write_block(inside, 8 * sizeof(T), [&] {
            char* base = static_cast<char*>(require_mapper()->get_data(PYCAUSET_RAW));
            targets.each([&](size_t k, uint64_t i, uint64_t j) {
                if (outside(i, j)) return;
                if (t) std::swap(i, j);
                reinterpret_cast<T*>(base + get_row_offset(i))[has_diagonal_ ? (j - i) : (j - (i + 1))] = values[k * step];
            });
        });
    }

    PYCAUSET_DOOR(element) void set_element_double(uint64_t i, uint64_t j, double value) override {
        set(i, j, static_cast<T>(value));
    }

    PYCAUSET_DOOR(element) T get(uint64_t i, uint64_t j, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        if (is_transposed()) {
            // Transposed: Lower Triangular.
            // User gets (i, j). If i > j (lower), we map to (j, i) (upper).
            // If i <= j (upper/diag), its 0 (unless diag and i==j).
            if (has_diagonal_) {
                if (i < j) return static_cast<T>(0);
            } else {
                if (i <= j) return static_cast<T>(0);
            }
            std::swap(i, j);
        } else {
            if (has_diagonal_) {
                if (i > j) return static_cast<T>(0);
            } else {
                if (i >= j) return static_cast<T>(0);
            }
        }
        
        if (j >= cols()) throw std::out_of_range("Index out of bounds");

        uint64_t row_offset_bytes = get_row_offset(i);
        uint64_t col_index = has_diagonal_ ? (j - i) : (j - (i + 1));
        
        const char* base_ptr = static_cast<const char*>(require_mapper()->get_data(PYCAUSET_READ));
        const T* row_ptr = reinterpret_cast<const T*>(base_ptr + row_offset_bytes);
        
        return row_ptr[col_index];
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
        if (i < rows() && j < cols()) {  // the empty triangle: a structural zero (ViewValue.hpp)
            const uint64_t r = is_transposed() ? j : i, c = is_transposed() ? i : j;
            if (has_diagonal_ ? r > c : r >= c) return {};
        }
        return view_value(get(i, j), scalar_, is_conjugated());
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
        // Implicit transpose: get(i, j) of the lower triangle reads the stored upper one.
        return transposed_clone();
    }

};

} // namespace pycauset
