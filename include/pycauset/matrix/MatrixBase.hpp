#pragma once
#include "pycauset/core/Doors.hpp"
#include "pycauset/math/ViewValue.hpp"

#include "pycauset/core/AccessCounter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <optional>
#include <vector>
#include <complex>
#include <stdexcept>
#include <algorithm>

#include "pycauset/core/PersistentObject.hpp"

namespace pycauset {

class BitView;

class MatrixBase : public PersistentObject {
public:
    // Constructor for creating new matrix (square)
    MatrixBase(uint64_t n,
               pycauset::Structure structure,
               pycauset::DataType data_type);

    // Constructor for creating new matrix (rectangular)
    MatrixBase(uint64_t rows,
               uint64_t cols,
               pycauset::Structure structure,
               pycauset::DataType data_type);

    // Constructor for loading/wrapping existing storage (square)
    MatrixBase(uint64_t n,
               std::shared_ptr<MemoryMapper> mapper,
               pycauset::Structure structure,
               pycauset::DataType data_type,
               uint64_t seed = 0,
               std::complex<double> scalar = 1.0,
               bool is_transposed = false);

    // Constructor for loading/wrapping existing storage (rectangular)
    MatrixBase(uint64_t rows,
               uint64_t cols,
               std::shared_ptr<MemoryMapper> mapper,
               pycauset::Structure structure,
               pycauset::DataType data_type,
               uint64_t seed = 0,
               std::complex<double> scalar = 1.0,
               bool is_transposed = false);

    virtual ~MatrixBase() {
    }

    std::unique_ptr<PersistentObject> clone() const override;

    // NumPy-aligned: size is total elements.
    uint64_t size() const { return rows() * cols(); }

    // Logical dimensions (transpose is a metadata view).
    uint64_t rows() const { return is_transposed() ? logical_cols_ : logical_rows_; }
    uint64_t cols() const { return is_transposed() ? logical_rows_ : logical_cols_; }

    // Base (storage) dimensions.
    uint64_t base_rows() const { return get_rows(); }
    uint64_t base_cols() const { return get_cols(); }

    uint64_t row_offset() const { return row_offset_; }
    uint64_t col_offset() const { return col_offset_; }

    // The storage this matrix's values are read from: what every "one storage" question compares
    // (the transpose pair of f(A, A.T), the Gram product A @ A.T, the in-place destination). A view
    // over a causal matrix's bits (BitView) answers C's bits until a write materializes it, then
    // its own packed values: a view of it taken before the write still reads the bits, so it is
    // never taken for the written matrix's transpose (S = C * 2; V = S.T; S[3, 6] = -2; S + V read
    // V's values from S's new storage, catalog 664).
    virtual std::shared_ptr<MemoryMapper> shared_mapper() const { return mapper_; }

    // A window into larger storage: offset, or fewer rows/cols than the storage. Kernels that
    // read storage directly must treat a subview as non-plain (a [0:3, 0:3] window has no
    // offset but a different row stride).
    bool is_subview() const {
        return row_offset_ != 0 || col_offset_ != 0 || logical_rows_ != get_rows() || logical_cols_ != get_cols();
    }

    // Generic per-element access (logical coordinates, view metadata applied). Non-virtual
    // wrappers count calls (access_counter, debug only) and dispatch to the element_* virtuals
    // that each storage class implements. Kernels should not loop over these.
    PYCAUSET_DOOR(element) double get_element_as_double(uint64_t i, uint64_t j, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        access_counter::hit();
        return element_as_double(i, j);
    }
    PYCAUSET_DOOR(element) std::complex<double> get_element_as_complex(uint64_t i, uint64_t j, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        access_counter::hit();
        return element_as_complex(i, j);
    }
    PYCAUSET_DOOR(element) void set_element_as_double(uint64_t i, uint64_t j, double value, key::Element = PYCAUSET_CALLER_ELEMENT) {
        access_counter::hit();
        set_element_double(i, j, value);
    }

protected:
    PYCAUSET_DOOR(element) virtual double element_as_double(uint64_t i, uint64_t j) const = 0;
    PYCAUSET_DOOR(element) virtual std::complex<double> element_as_complex(uint64_t i, uint64_t j) const {
        return std::complex<double>(element_as_double(i, j), 0.0);
    }
    PYCAUSET_DOOR(element) virtual void set_element_double(uint64_t i, uint64_t j, double value) = 0;

public:

    virtual std::unique_ptr<MatrixBase> multiply_scalar(double scalar) const = 0;
    virtual std::unique_ptr<MatrixBase> multiply_scalar(int64_t scalar) const = 0;
    virtual std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> scalar) const {
        throw std::runtime_error("Complex scalar multiplication not implemented for this matrix type");
    }

    // The clone helpers below return O(1) views sharing this object's storage, with its
    // whole view state (window, offsets, transposition, conjugation, factor) kept: one
    // implementation for every class, so a hand-built copy cannot drop a flag.
    //
    // view_clone: clone() as a MatrixBase (every class clones to its own class).
    std::unique_ptr<MatrixBase> view_clone() const {
        return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(clone().release()));
    }
    // scaled_clone: clone() keeps every view flag, then the factor is scaled. value =
    // conj?(raw * s), so scaling the value by f scales s by conj(f) under a pending conjugation.
    std::unique_ptr<MatrixBase> scaled_clone(double f) const {
        auto out = view_clone();
        out->set_scalar(compose_factors(get_scalar(), f));
        return out;
    }
    std::unique_ptr<MatrixBase> scaled_clone(std::complex<double> f) const {
        auto out = view_clone();
        out->set_scalar(compose_factors(get_scalar(), is_conjugated() ? std::conj(f) : f));
        return out;
    }
    // transposed_clone: the same view with the transposition flipped.
    std::unique_ptr<MatrixBase> transposed_clone() const {
        auto out = view_clone();
        out->set_transposed(!is_transposed());
        return out;
    }

    // windowed_clone: logical rows [r0, r0 + rows) and columns [c0, c0 + cols) of this view, as
    // a view of the same storage (O(1)). Dense storage of a byte-addressed dtype is read through
    // it by the typed readers; other classes' windows through the virtual accessor (block::cut
    // copies those instead).
    std::unique_ptr<MatrixBase> windowed_clone(uint64_t r0, uint64_t rows, uint64_t c0, uint64_t cols) const {
        auto out = view_clone();
        const bool t = is_transposed();
        out->set_view(t ? cols : rows, t ? rows : cols, row_offset_ + (t ? c0 : r0), col_offset_ + (t ? r0 : c0));
        return out;
    }

    // line_clone: this transposed view of one row or one column over a whole dense storage of bytes, as the matrix of the
    // same shape whose storage is not transposed: the bytes are the same ones in the same order.
    std::unique_ptr<MatrixBase> line_clone() const {
        auto out = view_clone();
        out->rows_ = rows(), out->cols_ = cols();
        out->set_view(rows(), cols(), 0, 0);
        out->set_transposed(false);
        return out;
    }

    virtual std::unique_ptr<MatrixBase> transpose() const = 0;

    // The view over a causal matrix's bits this object is (BitClosureMatrix, BitScaledMatrix), or
    // nullptr: with (structure, dtype) it names the class (core/ClassQuestions.hpp).
    virtual const BitView* as_bit_view() const { return nullptr; }
    // The matrix that takes this one's writes: itself, or a bit view's packed values (made by the first write), which carry
    // neither the view's factor nor its orientation.
    virtual MatrixBase& written_matrix() { return *this; }

protected:
    // No in-object result caches; the derived-value cache (math/DerivedCache.hpp) lives on
    // the storage.

    void set_view(uint64_t logical_rows, uint64_t logical_cols, uint64_t row_offset, uint64_t col_offset) {
        logical_rows_ = logical_rows;
        logical_cols_ = logical_cols;
        row_offset_ = row_offset;
        col_offset_ = col_offset;
    }

    uint64_t logical_rows_ = 0;
    uint64_t logical_cols_ = 0;
    uint64_t row_offset_ = 0;
    uint64_t col_offset_ = 0;
};

// ---------------------------------------------------------------------------
// Structure bases. One per user-visible structure; no data, no behaviour. They exist
// so Python can expose ONE class per structure (DenseMatrix, DiagonalMatrix, ...) with
// the dtype as an attribute: the polymorphic type hook in
// src/bindings/bindings_common.hpp maps every concrete template instantiation to its
// structure class.
// ---------------------------------------------------------------------------
class DenseMatrixBase : public MatrixBase {
public:
    using MatrixBase::MatrixBase;
};

class DiagonalMatrixBase : public MatrixBase {
public:
    using MatrixBase::MatrixBase;
};

class IdentityMatrixBase : public MatrixBase {
public:
    using MatrixBase::MatrixBase;
};

} // namespace pycauset
