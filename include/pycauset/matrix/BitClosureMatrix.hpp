#pragma once
// C + C^T (symmetric) or C - C^T (antisymmetric) for a causal (bit, strictly upper
// triangular) matrix C, read straight from C's bits: LAZY.md L2b.
//
// The comparability matrix and the Pauli-Jordan-like C - C^T are the central objects of a
// causal set. Written out they take n^2/2 int32 elements (L2a); this view keeps the n^2/2
// *bits* of C (32x less) and computes elements on read. Matrix-vector products use the bits
// directly (two triangular passes), so iterative eigensolvers never materialize anything.
//
// Contract (LAZY.md section 2): indistinguishable from the eager result except for speed and
// memory. Structure symmetric/antisymmetric, value semantics (shares C's storage
// copy-on-write; later writes to C don't leak in), and writable: the first write (or an
// operation without a closure-aware path) materializes the packed result in place, so the
// Python object keeps its identity.
//
// Two element types (review session 10, PLAN L2): int32, the bit +- bit promotion, and
// float64, the result of a real scalar times or divided by a closure (0.5 * (C - C.T), the 2D
// Pauli-Jordan function; it was written out as n^2/2 float64). A closure's stored region (the
// upper triangle, with the diagonal for the symmetric kind) holds one of two values, `one`
// where C's bit is set and `zero` where it is clear: exactly what the eager packed result
// stores, so its elements (signed zeros, inf and nan included) are the eager ones. The lower
// triangle and the antisymmetric diagonal follow the SymmetricMatrix rules. int32 closures
// have one = 1, zero = 0.

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"

namespace pycauset {

// What every closure has, whatever its element type (the bits, the sign, materialization).
class BitClosureMatrix : public AntiSymmetricMatrixBase {
public:
    // sign = +1: C + C^T; sign = -1: C - C^T. `mapper` is C's storage (shared, CoW).
    BitClosureMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper, int sign, DataType dt)
        : AntiSymmetricMatrixBase(n, mapper, sign > 0 ? Structure::SYMMETRIC : Structure::ANTISYMMETRIC, dt),
          bits_(std::make_shared<TriangularMatrix<bool>>(n, mapper)),
          sign_(sign > 0 ? 1 : -1) {}

    int sign() const { return sign_; }
    const TriangularMatrix<bool>& bits() const { return *bits_; }
    virtual bool is_materialized() const = 0;

    // Packed result with the factor folded in (used by save, export, unsupported ops).
    virtual std::unique_ptr<MatrixBase> materialized_copy() const = 0;

    // L when every logical element is exactly L * (C(i,j) + sign * C(j,i)) with zeros where
    // both bits are clear, for the bit kernels (matrix-vector products); empty otherwise.
    virtual std::optional<double> bit_unit() const = 0;

protected:
    std::shared_ptr<TriangularMatrix<bool>> bits_;
    int sign_;
};

template <typename T>
class BitClosure final : public BitClosureMatrix {
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, double>, "closures are int32 or float64");

public:
    BitClosure(uint64_t n, std::shared_ptr<MemoryMapper> mapper, int sign, T one = T(1), T zero = T(0))
        : BitClosureMatrix(n, std::move(mapper), sign, MatrixTraits<T>::data_type), one_(one), zero_(zero) {}

    T one() const { return one_; }
    T zero() const { return zero_; }
    bool is_materialized() const override { return materialized_ != nullptr; }

    // Element without the view factor (the eager packed result's stored value or its mirror).
    T base_get(uint64_t i, uint64_t j) const {
        if (materialized_) return materialized_->get(i, j);
        if (i == j) return sign_ < 0 ? T(0) : zero_;
        const bool lower = i > j;
        if (lower) std::swap(i, j);
        const T v = bits_->get(i, j) ? one_ : zero_;
        return lower && sign_ < 0 ? static_cast<T>(-v) : v;
    }

    // Typed get follows the codebase convention: the stored value WITHOUT the view factor
    // (callers apply it, see element_get / exact_int_reader). Use value() for the logical one.
    T get(uint64_t i, uint64_t j) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        return base_get(i, j);
    }

    // Logical element: the one view rule (ViewValue.hpp; an integer factor wraps as NumPy's).
    // The antisymmetric diagonal is +0.0 whatever the factor (F-078, as SymmetricMatrix).
    std::complex<double> logical(uint64_t i, uint64_t j) const {
        if (sign_ < 0 && i == j && i < rows()) return {0.0, 0.0};
        return view_value(get(i, j), scalar_, false);
    }
    T value(uint64_t i, uint64_t j) const {
        if constexpr (std::is_same_v<T, int32_t>) return static_cast<int32_t>(logical(i, j).real());
        else return logical(i, j).real();
    }

    void set(uint64_t i, uint64_t j, T value) {
        materialize_in_place();
        materialized_->set(i, j, value);
    }

    double element_as_double(uint64_t i, uint64_t j) const override { return logical(i, j).real(); }
    std::complex<double> element_as_complex(uint64_t i, uint64_t j) const override { return logical(i, j); }
    void set_element_double(uint64_t i, uint64_t j, double value) override { set(i, j, static_cast<T>(value)); }

    std::unique_ptr<MatrixBase> materialized_copy() const override {
        const uint64_t n = rows();
        auto out = std::make_unique<SymmetricMatrix<T>>(n, "", sign_ < 0 ? Structure::ANTISYMMETRIC : Structure::SYMMETRIC);
        for (uint64_t i = 0; i < n; ++i) {
            for (uint64_t j = sign_ < 0 ? i + 1 : i; j < n; ++j) out->set(i, j, value(i, j));
        }
        return out;
    }

    std::optional<double> bit_unit() const override {
        if (materialized_ || scalar_.imag() != 0.0) return std::nullopt;
        if constexpr (std::is_same_v<T, int32_t>) {
            return scalar_.real();  // integer factors only (int32 closures' scalar ops materialize)
        } else {
            if (zero_ != 0.0 || !std::isfinite(one_) || !std::isfinite(scalar_.real())) return std::nullopt;
            return view_value(one_, scalar_, false).real();
        }
    }

    // int32: an integer view factor is an O(1) view (int_scale_view); other factors change the
    // dtype and go through scalar_op. float64: O(1), the factor composes as the float classes'.
    std::unique_ptr<MatrixBase> multiply_scalar(double s, const std::string& f = "") const override {
        if constexpr (std::is_same_v<T, double>) return scaled_clone(s);
        else return materialized_copy()->multiply_scalar(s, f);
    }
    std::unique_ptr<MatrixBase> multiply_scalar(int64_t s, const std::string& f = "") const override {
        if constexpr (std::is_same_v<T, double>) return scaled_clone(static_cast<double>(s));
        else return materialized_copy()->multiply_scalar(s, f);
    }
    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> s, const std::string& f = "") const override {
        return materialized_copy()->multiply_scalar(s, f);
    }

    // (C + C^T)^T = itself; (C - C^T)^T = -(C - C^T): a factor of -1 (as SymmetricMatrix).
    std::unique_ptr<MatrixBase> transpose(const std::string& = "") const override {
        auto c = clone();
        auto out = std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
        if (sign_ < 0) out->set_scalar(-out->get_scalar());
        return out;
    }

    std::unique_ptr<PersistentObject> clone() const override {
        auto out = std::make_unique<BitClosure<T>>(rows(), mapper_, sign_, one_, zero_);
        if (materialized_) {
            auto m = materialized_->clone();  // shares packed storage (CoW)
            out->materialized_.reset(static_cast<SymmetricMatrix<T>*>(m.release()));
        }
        out->set_scalar(get_scalar());
        out->set_seed(get_seed());
        return out;
    }

private:
    void materialize_in_place() {
        if (materialized_) return;
        // Values without the factor: the factor stays in scalar_ and applies on read.
        const uint64_t n = rows();
        auto m = std::make_unique<SymmetricMatrix<T>>(n, "", sign_ < 0 ? Structure::ANTISYMMETRIC : Structure::SYMMETRIC);
        for (uint64_t i = 0; i < n; ++i) {
            for (uint64_t j = sign_ < 0 ? i + 1 : i; j < n; ++j) m->set(i, j, base_get(i, j));
        }
        materialized_ = std::move(m);
    }

    T one_;
    T zero_;
    std::unique_ptr<SymmetricMatrix<T>> materialized_;
};

template <typename M>
inline constexpr bool is_bit_closure_v = false;
template <typename T>
inline constexpr bool is_bit_closure_v<BitClosure<T>> = true;
// The element type of a closure class (void for any other class).
template <typename M>
struct bit_closure_element { using type = void; };
template <typename T>
struct bit_closure_element<BitClosure<T>> { using type = T; };

}  // namespace pycauset
