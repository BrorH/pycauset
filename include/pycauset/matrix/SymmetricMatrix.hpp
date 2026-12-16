#pragma once
#include <limits>
#include "pycauset/math/DtypeRules.hpp"

#include <algorithm>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

// Structure bases (see MatrixBase.hpp). The four packed symmetry kinds share one
// implementation (SymmetricMatrix<T> with a runtime kind), so every packed object derives all
// marker bases; the Python type hook picks the class from the object's structure.
//
//   kind             lower triangle A(j, i)   diagonal          dtypes
//   SYMMETRIC        A(i, j)                  any               all
//   ANTISYMMETRIC    -A(i, j)                 0                 signed (not unsigned, not bool)
//   HERMITIAN        conj(A(i, j))            real              complex
//   SKEW_HERMITIAN   -conj(A(i, j))           imaginary         complex
//
// A complex symmetric matrix (A = A^T) and a Hermitian one (A = A^H) are different structures.
class SymmetricMatrixBase : public TriangularMatrixBase {
public:
    using TriangularMatrixBase::TriangularMatrixBase;
};
class AntiSymmetricMatrixBase : public SymmetricMatrixBase {
public:
    using SymmetricMatrixBase::SymmetricMatrixBase;
};
class HermitianMatrixBase : public AntiSymmetricMatrixBase {
public:
    using AntiSymmetricMatrixBase::AntiSymmetricMatrixBase;
};
class SkewHermitianMatrixBase : public HermitianMatrixBase {
public:
    using HermitianMatrixBase::HermitianMatrixBase;
};

inline bool is_symmetric_family(Structure s) {
    return s == Structure::SYMMETRIC || s == Structure::ANTISYMMETRIC || s == Structure::HERMITIAN ||
           s == Structure::SKEW_HERMITIAN;
}

template <typename T>
class SymmetricMatrix : public SkewHermitianMatrixBase {
    static constexpr bool kComplex = is_complex_storage_v<T>;

    static Structure checked(Structure kind) {
        if (!is_symmetric_family(kind)) throw std::invalid_argument("SymmetricMatrix: not a symmetry kind");
        // A(j,i) = -A(i,j) has no meaning for unsigned or bit storage.
        if ((kind == Structure::ANTISYMMETRIC || kind == Structure::SKEW_HERMITIAN) &&
            (std::is_unsigned_v<T> || std::is_same_v<T, bool>)) {
            throw std::invalid_argument(std::string("antisymmetric matrices need a signed dtype (got ") +
                                        MatrixTraits<T>::name + ")");
        }
        if ((kind == Structure::HERMITIAN || kind == Structure::SKEW_HERMITIAN) && !kComplex) {
            throw std::invalid_argument(std::string("Hermitian matrices need a complex dtype (got ") +
                                        MatrixTraits<T>::name + "); for real dtypes use SymmetricMatrix / "
                                        "AntiSymmetricMatrix");
        }
        return kind;
    }

    static std::string prefix(Structure kind) {
        switch (kind) {
            case Structure::ANTISYMMETRIC: return "antisymmetric_";
            case Structure::HERMITIAN: return "hermitian_";
            case Structure::SKEW_HERMITIAN: return "skew_hermitian_";
            default: return "symmetric_";
        }
    }

public:
    SymmetricMatrix(uint64_t n, const std::string& backing_file = "", Structure kind = Structure::SYMMETRIC)
        : SkewHermitianMatrixBase(n, checked(kind), MatrixTraits<T>::data_type), kind_(kind) {
        has_diagonal_ = true;  // the packed upper triangle includes the diagonal
        uint64_t size_in_bytes = init_layout(sizeof(T) * 8, 64);
        initialize_storage(size_in_bytes, backing_file, prefix(kind) + MatrixTraits<T>::name, 8, kind,
                           MatrixTraits<T>::data_type, n, n);
    }

    // Constructor for loading with explicit metadata
    SymmetricMatrix(uint64_t n, const std::string& backing_file, size_t offset, uint64_t seed,
                    std::complex<double> scalar, bool is_transposed, Structure kind)
        : SkewHermitianMatrixBase(n, checked(kind), MatrixTraits<T>::data_type), kind_(kind) {
        has_diagonal_ = true;
        uint64_t size_in_bytes = init_layout(sizeof(T) * 8, 64);
        initialize_storage(size_in_bytes, backing_file, "", 8, kind, MatrixTraits<T>::data_type, n, n, offset,
                           false);
        set_seed(seed);
        set_scalar(scalar);
        set_transposed(is_transposed);
    }

    // Over existing storage; `layout`: the storage's layout, when an object over it has one.
    SymmetricMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper, Structure kind = Structure::SYMMETRIC,
                    std::shared_ptr<const TriangularLayout> layout = nullptr)
        : SkewHermitianMatrixBase(n, std::move(mapper), checked(kind), MatrixTraits<T>::data_type), kind_(kind) {
        has_diagonal_ = true;
        init_layout(sizeof(T) * 8, 64, std::move(layout));
    }

    Structure kind() const { return kind_; }
    bool is_antisymmetric() const { return kind_ == Structure::ANTISYMMETRIC; }

    // The value of the lower triangle given the stored upper value (see the table above).
    T mirror(T v) const {
        switch (kind_) {
            case Structure::ANTISYMMETRIC: return mirror_as<Structure::ANTISYMMETRIC>(v);
            case Structure::HERMITIAN: return mirror_as<Structure::HERMITIAN>(v);
            case Structure::SKEW_HERMITIAN: return mirror_as<Structure::SKEW_HERMITIAN>(v);
            default: return v;
        }
    }
    // The mirror of kind K, chosen at compile time (a loop over many elements picks the kind once).
    template <Structure K>
    static T mirror_as(T v) {
        if constexpr (K == Structure::ANTISYMMETRIC) return negate(v);
        else if constexpr (K == Structure::HERMITIAN) return conj_of(v);
        else if constexpr (K == Structure::SKEW_HERMITIAN) return negate(conj_of(v));
        else return v;
    }

    // Throws what set(i, j, value) would throw for the value, writing nothing: a caller that
    // rewrites many elements checks them all first (all or nothing).
    void check(uint64_t i, uint64_t j, T value) const {
        check_mirror(value);
        if (i == j) check_diagonal(value);
    }

    void set(uint64_t i, uint64_t j, T value) {
        ensure_unique();
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        check(i, j, value);
        if (i > j) {
            std::swap(i, j);
            value = mirror(value);  // the mirror is an involution: storing A(i,j) from A(j,i)
        }
        T* ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(this->require_mapper()->get_data()) + get_row_offset(i) +
                                      (j - i) * sizeof(T));
        *ptr = value;
    }

    // set() for n elements, all or nothing: every position and value is checked before the
    // first write, and the storage is made unique once (a block write). Value k is
    // values[k * step] (step 0: one value for all).
    void set_many(const std::pair<uint64_t, uint64_t>* targets, size_t n, const T* values, size_t step) {
        for (size_t k = 0; k < n; ++k) {
            const auto [i, j] = targets[k];
            if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
            check(i, j, values[k * step]);
        }
        if (n == 0) return;
        ensure_unique();
        uint8_t* base = static_cast<uint8_t*>(this->require_mapper()->get_data());
        for (size_t k = 0; k < n; ++k) {
            auto [i, j] = targets[k];
            T value = values[k * step];
            if (i > j) {
                std::swap(i, j);
                value = mirror(value);
            }
            *reinterpret_cast<T*>(base + get_row_offset(i) + (j - i) * sizeof(T)) = value;
        }
    }

    T get(uint64_t i, uint64_t j) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        const bool lower = i > j;
        if (lower) std::swap(i, j);
        const T* ptr = reinterpret_cast<const T*>(static_cast<const uint8_t*>(this->require_mapper()->get_data()) +
                                                  get_row_offset(i) + (j - i) * sizeof(T));
        return lower ? mirror(*ptr) : *ptr;
    }

    T* data() { return static_cast<T*>(this->require_mapper()->get_data()); }
    const T* data() const { return static_cast<const T*>(this->require_mapper()->get_data()); }

    double element_as_double(uint64_t i, uint64_t j) const override {
        if constexpr (kComplex) {
            throw std::runtime_error("Complex matrix does not support get_element_as_double; use get_element_as_complex");
        } else {
            return element_as_complex(i, j).real();
        }
    }

    std::complex<double> element_as_complex(uint64_t i, uint64_t j) const override {
        // The antisymmetric diagonal is +0.0 whatever the factor.
        if (kind_ == Structure::ANTISYMMETRIC && i == j) return {0.0, 0.0};
        if constexpr (kComplex) {
            // A Hermitian diagonal is real (skew-Hermitian: imaginary) under every real factor.
            if (i == j && (kind_ == Structure::HERMITIAN || kind_ == Structure::SKEW_HERMITIAN))
                return hermitian_diagonal(view_value(get(i, j), scalar_, is_conjugated()), scalar_,
                                          kind_ == Structure::SKEW_HERMITIAN);
        }
        return view_value(get(i, j), scalar_, is_conjugated());
    }

    void set_element_double(uint64_t i, uint64_t j, double value) override {
        if constexpr (kComplex) set(i, j, T(value));
        else set(i, j, static_cast<T>(value));
    }

    std::unique_ptr<MatrixBase> multiply_scalar(double factor, const std::string& = "") const override {
        return scaled_clone(factor);
    }

    std::unique_ptr<MatrixBase> multiply_scalar(int64_t factor, const std::string& = "") const override {
        return scaled_clone(static_cast<double>(factor));
    }

    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> factor, const std::string& = "") const override {
        return scaled_clone(factor);
    }

    // O(1): A^T = A (symmetric), -A (antisymmetric), conj(A) (Hermitian), -conj(A) (skew). A
    // conjugation is applied as a toggled flag with the factor conjugated, so that
    // conj'(raw * s') equals the transposed value under the view rule.
    std::unique_ptr<MatrixBase> transpose(const std::string& = "") const override {
        auto out = std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(this->clone().release()));
        std::complex<double> s = out->get_scalar();
        if (kind_ == Structure::HERMITIAN || kind_ == Structure::SKEW_HERMITIAN) {
            out->set_conjugated(!out->is_conjugated());
            s = std::conj(s);
        }
        if (kind_ == Structure::ANTISYMMETRIC || kind_ == Structure::SKEW_HERMITIAN) s = -s;
        out->set_scalar(s);
        return out;
    }

    std::unique_ptr<PersistentObject> clone() const override {
        // Keep the view metadata: transpose/negation and scaling are stored in it.
        auto out = std::make_unique<SymmetricMatrix<T>>(base_rows(), mapper_, kind_, layout_);
        out->set_scalar(this->get_scalar());
        out->set_conjugated(this->is_conjugated());
        out->set_transposed(this->is_transposed());
        out->set_seed(this->get_seed());
        out->set_view_origin(this->view_origin());
        return out;
    }

    // The matrix of the given kind whose upper triangle (strict for antisymmetric) is `source`'s.
    static std::unique_ptr<SymmetricMatrix<T>> from_triangular(const TriangularMatrix<T>& source, Structure kind,
                                                                const std::string& backing_file = "") {
        const uint64_t n = source.rows();
        auto mat = std::make_unique<SymmetricMatrix<T>>(n, backing_file, kind);
        // The source's values, through its view (T * 2, T.conj()): it copied the stored
        // triangle. Integer views carry exact integer factors (wrap like
        // NumPy); real storage carries real factors; conj of real values is a no-op.
        const std::complex<double> s = source.get_scalar();
        const bool conj = source.is_conjugated();
        const bool plain = s == std::complex<double>(1.0, 0.0) && (!conj || !kComplex);
        auto value = [&](uint64_t i, uint64_t j) -> T {
            const T raw = source.get(i, j);
            if (plain) return raw;
            if constexpr (rules::Rules<T>::is_int) return scalar::wrap_scale(raw, static_cast<int64_t>(s.real()));
            else if constexpr (kComplex) return static_cast<T>(view_value(raw, s, conj));
            else return static_cast<T>(view_value(raw, s, false).real());
        };
        for (uint64_t i = 0; i < n; ++i) {
            // The diagonal too: set() refuses a non-zero antisymmetric diagonal, as it refuses
            // a non-real Hermitian one, so no value is dropped silently.
            for (uint64_t j = i; j < n; ++j) mat->set(i, j, value(i, j));
        }
        return mat;
    }

private:
    // The mirror's negation is -v: -0.0 below a stored 0, where NumPy's a - a.T has +0.0
    // (documented in Differences from NumPy). 0 - v would give +0.0 there, but it does not
    // commute with a negative factor: -s * (0 - u) and 0 - (-s * u) differ at zeros, so a scaled
    // view and its materialized copy would read different zero signs; -v commutes.
    static T negate(T v) {
        if constexpr (rules::Rules<T>::is_bool) return v;  // never reached: bool is never antisymmetric
        // A signed integer's minimum has no negation (stored only through casts that wrap):
        // -v is undefined for it; unsigned arithmetic wraps it to itself.
        else if constexpr (rules::Rules<T>::kind == rules::Kind::Signed)
            return static_cast<T>(0u - static_cast<std::make_unsigned_t<T>>(v));
        else return static_cast<T>(-v);
    }
    static T conj_of(T v) {
        if constexpr (kComplex) {
            using std::conj;  // std::complex; complex_half's conj is found by argument lookup
            return T(conj(v));
        } else {
            return v;
        }
    }
    // An antisymmetric integer element must have a negative in its dtype: the most negative
    // value has none (-(-128) is not an int8), and the two triangles then disagreed by route.
    void check_mirror(T v) const {
        if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) {
            if (kind_ == Structure::ANTISYMMETRIC && v == std::numeric_limits<T>::min()) {
                throw std::overflow_error("antisymmetric matrix: the negative of this value does not fit the dtype");
            }
        }
    }
    void check_diagonal(T v) const {
        if (kind_ == Structure::ANTISYMMETRIC && v != T(0)) {
            throw std::invalid_argument("Diagonal of an antisymmetric matrix must be zero");
        }
        if constexpr (kComplex) {
            if (kind_ == Structure::HERMITIAN && v.imag() != 0) {
                throw std::invalid_argument("Diagonal of a Hermitian matrix must be real");
            }
            if (kind_ == Structure::SKEW_HERMITIAN && v.real() != 0) {
                throw std::invalid_argument("Diagonal of a skew-Hermitian matrix must be imaginary");
            }
        }
    }

    Structure kind_;
};

}  // namespace pycauset
