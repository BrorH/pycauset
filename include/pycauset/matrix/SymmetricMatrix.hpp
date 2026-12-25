#pragma once

#include "pycauset/core/Keys.hpp"
#include "pycauset/core/Targets.hpp"
#include <limits>
#include "pycauset/math/DtypeRules.hpp"

#include <algorithm>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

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
                                        pycauset::dtype_name(MatrixTraits<T>::data_type) + ")");
        }
        if ((kind == Structure::HERMITIAN || kind == Structure::SKEW_HERMITIAN) && !kComplex) {
            throw std::invalid_argument(std::string("Hermitian matrices need a complex dtype (got ") +
                                        pycauset::dtype_name(MatrixTraits<T>::data_type) + "); for real dtypes use SymmetricMatrix / "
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
    // The bytes of a new storage of this class (its packed upper triangle, the diagonal included).
    static uint64_t storage_bytes(uint64_t n, uint64_t, bool = true) {
        return triangular_bytes(n, true, sizeof(T) * 8, kRowAlignmentBits);
    }
    SymmetricMatrix(uint64_t n, const std::string& backing_file = "", Structure kind = Structure::SYMMETRIC)
        : SkewHermitianMatrixBase(n, checked(kind), MatrixTraits<T>::data_type), kind_(kind) {
        has_diagonal_ = true;  // the packed upper triangle includes the diagonal
        uint64_t size_in_bytes = init_layout(sizeof(T) * 8, kRowAlignmentBits);
        initialize_storage(size_in_bytes, backing_file, prefix(kind) + pycauset::dtype_name(MatrixTraits<T>::data_type), 8, kind,
                           MatrixTraits<T>::data_type, n, n);
    }

    // Constructor for loading with explicit metadata
    SymmetricMatrix(uint64_t n, const std::string& backing_file, size_t offset, uint64_t seed,
                    std::complex<double> scalar, bool is_transposed, Structure kind)
        : SkewHermitianMatrixBase(n, checked(kind), MatrixTraits<T>::data_type), kind_(kind) {
        has_diagonal_ = true;
        uint64_t size_in_bytes = init_layout(sizeof(T) * 8, kRowAlignmentBits);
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
        init_layout(sizeof(T) * 8, kRowAlignmentBits, std::move(layout));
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

    void set(uint64_t i, uint64_t j, T value) { set_many(Targets{{&i, 1}, {&j, 1}}, &value, 0); }

    // set() for n elements, all or nothing: every position and value is checked before the
    // first write, and the storage is made unique once (a block write). Value k is
    // values[k * step] (step 0: one value for all).
    void set_many(const Targets& targets, const T* values, size_t step) {
        targets.each([&](size_t k, uint64_t i, uint64_t j) {
            if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
            check(i, j, values[k * step]);
        });
        if (targets.size() == 0) return;
        check_pairs(targets, values, step);
        ensure_unique();
        uint8_t* base = static_cast<uint8_t*>(this->require_mapper()->get_data(PYCAUSET_RAW));
        targets.each([&](size_t k, uint64_t i, uint64_t j) {
            T value = values[k * step];
            if (i > j) {
                std::swap(i, j);
                value = mirror(value);  // the mirror is an involution: storing A(i,j) from A(j,i)
            }
            *reinterpret_cast<T*>(base + get_row_offset(i) + (j - i) * sizeof(T)) = value;
        });
    }

    T get(uint64_t i, uint64_t j) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        const bool lower = i > j;
        if (lower) std::swap(i, j);
        const T* ptr = reinterpret_cast<const T*>(static_cast<const uint8_t*>(this->require_mapper()->get_data(PYCAUSET_READ)) +
                                                  get_row_offset(i) + (j - i) * sizeof(T));
        return lower ? mirror(*ptr) : *ptr;
    }

    T* data(key::Raw) { return static_cast<T*>(this->require_mapper()->get_data(PYCAUSET_RAW)); }
    const T* data(key::Read) const { return static_cast<const T*>(this->require_mapper()->get_data(PYCAUSET_READ)); }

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

    std::unique_ptr<MatrixBase> multiply_scalar(double factor) const override {
        return scaled_clone(factor);
    }

    std::unique_ptr<MatrixBase> multiply_scalar(int64_t factor) const override {
        return scaled_clone(static_cast<double>(factor));
    }

    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> factor) const override {
        return scaled_clone(factor);
    }

    // O(1): A^T = A (symmetric), -A (antisymmetric), conj(A) (Hermitian), -conj(A) (skew). A
    // conjugation is applied as a toggled flag with the factor conjugated, so that
    // conj'(raw * s') equals the transposed value under the view rule.
    std::unique_ptr<MatrixBase> transpose() const override {
        auto out = this->view_clone();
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
            using std::conj;
            return T(conj(v));
        } else {
            return v;
        }
    }
    // An antisymmetric integer element must have a negative in its dtype: the most negative
    // value has none (-(-128) is not an int8), and the two triangles then disagreed by route.
    // A block that writes both (i, j) and (j, i) gives them values of the class: the later write
    // of each position (NumPy's order) must be the other's mirror. Else ValueError naming the
    // pair, as pc.symmetric(data) raises: S[:, :] = [[1, 2], [3, 4]] stored 3 at both, and a
    // Hermitian block's 2j was gone, without a word.
    void check_pairs(const Targets& t, const T* values, size_t step) const {
        if (t.size() < 2) return;  // (an element write)
        const auto same = [](T a, T b) {
            if constexpr (kComplex) {
                return (a.real() == b.real() || (a.real() != a.real() && b.real() != b.real())) &&
                       (a.imag() == b.imag() || (a.imag() != a.imag() && b.imag() != b.imag()));
            } else {
                return a == b || (a != a && b != b);
            }
        };
        // One value for all (S[:, :] = 0.5): every pair compares it with itself.
        if (step == 0 && same(mirror(values[0]), values[0])) return;
        const auto clash = [&](uint64_t i, uint64_t j, size_t kij, size_t kji) {
            const T a = values[kij * step], b = values[kji * step];
            if (same(mirror(a), b)) return;
            throw std::invalid_argument("the block gives (" + std::to_string(i) + ", " + std::to_string(j) + ") and (" +
                                        std::to_string(j) + ", " + std::to_string(i) + ") values that are not mirrors of each " +
                                        "other in " + kind_name() + " matrix");
        };
        if (t.paired) {  // (index arrays: few positions) the last write of each
            std::unordered_map<uint64_t, size_t> last;
            t.each([&](size_t k, uint64_t i, uint64_t j) { if (i != j) last[i * rows() + j] = k; });
            for (const auto& [key, k] : last) {
                const uint64_t i = key / rows(), j = key % rows();
                if (i > j) continue;
                if (const auto it = last.find(j * rows() + i); it != last.end()) clash(i, j, k, it->second);
            }
            return;
        }
        // A grid: positions both among its rows and its columns, each at its last place (sorted
        // (index, place) lists, merged: no hash lookups in the pair loop).
        const auto last_places = [](const auto& idx) {
            std::vector<std::pair<uint64_t, size_t>> v(idx.size());
            for (size_t a = 0; a < idx.size(); ++a) v[a] = {idx[a], a};
            std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            size_t w = 0;  // the last place of each index
            for (size_t a = 0; a < v.size(); ++a)
                if (a + 1 == v.size() || v[a + 1].first != v[a].first) v[w++] = v[a];
            v.resize(w);
            return v;
        };
        const auto rs = last_places(t.rows), cs = last_places(t.cols);
        std::vector<uint64_t> both;
        std::vector<size_t> ra, cb;  // each index's row place and column place
        for (size_t p = 0, q = 0; p < rs.size() && q < cs.size();) {
            if (rs[p].first < cs[q].first) ++p;
            else if (cs[q].first < rs[p].first) ++q;
            else both.push_back(rs[p].first), ra.push_back(rs[p].second), cb.push_back(cs[q].second), ++p, ++q;
        }
        // In 64 x 64 tiles: the (q, p) reads go down a column, which a tile keeps in the cache.
        const size_t w = t.cols.size(), m = both.size(), tile = 64;
        for (size_t p0 = 0; p0 < m; p0 += tile)
            for (size_t q0 = p0; q0 < m; q0 += tile)
                for (size_t p = p0; p < std::min(p0 + tile, m); ++p)
                    for (size_t q = std::max(q0, p + 1); q < std::min(q0 + tile, m); ++q)
                        clash(both[p], both[q], ra[p] * w + cb[q], ra[q] * w + cb[p]);
    }
    std::string kind_name() const {
        switch (kind_) {
            case Structure::ANTISYMMETRIC: return "an antisymmetric";
            case Structure::HERMITIAN: return "a Hermitian";
            case Structure::SKEW_HERMITIAN: return "a skew-Hermitian";
            default: return "a symmetric";
        }
    }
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
