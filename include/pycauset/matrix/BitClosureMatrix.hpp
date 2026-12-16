#pragma once
#include <algorithm>
#include "pycauset/math/DtypeRules.hpp"
#include <bit>
// C + C^T (symmetric) or C - C^T (antisymmetric) for a causal (bit, strictly upper
// triangular) matrix C, read straight from C's bits.
//
// The comparability matrix and the Pauli-Jordan-like C - C^T are the central objects of a
// causal set. Written out they take n^2/2 int8 elements; this view keeps the n^2/2
// *bits* of C (32x less) and computes elements on read. Matrix-vector products use the bits
// directly (two triangular passes), so iterative eigensolvers never materialize anything.
//
// Contract: indistinguishable from the eager result except for speed and
// memory. Structure symmetric/antisymmetric, value semantics (shares C's storage
// copy-on-write; later writes to C don't leak in), and writable: the first write (or an
// operation without a closure-aware path) materializes the packed result in place, so the
// Python object keeps its identity.
//
// Element types: an integer type, int8 for the bit +- bit result
// (the value-bounds dtype of 0 / 1 sums; int16 / int32 when an integer
// factor widens one, `widen`), and
// float64, the result of a real scalar times or divided by a closure (0.5 * (C - C.T), the 2D
// Pauli-Jordan function, which stays a closure instead of being written out as n^2/2 float64). A closure's stored region (the
// upper triangle, with the diagonal for the symmetric kind) holds one of two values, `one`
// where C's bit is set and `zero` where it is clear: exactly what the eager packed result
// stores, so its elements (signed zeros, inf and nan included) are the eager ones. The lower
// triangle and the antisymmetric diagonal follow the SymmetricMatrix rules. C +- C^T has one =
// 1, zero = 0.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

// "|one|zero" exactly (hex floats), for BitView::cell_key.
template <typename T>
inline std::string bit_cell_key(T one, T zero) {
    char buf[80];
    if constexpr (rules::Rules<T>::kind == rules::Kind::Complex) {
        char cbuf[160];
        std::snprintf(cbuf, sizeof cbuf, "|%a,%a|%a,%a", one.real(), one.imag(), zero.real(), zero.imag());
        return cbuf;
    } else {
        std::snprintf(buf, sizeof buf, "|%a|%a", static_cast<double>(one), static_cast<double>(zero));
        return buf;
    }
}

// Byte j of the result is bit j of b's low byte (0 or 1): the byte copied into every lane,
// each lane's own bit kept, then lane j + (0x80 - 2^j) reaches 0x80 exactly when its bit is set
// (no carry leaves a lane).
inline uint64_t bits_to_bytes(uint64_t b) {
    uint64_t x = (b & 0xFFu) * 0x0101010101010101ull;
    x &= 0x8040201008040201ull;
    x += 0x00406070787C7E7Full;
    return (x >> 7) & 0x0101010101010101ull;
}

// dst[b] = tab[bit b of w] for b < nb: a table index, not a branch (random bits mispredicted
// half the time).
template <typename T>
inline void spread_bits(const uint64_t* w, uint64_t nb, const T (&tab)[2], T* dst) {
    uint64_t q = 0;
    if constexpr (sizeof(T) == 1) {
        // One-byte cells eight at a time: tab[0] in every lane, xor'd with (tab[0] ^ tab[1]) in
        // the lanes whose bit is set (per cell, a shift, a mask and a table load, is slower).
        static_assert(std::endian::native == std::endian::little, "lane j is byte j in memory");
        uint8_t t0, t1;
        std::memcpy(&t0, &tab[0], 1);
        std::memcpy(&t1, &tab[1], 1);
        const uint64_t base = t0 * 0x0101010101010101ull, diff = static_cast<uint8_t>(t0 ^ t1);
        for (; (q + 1) * 64 <= nb; ++q) {
            const uint64_t word = w[q];
            unsigned char* d = reinterpret_cast<unsigned char*>(dst + q * 64);
            for (int b = 0; b < 8; ++b) {
                const uint64_t v = base ^ (bits_to_bytes(word >> (8 * b)) * diff);
                std::memcpy(d + 8 * b, &v, 8);
            }
        }
    }
    for (; q * 64 < nb; ++q) {
        const uint64_t word = w[q];
        const uint64_t lim = std::min<uint64_t>(64, nb - q * 64);
        T* d = dst + q * 64;
        for (uint64_t k = 0; k < lim; ++k) d[k] = tab[(word >> k) & 1u];
    }
}

// What every view over a causal matrix's bits has (the closures C +- C^T and the cast views
// k * C): elements computed from the bits until the first write materializes them.
class BitView {
public:
    virtual ~BitView() = default;
    virtual bool is_materialized() const = 0;
    // The eager result (packed, the factor folded in): save, export, unsupported operations.
    virtual std::unique_ptr<MatrixBase> materialized_copy() const = 0;
    // The values that are part of the view's value besides the storage and the view state (the
    // derived-value cache key: 2 * C and 3 * C share C's storage with the factor 1).
    virtual std::string cell_key() const = 0;
    // The causal matrix C whose bits the view reads (a strict C for the closures).
    virtual const TriangularMatrix<bool>& bits() const = 0;
    // The stored values, without the view's factor, in complex128 (exact for every view dtype):
    // `one` where C's bit is set, `zero` where it is clear, and a cast view's diagonal shift.
    struct Cells {
        std::complex<double> one, zero;
        std::optional<std::complex<double>> diag;
    };
    virtual Cells cells() const = 0;
};

// What every closure has, whatever its element type (the bits, the sign, materialization).
class BitClosureMatrix : public AntiSymmetricMatrixBase, public BitView {
public:
    // sign = +1: C + C^T; sign = -1: C - C^T, over the storage (shared, CoW) and layout of `bits`,
    // a strict C (its view state is not read).
    BitClosureMatrix(const TriangularMatrix<bool>& bits, int sign, DataType dt)
        : AntiSymmetricMatrixBase(bits.base_rows(), bits.shared_mapper(),
                                  sign > 0 ? Structure::SYMMETRIC : Structure::ANTISYMMETRIC, dt),
          bits_(std::make_shared<TriangularMatrix<bool>>(bits.base_rows(), bits.shared_mapper(), false, bits.layout())),
          sign_(sign > 0 ? 1 : -1) {}

    int sign() const { return sign_; }
    const TriangularMatrix<bool>& bits() const override { return *bits_; }
    const BitView* as_bit_view() const override { return this; }

    // L when every logical element is exactly L * (C(i,j) + sign * C(j,i)) with zeros where
    // both bits are clear, for the bit kernels (matrix-vector products); empty otherwise.
    virtual std::optional<double> bit_unit() const = 0;

protected:
    std::shared_ptr<TriangularMatrix<bool>> bits_;
    int sign_;
};

template <typename T>
class BitClosure final : public BitClosureMatrix {
    // complex128: k * (C - C^T) with a complex k (the Pauli-Jordan operator i a (C - C^T)) and
    // k * (C + C^T).
    static_assert(std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
                      std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>,
                  "closures are int8 / int16 / int32, float64 or complex128");
    static constexpr bool kComplex = std::is_same_v<T, std::complex<double>>;

public:
    BitClosure(const TriangularMatrix<bool>& bits, int sign, T one = T(1), T zero = T(0))
        : BitClosureMatrix(bits, sign, MatrixTraits<T>::data_type), one_(one), zero_(zero) {}

    T one() const { return one_; }
    T zero() const { return zero_; }
    Cells cells() const override { return {std::complex<double>(one_), std::complex<double>(zero_), std::nullopt}; }
    bool is_materialized() const override { return materialized_ != nullptr; }

    // Element without the view factor (the eager packed result's stored value or its mirror).
    T base_get(uint64_t i, uint64_t j) const {
        if (materialized_) return materialized_->get(i, j);
        if (i == j) return sign_ < 0 ? T(0) : zero_;
        const bool lower = i > j;
        if (lower) std::swap(i, j);
        const T v = bits_->get(i, j) ? one_ : zero_;
        return lower ? mirrored(v) : v;
    }
    // The lower triangle's stored value for upper value v: v (C + C^T), or the antisymmetric
    // mirror -v (SymmetricMatrix's, wrapping for integers). Every reader of a closure's lower
    // cells uses this.
    T mirrored(T v) const {
        return sign_ < 0 ? SymmetricMatrix<T>::template mirror_as<Structure::ANTISYMMETRIC>(v) : v;
    }

    // Typed get follows the codebase convention: the stored value WITHOUT the view factor
    // (callers apply it with view_value). Use value() for the logical one.
    T get(uint64_t i, uint64_t j) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        return base_get(i, j);
    }

    // Logical element: the one view rule (ViewValue.hpp; an integer factor wraps as NumPy's).
    // The antisymmetric diagonal is +0.0 whatever the factor.
    std::complex<double> logical(uint64_t i, uint64_t j) const {
        if (sign_ < 0 && i == j && i < rows()) return {0.0, 0.0};
        return view_value(get(i, j), scalar_, is_conjugated());  // (the flag changes complex values only)
    }
    T value(uint64_t i, uint64_t j) const {
        if constexpr (!rules::Rules<T>::is_float) return static_cast<T>(logical(i, j).real());
        else if constexpr (kComplex) return logical(i, j);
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
        if (materialized_) {
            const uint64_t n = rows();
            auto out = std::make_unique<SymmetricMatrix<T>>(n, "", sign_ < 0 ? Structure::ANTISYMMETRIC : Structure::SYMMETRIC);
            for (uint64_t i = 0; i < n; ++i) {
                for (uint64_t j = sign_ < 0 ? i + 1 : i; j < n; ++j) out->set(i, j, value(i, j));
            }
            return out;
        }
        return packed(true);
    }

    std::string cell_key() const override { return bit_cell_key(one_, zero_); }

    std::optional<double> bit_unit() const override {
        if (materialized_ || scalar_.imag() != 0.0) return std::nullopt;
        if constexpr (kComplex) {
            return std::nullopt;  // complex values: LinearAlgebra's complex closure matvec
        } else if constexpr (!rules::Rules<T>::is_float) {
            // Integer factors only (integer closures' other scalar ops make a float64 closure).
            if (zero_ != 0) return std::nullopt;
            return static_cast<double>(one_) * scalar_.real();
        } else {
            if (zero_ != 0.0 || !std::isfinite(one_) || !std::isfinite(scalar_.real())) return std::nullopt;
            return view_value(one_, scalar_, false).real();
        }
    }

    // Integer cells: an integer view factor is an O(1) view (the factor composes into the view); other
    // factors change the dtype and go through scalar_op. float64: O(1), the factor composes as the float classes'.
    std::unique_ptr<MatrixBase> multiply_scalar(double s, const std::string& f = "") const override {
        if constexpr (rules::Rules<T>::is_float) return scaled_clone(s);
        else return materialized_copy()->multiply_scalar(s, f);
    }
    std::unique_ptr<MatrixBase> multiply_scalar(int64_t s, const std::string& f = "") const override {
        if constexpr (rules::Rules<T>::is_float) return scaled_clone(static_cast<double>(s));
        else return materialized_copy()->multiply_scalar(s, f);
    }
    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> s, const std::string& f = "") const override {
        if constexpr (kComplex) return scaled_clone(s);  // O(1), the factor composes as the complex classes'
        else return materialized_copy()->multiply_scalar(s, f);
    }

    // (C + C^T)^T = itself; (C - C^T)^T = -(C - C^T): a factor of -1 (as SymmetricMatrix).
    std::unique_ptr<MatrixBase> transpose(const std::string& = "") const override {
        auto c = clone();
        auto out = std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
        if (sign_ < 0) out->set_scalar(-out->get_scalar());
        return out;
    }

    std::unique_ptr<PersistentObject> clone() const override {
        auto out = std::make_unique<BitClosure<T>>(*bits_, sign_, one_, zero_);
        if (materialized_) {
            auto m = materialized_->clone();  // shares packed storage (CoW)
            out->materialized_.reset(static_cast<SymmetricMatrix<T>*>(m.release()));
        }
        out->set_scalar(get_scalar());
        out->set_conjugated(is_conjugated());  // (a complex closure's conj(); a no-op for real ones)
        out->set_seed(get_seed());
        out->set_view_origin(view_origin());
        return out;
    }

private:
    void materialize_in_place() {
        if (materialized_) return;
        // Values without the factor: the factor stays in scalar_ and applies on read.
        materialized_ = packed(false);
    }

    // The packed form from the bits, a stored row at a time: two cell values and the diagonal
    // written straight into each row (set() per element, with its bounds, diagonal and
    // copy-on-write checks, is slower). `logical`: the view
    // factor applied (the eager result), otherwise the stored values.
    std::unique_ptr<SymmetricMatrix<T>> packed(bool logical) const {
        const uint64_t n = rows();
        auto m = std::make_unique<SymmetricMatrix<T>>(n, "", sign_ < 0 ? Structure::ANTISYMMETRIC : Structure::SYMMETRIC);
        auto val = [&](T raw) -> T {
            if (!logical) return raw;
            const std::complex<double> z = view_value(raw, scalar_, is_conjugated());
            if constexpr (!rules::Rules<T>::is_float) return static_cast<T>(z.real());
            else if constexpr (kComplex) return z;
            else return z.real();
        };
        const T v1 = val(one_), v0 = val(zero_);
        const T diag = sign_ < 0 ? T(0) : v0;  // the antisymmetric diagonal is +0
        char* base = reinterpret_cast<char*>(m->data());
        const auto* words = reinterpret_cast<const char*>(bits_->data());
        // Rows on the pool, visited 0, n-1, 1, n-2, ... (row i holds n - i values: equal work per
        // chunk). Parallel, as a serial pass over n^2 / 2 cells is slow.
        ParallelFor(0, n, [&](size_t r) {
            const uint64_t i = (r & 1) ? n - 1 - r / 2 : r / 2;
            T* row = reinterpret_cast<T*>(base + m->get_row_offset(i));  // row[j - i] is (i, j)
            row[0] = diag;
            const uint64_t nb = bits_->row_bits(i), first = bits_->first_col(i);  // first = i + 1
            const auto* w = reinterpret_cast<const uint64_t*>(words + bits_->get_row_offset(i));
            T* dst = row + (first - i);
            const T tab[2] = {v0, v1};
            spread_bits(w, nb, tab, dst);
        });
        return m;
    }

    T one_;
    T zero_;
    std::unique_ptr<SymmetricMatrix<T>> materialized_;
};

// k * C or C / k for a bit triangular matrix C (a causal matrix), int8 / int16 / int32 (the
// value-bounds dtype of k) or float64
// (cast views): computed from C's bits, 1/32 or 1/64 of the memory of the
// packed result. 0.5 * C is the 2D retarded propagator, a * L (L the link matrix) the 4D one.
// A diagonal shift of a strict C (C + I, I - C, C - 2I) has a third value, `diag`,
// on the diagonal.
// Like the float64 closures, the stored region (j > i, with the diagonal if C has one) holds
// one of two values, `one` where C's bit is set and `zero` where it is clear, exactly the eager
// packed result's; the rest is 0, as TriangularMatrix. Transposition is the view flag, as
// TriangularMatrix's (C.T * 2 is lower triangular).
template <typename T>
class BitScaledMatrix final : public TriangularMatrixBase, public BitView {
    static_assert(std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
                      std::is_same_v<T, double>,
                  "cast views are int8 / int16 / int32 or float64");

public:
    // Over the storage (shared, CoW) and layout of C = `bits` (its view state is not read).
    // `diag`: the shift's diagonal value (C strict).
    BitScaledMatrix(const TriangularMatrix<bool>& bits, T one, T zero, std::optional<T> diag = std::nullopt)
        : TriangularMatrixBase(bits.base_rows(), bits.shared_mapper(), Structure::TRIANGULAR, MatrixTraits<T>::data_type),
          bits_(std::make_shared<TriangularMatrix<bool>>(bits.base_rows(), bits.shared_mapper(), bits.has_diagonal(),
                                                         bits.layout())),
          one_(one), zero_(zero), diag_(bits.has_diagonal() ? std::nullopt : diag) {
        has_diagonal_ = bits.has_diagonal() || diag_.has_value();
        set_view_origin(next_view_origin());  // a new evaluation (clone() keeps the source's)
    }

    T one() const { return one_; }
    T zero() const { return zero_; }
    std::optional<T> diag() const { return diag_; }
    Cells cells() const override {
        return {std::complex<double>(one_), std::complex<double>(zero_),
                diag_ ? std::optional<std::complex<double>>(std::complex<double>(*diag_)) : std::nullopt};
    }
    const TriangularMatrix<bool>& bits() const override { return *bits_; }
    const BitView* as_bit_view() const override { return this; }
    bool is_materialized() const override { return materialized_ != nullptr; }
    std::string cell_key() const override {
        return bit_cell_key(one_, zero_) + (diag_ ? bit_cell_key(*diag_, *diag_) : std::string());
    }
    // The stored value at (i, j) of the stored region (j >= i), without the factor.
    T cell(uint64_t i, uint64_t j) const {
        if (i == j && diag_) return *diag_;
        return bits_->get(i, j) ? one_ : zero_;
    }

    // Stored value without the view factor, as TriangularMatrix<T>::get.
    T get(uint64_t i, uint64_t j) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        if (is_transposed()) {
            if (has_diagonal_ ? i < j : i <= j) return T(0);
            std::swap(i, j);
        } else if (has_diagonal_ ? i > j : i >= j) {
            return T(0);
        }
        if (materialized_) return materialized_->get(i, j);
        return cell(i, j);
    }

    void set(uint64_t i, uint64_t j, T value) {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        materialize_in_place();
        if (is_transposed()) std::swap(i, j);  // the stored upper triangle (it checks the region)
        materialized_->set(i, j, value);
    }

    double element_as_double(uint64_t i, uint64_t j) const override { return element_as_complex(i, j).real(); }
    // The empty triangle is a structural zero (ViewValue.hpp), as TriangularMatrix's: under an
    // infinite or nan factor ((0.5 * C) * inf) M[i, j] read nan there, export 0.
    std::complex<double> element_as_complex(uint64_t i, uint64_t j) const override {
        if (i < rows() && j < cols()) {
            const uint64_t r = is_transposed() ? j : i, c = is_transposed() ? i : j;
            if (has_diagonal_ ? r > c : r >= c) return structural_zero<T>(scalar_, false);
        }
        return view_value(get(i, j), scalar_, false);
    }
    void set_element_double(uint64_t i, uint64_t j, double value) override { set(i, j, static_cast<T>(value)); }

    std::unique_ptr<MatrixBase> materialized_copy() const override {
        if (!materialized_) {
            auto out = packed(true);
            out->set_transposed(is_transposed());
            return out;
        }
        const uint64_t n = rows();
        auto out = std::make_unique<TriangularMatrix<T>>(n, "", has_diagonal_);
        for (uint64_t i = 0; i < n; ++i) {
            for (uint64_t j = has_diagonal_ ? i : i + 1; j < n; ++j) {
                const T raw = materialized_ ? materialized_->get(i, j) : cell(i, j);
                const std::complex<double> v = view_value(raw, scalar_, false);
                if constexpr (!rules::Rules<T>::is_float) out->set(i, j, static_cast<T>(v.real()));
                else out->set(i, j, v.real());
            }
        }
        out->set_transposed(is_transposed());
        return out;
    }

    // Integer cells: an integer factor is an O(1) view (the factor composes into the view); others change the dtype.
    // float64: O(1), the factor composes as TriangularMatrix's.
    std::unique_ptr<MatrixBase> multiply_scalar(double s, const std::string& f = "") const override {
        if constexpr (rules::Rules<T>::is_float) return scaled_clone(s);
        else return materialized_copy()->multiply_scalar(s, f);
    }
    std::unique_ptr<MatrixBase> multiply_scalar(int64_t s, const std::string& f = "") const override {
        if constexpr (rules::Rules<T>::is_float) return scaled_clone(static_cast<double>(s));
        else return materialized_copy()->multiply_scalar(s, f);
    }
    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> s, const std::string& f = "") const override {
        return materialized_copy()->multiply_scalar(s, f);
    }

    std::unique_ptr<MatrixBase> transpose(const std::string& = "") const override { return transposed_clone(); }

    std::unique_ptr<PersistentObject> clone() const override {
        auto out = std::make_unique<BitScaledMatrix<T>>(*bits_, one_, zero_, diag_);
        if (materialized_) {
            auto m = materialized_->clone();  // shares the packed storage (CoW)
            out->materialized_.reset(static_cast<TriangularMatrix<T>*>(m.release()));
        }
        out->set_scalar(get_scalar());
        out->set_transposed(is_transposed());
        out->set_seed(get_seed());
        out->set_view_origin(view_origin());
        return out;
    }

private:
    void materialize_in_place() {
        if (materialized_) return;
        // Stored values without the factor (it stays in scalar_), untransposed storage.
        materialized_ = packed(false);
    }

    // The packed triangle from the bits, a stored row at a time (as BitClosure::packed: set()
    // per element was the cost). `logical`: the view factor applied.
    std::unique_ptr<TriangularMatrix<T>> packed(bool logical) const {
        const uint64_t n = rows();
        auto m = std::make_unique<TriangularMatrix<T>>(n, "", has_diagonal_);
        auto val = [&](T raw) -> T {
            if (!logical) return raw;
            const double v = view_value(raw, scalar_, false).real();
            if constexpr (!rules::Rules<T>::is_float) return static_cast<T>(v);
            else return v;
        };
        const T v1 = val(one_), v0 = val(zero_);
        const T vd = diag_ ? val(*diag_) : T(0);
        char* base = reinterpret_cast<char*>(m->data());
        const auto* words = reinterpret_cast<const char*>(bits_->data());
        // Rows on the pool, visited 0, n-1, 1, n-2, ... (equal work per chunk).
        ParallelFor(0, n, [&](size_t r) {
            const uint64_t i = (r & 1) ? n - 1 - r / 2 : r / 2;
            T* row = reinterpret_cast<T*>(base + m->get_row_offset(i));  // from column has_diagonal_ ? i : i + 1
            if (diag_) *row++ = vd;  // the shift's diagonal (C strict)
            const uint64_t nb = bits_->row_bits(i);
            const auto* w = reinterpret_cast<const uint64_t*>(words + bits_->get_row_offset(i));
            const T tab[2] = {v0, v1};
            spread_bits(w, nb, tab, row);
        });
        return m;
    }

    std::shared_ptr<TriangularMatrix<bool>> bits_;
    T one_;
    T zero_;
    std::optional<T> diag_;
    std::unique_ptr<TriangularMatrix<T>> materialized_;
};


template <typename M>
inline constexpr bool is_bit_scaled_v = false;
template <typename T>
inline constexpr bool is_bit_scaled_v<BitScaledMatrix<T>> = true;

template <typename M>
inline constexpr bool is_bit_closure_v = false;
template <typename T>
inline constexpr bool is_bit_closure_v<BitClosure<T>> = true;
// The cell types of the views over causal bits: a cast view k * C (BitScaledMatrix) holds int8,
// int16, int32 or float64 cells; a closure C +- C^T (BitClosure) those and complex128.
template <typename T>
inline constexpr bool is_bit_scaled_cell_v =
    std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> || std::is_same_v<T, double>;
template <typename T>
inline constexpr bool is_bit_closure_cell_v = is_bit_scaled_cell_v<T> || std::is_same_v<T, std::complex<double>>;

// The element type of a closure class (void for any other class).
template <typename M>
struct bit_closure_element { using type = void; };
template <typename T>
struct bit_closure_element<BitClosure<T>> { using type = T; };
template <typename T>
struct bit_closure_element<BitScaledMatrix<T>> { using type = T; };

}  // namespace pycauset
