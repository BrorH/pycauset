#pragma once
// Derived-value algebra: a whole-matrix quantity of a
// view answered from the same quantity of another view of the same storage, when one is
// cached, instead of computing it. Two views of one storage S are m = k * op(S) and
// m0 = k0 * op0(S) (op: conjugation and transposition flags; k the factor, for a closure or
// cast view over causal bits whose other cells are 0 the factor times its set cells' value), so
// m = r * op'(m0) with r = k / conj?(k0) and op' = op o op0. Then
//   sum, trace      r * conj?(v0)                  det      r^n * conj?(d0)
//   slogdet         sign (r/|r|)^n conj?(s0), log n log|r| + l0
//   norm            |r| * v0 (ord 1 and inf swap under a transposition)
//   matrix_rank     v0 (NumPy's default tolerance only: an explicit one is absolute)
//   eigvals         r * conj?(lambda0), in lambda0's order; a transposition only where the class
//                   makes S symmetric or Hermitian (symmetric, Hermitian, diagonal, identity)
//   eigvalsh        r * lambda0 for a real r (reversed for r < 0); a transposition only where the
//                   class makes S Hermitian (symmetric, Hermitian, diagonal, identity), as eigvalsh
//                   reads one triangle
//   svdvals         |r| * sigma0
//   inv             (1/r) * op'(inv(m0)): an O(1) view of the cached inverse
// One or two roundings away from computing it (the derived answer is cached under the view's
// own key, so every later call returns the same bits); a transposition alone (r = 1) is exact.
// float64 and complex128 views share answers (both computed in double precision); every other
// dtype only with itself (half and single precision only by a factor of +-1: their views' values
// are rounded), and integer and bool views only by transposition (their factors
// wrap). Deriving is O(1) or O(n), plus for a float64 / complex128 factor other than +-1 one
// O(n^2) scan of the storage a version (factors_in_range): cheaper than computing. A non-finite answer, or
// r^n out of range, falls back to computing. Records are not saved with files (only the
// views' own entries, DERIVED_CACHE.md D.3).

#include <algorithm>
#include <any>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/vector/DenseVector.hpp"

namespace pycauset::derived_algebra {

enum class Rule { Linear, Det, Slogdet, Norm, Rank, Eigvals, Eigvalsh, Svdvals, Inv };

// m = k * conj^c(transpose^t(S)); `key` names S, the quantity and its parameters as seen by S.
struct Basis {
    std::string key;
    std::complex<double> k{1.0, 0.0};
    bool c = false;
    bool t = false;
    DataType dt = DataType::UNKNOWN;
    Structure structure = Structure::UNKNOWN;
    bool exact = false;  // shares only with views of the same dtype and factor (by transposition)
};

// A computed answer and the view it was computed for.
template <typename V>
struct Record {
    Basis basis;
    V value;
};

// m = r * conj^g(transpose^tau(m0)).
struct Relation {
    std::complex<double> r{1.0, 0.0};
    bool g = false;
    bool tau = false;
};

inline bool exact_only(DataType dt) { return !is_real_float_dtype(dt) && !is_complex_dtype(dt); }

// The largest value of an integer dtype (0 for the others).
inline double int_max(DataType dt) {
    switch (dt) {
        case DataType::INT8: return 127.0;
        case DataType::UINT8: return 255.0;
        case DataType::INT16: return 32767.0;
        case DataType::UINT16: return 65535.0;
        case DataType::INT32: return 2147483647.0;
        case DataType::UINT32: return 4294967295.0;
        default: return 0.0;
    }
}

inline std::string norm_of_transpose(const std::string& ord) {
    if (ord == "1") return "inf";
    if (ord == "inf") return "1";
    if (ord == "-1") return "-inf";
    if (ord == "-inf") return "-1";
    return ord;
}

// The value of a set cell of a closure or cast view over causal bits whose other cells are 0
// (no diagonal value): such a view is that value times a fixed 0 / +-1 pattern.
template <typename T>
bool pattern_unit_as(const MatrixBase& m, bool& found, std::complex<double>& one) {
    if (const auto* c = dynamic_cast<const BitClosure<T>*>(&m)) {
        found = c->zero() == T(0) && c->one() != T(0);
        one = scalar::to_complex_double(c->one());
        return true;
    }
    if constexpr (!std::is_same_v<T, std::complex<double>>) {  // (cast views are real)
        if (const auto* b = dynamic_cast<const BitScaledMatrix<T>*>(&m)) {
            found = !b->diag() && b->zero() == T(0) && b->one() != T(0);
            one = scalar::to_complex_double(b->one());
            return true;
        }
    }
    return false;
}
inline bool pattern_unit(const MatrixBase& m, std::complex<double>& one) {
    bool found = false;
    pattern_unit_as<int8_t>(m, found, one) || pattern_unit_as<int16_t>(m, found, one) ||
        pattern_unit_as<int32_t>(m, found, one) || pattern_unit_as<double>(m, found, one) ||
        pattern_unit_as<std::complex<double>>(m, found, one);
    return found;
}

inline std::optional<Basis> basis_of(const MatrixBase& m, Rule rule, const char* quantity, const std::string& params) {
    if (!derived_cache::enabled().load(std::memory_order_relaxed) || m.is_subview() || !m.shared_mapper())
        return std::nullopt;
    Basis b;
    b.dt = m.get_data_type();
    b.structure = m.get_structure();
    const std::complex<double> s = m.get_scalar();
    const bool flag = m.is_conjugated();
    if (!is_complex_dtype(b.dt) && s.imag() != 0.0) return std::nullopt;  // (not a view this engine makes)
    b.k = flag ? std::conj(s) : s;
    b.c = flag && is_complex_dtype(b.dt);
    b.t = m.is_transposed();
    std::string pattern;
    if (const auto* v = dynamic_cast<const BitView*>(&m)) {
        if (v->is_materialized()) return std::nullopt;
        std::complex<double> one;
        if (pattern_unit(m, one)) {
            const std::complex<double> z = one * s;  // the set cells' value (the pattern is real)
            b.k = flag ? std::conj(z) : z;
            b.c = false;
            pattern = "|P";
        } else {
            pattern = v->cell_key();
        }
    }
    if (!std::isfinite(b.k.real()) || !std::isfinite(b.k.imag()) || b.k == std::complex<double>(0.0, 0.0))
        return std::nullopt;
    // Integer and bool views share by transposition only: an integer factor wraps (NumPy's rule),
    // and sums are exact integers. Where a quantity is computed in float64 anyway (LAPACK's dtype
    // for them: det, slogdet, norms, rank, eigenvalues, singular values) and the view's values are
    // exactly k times its storage's (factor 1, or a closure / cast-view pattern whose k fits the
    // dtype), the view joins float64's: eigvals(C - C^T) answers eigvals(0.5j * (C - C^T)).
    b.exact = exact_only(b.dt);
    if (b.exact && rule != Rule::Linear && rule != Rule::Inv) {
        const bool fits = pattern.empty()
                              ? b.k == std::complex<double>(1.0, 0.0)
                              : pattern == "|P" && b.k.imag() == 0.0 && std::trunc(b.k.real()) == b.k.real() &&
                                    std::abs(b.k.real()) <= int_max(b.dt);
        if (fits) b.exact = false;
    }
    std::string p = params;
    if (rule == Rule::Norm && b.t) p = norm_of_transpose(params);
    if (rule == Rule::Rank && (params.empty() || params[0] != '-')) return std::nullopt;  // an explicit tolerance
    const auto* tri = dynamic_cast<const TriangularMatrixBase*>(&m);
    const DataType cls = b.exact ? b.dt
                                 : (b.dt == DataType::COMPLEX_FLOAT64 || exact_only(b.dt) ? DataType::FLOAT64 : b.dt);
    b.key = std::string("L4|") + quantity + "|" + p + "|" + dtype_name(cls) + "|" +
            std::to_string(static_cast<int>(b.structure)) + "|" + (tri && tri->has_diagonal() ? "1" : "0") + pattern;
    return b;
}

// m = r * op'(m0) holds for the values only where neither view's factor takes a stored value past
// the double range or into subnormals (VERIFY 186: with sum(A) = 0 cached for A = [[3, 2], [0, -5]],
// sum(1e308 * A), whose values hold inf and -inf, was answered 0 for NumPy's nan; rank(5e-324 * A)
// 2 for 1). A factor of +-1 keeps every value; any other needs the storage's magnitudes (one scan
// a version, kept with the storage; sum and trace, cheaper than the scan, derive only where they
// are kept). A closure or cast view whose cells are its factor and 0 (`|P`) has no other value.
inline bool factors_in_range(const MatrixBase& m, const Basis& b0, const Basis& b, Rule rule) {
    const auto sign = [](std::complex<double> k) {
        return k == std::complex<double>(1.0, 0.0) || k == std::complex<double>(-1.0, 0.0);
    };
    const auto wide = [&](const Basis& x) {
        return (x.dt == DataType::FLOAT64 || x.dt == DataType::COMPLEX_FLOAT64) && !sign(x.k);
    };
    if (!wide(b) && !wide(b0)) return true;
    if (b.key.size() >= 2 && b.key.compare(b.key.size() - 2, 2, "|P") == 0) return true;
    const auto mags = stored_magnitudes(m, rule != Rule::Linear);
    if (!mags || mags->nonfinite) return false;
    if (mags->hi == 0.0) return true;  // all zero
    for (const Basis* x : {&b, &b0}) {
        if (!wide(*x)) continue;
        const double kr = std::abs(x->k.real()), ki = std::abs(x->k.imag());
        const double big = kr + ki;
        const double tiny = kr == 0.0 ? ki : (ki == 0.0 ? kr : std::min(kr, ki));
        if (mags->hi * big > std::numeric_limits<double>::max() / 4 ||
            mags->lo * tiny < std::numeric_limits<double>::min())
            return false;
    }
    return true;
}

// How m relates to the record's view; nullopt where the rule does not apply.
inline std::optional<Relation> relation(const Basis& b0, const Basis& b, Rule rule) {
    Relation rel;
    rel.g = b.c != b0.c;
    rel.tau = b.t != b0.t;
    if (b.exact || b0.exact) {
        if (b.dt != b0.dt || b.k != b0.k || b.c != b0.c) return std::nullopt;
        rel.r = {1.0, 0.0};
    } else {
        const std::complex<double> k0 = rel.g ? std::conj(b0.k) : b0.k;
        rel.r = b.k == k0 ? std::complex<double>(1.0, 0.0) : b.k / k0;
        if (!std::isfinite(rel.r.real()) || !std::isfinite(rel.r.imag()) || rel.r == std::complex<double>(0.0, 0.0))
            return std::nullopt;
    }
    // Half and single storage: a view's values are k * S rounded to the storage's precision
    // (ViewValue.hpp, VERIFY 38), not exactly r times m0's, so only a negation, conjugation or
    // transposition derives (exact); any other factor computes. Derived from a cached unscaled
    // answer, det(2.5 * D) of a float16 D depended on what had been computed before (VERIFY 121).
    if (rel.r != std::complex<double>(1.0, 0.0) && rel.r != std::complex<double>(-1.0, 0.0)) {
        const DataType d = b.dt;
        if (d == DataType::FLOAT16 || d == DataType::FLOAT32 || d == DataType::COMPLEX_FLOAT16 ||
            d == DataType::COMPLEX_FLOAT32)
            return std::nullopt;
    }
    // A transposition keeps the eigenvalues but not LAPACK's order of them (nor their last bits),
    // so eigvals derives across one only where the class makes the matrix its own transpose up to
    // conjugation (VERIFY 152: eigvals(A) answered in A.T's order once eigvals(A.T) was asked).
    if (rule == Rule::Eigvals && rel.tau && b.structure != Structure::SYMMETRIC &&
        b.structure != Structure::HERMITIAN && b.structure != Structure::DIAGONAL &&
        b.structure != Structure::IDENTITY)
        return std::nullopt;
    if (rule == Rule::Eigvalsh) {
        if (rel.r.imag() != 0.0) return std::nullopt;
        if (rel.tau && b.structure != Structure::SYMMETRIC && b.structure != Structure::HERMITIAN &&
            b.structure != Structure::DIAGONAL && b.structure != Structure::IDENTITY)
            return std::nullopt;
    }
    if (rule == Rule::Inv) {
        if (b.dt != b0.dt) return std::nullopt;  // the inverse's dtype follows the operand's
        if (!is_complex_dtype(b.dt) && rel.r.imag() != 0.0) return std::nullopt;
    }
    return rel;
}

inline bool finite(std::complex<double> z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

// z^n by squaring (log2 n roundings); nullopt when it leaves the finite non-zero range.
inline std::optional<std::complex<double>> power(std::complex<double> z, uint64_t n) {
    std::complex<double> out(1.0, 0.0);
    if (z.imag() == 0.0) {
        out = {std::pow(z.real(), static_cast<double>(n)), 0.0};
    } else {
        std::complex<double> base = z;
        for (uint64_t e = n; e; e >>= 1) {
            if (e & 1) out *= base;
            if (e > 1) base *= base;
        }
    }
    if (!finite(out) || out == std::complex<double>(0.0, 0.0)) return std::nullopt;
    return out;
}

// m * 2^e: z^n beyond double range (2.5^1000), the exponent kept apart.
struct Scaled {
    std::complex<double> m{1.0, 0.0};
    int64_t e = 0;
};
inline void renormalize(Scaled& s) {
    const double top = std::max(std::abs(s.m.real()), std::abs(s.m.imag()));
    if (top == 0.0 || !std::isfinite(top)) return;
    int ex = 0;
    std::frexp(top, &ex);
    s.m = {std::ldexp(s.m.real(), -ex), std::ldexp(s.m.imag(), -ex)};
    s.e += ex;
}
inline Scaled scaled_power(std::complex<double> z, uint64_t n) {
    Scaled out, base;
    base.m = z;
    renormalize(base);
    for (uint64_t e = n; e; e >>= 1) {
        if (e & 1) {
            out.m = out.m * base.m;
            out.e += base.e;
            renormalize(out);
        }
        if (e > 1) {
            base.m = base.m * base.m;
            base.e *= 2;
            renormalize(base);
        }
    }
    return out;
}
inline std::complex<double> times_power_of_two(std::complex<double> z, int64_t e) {
    const int ee = static_cast<int>(std::clamp<int64_t>(e, -100000, 100000));  // beyond: 0 or inf either way
    return {std::ldexp(z.real(), ee), std::ldexp(z.imag(), ee)};
}

inline std::complex<double> times(std::complex<double> r, std::complex<double> z) {
    if (r == std::complex<double>(1.0, 0.0)) return z;
    if (r.imag() == 0.0 && z.imag() == 0.0) return {r.real() * z.real(), 0.0};
    return r * z;
}

// The scalar answers.
template <typename V>
std::optional<V> derive_scalar(const V& v0, const Relation& rel, Rule rule, const MatrixBase& m) {
    auto cj = [&](std::complex<double> z) { return rel.g ? std::conj(z) : z; };
    if constexpr (std::is_same_v<V, ReductionValue>) {
        if (v0.kind == ReductionValue::Kind::Int) {
            if (rel.r != std::complex<double>(1.0, 0.0)) return std::nullopt;
            return v0;
        }
        const std::complex<double> z0 = v0.kind == ReductionValue::Kind::Real ? std::complex<double>(v0.r, 0.0) : v0.c;
        if (!finite(z0)) return std::nullopt;
        const std::complex<double> z = times(rel.r, cj(z0));
        ReductionValue out;
        if (is_complex_dtype(m.get_data_type())) {
            out.kind = ReductionValue::Kind::Complex;
            out.c = z;
        } else {
            out.kind = ReductionValue::Kind::Real;
            out.r = z.real();
        }
        return out;
    } else if constexpr (std::is_same_v<V, std::complex<double>>) {  // det
        if (!finite(v0)) return std::nullopt;
        if (rel.r == std::complex<double>(1.0, 0.0)) return cj(v0);
        // A zero or subnormal determinant may be one that underflowed (0.5 Q at n = 2000: -0.0, |det|
        // 2^-2000), without the digits r^n would bring back: det(2.5 A) gave -0.0 where it is
        // -6.6e193, and from -1e-320 a value 1.1e-5 off (round 20). Computed afresh then, unless
        // |r| = 1 (a sign or a phase: exact).
        if (std::abs(rel.r) != 1.0 && std::max(std::abs(v0.real()), std::abs(v0.imag())) < std::numeric_limits<double>::min())
            return std::nullopt;
        if (const auto p = power(rel.r, m.rows())) {
            const std::complex<double> d = times(*p, cj(v0));
            if (finite(d) && d != std::complex<double>(0.0, 0.0)) return d;
        }
        // r^n or the product out of range: mantissa and exponent apart (the answer may be inf or
        // 0, as the pivots' product would be).
        const Scaled p = scaled_power(rel.r, m.rows());
        return times_power_of_two(times(p.m, cj(v0)), p.e);
    } else if constexpr (std::is_same_v<V, std::pair<std::complex<double>, double>>) {  // slogdet
        if (!finite(v0.first) || std::isnan(v0.second) || v0.second == HUGE_VAL) return std::nullopt;
        if (rel.r == std::complex<double>(1.0, 0.0)) return V(cj(v0.first), v0.second);
        const double a = std::abs(rel.r);
        const auto ph = power(rel.r / a, m.rows());
        if (!ph) return std::nullopt;
        return V(times(*ph, cj(v0.first)), static_cast<double>(m.rows()) * std::log(a) + v0.second);
    } else if constexpr (std::is_same_v<V, double>) {  // norm
        if (!std::isfinite(v0)) return std::nullopt;
        return rel.r == std::complex<double>(1.0, 0.0) ? v0 : std::abs(rel.r) * v0;
    } else {  // rank
        (void)rule;
        return v0;
    }
}

// A new dense vector of `dt` holding `z` (real dtypes take the real parts); nullptr for a dtype
// outside the LAPACK results' (float32 / float64 / complex64 / complex128).
inline std::unique_ptr<VectorBase> make_vector(DataType dt, const std::vector<std::complex<double>>& z) {
    auto out = ObjectFactory::create_vector(z.size(), dt, Structure::VECTOR, "");
    if (auto* d = dynamic_cast<DenseVector<double>*>(out.get())) {
        for (size_t i = 0; i < z.size(); ++i) d->set(i, z[i].real());
    } else if (auto* f = dynamic_cast<DenseVector<float>*>(out.get())) {
        for (size_t i = 0; i < z.size(); ++i) f->set(i, static_cast<float>(z[i].real()));
    } else if (auto* cd = dynamic_cast<DenseVector<std::complex<double>>*>(out.get())) {
        for (size_t i = 0; i < z.size(); ++i) cd->set(i, z[i]);
    } else if (auto* cf = dynamic_cast<DenseVector<std::complex<float>>*>(out.get())) {
        for (size_t i = 0; i < z.size(); ++i) cf->set(i, std::complex<float>(z[i]));
    } else {
        return nullptr;
    }
    return out;
}

// eigvals / eigvalsh / svdvals.
inline std::unique_ptr<VectorBase> derive_vector(const VectorBase& v0, const Relation& rel, Rule rule) {
    const uint64_t n = v0.size();
    std::vector<std::complex<double>> z(n);
    for (uint64_t i = 0; i < n; ++i) {
        z[i] = v0.get_element_as_complex(i);
        if (!finite(z[i])) return nullptr;
    }
    if (rule == Rule::Svdvals) {
        const double a = std::abs(rel.r);
        if (a != 1.0)
            for (auto& x : z) x = {a * x.real(), 0.0};
    } else {
        for (auto& x : z) x = times(rel.r, rel.g ? std::conj(x) : x);
        if (rule == Rule::Eigvalsh && rel.r.real() < 0.0) std::reverse(z.begin(), z.end());  // ascending again
    }
    for (const auto& x : z)
        if (!finite(x)) return nullptr;
    return make_vector(v0.get_data_type(), z);
}

// inv: (1/r) * op'(inv(m0)), a view of the cached inverse.
inline std::unique_ptr<MatrixBase> derive_inverse(const MatrixBase& r0, const Relation& rel) {
    auto out = std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(r0.clone().release()));
    if (rel.tau) out = out->transposed_clone();
    if (rel.g) out->set_conjugated(!out->is_conjugated());
    if (rel.r != std::complex<double>(1.0, 0.0)) {
        const std::complex<double> f = std::complex<double>(1.0, 0.0) / rel.r;
        if (!finite(f)) return nullptr;
        out = f.imag() == 0.0 ? out->scaled_clone(f.real()) : out->scaled_clone(f);
    }
    return out;
}

// The record of `b` in m's storage, if any.
template <typename V>
const Record<V>* find_record(const std::shared_ptr<MemoryMapper>& mapper, const Basis& b, std::any& slot) {
    if (!mapper->cache_get(b.key, slot)) return nullptr;
    return std::any_cast<Record<V>>(&slot);
}
template <typename V>
void keep_record(const std::shared_ptr<MemoryMapper>& mapper, uint64_t version, const Basis& b, V value) {
    std::any slot;
    if (mapper->cache_get(b.key, slot)) return;  // the first answer stays the source
    mapper->cache_put(b.key, version, std::any(Record<V>{b, std::move(value)}));
}

// The cache's `cached<V>` with the algebra on a miss.
template <typename V, typename F>
V scalar(const MatrixBase& m, Rule rule, const char* quantity, const std::string& params, F&& compute) {
    const auto b = basis_of(m, rule, quantity, params);
    if (!b) return cached<V>(m, quantity, params, std::forward<F>(compute));
    const auto mapper = m.shared_mapper();
    const uint64_t version = mapper->version();
    bool computed = false;
    V out = cached<V>(m, quantity, params, [&]() -> V {
        std::any slot;
        if (const auto* rec = find_record<V>(mapper, *b, slot)) {
            const auto rel = relation(rec->basis, *b, rule);
            if (rel && factors_in_range(m, rec->basis, *b, rule)) {
                if (auto d = derive_scalar(rec->value, *rel, rule, m)) {
                    derived_cache::hits().fetch_add(1, std::memory_order_relaxed);
                    return *d;
                }
            }
        }
        computed = true;
        return compute();
    });
    if (computed) keep_record<V>(mapper, version, *b, out);
    return out;
}

// cached_vector with the algebra.
template <typename F>
std::unique_ptr<VectorBase> vector(const MatrixBase& m, Rule rule, const char* quantity, F&& compute) {
    const auto b = basis_of(m, rule, quantity, "");
    if (!b) return cached_vector(m, quantity, std::forward<F>(compute));
    using Held = std::shared_ptr<const VectorBase>;
    const auto mapper = m.shared_mapper();
    const uint64_t version = mapper->version();
    bool computed = false;
    auto out = cached_vector(m, quantity, [&]() -> std::unique_ptr<VectorBase> {
        std::any slot;
        if (const auto* rec = find_record<Held>(mapper, *b, slot)) {
            const auto rel = relation(rec->basis, *b, rule);
            if (rel && factors_in_range(m, rec->basis, *b, rule)) {
                if (auto d = derive_vector(*rec->value, *rel, rule)) {
                    derived_cache::hits().fetch_add(1, std::memory_order_relaxed);
                    return d;
                }
            }
        }
        computed = true;
        return compute();
    });
    if (computed && out)
        keep_record<Held>(mapper, version, *b, Held(derived_cache::clone_as(*out)));
    return out;
}

// cached_matrix (inv) with the algebra; records only for results the cache keeps.
template <typename F>
std::unique_ptr<MatrixBase> inverse(const MatrixBase& m, const char* quantity, F&& compute) {
    const auto b = basis_of(m, Rule::Inv, quantity, "");
    if (!b) return cached_matrix(m, quantity, std::forward<F>(compute));
    using Held = std::shared_ptr<const MatrixBase>;
    const auto mapper = m.shared_mapper();
    const uint64_t version = mapper->version();
    bool computed = false;
    auto out = cached_matrix(m, quantity, [&]() -> std::unique_ptr<MatrixBase> {
        std::any slot;
        if (const auto* rec = find_record<Held>(mapper, *b, slot)) {
            const auto rel = relation(rec->basis, *b, Rule::Inv);
            if (rel && factors_in_range(m, rec->basis, *b, Rule::Inv)) {
                if (auto d = derive_inverse(*rec->value, *rel)) {
                    derived_cache::hits().fetch_add(1, std::memory_order_relaxed);
                    return d;
                }
            }
        }
        computed = true;
        return compute();
    });
    if (computed && out && derived_cache::keepable(*out))
        keep_record<Held>(mapper, version, *b, Held(derived_cache::clone_as(*out)));
    return out;
}

}  // namespace pycauset::derived_algebra
