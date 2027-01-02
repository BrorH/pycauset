#pragma once

// Derived-value cache: results of whole-matrix computations (scalars: determinant, slogdet,
// trace, sum, norms, rank; and objects, D.4: inverse, factors, eigen- and singular vectors, kept
// as container sections on save) are kept on the
// matrix's storage and dropped the moment the storage can change (MemoryMapper::bump_version,
// called by PersistentObject::ensure_unique before every write).
//
// Exactness: an entry is keyed on the exact view (class, structure, factor, conjugation,
// transposition) and on the parameters, so a cached answer is bit-for-bit what recomputing
// would return now. (The spec's view rules, deriving A * s from A's entry, are not used: they
// round differently from recomputation.) Windows (`m[1:4, 2:6]`) and objects without storage
// are not cached.

#include "pycauset/core/ClassQuestions.hpp"
#include <any>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset {

namespace derived_cache {
// Counters for tests and the atlas (hits and stores since start); the switch is for timing
// a cold computation. One copy per process: defined in core/ProcessState.cpp (inline functions'
// statics are one per DLL on Windows).
std::atomic<uint64_t>& hits();
std::atomic<uint64_t>& stores();
std::atomic<bool>& enabled();
// With the cache off, an object's value range (its exact extremes: what the integer dtype rule
// reads) is still remembered when this is set. For timing an operation as it runs by default
// from its second call on an operand, without a cached result (tests/atlas/timing.py).
std::atomic<bool>& ranges_kept();
inline bool ranges_on() {
    return enabled().load(std::memory_order_relaxed) || ranges_kept().load(std::memory_order_relaxed);
}

// The key names the matrix by what makes its values differ for the same storage: dtype,
// structure (a C + C^T closure is int32 symmetric over C's bool triangular bits), a triangle's
// diagonal, and the view. Portable (no compiler type names): keys are saved with the file.
inline std::string view_key(const MatrixBase& m, const char* quantity, const std::string& params) {
    const std::complex<double> s = m.get_scalar();
    char factor[80] = "|0x1p+0|0x0p+0|";  // (a plain matrix's, asked by every small call: no formatting)
    // %a: the factor exactly (hex float), so 0.1 and 0.1000000000001 are different keys.
    if (s.real() != 1.0 || s.imag() != 0.0 || std::signbit(s.imag())) std::snprintf(factor, sizeof factor, "|%a|%a|", s.real(), s.imag());
    const auto flag = [](bool on) { return on ? "1" : "0"; };
    std::string key;
    key.reserve(96);
    key.append(quantity).append("|").append(params).append("|").append(dtype_name(m.get_data_type())).append("|");
    key.append(std::to_string(static_cast<int>(m.get_structure()))).append("|").append(flag(cls::stored_diagonal(m))).append(factor);
    key.append(flag(m.is_conjugated())).append("|").append(flag(m.is_transposed()));
    // A bit view's cell values are part of its value (0.5 * (C - C.T) and 0.25 * (C - C.T),
    // 2 * C and 3 * C, share C's storage with the factor 1).
    if (const auto* v = cls::bit_view(m)) key += v->cell_key();
    return key;
}

// "No read", asked first: the storage that keeps m's derived values, null where none does. Not a window's, and not a
// written lazy closure's: it holds its own values (materialized) but keeps C's bit storage as its mapper, shared
// with C's other closures, and a write to one closure would answer for every other.
inline std::shared_ptr<MemoryMapper> keeper(const MatrixBase& m) {
    if (m.is_subview()) return nullptr;
    if (const auto* v = cls::bit_view(m); v && v->is_materialized()) return nullptr;
    return m.shared_mapper();
}
// The value kept there under `key` (in `slot`), null where there is none.
template <typename V>
const V* find(const MemoryMapper& keeper, const std::string& key, std::any& slot) {
    return keeper.cache_get(key, slot) ? std::any_cast<V>(&slot) : nullptr;
}

// compute() through the cache of m's storage when `on` and keep(result) allows; Held is the
// stored (shared, copyable) form.
template <typename Held, typename F, typename ToHeld, typename FromHeld, typename Keep>
auto cached_if(bool on, const MatrixBase& m, const char* quantity, const std::string& params, F&& compute, ToHeld&& to_held,
               FromHeld&& from_held, Keep&& keep) -> decltype(compute()) {
    const auto mapper = on ? keeper(m) : nullptr;
    if (!mapper) return compute();
    const std::string key = view_key(m, quantity, params);
    std::any hit;
    if (const Held* h = find<Held>(*mapper, key, hit)) {
        hits().fetch_add(1, std::memory_order_relaxed);
        return from_held(*h);
    }
    const uint64_t version = mapper->version();
    auto fresh = compute();
    if (keep(fresh)) {
        mapper->cache_put(key, version, std::any(to_held(fresh)));
        stores().fetch_add(1, std::memory_order_relaxed);
    }
    return fresh;
}
}  // namespace derived_cache

// compute() through the cache of m's storage when `on`. V must be copyable.
template <typename V, typename F>
V cached_when(bool on, const MatrixBase& m, const char* quantity, const std::string& params, F&& compute) {
    auto same = [](const V& v) { return v; };
    return derived_cache::cached_if<V>(on, m, quantity, params, [&]() -> V { return compute(); }, same, same,
                                       [](const V&) { return true; });
}
template <typename V, typename F>
V cached(const MatrixBase& m, const char* quantity, const std::string& params, F&& compute) {
    return cached_when<V>(derived_cache::enabled().load(std::memory_order_relaxed), m, quantity, params,
                          std::forward<F>(compute));
}

// Vector-valued results (eigenvalues): the cache holds one copy-on-write clone of the result
// and every call returns a new clone of it (O(1): the clones share the storage, and a write to
// one copies it first, so the cached vector never changes).
// `params`: the question's parameters (a top-k solver's k and tolerance), part of the key.
template <typename F>
std::unique_ptr<VectorBase> cached_vector(const MatrixBase& m, const char* quantity, const std::string& params,
                                          F&& compute) {
    auto clone_of = [](const VectorBase& v) {
        return std::unique_ptr<VectorBase>(static_cast<VectorBase*>(v.clone().release()));
    };
    std::shared_ptr<const VectorBase> held;
    std::unique_ptr<VectorBase> fresh;
    held = cached<std::shared_ptr<const VectorBase>>(m, quantity, params, [&] {
        fresh = compute();
        return std::shared_ptr<const VectorBase>(clone_of(*fresh));
    });
    if (fresh) return fresh;  // computed now: the caller gets the original
    return clone_of(*held);
}
template <typename F>
std::unique_ptr<VectorBase> cached_vector(const MatrixBase& m, const char* quantity, F&& compute) {
    return cached_vector(m, quantity, std::string(), std::forward<F>(compute));
}

// Matrix-valued results (the inverse, eigenvectors), as cached_vector: one
// copy-on-write clone held, a new clone per call. Kept only while small and in RAM: an entry
// keeps its result alive as long as the source storage, and a NumPy user does not expect
// inv(A) to hold memory afterwards. A result above kMatrixEntryBytes or in a file is returned
// and not kept (a memory rule: the values are the same either way). Saved with files as
// payload sections (_derived_cache_export_objects, persistence.py).
inline constexpr uint64_t kMatrixEntryBytes = uint64_t{64} << 20;

namespace derived_cache {
template <typename O>
bool keepable(const O& o) {
    const auto mapper = o.shared_mapper();
    return mapper && o.get_backing_file() == ":memory:" && mapper->get_data_size() <= kMatrixEntryBytes;
}
template <typename O>
std::unique_ptr<O> clone_as(const O& o) { return std::unique_ptr<O>(static_cast<O*>(o.clone().release())); }

}  // namespace derived_cache

template <typename F>
std::unique_ptr<MatrixBase> cached_matrix(const MatrixBase& m, const char* quantity, F&& compute) {
    using derived_cache::clone_as;
    using Held = std::shared_ptr<const MatrixBase>;
    return derived_cache::cached_if<Held>(
        derived_cache::enabled().load(std::memory_order_relaxed), m, quantity, "", std::forward<F>(compute),
        [](const std::unique_ptr<MatrixBase>& r) { return Held(clone_as(*r)); },
        [](const Held& h) { return clone_as(*h); },
        [](const std::unique_ptr<MatrixBase>& r) { return derived_cache::keepable(*r); });
}

// (values, vectors) pairs: eig, eigh, and the top-k solvers' (`params`: k, the tolerance, ...).
// Both parts are objects: a values-only answer is a cached_vector (a held entry is saved with the
// file, part by part).
template <typename F>
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> cached_pair(const MatrixBase& m, const char* quantity,
                                                                                const std::string& params, F&& compute) {
    using derived_cache::clone_as;
    using Held = std::pair<std::shared_ptr<const VectorBase>, std::shared_ptr<const MatrixBase>>;
    using Result = std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>>;
    return derived_cache::cached_if<Held>(
        derived_cache::enabled().load(std::memory_order_relaxed), m, quantity, params, std::forward<F>(compute),
        [](const Result& r) { return Held(clone_as(*r.first), clone_as(*r.second)); },
        [](const Held& h) { return Result(clone_as(*h.first), clone_as(*h.second)); },
        [](const Result& r) { return derived_cache::keepable(*r.first) && derived_cache::keepable(*r.second); });
}
template <typename F>
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> cached_pair(const MatrixBase& m, const char* quantity,
                                                                                F&& compute) {
    return cached_pair(m, quantity, std::string(), std::forward<F>(compute));
}

// Tuples of factors (lu, qr, the full svd): every part kept or none.
template <typename... Ts, typename F>
std::tuple<std::unique_ptr<Ts>...> cached_tuple(const MatrixBase& m, const char* quantity, const std::string& params,
                                                F&& compute) {
    using derived_cache::clone_as;
    using Held = std::tuple<std::shared_ptr<const Ts>...>;
    using Result = std::tuple<std::unique_ptr<Ts>...>;
    return derived_cache::cached_if<Held>(
        derived_cache::enabled().load(std::memory_order_relaxed), m, quantity, params, std::forward<F>(compute),
        [](const Result& r) { return std::apply([](const auto&... p) { return Held(clone_as(*p)...); }, r); },
        [](const Held& h) { return std::apply([](const auto&... p) { return Result(clone_as(*p)...); }, h); },
        [](const Result& r) { return std::apply([](const auto&... p) { return (derived_cache::keepable(*p) && ...); }, r); });
}

}  // namespace pycauset
