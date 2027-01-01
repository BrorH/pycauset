#pragma once
// The one value reader (documentation/dev/design/OPERATOR_LAYER.md §3.1): an operand's logical values (the
// view rule of ViewValue.hpp applied) in a kernel's compute type C, a row segment at a time.
//
//     values::Reader<double> r(a);                 // the class is dispatched here, once
//     const double* x = r.segment(i, j0, j1, buf); // (i, j) for j in [j0, j1)
//
// The segment is the storage itself when the operand is stored in C, row-contiguous, with no
// factor or conjugation (zero copy: the fast cells are the cells where the copy is skipped);
// stored values converted by the rule when the segment lies in storage; the segment's columns read in
// bulk (RawRows.hpp) and converted otherwise (bits, closures, transposed packed classes, identities). Every element a
// class does not store is its structural zero (ViewValue.hpp's structural-zero rule), an antisymmetric
// diagonal is 0 and a Hermitian diagonal real, as in every other reader.
//
// The helpers below (logical_of, logical_span, the patches) are the rule's span
// forms shared with the row and diagonal readers (ViewReadKernels.hpp): one definition.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <complex>
#include <memory>
#include <optional>
#include <vector>
#include <cstdint>
#include <type_traits>

#include "Pattern.hpp"
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/IOAccelerator.hpp"  // kRunsAhead
#include "pycauset/core/MemoryPlan.hpp"   // Plan::of
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/BlockMatrix.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // halves_to_floats
#include "pycauset/math/Access.hpp"
#include "pycauset/math/EntryPlan.hpp"

namespace pycauset::values {

template <typename T>
inline constexpr bool is_complex_v = std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

// The compute types: a kernel is written for these only; every storage dtype is read into one
// of them by this reader. The narrow unsigned ones compute a result that is stored in them (its
// value range fits: wrapping arithmetic modulo 2^bits is exact there).
template <typename C>
inline constexpr bool is_compute_v = std::is_same_v<C, int8_t> || std::is_same_v<C, int16_t> ||
                                     std::is_same_v<C, int32_t> || std::is_same_v<C, int64_t> ||
                                     std::is_same_v<C, uint8_t> || std::is_same_v<C, uint16_t> ||
                                     std::is_same_v<C, uint32_t> || std::is_same_v<C, uint64_t> ||
                                     std::is_same_v<C, float> || std::is_same_v<C, double> || is_complex_v<C>;

// The view rule's value z as C: complex as it is (complex64 rounded once), real types its real part.
template <typename C>
PYCAUSET_VIEW_INLINE C rule_value_as(std::complex<double> z) {
    if constexpr (is_complex_v<C>) return static_cast<C>(z);
    else return static_cast<C>(z.real());
}

// Integer storage under an exact integer factor k: exact, no detour through double.
template <typename In>
inline int64_t int_factor_value(const In& raw, int64_t k) {
    return static_cast<int64_t>(k == 1 ? raw : scalar::wrap_scale(raw, k));
}

template <typename C, typename In>
inline constexpr bool exact_int_v = std::is_integral_v<C> && !std::is_same_v<C, bool> && std::is_integral_v<In> &&
                                    !std::is_same_v<In, bool>;

// The logical value of a stored value `raw` (the class's typed get: transposition applied) as C.
template <typename C, typename In>
PYCAUSET_VIEW_INLINE C logical_of(const In& raw, std::complex<double> s, bool conj) {
    if constexpr (exact_int_v<C, In>) {
        if (scalar::is_exact_int_factor(s)) return static_cast<C>(int_factor_value(raw, static_cast<int64_t>(s.real())));
        return static_cast<C>(view_value(raw, s, conj).real());
    } else {
        return rule_value_as<C>(view_value(raw, s, conj));
    }
}

template <typename C, typename Src>
PYCAUSET_DOOR(element) inline C logical(const Src& m, uint64_t i, uint64_t j, std::complex<double> s, bool conj, bool anti) {
    if (anti && i == j) return C(0);
    return logical_of<C>(m.get(i, j), s, conj);
}

#if defined(__GNUC__) || defined(__clang__)
// (noinline: inlined into a caller, its conversion loops spilled registers: float32 -> float64
// took 1.14x the instructions)
#define PYCAUSET_SPAN_FLATTEN __attribute__((flatten, noinline))
#else
#define PYCAUSET_SPAN_FLATTEN
#endif

// out[q] = logical_of<C>(src[q * stride]) for q < len, the factor's case decided once per span.
// A plain view (factor 1, no conjugation) is a conversion (vectorizes); half precision converts a
// span at a time (F16C where present), then the rule on the same values; complex storage uses
// the rule's span form (view_values).
template <typename C, typename In>
PYCAUSET_SPAN_FLATTEN inline void logical_span(const In* __restrict src, int64_t stride, C* __restrict out,
                                               uint64_t len, std::complex<double> s, bool conj) {
    constexpr bool kHalf = std::is_same_v<In, float16_t>;
    constexpr bool kComplexIn = std::is_same_v<In, std::complex<float>> || std::is_same_v<In, std::complex<double>>;
    if constexpr (kHalf) {
        constexpr uint64_t kChunk = 256;
        float f[kChunk];
        uint16_t h[kChunk];
        const auto* raw = reinterpret_cast<const uint16_t*>(src);
        for (uint64_t c0 = 0; c0 < len; c0 += kChunk) {
            const uint64_t n = std::min(kChunk, len - c0);
            const uint16_t* hp = raw + c0;
            if (stride != 1) {
                for (uint64_t q = 0; q < n; ++q) h[q] = raw[(c0 + q) * stride];
                hp = h;
            }
            cpu_detail::halves_to_floats(hp, f, n);
            if (s == std::complex<double>(1.0, 0.0) && !conj) {  // the value itself
                for (uint64_t q = 0; q < n; ++q) out[c0 + q] = static_cast<C>(f[q]);
                continue;
            }
            for (uint64_t q = 0; q < n; ++q) {
                // The rule on the widened values, rounded back to half precision as the rule does
                // for half storage itself (ViewValue.hpp, round_to_storage).
                out[c0 + q] = rule_value_as<C>(detail::round_to_storage<In>(view_value(static_cast<double>(f[q]), s, conj)));
            }
        }
    } else if constexpr (kComplexIn && is_complex_v<C>) {
        view_values(src, stride, len, s, conj, out);
    } else {
        if constexpr (!kComplexIn || is_complex_v<C>) {
            if (s == std::complex<double>(1.0, 0.0) && !conj) {  // the value itself
                if (stride == 1) {  // (contiguous: vectorizes; a run-time stride kept it scalar)
                    for (uint64_t q = 0; q < len; ++q) out[q] = static_cast<C>(src[q]);
                    return;
                }
                for (uint64_t q = 0; q < len; ++q) out[q] = static_cast<C>(src[static_cast<int64_t>(q) * stride]);
                return;
            }
        }
        if constexpr (std::is_floating_point_v<In> && !is_complex_v<C>) {
            if (s.imag() == 0.0) {  // a real factor: the product rounded to the storage (ViewValue.hpp)
                const double k = s.real();
                if (stride == 1) {
                    for (uint64_t q = 0; q < len; ++q) out[q] = static_cast<C>(static_cast<In>(static_cast<double>(src[q]) * k));
                    return;
                }
                for (uint64_t q = 0; q < len; ++q)
                    out[q] = static_cast<C>(static_cast<In>(static_cast<double>(src[static_cast<int64_t>(q) * stride]) * k));
                return;
            }
        }
        if constexpr (exact_int_v<C, In>) {
            if (scalar::is_exact_int_factor(s)) {
                const int64_t k = static_cast<int64_t>(s.real());
                for (uint64_t q = 0; q < len; ++q)
                    out[q] = static_cast<C>(int_factor_value(src[static_cast<int64_t>(q) * stride], k));
                return;
            }
        }
        for (uint64_t q = 0; q < len; ++q) out[q] = logical_of<C>(src[static_cast<int64_t>(q) * stride], s, conj);
    }
}

// The diagonal elements among dst[q * stride], q < n, of a Hermitian / skew-Hermitian matrix: a
// real (imaginary) number under the view (ViewValue.hpp, hermitian_diagonal); read as a real C,
// that number's real part (a skew-Hermitian diagonal's is 0 under any real factor: inf * S).
template <typename C, typename Src>
void patch_hermitian(const Src& m, const MatrixBase& a, C* dst, uint64_t n, uint64_t stride) {
    using In = element_t<Src>;
    if constexpr (std::is_same_v<Src, SymmetricMatrix<In>> &&
                  (is_complex_v<C> || (is_complex_element_v<In> && std::is_floating_point_v<C>))) {
        const Structure k = m.kind();
        if (k != Structure::HERMITIAN && k != Structure::SKEW_HERMITIAN) return;
        const std::complex<double> s = a.get_scalar();
        const bool skew = k == Structure::SKEW_HERMITIAN;
        for (uint64_t q = 0; q < n; ++q) {
            C& d = dst[q * stride];
            if constexpr (is_complex_v<C>) d = hermitian_diagonal(d, s, skew);
            else d = hermitian_diagonal(std::complex<C>(d, C(0)), s, skew).real();
        }
    }
}

// Structural zeros of rows [i0, i1) x columns [j0, j1) (dst j1 - j0 wide): +0.0 where the view rule
// gives a stored zero another value (nan under inf / nan, -0.0 under a negative factor or a
// conjugation); and the Hermitian diagonal.
template <typename C, typename Src>
void patch_structural(const Src& m, const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, C* dst) {
    const uint64_t w = j1 - j0;
    for (uint64_t i = std::max(i0, j0); i < std::min(i1, j1); ++i) patch_hermitian<C>(m, a, dst + (i - i0) * w + (i - j0), 1, 1);
    const std::complex<double> s = a.get_scalar();
    using In = element_t<Src>;
    if (!view_changes_zero<In>(s, a.is_conjugated())) return;
    constexpr bool kTri = std::is_same_v<Src, TriangularMatrix<In>> || std::is_same_v<Src, BitScaledMatrix<In>>;
    constexpr bool kDiag = std::is_same_v<Src, DiagonalMatrix<In>> || std::is_same_v<Src, IdentityMatrix<In>>;
    if constexpr (kTri || kDiag) {
        const C z = rule_value_as<C>({});
        const bool tr = a.is_transposed();
        for (uint64_t i = i0; i < i1; ++i) {
            C* row = dst + (i - i0) * w;
            for (uint64_t j = j0; j < j1; ++j) {
                bool structural;
                if constexpr (kDiag) {
                    structural = i != j;
                } else {
                    const uint64_t r = tr ? j : i, c = tr ? i : j;
                    structural = m.has_diagonal() ? r > c : r >= c;
                }
                if (structural) row[j - j0] = z;
            }
        }
    }
}

// Can the class's typed get read a? Every class's get honours transposition; windows only where
// cls::typed_window says so (the others read through the virtual accessor).
inline bool typed_readable(const MatrixBase& a) {
    return a.get_structure() != Structure::BLOCK && (!a.is_subview() || cls::typed_window(a));
}

// Logical rows [i0, i1) x columns [j0, j1) of a typed operand into dst (row-major, j1 - j0 wide), on
// the calling thread: stored values in bulk (RawRows.hpp), the rule over the span. Not for windows of
// structured classes (typed_readable). Under the view (s, conj): a's own, or a reader's other one.
template <typename C, typename Src>
void read_rows_into(const Src& m, const MatrixBase& a, std::complex<double> s, bool conj, uint64_t i0, uint64_t i1,
                    uint64_t j0, uint64_t j1, C* dst) {
    const bool anti = a.get_structure() == Structure::ANTISYMMETRIC;
    const uint64_t w = j1 - j0;
    using In = element_t<Src>;
    static_assert(has_raw_rows_v<In, Src>, "every class with a typed read has a bulk reader (RawRows.hpp)");
    // Stored in C with no view: straight into dst (a copy through scratch was a third of a
    // scaled causal matrix's (2.5 * C) + 1).
    const bool direct = std::is_same_v<In, C> && s == std::complex<double>(1.0, 0.0) && !conj;
    const core::PoolScratch<In> raw(direct ? 0 : (i1 - i0) * w);
    if (!raw_rows<In>(m, i0, i1, j0, j1, direct ? reinterpret_cast<In*>(dst) : raw.get()))
        throw std::logic_error("read_rows_into: a window of a structured class (typed_readable)");
    if (!direct) logical_span<C>(raw.get(), 1, dst, (i1 - i0) * w, s, conj);
    if (anti)
        for (uint64_t i = std::max(i0, j0); i < std::min(i1, j1); ++i) dst[(i - i0) * w + (i - j0)] = C(0);
    patch_structural<C>(m, a, i0, i1, j0, j1, dst);
}

// A transposed dense operand of one row or one column (no window, not bits: their rows are padded) is its storage in
// order: the same values as a matrix that is not transposed, over the same storage, so every read of it is the plain
// one's. Null for any other operand.
inline std::shared_ptr<const MatrixBase> as_stored_line(const MatrixBase& a) {
    if (!a.is_transposed() || (a.rows() != 1 && a.cols() != 1) || a.get_structure() != Structure::DENSE || a.is_subview() ||
        a.get_data_type() == DataType::BIT)
        return nullptr;
    return a.line_clone();
}

// The reader. Built once per operand per call (one class dispatch); segment() is then a call
// through one function pointer per row segment.
template <typename C>
class PYCAUSET_DOOR(reader) Reader {
    static_assert(is_compute_v<C>, "values::Reader reads into the compute types");

public:
    explicit Reader(const MatrixBase& a) : Reader(a, a.get_scalar(), a.is_conjugated()) {}
    // a's values under another view (factor s, conjugation): (1, false) reads its stored values.
    // Defined after the class, so not inline: the units take it from Values*.cpp (`extern template`
    // below) and none compiles it, or the class binds it alone uses, again.
    Reader(const MatrixBase& a, std::complex<double> s, bool conj);

    // (i, j) for j in [j0, j1): a pointer into storage when the segment is stored in C as it is,
    // else into buf (j1 - j0 values, whatever the class: a part of a row reads that part alone).
    const C* segment(uint64_t i, uint64_t j0, uint64_t j1, C* buf) const {
        const C* p = fn_(*this, i, j0, j1, buf);
        measure(p, j1 - j0);
        return p;
    }
    // Logical rows [i0, i1) into buf (row-major, cols() wide) whatever the class: read_rows
    // (ViewRead.hpp), measured under a MeasuredReads scope as every read here is.
    void read(uint64_t i0, uint64_t i1, C* buf) const {
        read_rows<C>(a_, i0, i1, 0, a_.cols(), buf);
        measure(buf, (i1 - i0) * a_.cols());
    }

    // Rows [i0, i1) of a plain dense storage (no window, not transposed, not bits) from its stored
    // bytes as a walk's piece holds them (`bytes`: row i0's, the rows side by side), through the
    // view: the bytes themselves where they are C as they are, else buf (row-major, cols() wide).
    // For a routine that walks the storage itself (io::StoredRows on the explicit route: its
    // pieces read into the walk's buffers, not the mapping). reads_stored(): whether the class is one.
    bool reads_stored() const { return stored_fn_ != nullptr; }
    const C* from_stored(uint64_t i0, uint64_t i1, const void* bytes, C* buf) const {
        const C* p = stored_fn_(*this, i0, i1, bytes, buf);
        measure(p, (i1 - i0) * a_.cols());
        return p;
    }
    // The same from where the storage's bytes are now: the band a walk holds (hold), else the storage,
    // its read-ahead told of every piece the rows reach, as a segment a row would tell it.
    const C* stored_rows(uint64_t i0, uint64_t i1, C* buf) const {
        const bool held = held_.base != nullptr;
        if (ahead_ && !held)
            for (uint64_t p = (i0 + ahead_ - 1) / ahead_; p * ahead_ < i1; ++p) ahead_rows_->reached(p);
        return from_stored(i0, i1, (held ? held_ : layout_).at(i0, 0), buf);
    }

    // Row i's columns [j0, j1) as stored, where they lie in storage contiguously and the view
    // changes no value (factor 1, no conjugation, no antisymmetric or Hermitian diagonal among
    // them): a copy into the operand's own dtype is these bytes (half precision included). Null
    // otherwise.
    const void* stored_bytes(uint64_t i, uint64_t j0, uint64_t j1) const { return raw_fn_ ? raw_fn_(*this, i, j0, j1) : nullptr; }

    // The band walk (walk_bands; documentation/dev/design/ONE_READ_PATH.md). band_storage(): the
    // operand whose stored row i holds logical row i (plain dense, a plain triangle or symmetric
    // storage, a file), so a band of logical rows is a run of stored bytes; null otherwise.
    // hold(L): while a band is held, every stored read (segment, stored_bytes, scaled_row) is
    // served from L (band_layout() rebased onto the held bytes); hold(nullptr) lets it go.
    const MatrixBase* band_storage() const { return band_storage_; }
    // The explicit route of the storage whose bands can be held (a file past the memory), or none.
    std::optional<core::ReadRoute> band_route() const {
        return band_storage() ? io::explicit_route(band_storage(), band_layout().base) : std::nullopt;
    }
    // (A bit storage's band is its rows of words: bit_rows_.)
    const access::Layout& band_layout() const { return bit_band_ ? bit_rows_ : layout_; }
    void hold(const access::Layout* held) const { held_ = held ? *held : access::Layout{}; }

    // The most bytes a read of h rows and w columns (a segment: one row; rows, read, block) takes of its own beside the
    // caller's buffer, on the thread that reads: a loop over this reader grants them with its own.
    uint64_t scratch_bytes(uint64_t h, uint64_t w) const {
        uint64_t most = h * w * through_;
        if (grid_)
            for (const auto& leaf : grid_->leaves) most = std::max(most, leaf->scratch_bytes(h, w));
        if (!block_fn_) return most;
        return std::max(most + access::most_scratch_values(layout_, h, w) * layout_.elem, piece_scratch_bytes(h, w, access::kTile));
    }
    // The same for a piece of such a region (piece; plan's rows_per_piece).
    uint64_t piece_scratch_bytes(uint64_t h, uint64_t w, uint64_t rows_per_piece = access::kStrip) const {
        if (layout_.elem == 0) return (w + 64) * (sizeof(uint64_t) + sizeof(C)) + w / 8;  // (piece_bits)
        return access::most_scratch_values(layout_, h, w, rows_per_piece) * layout_.elem + w * sizeof(C);
    }

    // Whether segments are read from storage (not the whole row): a kernel may split a long row.
    bool segments_cheap() const { return cheap_; }

    // Whole rows [i0, i1) into buf (row-major, cols() wide) where the class is read row by row
    // anyway (bits, closures, transposed packed classes) or its rows below the diagonal are
    // mirrored (the symmetric family: read a tile at a time by the access planner's pieces,
    // RawRows.hpp's planned_rows; a row alone gathers its lower part down a column): one bulk read per tile instead of one per row. False
    // where segments are read from storage (use segment()). `result`: the class of what the
    // kernel writes; a result that stores the symmetric family's upper half only reads its stored
    // rows as segments (zero copy).
    bool rows(uint64_t i0, uint64_t i1, C* buf) const {
        if (!rows_fn_ || !rows_fn_(*this, i0, i1, buf)) return false;
        measure(buf, (i1 - i0) * a_.cols());
        return true;
    }
    bool reads_rows(Structure result = Structure::DENSE) const {
        return rows_fn_ != nullptr && (result == Structure::DENSE || !mirrored_rows_);
    }

    // An operand whose whole rows read its storage's columns: a transposed dense one or a
    // triangle's transpose (into any class: tril(T) of an upper triangle read its columns, 16+
    // reads in the read gate), or the symmetric family where the result is dense (its lower
    // half), read by mirror tiles (math/Access.hpp). block(i0, i1, j0, j1, dst): rows [i0, i1) x columns
    // [j0, j1) into dst (j1 - j0 wide), through the view, for every dense operand, the symmetric
    // family and a byte triangle (`blocks`): a routine tiled for one operand reads its other such operands by the same blocks.
    bool tiles(Structure result = Structure::DENSE) const {
        if (!block_fn_) return false;
        if (mirrored_rows_) return result == Structure::DENSE;
        // Tiles only where the result computes stored values of the operand: a mirrored result
        // (the symmetric family) computes its upper half, where a triangle's transpose stores
        // nothing; its known zeros are read as such there (zeros_known: T + T.T reads T once, 771).
        if (layout_.zeros && is_symmetric_family(result)) return false;
        return a_.is_transposed();
    }
    bool blocks() const { return block_fn_ != nullptr; }
    // Whether its mirror pieces are taken as wide as the result: bits that stay in memory for the call (core::Plan::of;
    // the read gate's storage is streamed: read_gate::covers), whose pieces need a word of scratch a stored row.
    bool wide_pieces() const { return resident_ && layout_.elem == 0; }
    void block(uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, C* dst) const {
        const access::Region g{i0, i1, j0, j1};
        const uint64_t w = j1 - j0;
        for (const access::Piece& p : access::plan(layout_, g, access::kTile))
            piece(g, p, [&](uint64_t i, uint64_t a, uint64_t b, const C* x) {
                C* to = dst + (i - i0) * w + (a - j0);
                if (x != to) std::copy(x, x + (b - a), to);
            }, dst);
    }
    // Where blocks(): the storage's layout (the planner's input: math/Access.hpp), and piece p of a
    // region it planned, f(i, j0, j1, x) for each logical row of it (x[j - j0] is (i, j)). Pieces
    // of one region may be read in parallel.
    const access::Layout& layout() const { return layout_; }
    // Row i, held as a stored row from `least` on: the column, `least` or after, where the page that holds column j begins.
    uint64_t page_start(uint64_t i, uint64_t least, uint64_t j) const {
        const uint64_t into = reinterpret_cast<uintptr_t>(layout_.at(i, j)) % 4096 / std::max<uint64_t>(1, layout_.elem);
        return std::max(least, j - std::min(j, into));
    }
    // Whether the storage is in memory for the plan (none, as a closure's, is).
    bool in_memory() const {
        const auto stored = a_.shared_mapper();
        return !stored || core::Plan::of(*stored) == core::Residency::Resident;
    }
    // Whether the stored values it reads lie in a file (by their layout, so nothing is asked of the storage).
    bool in_file() const { return layout_.file || bit_rows_.file; }
    // The value a folded layout's (j, i) holds where (i, j) holds v (the class's mirror rule,
    // SymmetricMatrix::mirror_as); v for any other layout.
    C mirror(C v) const {
        if (layout_.folded()) mirror_run(mirror_kind_, &v, 1);
        return v;
    }
    // (Each run measured as it is handed over, under a MeasuredReads scope.) An f that also takes (i0, i1, j0, j1, run)
    // has rows that lie side by side in one call.
    template <typename F>
    void piece(const access::Region& g, const access::Piece& p, F&& f, C* tile = nullptr) const {
        auto measured = [&](uint64_t i, uint64_t a, uint64_t b, const C* x) {
            measure(x, b - a);
            f(i, a, b, x);
        };
        auto rows = [&](uint64_t i0, uint64_t i1, uint64_t a, uint64_t b, const C* x) {
            const uint64_t w = b - a;
            if constexpr (std::is_invocable_v<F&, uint64_t, uint64_t, uint64_t, uint64_t, const C*>) {
                measure(x, (i1 - i0) * w);
                f(i0, i1, a, b, x);
            } else {
                for (uint64_t i = i0; i < i1; ++i) measured(i, a, b, x + (i - i0) * w);
            }
        };
        std::pair<decltype(measured)*, decltype(rows)*> both{&measured, &rows};
        using Both = decltype(both);
        block_fn_(*this, g, p, {&both, [](void* c, uint64_t i, uint64_t a, uint64_t b, const C* x) {
                                    (*static_cast<Both*>(c)->first)(i, a, b, x);
                                }, [](void* c, uint64_t i0, uint64_t i1, uint64_t a, uint64_t b, const C* x) {
                                    (*static_cast<Both*>(c)->second)(i0, i1, a, b, x);
                                }, tile});
    }

    // A real dense operand stored in C under a real factor k (2.5 * M): row i's storage from j0,
    // whose logical values are C(double(x) * k) (logical_span's rule), so a kernel can apply the
    // factor in its own loop instead of through a buffer. Null otherwise.
    const C* scaled_row(uint64_t i, uint64_t j0) const {
        if (scaled_ && held_.base) return reinterpret_cast<const C*>(held_.at(i, j0));  // (a band walk's)
        return scaled_ ? scaled_ + i * scaled_stride_ + j0 : nullptr;
    }
    double scale() const { return s_.real(); }

    // An upper triangle or a diagonal (no window, not transposed): row i holds its structural
    // zero, zero(), outside columns [first(i), last(i)) (Pattern.hpp's stored columns), so a
    // kernel maps that value once per call instead of once per element.
    bool patterned() const { return pattern_ != Structure::DENSE; }
    // patterned(), or a square triangle's transpose (no window): a lower pattern, row i holding
    // zero() outside columns(i) = [0, i] ([0, i) without its diagonal). A kernel that reads only a
    // row's stored columns maps the rest (T + T.T read T's storage down its columns: catalog 771).
    bool zeros_known() const { return pattern_ != Structure::DENSE || lower_zeros_; }

    // An upper triangle that stores every column of row i a triangle with (`diagonal`) or without its diagonal has.
    bool stores_upper(bool diagonal) const { return pattern_ == Structure::TRIANGULAR && (has_diagonal_ || !diagonal); }

    // A diagonal or an identity (no window, not transposed): every element off the diagonal is
    // zero(), so a kernel writes the diagonal's values and that one value.
    bool diagonal_pattern() const { return pattern_ == Structure::DIAGONAL; }

    // A diagonal's stored values [i0, i1) through the view (a diagonal storage only): one span
    // for the whole diagonal instead of a row segment per element. Without a buffer: the storage's own values, or null.
    bool reads_diagonal() const { return diag_fn_ != nullptr; }
    const C* diagonal(uint64_t i0, uint64_t i1, C* buf) const { return diag_fn_(*this, i0, i1, buf); }

    // Values each one of two, picked by a bit: causal bits (a bool dense or triangular matrix) and
    // the views over them (k * C, C +- C^T, not written to), no window, not transposed. A kernel
    // computes its op on the two values (or four pairs) once and picks per element by the bits.
    // bit_run: the run of bit-valued columns of row i from column j (a pattern's stored columns;
    // a closure's upper half, and its lower half from C^T's bits once given: with_lower_bits).
    struct BitRun {
        const uint64_t* words;  // the row's bits: column j' is bit bit0 + (j' - j)
        uint64_t bit0, end;     // columns [j, end)
        C v0, v1;               // the values of a clear and of a set bit
    };
    bool two_valued() const { return bit_words_ != nullptr; }
    PYCAUSET_SCALAR_INLINE bool bit_run(uint64_t i, uint64_t j, BitRun& run) const {  // (once a row of bits: a call was a fifth of a row's count)
        if (!bit_words_) return false;
        const access::Layout& L = held_.base ? held_ : bit_rows_;  // (a band walk's)
        if (!bit_tri_) {  // dense bits
            run = {reinterpret_cast<const uint64_t*>(L.stored_row(i).ptr), j, a_.cols(), two_[0], two_[1]};
            return true;
        }
        const uint64_t f = bit_tri_->first_col(i), e = f + bit_tri_->row_bits(i);
        if (j >= f && j < e) {
            run = {reinterpret_cast<const uint64_t*>(L.stored_row(i).ptr), j - f, e, two_[0], two_[1]};
            return true;
        }
        if (lower_ && j < i) {
            run = {lower_->data(PYCAUSET_READ) + i * (lower_->stride_bytes() / 8), j, i, lower_two_[0], lower_two_[1]};
            return true;
        }
        return false;
    }
    // The whole bit storage of a two-valued operand whose every stored bit is a value (causal or
    // dense bits and k * C: no closure, no diagonal constant), as words, with its layout: a
    // triangle (its diagonal stored or not) or dense rows of `stride` words. A kernel whose
    // result has the same layout runs over the storage as one span of words (rows are padded with
    // zero bits). Null otherwise.
    struct BitStorage {
        const uint64_t* words = nullptr;
        bool triangle = false, has_diagonal = false;
        uint64_t stride = 0;
        C v0{}, v1{};
    };
    BitStorage bit_storage() const {
        if (!bit_words_ || closure_ || has_diag_const_ || lower_) return {};
        if (bit_tri_ && pattern_ != Structure::TRIANGULAR) return {};
        return {reinterpret_cast<const uint64_t*>(bit_words_), bit_tri_ != nullptr, bit_tri_ && bit_tri_->has_diagonal(),
                bit_stride_ / 8, two_[0], two_[1]};
    }
    // A closure's lower half as bits: C^T as dense bits (the caller's, alive while it reads).
    bool closure_bits() const { return closure_; }
    const TriangularMatrix<bool>& closure_upper() const { return *bit_tri_; }
    void with_lower_bits(const DenseMatrix<bool>* ct) { lower_ = ct; }
    // Every value a two-valued operand takes (its bits' values, a closure's mirrored ones, a
    // diagonal constant, a pattern's zero; perhaps more than it holds) into out (6 at most): their count, or 0 when the
    // operand is not two-valued or takes others.
    int value_set(C* out) const {
        if (!bit_words_ || (bit_tri_ && !closure_ && pattern_ == Structure::DENSE)) return 0;
        int k = 0;
        out[k++] = two_[0], out[k++] = two_[1];
        if (closure_) out[k++] = lower_two_[0], out[k++] = lower_two_[1];
        if (has_diag_const_) out[k++] = diag_const_;
        if (pattern_ != Structure::DENSE) out[k++] = zero_;
        return k;
    }
    // How many elements take each value of value_set (in its order), given `ones`, the set bits
    // of the operand's bit triangle (whole: no window or transpose); false where not known.
    const TriangularMatrix<bool>* bit_triangle() const { return bit_tri_; }
    bool value_counts(uint64_t ones, uint64_t* count) const {
        if (!bit_tri_ || a_.is_subview() || a_.is_transposed() || a_.rows() != a_.cols()) return false;
        const uint64_t n = a_.rows(), cells = bit_tri_->has_diagonal() ? n * (n + 1) / 2 : n * (n - 1) / 2;
        int k = 0;
        count[k++] = cells - ones, count[k++] = ones;
        if (closure_) count[k++] = cells - ones, count[k++] = ones;
        if (has_diag_const_) count[k++] = n;
        if (pattern_ != Structure::DENSE) count[k++] = n * n - cells * (closure_ ? 2 : 1) - (has_diag_const_ ? n : 0);
        return true;
    }
    // A value every diagonal element has (a closure's, a shifted k * C's), or none.
    bool diagonal_constant(C& v) const {
        if (has_diag_const_) v = diag_const_;
        return has_diag_const_;
    }

    // Row-major storage of the logical values in C, rows cols() wide and contiguous (a dense
    // operand stored in C, no window, transpose, factor or conjugation): a kernel may treat the
    // whole matrix as one span. Null otherwise.
    const C* contiguous() const { return flat_; }
    pattern::Columns columns(uint64_t i) const {
        if (lower_zeros_) return {0, std::min(a_.cols(), has_diagonal_ ? i + 1 : i)};
        return pattern::stored_columns(pattern_, has_diagonal_, i, a_.cols());
    }
    C zero() const { return zero_; }

private:
    using Fn = const C* (*)(const Reader&, uint64_t, uint64_t, uint64_t, C*);
    using RowsFn = bool (*)(const Reader&, uint64_t, uint64_t, C*);
    using RawFn = const void* (*)(const Reader&, uint64_t, uint64_t, uint64_t);
    struct RowSink {
        void* ctx;
        void (*call)(void*, uint64_t, uint64_t, uint64_t, const C*);
        void (*rows)(void*, uint64_t, uint64_t, uint64_t, uint64_t, const C*);  // (rows [i0, i1), side by side)
        // The caller's block for the region's values ((i, j) at tile[(i - i0) (j1 - j0) + j - j0]),
        // where a piece may put them before the call (block(); a map's in-memory result).
        C* tile = nullptr;
    };
    using BlockFn = void (*)(const Reader&, const access::Region&, const access::Piece&, RowSink);

    // A grid: each leaf through its own reader.
    void bind_grid(const MatrixBase& a) {
        auto grid = std::make_shared<Grid>();
        grid->g = cls::expect<BlockMatrix>(a).resolved();
        for (uint64_t r = 0; r < grid->g->block_rows(); ++r)
            for (uint64_t c = 0; c < grid->g->block_cols(); ++c)
                grid->leaves.push_back(std::make_unique<Reader>(*grid->g->leaf(r, c)));
        grid_ = std::move(grid);
        fn_ = &Reader::read_grid;
    }
    template <typename Src>
    void bind(const Src& typed) {
        typed_ = &typed;
        fn_ = &Reader::read_typed<Src>;
        raw_fn_ = &Reader::raw_typed<Src>;
        using In = element_t<Src>;
        through_ = std::is_same_v<In, C> && s_ == std::complex<double>(1.0, 0.0) && !conj_ ? 0 : sizeof(In);
        cheap_ = (std::is_same_v<Src, DenseMatrix<In>> || std::is_same_v<Src, DenseVector<In>>) && !std::is_same_v<In, bool>;
        constexpr bool kStoredRows = (std::is_same_v<Src, DenseMatrix<In>> && !std::is_same_v<In, bool>) ||
                                     (std::is_same_v<Src, TriangularMatrix<In>> && !std::is_same_v<In, bool>) ||
                                     std::is_same_v<Src, SymmetricMatrix<In>> || std::is_same_v<Src, DiagonalMatrix<In>>;
        if (!kStoredRows || a_.is_transposed()) rows_fn_ = &Reader::rows_typed<Src>;
        if constexpr (std::is_same_v<Src, DenseMatrix<In>> && !std::is_same_v<In, bool>) {
            layout_ = access::layout_of(typed), block_fn_ = &Reader::piece_typed<Src, In>;
            if (!a_.is_subview() && !a_.is_transposed()) stored_fn_ = &Reader::stored_typed<In>;
        }
        if constexpr (std::is_same_v<Src, SymmetricMatrix<In>>) rows_fn_ = &Reader::rows_typed<Src>, mirrored_rows_ = true;
        if constexpr (std::is_same_v<Src, SymmetricMatrix<In>>)  // (a bool one too: a byte an element)
            layout_ = access::layout_of(typed), block_fn_ = &Reader::piece_typed<Src, In>, mirror_kind_ = typed.kind();
        // A byte triangle (no window): its transpose's whole rows are its stored columns.
        if constexpr (std::is_same_v<Src, TriangularMatrix<In>> && !std::is_same_v<In, bool>)
            if (!a_.is_subview()) layout_ = access::layout_of(typed), block_fn_ = &Reader::piece_typed<Src, In>;
        // A transposed dense bit storage (no window): its logical rows are its stored columns, a bit
        // of every stored row each, so it is read as the planner's mirror pieces too (piece_bits),
        // a run of words of each stored row a band (catalog 780: astype / square / round of B.T
        // read its storage 16+ times through the read gate).
        if constexpr (std::is_same_v<Src, DenseMatrix<bool>>)
            if (a_.is_transposed() && !a_.is_subview()) layout_ = access::layout_of(typed), block_fn_ = &Reader::piece_bits;
        if (block_fn_) resident_ = core::Plan::of(*typed.require_mapper()) == core::Residency::Resident;
        // A file on the explicit read route (past the memory): each tile's piece has its runs read
        // (io::HeldPiece), not faulted in through the mapping (ONE_READ_PATH.md, phase B).
        if (block_fn_ && layout_.file && !resident_)
            if (const auto route = io::explicit_route(&a_, layout_.base - layout_.origin))
                held_tiles_ = std::make_shared<io::HeldTiles>(*route);
        // A file read a stored row after another: its rows by pieces that the stored-rows source
        // asks for ahead of the reads (stored()). Pieces of about 8 MB of whole rows; a narrow window
        // (catalog 551) kRunsAhead rows' runs. Without it a reduction of a dense file on Windows read
        // 1.6 GB/s, a product's panels 2.3 GB/s; A + 1 waited on its faults (72% of the disk's rate).
        if constexpr (kStoredRows && !std::is_same_v<Src, DiagonalMatrix<In>>)
            if (!a_.is_transposed() && layout_.file && layout_.base) {
                if constexpr (std::is_same_v<Src, DenseMatrix<In>>)
                    runs_file_ = (a_.cols() + 4096 / sizeof(In)) <= typed.base_cols();
                ahead_ = runs_file_ ? core::kRunsAhead
                                    : std::max<uint64_t>(1, (uint64_t{8} << 20) / std::max<uint64_t>(1, typed.base_cols() * sizeof(In)));
                io::Pieces pieces{{0}, 0, false};
                for (uint64_t r = 0; r < layout_.stored_rows();) pieces.starts.push_back(r = std::min(layout_.stored_rows(), r + ahead_));
                ahead_rows_.emplace(layout_, std::move(pieces), io::Passes::once);
                // Its stored rows in order, row i's bytes those of stored row i: a band walk
                // (walk_bands) holds them, on the storage's read route.
                if (!a_.is_subview() && !runs_file_) band_storage_ = &a_;
            }
        constexpr bool kTri = std::is_same_v<Src, TriangularMatrix<In>> || std::is_same_v<Src, BitScaledMatrix<In>>;
        constexpr bool kDiag = std::is_same_v<Src, DiagonalMatrix<In>> || std::is_same_v<Src, IdentityMatrix<In>>;
        if constexpr (kTri || kDiag) {
            bool shifted = false;  // k * C + d I: its diagonal is d, not the structural zero
            if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled) shifted = typed.diag().has_value();
            // (A diagonal pattern is its own transpose.)
            if ((kDiag || !a_.is_transposed()) && !a_.is_subview() && (kDiag || a_.rows() == a_.cols()) && !shifted) {
                pattern_ = kTri ? Structure::TRIANGULAR : Structure::DIAGONAL;
                if constexpr (kTri) has_diagonal_ = typed.has_diagonal();
                zero_ = rule_value_as<C>({});
            } else if (kTri && !a_.is_subview() && a_.rows() == a_.cols() && !shifted) {  // (transposed)
                lower_zeros_ = true;
                if constexpr (kTri) has_diagonal_ = typed.has_diagonal();
                zero_ = rule_value_as<C>({});
            }
        }
        if constexpr (std::is_same_v<Src, IdentityMatrix<In>>) {  // its diagonal: the factor
            if (!a_.is_subview()) has_diag_const_ = true, diag_const_ = logical_of<C>(In(1), s_, conj_);
            // (Read as a diagonal's: a map to a diagonal result reads n values, not n^2.)
            if (!a_.is_subview() && a_.rows() == a_.cols())
                diag_fn_ = [](const Reader& r, uint64_t i0, uint64_t i1, C* buf) -> const C* {
                    if (!buf) return nullptr;
                    std::fill(buf, buf + (i1 - i0), r.diag_const_);
                    return buf;
                };
        }
        if constexpr (std::is_same_v<Src, SymmetricMatrix<In>>) {
            // An antisymmetric diagonal is +0 whatever is stored or the view: a kernel takes it as
            // a constant and reads the stored rows past it without a copy.
            if (!a_.is_subview() && a_.get_structure() == Structure::ANTISYMMETRIC) has_diag_const_ = true, diag_const_ = C(0);
        }
        if constexpr (std::is_same_v<Src, DiagonalMatrix<In>>) {
            if (!a_.is_subview() && a_.get_structure() == Structure::DIAGONAL)
                diag_fn_ = [](const Reader& r, uint64_t i0, uint64_t i1, C* buf) -> const C* {
                    const In* p = static_cast<const Src*>(r.typed_)->data(PYCAUSET_READ) + i0;
                    if constexpr (std::is_same_v<In, C>)
                        if (r.s_ == std::complex<double>(1.0, 0.0) && !r.conj_) return p;
                    if (!buf) return nullptr;
                    logical_span<C>(p, 1, buf, i1 - i0, r.s_, r.conj_);
                    return buf;
                };
        }
        if constexpr (std::is_same_v<Src, DenseMatrix<bool>> || std::is_same_v<Src, TriangularMatrix<bool>>) {
            if (!a_.is_transposed() && !a_.is_subview()) {
                bit_words_ = static_cast<const uint8_t*>(typed.require_mapper()->get_data(PYCAUSET_READ));
                if constexpr (std::is_same_v<Src, DenseMatrix<bool>>) bit_stride_ = typed.stride_bytes();
                else bit_tri_ = &typed;
                bit_rows_ = access::layout_of(typed);
                two_[0] = logical_of<C>(false, s_, conj_), two_[1] = logical_of<C>(true, s_, conj_);
                // Its rows of words in order: a band walk holds them (bit_run reads the held band).
                band_storage_ = &a_, bit_band_ = true;  // (walk_bands reads it only on the explicit route)
            }
        }
        if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled || cls::kind_v<Src> == cls::Kind::Closure) {
            bool ok = !a_.is_transposed() && bit_view_rows_readable(typed);
            if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled) ok = ok && !(typed.diag() && typed.bits().has_diagonal());
            if (ok) {
                bit_tri_ = &typed.bits(), bit_rows_ = access::layout_of(*bit_tri_);
                bit_words_ = reinterpret_cast<const uint8_t*>(bit_rows_.base);
                band_storage_ = bit_tri_, bit_band_ = true;  // (its bits' rows: bit_run)
                two_[0] = logical_of<C>(typed.zero(), s_, conj_), two_[1] = logical_of<C>(typed.one(), s_, conj_);
                if constexpr (cls::kind_v<Src> == cls::Kind::Closure) {
                    closure_ = true;
                    lower_two_[0] = logical_of<C>(typed.mirrored(typed.zero()), s_, conj_);
                    lower_two_[1] = logical_of<C>(typed.mirrored(typed.one()), s_, conj_);
                    has_diag_const_ = true;  // (the antisymmetric diagonal is +0 whatever the factor)
                    diag_const_ = typed.sign() < 0 ? C(0) : logical_of<C>(typed.zero(), s_, conj_);
                } else if (const auto d = typed.diag(); d && !typed.bits().has_diagonal()) {
                    has_diag_const_ = true;
                    diag_const_ = logical_of<C>(*d, s_, conj_);
                }
            }
        }
        // Integer storage of at most 32 bits read in a type that holds its values exactly: its
        // extremes measured where a MeasuredReads scope asks for them (dense, and the packed kinds
        // a scope with `packed` takes: a kernel that reads their stored part only measures it,
        // MeasuredReads turns it into the logical extremes).
        if constexpr ((std::is_same_v<Src, DenseMatrix<In>> || std::is_same_v<Src, SymmetricMatrix<In>> ||
                       std::is_same_v<Src, TriangularMatrix<In>>) &&
                      std::is_integral_v<In> && !std::is_same_v<In, bool> && sizeof(In) <= 4)
            if constexpr (std::is_same_v<C, double> ||
                          (std::is_integral_v<C> && (std::is_signed_v<C> == std::is_signed_v<In> ? sizeof(C) >= sizeof(In)
                                                                                                    : std::is_signed_v<C> && sizeof(C) > sizeof(In))))
                probe_ = MeasuredReads::of(a_);
        if constexpr (std::is_same_v<Src, DenseMatrix<C>>) {
            if (!a_.is_transposed() && !a_.is_subview() && s_ == std::complex<double>(1.0, 0.0) && !conj_ &&
                typed.base_cols() == a_.cols())
                flat_ = typed.data(PYCAUSET_READ);
        }
        if constexpr (std::is_same_v<Src, DenseVector<C>>) {  // (a row or a column: element (i, j) is i + j)
            if (!a_.is_subview() && s_ == std::complex<double>(1.0, 0.0) && !conj_) flat_ = typed.data();
        }
        if constexpr (std::is_same_v<Src, DenseMatrix<C>> && std::is_floating_point_v<C>) {
            if (!a_.is_transposed() && s_.imag() == 0.0 && std::isfinite(s_.real()) && s_.real() != 1.0) {
                scaled_stride_ = typed.base_cols();
                scaled_ = typed.data(PYCAUSET_READ) + typed.row_offset() * scaled_stride_ + typed.col_offset();
            }
        }
    }

    template <typename Src>
    static bool rows_typed(const Reader& r, uint64_t i0, uint64_t i1, C* buf) {
        read_rows_into<C>(*static_cast<const Src*>(r.typed_), r.a_, r.s_, r.conj_, i0, i1, 0, r.a_.cols(), buf);
        return true;
    }

    // Piece p of region g (access::plan) through the view, f(i, j0, j1, x) for each logical row of it:
    // the mirror's value rule on the gathered stored values (SymmetricMatrix::mirror_as), then the
    // factor and conjugation; the symmetric family's diagonal (+0 when antisymmetric, the Hermitian
    // rule's otherwise); a triangle's structural zeros (null runs, or stored zeros in a mirror
    // piece's scratch) as the structural zero (+0 whatever the view: ViewValue.hpp). A direct run
    // stored in C with no view to apply is handed over in place.
    // The mirror's kind of a layout's class (DENSE: a transposed dense storage, no value rule).
    template <typename Src>
    static Structure kind_of(const Src& m) {
        if constexpr (requires { m.kind(); }) return m.kind();
        else return Structure::DENSE;
    }

    // The mirror rule of kind `kind` on x[0, len) in place (DENSE, SYMMETRIC: none).
    template <typename T>
    static void mirror_run(Structure kind, T* x, uint64_t len) {
        using S = SymmetricMatrix<T>;
        switch (kind) {
            case Structure::ANTISYMMETRIC:
                for (uint64_t q = 0; q < len; ++q) x[q] = S::template mirror_as<Structure::ANTISYMMETRIC>(x[q]);
                break;
            case Structure::HERMITIAN:
                for (uint64_t q = 0; q < len; ++q) x[q] = S::template mirror_as<Structure::HERMITIAN>(x[q]);
                break;
            case Structure::SKEW_HERMITIAN:
                for (uint64_t q = 0; q < len; ++q) x[q] = S::template mirror_as<Structure::SKEW_HERMITIAN>(x[q]);
                break;
            default: break;
        }
    }

    template <typename Src, typename In>
    static void piece_typed(const Reader& r, const access::Region& g, const access::Piece& p, RowSink sink) {
        const auto& m = *static_cast<const Src*>(r.typed_);
        // (A mirror piece stored in C with no view to apply, as wide as the region, straight into
        // the caller's block.)
        const bool into = sink.tile && p.mirror && p.r1 - p.r0 == g.j1 - g.j0 && std::is_same_v<In, C> &&
                          r.s_ == std::complex<double>(1.0, 0.0) && !r.conj_ && kind_of(m) == Structure::DENSE;
        const core::PoolScratch<In> tile(into ? 0 : access::scratch_values(r.layout_, g, p));
        const core::PoolScratch<C> buf(p.mirror ? p.r1 - p.r0 : g.j1 - g.j0);  // (a run of it)
        const bool plain = std::is_same_v<In, C> && r.s_ == std::complex<double>(1.0, 0.0) && !r.conj_;
        const Structure kind = kind_of(m);
        In* const scratch = into ? reinterpret_cast<In*>(sink.tile) : tile.get();
        const io::HeldTiles::Taken held = r.held_tiles_ ? r.held_tiles_->take(r.layout_, g, p) : io::HeldTiles::Taken{};
        const auto row = [&](uint64_t i, uint64_t j0, uint64_t j1, const In* run, bool mirrored) {
            const uint64_t len = j1 - j0;
            if constexpr (std::is_same_v<Src, TriangularMatrix<In>>) {
                const C zero = rule_value_as<C>({});
                if (!run) {
                    std::fill(buf.get(), buf.get() + len, zero);
                    return sink.call(sink.ctx, i, j0, j1, buf.get());
                }
                if (mirrored && !plain) {  // (columns j with i < j + skip: structural)
                    logical_span<C>(run, 1, buf.get(), len, r.s_, r.conj_);
                    const uint64_t z = std::clamp<uint64_t>(i + 1 >= r.layout_.skip ? i + 1 - r.layout_.skip : 0, j0, j1);
                    std::fill(buf.get() + (z - j0), buf.get() + len, zero);
                    return sink.call(sink.ctx, i, j0, j1, buf.get());
                }
            }
            const bool diagonal = kind != Structure::DENSE && kind != Structure::SYMMETRIC && j0 <= i && i < j1;
            if constexpr (std::is_same_v<Src, SymmetricMatrix<In>>) {
                if (mirrored) mirror_run(kind, scratch + (run - scratch), len);  // (a mirrored run lies in the piece's scratch)
            }
            if (plain && !diagonal) return sink.call(sink.ctx, i, j0, j1, reinterpret_cast<const C*>(run));
            logical_span<C>(run, 1, buf.get(), len, r.s_, r.conj_);
            if (diagonal) {
                C* d = buf.get() + (i - j0);
                if (kind == Structure::ANTISYMMETRIC) *d = C(0);
                else patch_hermitian<C>(m, r.a_, d, 1, 1);
            }
            sink.call(sink.ctx, i, j0, j1, buf.get());
        };
        const auto rows = [&](uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, const In* run) {
            if (plain && kind == Structure::DENSE) return sink.rows(sink.ctx, i0, i1, j0, j1, reinterpret_cast<const C*>(run));
            for (uint64_t i = i0; i < i1; ++i) row(i, j0, j1, run + (i - i0) * (j1 - j0), true);
        };
        access::read<In>(r.layout_, g, p, scratch, access::Overloaded{row, rows}, into, true, held.held ? held.runs() : nullptr);
    }

    // Mirror piece p of a transposed dense bit storage (the only piece its plan has): stored row r
    // of [p.r0, p.r1) is logical column r, bit i of it (i, r). Its words over the region's rows
    // asked for first in a file (access::ask_piece); then each logical row's bits, transposed 64 x 64
    // at a time, as their two logical values (the view's), handed over a row at a time.
    static void piece_bits(const Reader& r, const access::Region& g, const access::Piece& p, RowSink sink) {
        const access::Layout& L = r.layout_;
        const uint64_t w = p.r1 - p.r0;
        // (On the explicit route the piece's runs read at once: run s holds words from g.i0 / 64.)
        const io::HeldTiles::Taken held = r.held_tiles_ ? r.held_tiles_->take(L, g, p) : io::HeldTiles::Taken{};
        const uint64_t w0 = held.held ? g.i0 / 64 : 0;
        const auto words = [&](uint64_t s) {
            return reinterpret_cast<const uint64_t*>(held.held ? held.runs()[s - p.r0] : L.stored_row(s).ptr);
        };
        if (L.file && !held.held) access::ask_piece(L, g, p);
        const C two[2] = {logical_of<C>(false, r.s_, r.conj_), logical_of<C>(true, r.s_, r.conj_)};
        // 64 logical rows at a time: the word holding them of each group of 64 stored rows, as a
        // 64 x 64 bit block transposed (RawRows.hpp), so each logical row's bits over the piece are
        // whole words, turned into values by select_words.
        const uint64_t groups = words_of(w);
        const core::PoolScratch<uint64_t> blk(groups * 64), bits(groups);
        // (Given the caller's block, each row's values straight into it: a float64 result's extra
        // copy of every value was a third of its time.)
        const core::PoolScratch<C> row(sink.tile ? 0 : w);
        for (uint64_t at = g.i0 / 64; at * 64 < g.i1; ++at) {
            for (uint64_t k = 0; k < groups; ++k) {
                uint64_t* b = blk.get() + k * 64;
                const uint64_t m = std::min<uint64_t>(64, w - k * 64);
                for (uint64_t q = 0; q < 64; ++q) b[q] = q < m ? words(p.r0 + k * 64 + q)[at - w0] : 0;
                transpose_bits64(b);
            }
            for (uint64_t i = std::max(g.i0, at * 64); i < std::min(g.i1, at * 64 + 64); ++i) {
                C* out = sink.tile ? sink.tile + (i - g.i0) * (g.j1 - g.j0) + (p.r0 - g.j0) : row.get();
                for (uint64_t k = 0; k < groups; ++k) bits.get()[k] = blk.get()[k * 64 + (i - at * 64)];
                select_words(bits.get(), 0, w, two[0], two[1], out);  // (the row's words in one call: a float64 row by tables)
                sink.call(sink.ctx, i, p.r0, p.r1, out);
            }
        }
    }

    // Where the segment lies in storage: its first stored value and the step, or null.
    template <typename Src, typename In>
    const In* stored(const Src& m, uint64_t i, uint64_t j0, uint64_t j1, int64_t& stride) const {
        stride = 1;
        if constexpr (std::is_same_v<Src, DenseMatrix<In>> && !std::is_same_v<In, bool>) {
            const uint64_t bc = m.base_cols();
            const In* base = m.data(PYCAUSET_READ) + m.row_offset() * bc + m.col_offset();
            if (!m.is_transposed()) {
                if (held_.base) return reinterpret_cast<const In*>(held_.at(i, j0));  // (a band walk's)
                if (ahead_ && i % ahead_ == 0 && (runs_file_ || j0 == 0))
                    ahead_rows_->reached(i / ahead_, runs_file_ ? j0 * sizeof(In) : 0, runs_file_ ? j1 * sizeof(In) : 0);
                return base + i * bc + j0;
            }
            stride = static_cast<int64_t>(bc);  // (i, j) is base[j * bc + i]
            return base + j0 * bc + i;
        } else if constexpr ((std::is_same_v<Src, TriangularMatrix<In>> && !std::is_same_v<In, bool>) ||
                             std::is_same_v<Src, SymmetricMatrix<In>>) {
            if (m.is_subview()) return nullptr;
            const access::Layout& L = held_.base ? held_ : layout_;  // (set for every source stored() reads; a band walk's)
            if (m.is_transposed()) {  // (i, j0) is stored (j0, i): one element, where row j0 stores it
                if (j1 != j0 + 1 || i < L.first(j0) || i >= L.cols) return nullptr;
                return reinterpret_cast<const In*>(L.at(j0, i));
            }
            const uint64_t first = L.first(i);
            if (j0 < first || j1 <= j0) return nullptr;
            if (ahead_ && !held_.base && j0 == first && i % ahead_ == 0) ahead_rows_->reached(i / ahead_);
            return reinterpret_cast<const In*>(L.at(i, j0));
        } else if constexpr (std::is_same_v<Src, DiagonalMatrix<In>>) {
            if (m.is_subview() || j0 != i || j1 != i + 1) return nullptr;
            return m.data(PYCAUSET_READ) + i;
        } else if constexpr (std::is_same_v<Src, DenseVector<In>> && !std::is_same_v<In, bool>) {
            if (m.is_subview()) return nullptr;
            return m.data() + i + j0;  // (one of i, j0 is 0)
        } else {
            (void)m, (void)i, (void)j0, (void)j1;
            return nullptr;
        }
    }

    template <typename Src>
    static const C* read_typed(const Reader& r, uint64_t i, uint64_t j0, uint64_t j1, C* buf) {
        const Src& m = *static_cast<const Src*>(r.typed_);
        using In = element_t<Src>;
        int64_t stride = 1;
        if (const In* p = r.template stored<Src, In>(m, i, j0, j1, stride)) {
            // The antisymmetric diagonal reads 0 and the Hermitian one is real: the stored value
            // is not the logical one there.
            const bool diag = i >= j0 && i < j1 && is_symmetric_family(r.a_.get_structure()) &&
                              r.a_.get_structure() != Structure::SYMMETRIC;
            if constexpr (std::is_same_v<In, C>) {
                if (stride == 1 && !diag && r.s_ == std::complex<double>(1.0, 0.0) && !r.conj_) return p;
            }
            logical_span<C>(p, stride, buf, j1 - j0, r.s_, r.conj_);
            if (diag) {
                if (r.a_.get_structure() == Structure::ANTISYMMETRIC) buf[i - j0] = C(0);
                else patch_hermitian<C>(m, r.a_, buf + (i - j0), 1, 1);
            }
            return buf;
        }
        read_rows_into<C>(m, r.a_, r.s_, r.conj_, i, i + 1, j0, j1, buf);
        return buf;
    }

    template <typename In>
    static const C* stored_typed(const Reader& r, uint64_t i0, uint64_t i1, const void* bytes, C* buf) {
        const In* x = static_cast<const In*>(bytes);
        if constexpr (std::is_same_v<In, C>)
            if (r.s_ == std::complex<double>(1.0, 0.0) && !r.conj_) return x;
        logical_span<C>(x, 1, buf, (i1 - i0) * r.a_.cols(), r.s_, r.conj_);
        return buf;
    }

    template <typename Src>
    static const void* raw_typed(const Reader& r, uint64_t i, uint64_t j0, uint64_t j1) {
        if (r.s_ != std::complex<double>(1.0, 0.0) || r.conj_) return nullptr;
        const Structure st = r.a_.get_structure();
        if (i >= j0 && i < j1 && is_symmetric_family(st) && st != Structure::SYMMETRIC) return nullptr;
        const Src& m = *static_cast<const Src*>(r.typed_);
        int64_t stride = 1;
        const void* p = r.template stored<Src, element_t<Src>>(m, i, j0, j1, stride);
        return stride == 1 ? p : nullptr;
    }

    // Windows of structured classes: the virtual accessor (view applied) per element.
    // A grid's row segment: each block's part of it from that leaf's reader, into its place in buf.
    static const C* read_grid(const Reader& r, uint64_t i, uint64_t j0, uint64_t j1, C* buf) {
        if (j0 >= j1) return buf;
        const BlockMatrix& g = *r.grid_->g;
        const auto& rp = g.row_partitions();
        const auto& cp = g.col_partitions();
        const uint64_t br = g.block_row_of(i), li = i - rp[br];
        for (uint64_t bc = g.block_col_of(j0); bc < g.block_cols() && cp[bc] < j1; ++bc) {
            const uint64_t a0 = std::max(j0, cp[bc]), a1 = std::min(j1, cp[bc + 1]);
            if (a0 >= a1) continue;
            const Reader& leaf = *r.grid_->leaves[br * g.block_cols() + bc];
            C* const to = buf + (a0 - j0);
            const C* p = leaf.segment(li, a0 - cp[bc], a1 - cp[bc], to);
            if (p != to) std::copy(p, p + (a1 - a0), to);
        }
        return buf;
    }

    static const C* read_virtual(const Reader& r, uint64_t i, uint64_t j0, uint64_t j1, C* buf) {
        for (uint64_t j = j0; j < j1; ++j) buf[j - j0] = rule_value_as<C>(r.a_.get_element_as_complex(i, j));
        return buf;
    }

    struct Grid {
        std::shared_ptr<const BlockMatrix> g;  // resolved: plain view state
        std::vector<std::unique_ptr<Reader>> leaves;
    };
    std::shared_ptr<const Grid> grid_;
    std::shared_ptr<const MatrixBase> line_;  // (as_stored_line's, or null)
    const MatrixBase& a_;
    std::complex<double> s_;
    bool conj_;
    const void* typed_ = nullptr;
    Fn fn_ = nullptr;
    RowsFn rows_fn_ = nullptr;
    RawFn raw_fn_ = nullptr;
    const C* (*stored_fn_)(const Reader&, uint64_t, uint64_t, const void*, C*) = nullptr;
    BlockFn block_fn_ = nullptr;
    uint64_t through_ = 0;  // (an element's bytes where a bulk read takes its stored values through a buffer: read_rows_into)
    bool resident_ = false;
    access::Layout layout_;
    bool cheap_ = false, mirrored_rows_ = false;
    bool runs_file_ = false;  // a narrow window of a file (stored(): the runs of its read columns asked for)
    uint64_t ahead_ = 0;      // a file's stored rows read in turn: rows a piece of ahead_rows_
    std::optional<io::StoredRows> ahead_rows_;
    const MatrixBase* band_storage_ = nullptr;  // (walk_bands: its rows can be held)
    std::shared_ptr<io::HeldTiles> held_tiles_;  // (a file on the explicit route: its tiles' pieces read, io::HeldPiece)
    mutable access::Layout held_;               // the band a walk holds (base null: none)
    const C* scaled_ = nullptr;
    uint64_t scaled_stride_ = 0;
    const C* (*diag_fn_)(const Reader&, uint64_t, uint64_t, C*) = nullptr;
    const uint8_t* bit_words_ = nullptr;
    const TriangularMatrix<bool>* bit_tri_ = nullptr;
    access::Layout bit_rows_;  // the bits' rows of words (layout_ is the byte storages')
    bool bit_band_ = false;    // band_layout() is bit_rows_
    uint64_t bit_stride_ = 0;
    C two_[2] = {}, lower_two_[2] = {}, diag_const_{};
    const DenseMatrix<bool>* lower_ = nullptr;
    bool closure_ = false, has_diag_const_ = false;
    const C* flat_ = nullptr;
    ReadProbe* probe_ = nullptr;
    Structure mirror_kind_ = Structure::DENSE;  // (a folded layout's class: mirror())
    void measure(const C* p, uint64_t len) const {
        if constexpr (std::is_arithmetic_v<C>)
            if (probe_) probe_->add(p, len);
    }
    Structure pattern_ = Structure::DENSE;
    bool lower_zeros_ = false;  // (zeros_known)
    bool has_diagonal_ = false;
    C zero_{};
};

template <typename C>
Reader<C>::Reader(const MatrixBase& a, std::complex<double> s, bool conj)
    : line_(as_stored_line(a)), a_(line_ ? *line_ : a), s_(s), conj_(conj) {
    // A pending (lazy) storage is computed here, on the calling thread, with the whole pool:
    // its first read inside a kernel's tile ran it on one pool worker, where nested parallel
    // loops run inline (`(C @ C) + 0` at n = 20,000: 38 s against 9.5 s).
    if (const auto mp = a.shared_mapper()) mp->ensure();
    if (a.get_structure() == Structure::BLOCK) {
        bind_grid(a);
        return;
    }
    if (!typed_readable(a_)) {
        fn_ = &Reader::read_virtual;
        return;
    }
    visit_matrix(a_, [&](const auto& typed) { bind(typed); });
    // Measured (MeasuredReads, math/Reductions.hpp): every value through segment, rows, block
    // or read, none from storage behind the reader's back.
    if (probe_) flat_ = nullptr, raw_fn_ = nullptr;
}

// A closure's lower half for a reader whose kernel reads it in full rows: C^T written out as
// dense bits (bit_words: 64 x 64 bit block transposes; read a bit per element down a column it
// was 20x slower), handed to the reader (with_lower_bits). Null for other operands. The caller
// keeps it while it reads.
template <typename C>
std::unique_ptr<MatrixBase> lower_bits(Reader<C>& r) {
    if (!r.closure_bits()) return nullptr;
    const auto& c = r.closure_upper();
    // (Known here, below the call's entry: a plan of its own, inside the call's.)
    EntryCost cost({});
    const core::StoreId id = cost.temp("C^T's bits", {c.cols(), c.rows(), DataType::BIT}, core::How::Placed);
    core::Plan plan = entry_plan(cost);
    std::unique_ptr<MatrixBase> t = plan.make(id);
    auto& bits = cls::expect<DenseMatrix<bool>>(*t);
    bit_words(*c.transposed_clone(), bits);
    r.with_lower_bits(&bits);
    return t;
}

// What a two-valued operand over a bit triangle is made of, from its class alone (no storage is
// read, so the bits of a causal matrix held as points are not built): the logical values of a
// clear and of a set bit, a closure's sign (0: no closure) and its mirrored values, a shifted
// k * C + d I's diagonal value, and the bits themselves. A kernel that maps the
// values (map::two_valued) makes the result a view over the same bits (transposed as the operand
// is: a triangle's two values do not depend on its orientation). None for dense bits, a window, a
// transposed closure, a view whose values were written out.
template <typename C>
struct TwoValues {
    C v0{}, v1{}, l0{}, l1{};
    int closure_sign = 0;
    std::optional<C> diag;
    const TriangularMatrix<bool>* bits = nullptr;  // the stored bits (their storage and layout)
};
template <typename C>
std::optional<TwoValues<C>> two_values_of(const MatrixBase& a) {
    if (a.is_subview() || a.rows() != a.cols()) return std::nullopt;
    const std::complex<double> s = a.get_scalar();
    const bool conj = a.is_conjugated();
    return visit_matrix(a, [&](const auto& typed) -> std::optional<TwoValues<C>> {
        using Src = std::decay_t<decltype(typed)>;
        TwoValues<C> tv;
        if constexpr (std::is_same_v<Src, TriangularMatrix<bool>>) {
            tv.v0 = logical_of<C>(false, s, conj), tv.v1 = logical_of<C>(true, s, conj);
            tv.bits = &typed;
            return tv;
        } else if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled || cls::kind_v<Src> == cls::Kind::Closure) {
            if (!bit_view_rows_readable(typed)) return std::nullopt;
            tv.v0 = logical_of<C>(typed.zero(), s, conj), tv.v1 = logical_of<C>(typed.one(), s, conj);
            tv.bits = &typed.bits();
            if constexpr (cls::kind_v<Src> == cls::Kind::Closure) {
                if (a.is_transposed()) return std::nullopt;
                tv.closure_sign = typed.sign();
                tv.l0 = logical_of<C>(typed.mirrored(typed.zero()), s, conj);
                tv.l1 = logical_of<C>(typed.mirrored(typed.one()), s, conj);
            } else if (const auto d = typed.diag()) {
                if (tv.bits->has_diagonal()) return std::nullopt;  // (a shift over stored diagonal bits: three values there)
                tv.diag = logical_of<C>(*d, s, conj);
            }
            return tv;
        } else {
            return std::nullopt;
        }
    });
}

// Instantiated once per compute type (Values*.cpp): every class's reader is compiled there.
// One operand of a band walk: its reader's band_layout(), band_storage() and hold.
struct BandOperand {
    const access::Layout* layout;
    const MatrixBase* storage;
    std::function<void(const access::Layout*)> hold;
};
template <typename Rd>
BandOperand band_operand(const Rd& r) {
    return {&r.band_layout(), r.band_storage(), [&r](const access::Layout* h) { r.hold(h); }};
}

template <typename Body>
void walk_bands_of(uint64_t rows, uint64_t tile, const Body& body, const std::vector<BandOperand>& ops) {
    const size_t N = ops.size();
    const uint64_t ntiles = tile ? (rows + tile - 1) / tile : 0;
    std::vector<std::optional<core::ReadRoute>> route(N);
    uint64_t widest = 0;  // the widest explicit operand's bytes per row
    for (size_t q = 0; q < N; ++q) {
        const BandOperand& o = ops[q];
        if (!o.storage || o.layout->stored_rows() != rows || !rows) continue;
        if ((route[q] = io::explicit_route(o.storage, o.layout->base)))
            widest = std::max<uint64_t>(widest, std::max<uint64_t>(o.layout->bytes / rows, 1));
    }
    if (!widest || ntiles == 0) return (void)body(uint64_t{0}, ntiles);
    // Bands of about a 32nd of the operand (the walk's two buffers a 16th of it: a walk whose widest
    // piece is past an eighth reads in the mapping), at most 64 MB of its stored rows (one read
    // each), whole tiles.
    const uint64_t target = std::min<uint64_t>(widest * rows / 32, uint64_t{64} << 20);
    const uint64_t per = std::max<uint64_t>(1, target / std::max<uint64_t>(1, widest * tile));
    io::Pieces pieces{{0}};
    for (uint64_t t = per; t < ntiles; t += per) pieces.starts.push_back(t * tile);
    pieces.starts.push_back(rows);
    std::vector<io::StoredRows> walk;
    std::vector<size_t> slot(N, SIZE_MAX);
    walk.reserve(N);
    for (size_t q = 0; q < N; ++q) {
        if (!route[q]) continue;
        for (size_t k = 0; k < q && slot[q] == SIZE_MAX; ++k)  // (an operand given twice is walked once)
            if (route[k] && ops[k].layout->base == ops[q].layout->base) slot[q] = slot[k];
        if (slot[q] != SIZE_MAX) continue;
        slot[q] = walk.size();
        walk.emplace_back(*ops[q].layout, pieces, io::Passes::once, io::MadeRows{}, &*route[q]);
    }
    std::vector<const io::StoredRows*> walks;
    for (const io::StoredRows& w : walk) walks.push_back(&w);
    struct Release {
        const std::vector<BandOperand>& ops;
        ~Release() {
            for (const BandOperand& o : ops) o.hold(nullptr);
        }
    } release{ops};
    std::vector<access::Layout> held(N);
    io::StoredRows::together(pieces.starts.size() - 1, walks, [&](size_t p, const std::vector<const char*>& at) {
        const uint64_t r0 = pieces.starts[p], r1 = pieces.starts[p + 1];
        for (size_t q = 0; q < N; ++q)
            if (slot[q] != SIZE_MAX) held[q] = ops[q].layout->rebased(at[slot[q]], r0), ops[q].hold(&held[q]);
        // (A body that returns false stops the walk: no later band is read, an early stop's.)
        if constexpr (std::is_same_v<decltype(body(uint64_t{0}, uint64_t{0})), bool>) return body(r0 / tile, (r1 + tile - 1) / tile);
        else return body(r0 / tile, (r1 + tile - 1) / tile), true;
    });
}

// The most rows a walk's tile may have where the tile is the family's own choice (a scan's read
// buffer): the walk's bands are whole tiles of about a 32nd of the operand, and a band past an
// eighth of it is read in the mapping (StoredRows), so a tile of more than rows / 32 (at least 32)
// would leave the walk. Values never depend on it.
inline uint64_t walk_tile(uint64_t rows, uint64_t tile) {
    return std::max<uint64_t>(1, std::min<uint64_t>(tile, std::max<uint64_t>(32, rows / 32)));
}

// The band walk (documentation/dev/design/ONE_READ_PATH.md): a family's row loop over tiles of
// `tile` rows ([0, rows), the last tile may be short), in bands of whole tiles, body(t0, t1) running
// tiles [t0, t1) (its own parallel loop). Every operand whose reader can hold bands (band_storage)
// and whose storage is on the explicit read route (a file past the memory) has each band's stored
// rows read by the stored-rows source, the next band's read in flight while body runs, and its
// reader serves every stored read from them. Values never depend on the bands: the tiles are the
// same tiles. With no such operand, one band: the loop as it was (RAM, a file that stays).
template <typename Body, typename... R>
void walk_bands(uint64_t rows, uint64_t tile, const Body& body, const R&... readers) {
    walk_bands_of(rows, tile, body, std::vector<BandOperand>{band_operand(readers)...});
}

#ifndef PYCAUSET_LIST_DOORS  // (as in ViewRead.hpp)
extern template class Reader<int8_t>;
extern template class Reader<int16_t>;
extern template class Reader<int32_t>;
extern template class Reader<int64_t>;
extern template class Reader<uint64_t>;
extern template class Reader<uint8_t>;
extern template class Reader<uint16_t>;
extern template class Reader<uint32_t>;
extern template class Reader<float>;
extern template class Reader<double>;
extern template class Reader<std::complex<float>>;
extern template class Reader<std::complex<double>>;
#endif

}  // namespace pycauset::values
