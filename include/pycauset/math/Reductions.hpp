#pragma once

#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <limits>
#include <optional>
// Reductions with NumPy's result kinds.
//
//   integer / bit input -> exact integer (128-bit accumulation; view factors applied with
//                          NumPy's element wrap; std::overflow_error beyond 127 bits)
//   real float input    -> double
//   complex input       -> complex<double>
//
// Floating-point sums are deterministic: each row is summed in order, then the row sums are
// added in row order, independent of the thread count.

#include <complex>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <string>
#include <string_view>
#include "pycauset/core/Int128.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;

struct Extremes;

struct ReductionValue {
    enum class Kind { Int, Real, Complex };
    Kind kind = Kind::Real;
    int128 i = 0;
    double r = 0.0;
    std::complex<double> c{0.0, 0.0};
};

ReductionValue sum(const MatrixBase& m);
enum class AxisReduction : uint8_t {
    Sum, WideSum, NanSum, Prod, Max, Min, NanMax, NanMin, Ptp, Any, All, ArgMax, ArgMin, CountNonzero, CountNotNan, SqDev
};
std::optional<AxisReduction> axis_reduction_by_name(std::string_view name);
const char* axis_reduction_name(AxisReduction op);  // (for a message)
// NumPy's reduction `op` along an axis (0: each column, 1: each row) on the reduce family:
// "sum", "nansum", "prod" (integers exact, as int64 (bool and signed) or uint64 (unsigned),
// uint64 for a signed matrix whose results pass int64 but are not negative, else
// std::overflow_error; floats in double / complex128, rounded once to the dtype, in an order fixed
// by the shape), "max", "min", "nanmax", "nanmin", "ptp" (in the compute type; integer ptp exact,
// std::overflow_error past the dtype), "any", "all" (bool), "argmax", "argmin", "count_nonzero",
// "count_notnan" (int64), "sqdev" (the sum of |x - mean|^2 of each line, float64), "wide_sum" (the
// sums rounded to the compute dtype: half precision's in single, NumPy's mean; else "sum").
// The names are the Python layer's (axis_reduction_by_name, at the binding).
// std::invalid_argument for an empty line where the reduction has no identity. nullptr for the
// sums of a pending product, the column sums of bits (and the views over them) and the sums of
// bits read with explicit reads: the caller's product route (ones @ A) reads those.
std::unique_ptr<VectorBase> reduce_axis(const MatrixBase& m, AxisReduction op, int axis);
// NumPy's vector p-norms (norm(x, ord=p, axis=...)): of each line (axis 1: each row, 0: each
// column) as a float64 vector, and of every element, in double: p = 2 (None) the root of the
// sum of |x|^2, 0 the count of non-zeros, inf / -inf the largest / least |x| (nan where one is
// nan; 0 for an empty line, std::invalid_argument for -inf of one), any other p the sum of |x|^p
// to the power 1 / p as NumPy's power takes it. A half / single view's rounded values.
std::unique_ptr<VectorBase> vector_norms(const MatrixBase& m, double p, int axis);
double vector_norm(const MatrixBase& m, double p);
// The least and the largest of the lines' 1-norms (a matrix's norms 1, -1, inf, -inf); nan where a line's is.
std::pair<double, double> line_norm_range(const MatrixBase& m, int axis);
// The product of every element (NumPy's prod): integers exact (std::overflow_error past int64
// for signed and bool, uint64 for unsigned: PyCauset does not wrap), floats in double, complex in
// complex128; 1 when empty.
ReductionValue prod(const MatrixBase& m);
ReductionValue prod(const VectorBase& v);
// How many elements are non-zero (count_nonzero), or with `not_nan` are not nan.
uint64_t count(const MatrixBase& m, bool not_nan);
uint64_t count(const VectorBase& v, bool not_nan);
// The sum with nan as 0 (NumPy's nansum; integers: sum).
ReductionValue nansum(const MatrixBase& m);
ReductionValue nansum(const VectorBase& v);
// nanmean's sum with nan as 0 and count of what is not nan, in one pass.
struct NanSumCount {
    ReductionValue sum;
    uint64_t count = 0;
};
NanSumCount nansum_count(const MatrixBase& m);
NanSumCount nansum_count(const VectorBase& v);
// The same of each line (axis 0: each column, 1: each row), in one pass: nansum's vector (as
// reduce_axis "nansum") and the counts (int64, as "count_notnan").
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<VectorBase>> nansum_count_axis(const MatrixBase& m, int axis);
// The extremes with nan passed over (nanmin / nanmax): nan where every element is nan.
// std::invalid_argument when empty.
Extremes nanextremes(const MatrixBase& m);
Extremes nanextremes(const VectorBase& v);
// The sum of |x - mean|^2 over every element, in double (var and std divide it by n - ddof).
double sq_deviations(const MatrixBase& m);
double sq_deviations(const VectorBase& v);
// The flat (C order) position of the first largest (max) or least element, the first nan if any
// (NumPy's argmax / argmin; complex in lexicographic order). std::invalid_argument when empty.
uint64_t arg_extreme(const MatrixBase& m, bool max);
uint64_t arg_extreme(const VectorBase& v, bool max);
// The Frobenius norm of the view's values (NumPy's norm), summed in double on the reduce family.
double frobenius_norm(const MatrixBase& m);
ReductionValue trace(const MatrixBase& m);  // sum of the main diagonal, same result kinds
ReductionValue sum(const VectorBase& v);

// The smallest and largest logical value (NumPy's min / max; the value bounds).
// Int: exact (uint64 included); Real: nan if any element is nan, as NumPy; Complex: NumPy's
// lexicographic order (real part, then imaginary part), nan if any part is nan; bool: Int 0 / 1.
// Raises std::invalid_argument for an empty operand (NumPy's ValueError). Cached.
struct Extremes {
    ReductionValue lo, hi;
};
Extremes extremes(const MatrixBase& m);
Extremes extremes(const VectorBase& v);
// Whether some logical value is non-zero (NumPy's a.any()) or, with `zero`, is zero (not a.all()):
// on the reduce family, stopping at the first decisive value (bits a word at a time). False for
// an empty operand.
bool contains(const MatrixBase& m, bool zero);
bool contains(const VectorBase& v, bool zero);
// Keep known extremes with m (a writer that knows them: a conversion keeps its source's values).
void record_extremes(const MatrixBase& m, const Extremes& e);
// m's extremes if they are kept (no scan).
std::optional<Extremes> kept_extremes(const MatrixBase& m);

// The least and the largest of len values (at least one). An integer of at most 32 bits is compared in the signedness
// SSE2 has a minimum or a compare for (one byte unsigned, wider signed: the top bit flipped where it is the other).
template <typename C>
void span_extremes(const C* p, uint64_t len, C& lo, C& hi) {
    if constexpr (rules::Rules<C>::is_int && sizeof(C) <= 4) {
        using U = std::make_unsigned_t<C>;
        using K = std::conditional_t<sizeof(C) == 1, U, std::make_signed_t<C>>;
        constexpr U top = std::is_signed_v<K> == std::is_signed_v<C> ? U(0) : static_cast<U>(U(1) << (8 * sizeof(C) - 1));
        K l = static_cast<K>(static_cast<U>(p[0]) ^ top), h = l;
        for (uint64_t k = 1; k < len; ++k) {
            const K v = static_cast<K>(static_cast<U>(p[k]) ^ top);
            l = v < l ? v : l;
            h = h < v ? v : h;
        }
        lo = static_cast<C>(static_cast<U>(l) ^ top), hi = static_cast<C>(static_cast<U>(h) ^ top);
    } else {
        C l = p[0], h = p[0];
        for (uint64_t k = 1; k < len; ++k) {
            l = p[k] < l ? p[k] : l;
            h = h < p[k] ? p[k] : h;
        }
        lo = l, hi = h;
    }
}

// The value-bounds rule without a scan first (bug catalog 557 / 558 / 562): an integer op whose
// dtype needs an operand's range, where that range would take a scan of its storage (a file
// read once for it, then again for the op), computes in NumPy's dtype (the rule never narrows
// it) while the value readers measure the operands on the op's own read; the rule's int_range
// then reads what they measured, and the caller computes again wider only where the rule picks
// another dtype (values near the dtype's edge).
//
// measured(operands, compute, packed): compute() under a MeasuredReads scope, where one of the
// operands would take a scan (measures_extremes: an integer operand of at most 32 bits, exact in
// double, dense or with `packed` a square packed class, whose extremes are not kept); null,
// compute not run, otherwise. Not into a destination (A += B: a wrapped value written there could
// not be taken back).
//
// The scope: every values::Reader built on this thread over one of the operands' storage (no
// window, the operand's factor; in a compute type that holds its values exactly) adds the values
// it hands a kernel to the storage's probe, and the packed matrix-vector kernel the logical range
// of the stored rows it read (add_range: a triangle's zeros, an antisymmetric mirror). When the
// scope ends, a storage whose readers handed out at least as many values as it holds keeps their
// extremes (at the version read before), so int_range reads them, not the storage. (A kernel
// reads each value it needs once, or all of a broadcast operand each time; one storage read as a
// pair of transposes, A + A.T into a symmetric result, is its two halves.)
struct ReadProbe {
    std::atomic<int64_t> lo{std::numeric_limits<int64_t>::max()}, hi{std::numeric_limits<int64_t>::min()};
    std::atomic<uint64_t> count{0};
    template <typename C>
    void add(const C* p, uint64_t len) {
        if (len == 0) return;
        C l, h;
        span_extremes(p, len, l, h);
        add_range(static_cast<int64_t>(l), static_cast<int64_t>(h), len);
    }
    // `count` logical values in [l, h].
    void add_range(int64_t l, int64_t h, uint64_t n) {
        for (int64_t v = lo.load(std::memory_order_relaxed); l < v && !lo.compare_exchange_weak(v, l, std::memory_order_relaxed);) {}
        for (int64_t v = hi.load(std::memory_order_relaxed); h > v && !hi.compare_exchange_weak(v, h, std::memory_order_relaxed);) {}
        count.fetch_add(n, std::memory_order_relaxed);
    }
};
class MeasuredReads {
public:
    explicit MeasuredReads(std::initializer_list<const MatrixBase*> operands, bool packed = false);
    ~MeasuredReads();
    MeasuredReads(const MeasuredReads&) = delete;
    MeasuredReads& operator=(const MeasuredReads&) = delete;
    bool any() const { return count_ > 0; }
    // The probe a reader of m on this thread adds m's values to (m no window, with the measured
    // operand's factor, not conjugated), or null.
    static ReadProbe* of(const MatrixBase& m);

private:
    struct Entry {
        const MatrixBase* m;
        uint64_t version;
        ReadProbe probe;
    };
    Entry entries_[2];
    int count_ = 0;
    MeasuredReads* outer_;
};
// `packed`: a square triangle or the real symmetric family too (factor 1 or -1: the packed
// matrix-vector kernel measures its stored rows).
bool measures_extremes(const MatrixBase& m, bool packed = false);
template <typename F>
auto measured(std::initializer_list<const MatrixBase*> operands, F&& compute, bool packed = false) -> decltype(compute()) {
    MeasuredReads scope(operands, packed);
    if (!scope.any()) return nullptr;
    return compute();
}

// The magnitudes of m's stored values, without its view (whether a factor takes them
// past the double range): the smallest non-zero and the largest |real| or |imaginary| part, and
// whether any is not finite. For float64 and complex128 storage (a bit view: its cells' values);
// nullopt for the rest and for windows. Kept with the storage (one scan a version); with `scan`
// false only a kept answer is returned.
struct StoredMagnitudes {
    double lo = std::numeric_limits<double>::infinity();  // smallest non-zero part (inf: none)
    double hi = 0.0;
    bool nonfinite = false;
};
std::optional<StoredMagnitudes> stored_magnitudes(const MatrixBase& m, bool scan);

// Whether m's view factor (not 1 or -1) takes a stored value out of double's normal range
// (past DBL_MAX / 2, below DBL_MIN, or a factor 0 or with a zero part against a stored inf /
// nan): then a kernel applying the factor once to a sum or product (a BLAS alpha) is not
// NumPy's value from the view's values (1e10 * [[-1e300], [1e300]] summed by column: 0 where the
// values -inf + inf give nan; (0 * M) @ (0 * M) nan for M of 1e300). Such an operand
// is written out first. From stored_magnitudes (a scan a version); false where it has no answer.
bool view_leaves_range(const MatrixBase& m);
// The same test against magnitudes the caller measured (a kernel that read the storage anyway).
bool view_leaves_range(const MatrixBase& m, const StoredMagnitudes& s);

// Whether view_leaves_range(m) would scan the storage: a factor not 1 or -1 over whole float /
// complex storage whose magnitudes are not kept. A kernel that reads the storage then measures
// them on its way (span_magnitudes; the product as it stands is kept only if the range holds)
// and keeps them (remember_magnitudes, at the storage version read before): one pass, not two
// (bug catalog 501: (2 * A) @ v of a file read it twice).
bool view_range_unknown(const MatrixBase& m);
template <typename T>
void span_magnitudes(StoredMagnitudes& acc, const T* p, uint64_t len);  // T float / double / complex
inline void merge_magnitudes(StoredMagnitudes& acc, const StoredMagnitudes& o) {
    acc = {std::min(acc.lo, o.lo), std::max(acc.hi, o.hi), acc.nonfinite || o.nonfinite};
}
void remember_magnitudes(const MatrixBase& m, uint64_t version, const StoredMagnitudes& s);

}  // namespace pycauset
