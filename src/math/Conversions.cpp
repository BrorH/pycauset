// Conversions between dtypes and structures (convert, write_out, pack_as, diagonal_from_vector).
// Declared in ScalarOps.hpp; the exact conversion is the map family's multiply by one
// (ScalarOpsDetail.hpp). Whether a matrix has a structure: StructureChecks.cpp.
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/math/Access.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "LinearAlgebraShared.hpp"
#include "Pattern.hpp"
#include "ScalarOpsDetail.hpp"
#include "Values.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/RangeWriter.hpp"

namespace pycauset {
using detail::run_exact;

bool is_plain(const MatrixBase& a) {
    return !a.is_transposed() && !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) &&
           !(a.is_conjugated() && is_complex_dtype(a.get_data_type()));
}

// The one conversion. Multiplying by one in the target type is exact (the map family; half-precision
// targets computed in single / double precision and rounded once); a bool target only from bool.
static std::unique_ptr<MatrixBase> convert_body(const MatrixBase& a, DataType dt, Keep keep) {
    const uint64_t rows = a.rows(), cols = a.cols();
    if (dt == DataType::BIT) {
        if (a.get_data_type() != DataType::BIT)
            throw std::invalid_argument("convert: no conversion to bool (compare with != 0 instead)");
        // Keep::Structure: bits without a factor are their own stored values. A structured bool
        // class keeps its class (a transpose stays a flag, as the other dtypes' triangles:
        // C.T.copy(), D.T.copy()); everything else (a dense matrix, a window: C[0:3, 0:3].T) is
        // written out below. (The scalar kernel has no bool result.)
        if (keep == Keep::Structure && a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_subview() &&
            a.get_structure() != Structure::DENSE) {
            auto c = a.clone();  // the storage shared copy-on-write: a write to either copies it
            return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
        }
        // The values as dense bit words (the reader's bit write-out, RawRows.hpp), under the
        // call's plan (the result's place and disk room, decided before it is made).
        const MatrixBase* in[] = {&a};
        EntryCost cost(in);
        const core::StoreId id = cost.result({rows, cols, dt}, core::How::Placed, in);
        core::Plan plan = entry_plan(cost);
        auto out = plan.make(id);
        values::bit_words(a, cls::expect<DenseMatrix<bool>>(*out));
        return out;
    }
    // Multiplying by one in the target type is an exact conversion (ints, floats, complex).
    return run_exact(a, dt, ScalarOpKind::Mul, ScalarArg::from_int64(1), keep == Keep::Structure);
}

// Keep::Structure keeps the class of a packed source where the target dtype offers it (the map
// family's rule, Pattern.hpp's unary_result: a Hermitian matrix's real part is symmetric, an
// antisymmetric matrix in uint8 is dense; a window or an identity's off-diagonal stores nothing
// of a class).
// A float or complex identity into another float or complex dtype, its class kept, when the
// target holds its value exactly: an identity with that value (a float16 identity
// as a dense float32 matrix on the way to float16 I * M would have its off-diagonal zeros read
// 0 * inf = nan). Null: not this case (the general path writes it out).
static std::unique_ptr<MatrixBase> identity_as(const MatrixBase& a, DataType dt) {
    const DataType in = a.get_data_type();
    auto floating = [](DataType t) { return is_real_float_dtype(t) || is_complex_dtype(t); };
    if (a.get_structure() != Structure::IDENTITY || a.is_subview() || in == dt || !floating(in) || !floating(dt))
        return nullptr;
    const std::complex<double> v = a.is_conjugated() ? std::conj(a.get_scalar()) : a.get_scalar();
    auto holds = [&v](DataType t) {
        if (!is_complex_dtype(t) && v.imag() != 0.0) return false;
        auto exact = [](double x, DataType u) {
            if (u == DataType::FLOAT32 || u == DataType::COMPLEX64) return static_cast<double>(static_cast<float>(x)) == x;
            if (u == DataType::FLOAT16)
                return static_cast<double>(static_cast<float>(float16_t(x))) == x;
            return true;
        };
        return exact(v.real(), t) && exact(v.imag(), t);
    };
    if (!holds(in) || !holds(dt)) return nullptr;
    // A real non-finite factor into a complex dtype: as an identity of factor inf + 0i its
    // diagonal read 1 * (inf + 0i) = inf + nan i (complex arithmetic), where the cast of the real
    // inf is inf + 0i: written out instead (convert's identity rule).
    if (is_complex_dtype(dt) && !is_complex_dtype(in) && (!std::isfinite(v.real()) || !std::isfinite(v.imag())))
        return nullptr;
    debug_trace::set_last("convert.identity");
    return identity_matrix(a.rows(), a.cols(), dt, v);
}

// a.astype(dt) into a float32 / float64 / complex dtype of a whole plain matrix (dense, a
// triangle or of the symmetric family; at least 2^16 elements; not bool or complex half): the
// eager result's class over pending storage (LAZY.md L5, as the lazy sums), so a product or a
// reduction reads the cast from a's rows (elementwise_rows: S32.astype(float64) @ v,
// H.astype(complex128) @ v of a packed file, one pass and nothing written; catalog 576). The first
// read of its elements converts it now, once. Null otherwise (converted now).
static std::unique_ptr<MatrixBase> lazy_cast(const MatrixBase& a, DataType dt) {
    const DataType d = a.get_data_type();
    const Structure st = a.get_structure();
    if (!may_defer() || d == dt || !lazy_float(dt) || d == DataType::BIT || (is_complex_dtype(d) && !is_complex_dtype(dt)) || !is_plain(a) ||
        cls::closure(a) || cls::bit_view(a) || std::min(a.rows(), a.cols()) < 16 || a.rows() * a.cols() < (uint64_t{1} << 16) ||
        (st != Structure::DENSE && !is_packed_triangle(st)))
        return nullptr;
    const int depth = 1 + recipe_depth(a);
    if (depth > 8) return nullptr;
    auto recipe = std::make_shared<ElementwiseRecipe>();
    recipe->a = keep_operand(a);
    recipe->op = ElementwiseRecipe::Op::Cast;
    recipe->depth = depth;
    const pattern::Algebra identity{true, 1, 1};  // (x -> x: the conversion's class rule, run_exact's)
    auto out = pending_result(std::move(recipe), pattern::unary_result(a, identity, dt), dt, a.rows(), a.cols(),
                              pattern::has_diagonal(a), "lazy cast",
                              [dt](const ElementwiseRecipe& r) { return convert_body(*r.a, dt, Keep::Structure); });
    debug_trace::set_last("lazy.cast");
    return out;
}

std::unique_ptr<MatrixBase> convert_operand(const MatrixBase& a, DataType dt, Keep keep) {
    const core::Destination::Aside not_the_result;
    return convert(a, dt, keep);
}

std::unique_ptr<MatrixBase> convert(const MatrixBase& a, DataType dt, Keep keep) {
    if (keep == Keep::Structure)  // a grid keeps its grid, each leaf its class (BlockOps.hpp)
        if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return convert(x, dt, keep); })) return g;
    if (keep == Keep::Structure) {
        if (auto r = identity_as(a, dt)) return r;
        if (auto r = lazy_cast(a, dt)) return r;
    }
    // A real identity with a non-finite factor (I * inf, I * nan), written out: the factor on the
    // diagonal and 0 at every other place, a structural zero whatever the factor (its reads and
    // the export give that), then cast as plain values. Through the factor, a rectangular one
    // read 0 * inf = nan off the diagonal (materialize, X + 0; astype("int32") gave INT_MIN
    // everywhere), and a real one into a complex dtype inf + nan i on it.
    if (a.get_structure() == Structure::IDENTITY && !a.is_subview() && !is_complex_dtype(a.get_data_type())) {
        const std::complex<double> f = a.is_conjugated() ? std::conj(a.get_scalar()) : a.get_scalar();
        if (f.imag() == 0.0 && !std::isfinite(f.real()) && (a.rows() != a.cols() || is_complex_dtype(dt))) {
            EntryCost cost({});
            const core::Shape shape{a.rows(), a.cols(), rules::float_dtype(64, false)};
            const core::StoreId id = shape.dtype == dt ? cost.result(shape, core::How::Placed, {})
                                                             : cost.temp("the identity written out", shape, core::How::Placed);
            core::Plan plan = entry_plan(cost);
            auto plain = plan.make(id);
            const double d = a.rows() > 0 && a.cols() > 0 ? a.get_element_as_double(0, 0) : 0.0;
            io::write_each_row<double>(*plain, a.cols(), [&](uint64_t i, double* row) {
                std::fill_n(row, a.cols(), 0.0);
                if (i < a.cols()) row[i] = d;
            });
            debug_trace::set_last("convert.identity_nonfinite");
            return dt == DataType::FLOAT64 ? std::move(plain) : convert(*plain, dt, keep);
        }
    }
    auto out = convert_body(a, dt, keep);
    // An integer cast that reached the dtype's most negative value in an antisymmetric class: the
    // class cannot hold it (it has no negative), the values (NumPy's: the value on both sides)
    // are written out dense. (A cast keeps antisymmetry otherwise: it is modular, cast(-x) =
    // -cast(x) whenever cast(x) is not that value; an int16 matrix holding 128 cast to int8
    // stores -128.)
    if (dt != a.get_data_type() && detail::antisymmetric_stores_lowest(*out)) return write_out(*out);
    return out;
}

std::unique_ptr<MatrixBase> write_out(const MatrixBase& a) {
    debug_trace::set_last("write_out");
    return convert(a, a.get_data_type(), Keep::Dense);
}

void fold_view(MatrixBase& a) {
    const std::complex<double> s = a.get_scalar();
    const bool conj = a.is_conjugated();
    const auto view = [](MatrixBase& m, std::complex<double> factor, bool conjugated) { m.set_scalar(factor), m.set_conjugated(conjugated); };
    if (s == std::complex<double>(1.0, 0.0) && !(conj && is_complex_dtype(a.get_data_type()))) return a.set_conjugated(false);
    if (MatrixBase& own = a.written_matrix(); &own != &a) {  // (a view over a causal matrix's bits)
        view(own, s, conj);
        try {
            fold_view(own);
        } catch (...) {  // (refused: the bits' matrix as it was)
            view(own, 1.0, false);
            throw;
        }
        return view(a, 1.0, false);
    }
    const core::Unbroken whole;  // (half way, some stored values would be multiplied and the view keep its factor)
    const auto values = core::compute_into(a, [&] { return convert(a, a.get_data_type(), Keep::Structure); });
    if (!values) return;
    // (A window: its values into the storage it shares with its matrix, its own copy from then on.)
    view(a, 1.0, false);
    try {
        if (!scatter_dense(a, {Positions::run(0, a.rows()), Positions::run(0, a.cols())}, {values.get()}))
            throw std::logic_error("fold_view: a view of this class does not take its values");
    } catch (...) {
        view(a, s, conj);
        throw;
    }
}

namespace {
struct WriteOutRecipe : LazyRecipe {
    std::shared_ptr<const MatrixBase> a;
    // Built: keeps nothing (its operands are as large as the result; kept, they would stay alive).
    void realized(MemoryMapper&) const override {}
};
}  // namespace

std::unique_ptr<MatrixBase> deferred_write_out(const MatrixBase& a) {
    auto r = std::make_shared<WriteOutRecipe>();
    r->a = keep_operand(a);
    r->depth = 1 + recipe_depth(a);
    return pending_result(std::move(r), Structure::DENSE, a.get_data_type(), a.rows(), a.cols(), false, "write-out",
                          [](const WriteOutRecipe& x) { return write_out(*x.a); });
}


// Bools: a's values as dense bit words (written out unless plain dense: values::bit_words), then
// each stored row copied: a triangle's bits a word at a time (row_window, the one copy between bit
// rows), the bytes of a symmetric or a diagonal matrix unpacked.
static std::unique_ptr<MatrixBase> pack_bits(const MatrixBase& a, Structure s, bool has_diagonal) {
    const MatrixBase* in[] = {&a};
    EntryCost cost(in);
    const core::StoreId id = cost.result({a.rows(), a.cols(), promotion::kTruth, s, has_diagonal}, core::How::Placed, {});
    core::Plan plan = entry_plan(cost);
    std::unique_ptr<MatrixBase> copy;
    if (!(is_plain(a) && a.get_structure() == Structure::DENSE)) copy = write_out(a);
    const auto& d = cls::expect<DenseMatrix<bool>>(copy ? *copy : a);
    const uint64_t n = a.rows(), stride = d.stride_bytes() / 8, nw = words_of(n);
    auto out = plan.make(id);
    const uint64_t* w = d.data(PYCAUSET_READ);
    // Through the shared band writer, each stored row once: a triangle's rows of words, the others'
    // bytes (a symmetric matrix's, a diagonal's).
    if (s == Structure::TRIANGULAR) {
        io::write_each_row<uint64_t>(*out, nw, [&](uint64_t i, uint64_t* row) {
            const auto c = pattern::stored_columns(s, has_diagonal, i, n);
            if (c.j0 < c.j1) row_window(w + i * stride, nw, 0, c.j0, c.j1 - c.j0, row);
        });
    } else {
        io::write_each_row<bool>(*out, n, [&](uint64_t i, bool* row) {
            const auto c = pattern::stored_columns(s, has_diagonal, i, n);
            if (c.j0 < c.j1) unpack_bits(w + i * stride, c.j0, c.j1 - c.j0, row);
        });
    }
    return out;
}

// The stored region of a (view applied) copied into a new matrix of structure s in a's dtype.
// Exact for every dtype. Entries outside the stored region are not read (the caller vouches for
// them, e.g. pc.symmetric validates its input first). Plain storage of the same class (A.copy())
// is copied as it is; otherwise the values are read into the class (the map of the identity: a
// stored row of a dense operand is a copy of its storage), bools through their bit words. An
// antisymmetric matrix's diagonal must be zero and a Hermitian one keeps its real part (a
// skew-Hermitian one its imaginary part): the caller found the matrix to have the structure,
// within its tolerance (pc.hermitian: the diagonal of G @ G.conj().T has imaginary parts of
// rounding size), and the part the structure excludes is dropped, as the lower triangle is.
std::unique_ptr<MatrixBase> pack_as(const MatrixBase& a, Structure s, bool has_diagonal) {
    if (s == Structure::BLOCK) {  // a grid's copy: each block copied in its class (BlockOps.hpp)
        if (a.get_structure() != Structure::BLOCK) throw std::invalid_argument("pack_as: only a block matrix is packed as one");
        return convert(a, a.get_data_type(), Keep::Structure);
    }
    const DataType dt = a.get_data_type();
    const uint64_t n = a.rows(), cols = a.cols();
    has_diagonal = has_diagonal && s == Structure::TRIANGULAR;
    if (s != Structure::DENSE) detail::require_square(s, n, cols);
    if (s == Structure::IDENTITY || !is_offered(s, dt)) return new_matrix({n, cols, dt, s}, core::How::Placed).out;  // (raises for a pair not offered)
    // The same class, plain (A.copy() of a dense matrix, a triangle or a symmetric matrix): its
    // storage copied. (Element by element, copy() of a 1900 x 2950 window took 80-90 ms in every
    // dtype, NumPy 1-13.) Not a view over bits: another storage behind the same class.
    if (a.get_structure() == s && is_plain(a) && !cls::bit_view(a) && pattern::has_diagonal(a) == has_diagonal) {
        const core::Shape shape{n, cols, dt, s, has_diagonal};
        const uint64_t bytes = ObjectFactory::storage_bytes(shape), have = a.require_mapper()->get_data_size();
        if (s == Structure::DENSE ? have >= bytes : have == bytes) {
            const MatrixBase* in[] = {&a};
            EntryCost cost(in, core::copy_held(*a.require_mapper()), Work::wanted);
            const core::StoreId id = cost.result(shape, core::How::Once, in);  // (written whole below: nothing to clear)
            core::Plan plan = entry_plan(cost);
            auto out = plan.make(id);
            debug_trace::set_last("pack_as.same_class_copy");
            core::copy_into(*out->require_mapper(), *a.require_mapper(), plan.working());
            return out;
        }
    }
    // The dense class: a's values in its own dtype, one pass (write_out's conversion). The copy is
    // the operation, not an operand written out before it, so it is traced as pack_as (under the
    // write_out trace the atlas marked every dense cell "input written out first": catalog 487).
    if (s == Structure::DENSE) {
        debug_trace::set_last("pack_as.dense");
        return convert(a, dt, Keep::Dense);
    }
    if (s == Structure::ANTISYMMETRIC) {
        const bool any = core::Plan::answer([&] {
            const auto d = diagonal_values<std::complex<double>>(a);
            return std::any_of(d.begin(), d.end(), [](const std::complex<double>& z) { return z != 0.0; });
        }, [] { return false; });
        if (any)
            throw std::invalid_argument("Diagonal of an antisymmetric matrix must be zero");
    }
    debug_trace::set_last("pack_as");
    if (dt == DataType::BIT) return pack_bits(a, s, has_diagonal);
    auto out = detail::convert_into(a, s, has_diagonal, dt);
    if (detail::antisymmetric_stores_lowest(*out))
        throw std::overflow_error("antisymmetric matrix: the negative of this value does not fit the dtype");
    return out;
}

std::unique_ptr<MatrixBase> written_copy(const TriangularMatrixBase& written, const MatrixBase& view) {
    const auto a = written.view_clone();
    a->set_scalar(view.get_scalar());
    a->set_conjugated(view.is_conjugated());
    return convert_operand(*a, a->get_data_type(), Keep::Structure);
}

std::unique_ptr<MatrixBase> new_packed(const core::Shape& shape, const MatrixBase& bits) {  // (BitClosureMatrix.hpp)
    const MatrixBase* const in[] = {&bits};
    return new_matrix(shape, core::How::Placed, in).out;
}

std::unique_ptr<MatrixBase> diagonal_row(const MatrixBase& m) {
    const Structure st = m.get_structure();
    const DataType dt = m.get_data_type();
    if (!is_diagonal_family(st) || m.is_subview() || m.rows() != m.cols() ||
        (dt != DataType::BIT && !is_signed_int_dtype(dt)))
        return nullptr;
    return as_row_matrix(*diagonal_of(m, 0));
}

std::unique_ptr<MatrixBase> diagonal_from_vector(const VectorBase& v) {
    auto row = write_out(*as_row_matrix(v));
    const uint64_t n = row->cols();
    const DataType dt = row->get_data_type();
    EntryCost cost({});
    const core::StoreId id = cost.result({n, n, dt, Structure::DIAGONAL}, core::How::Placed, {});
    core::Plan plan = entry_plan(cost);
    auto out = plan.make(id);
    debug_trace::set_last("diagonal_from_vector");
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto& src = cls::expect<typename DenseMatrixOf<T>::type>(*row);
        io::write_elements<T>(*out, [&](uint64_t i) { return src.get(0, i); });
    });
    return out;
}


}  // namespace pycauset

