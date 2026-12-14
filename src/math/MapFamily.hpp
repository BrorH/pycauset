#pragma once
// The map family (review/features/OPERATOR_LAYER.md §3.4): out = f(a) element by element. One
// loop for every unary element-wise operation; the operation is the functor `f`, a template
// argument of that loop only. An operation declares its algebra (Pattern.hpp), its result dtype
// and the compute dtype it runs in; the family picks the result's class, reads the operand
// through the value reader (Values.hpp) and runs f over the stored part of the result only (a
// triangle's n(n+1)/2 values, a diagonal's n).
//
// A functor is a struct with
//     template <typename C> static constexpr bool accepts;   // the compute types it has a loop for
//     template <typename C> R operator()(C x) const;          // R is C, or C's real type
// The result is stored as R, or narrowed to half precision when the result dtype asks (float16 /
// complex32 results are computed in float32 / complex64, as NumPy computes float16).

#include <algorithm>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

#include "Pattern.hpp"
#include "Values.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"

namespace pycauset::map {

// Row i's stored values in a result the family created (its class is known: no cast is a guess).
template <typename Out>
Out* out_row(MatrixBase& m, uint64_t i) {
    switch (m.get_structure()) {
        case Structure::DENSE: return static_cast<DenseMatrix<Out>&>(m).data() + i * m.cols();
        case Structure::DIAGONAL: return static_cast<DiagonalMatrix<Out>&>(m).data() + i;
        case Structure::TRIANGULAR: {
            auto& t = static_cast<TriangularMatrix<Out>&>(m);
            return reinterpret_cast<Out*>(static_cast<char*>(t.require_mapper()->get_data()) + t.get_row_offset(i));
        }
        default: {
            auto& s = static_cast<SymmetricMatrix<Out>&>(m);
            return reinterpret_cast<Out*>(static_cast<char*>(s.require_mapper()->get_data()) + s.get_row_offset(i));
        }
    }
}

// f over the stored part of a result of class st and dtype out_dt (element type Out), reading a
// in C. Rows in tiles, in parallel; a few long rows (a vector) split into column spans when the
// reader reads spans from storage.
template <typename C, typename Out, typename F>
std::unique_ptr<MatrixBase> run(const MatrixBase& a, Structure st, DataType out_dt, const F& f) {
    const uint64_t rows = a.rows(), n = a.cols();
    MatrixOptions opts;
    if (st == Structure::TRIANGULAR) opts.has_diagonal = static_cast<const TriangularMatrixBase&>(a).has_diagonal();
    std::unique_ptr<MatrixBase> out;
    {
        UninitializedStorage u;  // every stored element is written below
        out = ObjectFactory::create_matrix(rows, n, out_dt, st, "", opts);
    }
    const values::Reader<C> reader(a);
    // Row i's columns [j0, j1) of the stored part; `read` the row's values when given (a tile read).
    auto row = [&](uint64_t i, uint64_t j0, uint64_t j1, C* buf, const C* read = nullptr) {
        const auto cols = pattern::stored_columns(st, opts.has_diagonal, i, n);
        j0 = std::max(j0, cols.j0), j1 = std::min(j1, cols.j1);
        if (j0 >= j1) return;
        const C* __restrict x = read ? read + j0 : reader.segment(i, j0, j1, buf);
        Out* __restrict o = out_row<Out>(*out, i) + (j0 - cols.j0);
        if constexpr (std::is_same_v<Out, float16_t> || std::is_same_v<Out, complex_half>) {
            // Half precision: computed in single precision a chunk at a time, then narrowed in bulk
            // (F16C; one at a time the conversion was a third of a float16 exp).
            using R = decltype(f(C{}));
            constexpr uint64_t kChunk = 512;
            R tmp[kChunk];
            for (uint64_t k0 = j0; k0 < j1; k0 += kChunk) {
                const uint64_t len = std::min(kChunk, j1 - k0);
                for (uint64_t k = 0; k < len; ++k) tmp[k] = f(x[k0 - j0 + k]);
                constexpr uint64_t per = sizeof(R) / sizeof(float);
                cpu_detail::floats_to_halves(reinterpret_cast<const float*>(tmp), reinterpret_cast<uint16_t*>(o + (k0 - j0)), per * len);
            }
        } else {
            for (uint64_t k = 0, len = j1 - j0; k < len; ++k) o[k] = static_cast<Out>(f(x[k]));
        }
    };
    if (rows < 32 && reader.segments_cheap() && rows * n >= (uint64_t{1} << 15)) {
        const uint64_t spans = std::clamp<uint64_t>(n >> 14, 1, 64), span = (n + spans - 1) / spans;
        ParallelFor(0, rows * spans, [&](size_t t) {
            const core::PoolScratch<C> buf(span);
            const uint64_t j0 = (t % spans) * span;
            row(t / spans, j0, std::min(n, j0 + span), buf.get());
        });
    } else {
        const uint64_t tile = std::clamp<uint64_t>(rows / 64, 1, 32);
        ParallelFor(0, (rows + tile - 1) / tile, [&](size_t t) {
            const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
            if (reader.reads_rows()) {
                const core::PoolScratch<C> block((i1 - i0) * n);
                reader.rows(i0, i1, block.get());
                for (uint64_t i = i0; i < i1; ++i) row(i, 0, n, nullptr, block.get() + (i - i0) * n);
                return;
            }
            const core::PoolScratch<C> buf(n);
            for (uint64_t i = i0; i < i1; ++i) row(i, 0, n, buf.get());
        });
    }
    return out;
}

// The storage types a result computed as R may be stored in: R itself, half precision for
// float32 / complex64 (computed in single precision, as NumPy computes float16), and any integer
// dtype for an integer R (the storage tier: uint8 results computed in int16; the callers' value
// bounds make every value fit).
template <typename R> struct stored_as { using types = std::tuple<R>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };
template <> struct stored_as<std::complex<float>> { using types = std::tuple<std::complex<float>, complex_half>; };
template <typename R>
    requires(std::is_integral_v<R>)
struct stored_as<R> {
    using types = std::tuple<int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t>;
};

template <typename C, typename F, typename... Outs>
std::unique_ptr<MatrixBase> run_stored(const MatrixBase& a, Structure st, DataType result, const F& f, std::tuple<Outs...>*) {
    std::unique_ptr<MatrixBase> out;
    ((result == MatrixTraits<Outs>::data_type ? (out = run<C, Outs>(a, st, result, f), true) : false) || ...);
    if (!out) throw std::logic_error(std::string("map: no result type ") + dtype_name(result));
    return out;
}

template <typename C, typename F>
std::unique_ptr<MatrixBase> run_in(const MatrixBase& a, Structure st, DataType result, const F& f) {
    if constexpr (!values::is_compute_v<C>) {
        throw std::logic_error(std::string("map: ") + dtype_name(result) + " has no compute type here");
    } else if constexpr (!F::template accepts<C>) {
        throw std::logic_error("map: the operation has no loop for this compute type");
    } else {
        using R = decltype(f(C{}));
        return run_stored<C>(a, st, result, f, static_cast<typename stored_as<R>::types*>(nullptr));
    }
}

// The family's one entry: f(a) computed in `compute`, stored as `result`, in the class the
// algebra keeps. A lower triangle (a transposed upper one) is mapped as its transpose.
template <typename F>
std::unique_ptr<MatrixBase> unary(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result,
                                  const F& f, const char* trace) {
    // f(A^T) = f(A)^T: a transposed dense or triangular operand is mapped as stored (rows of its
    // storage, not strided columns), the result a transposed view.
    if (a.is_transposed() && (a.get_structure() == Structure::DENSE || a.get_structure() == Structure::TRIANGULAR))
        return unary(*a.transpose(), alg, compute, result, f, trace)->transpose();
    const Structure st = pattern::unary_result(a, alg, result);
    auto out = visit_dtype(compute, [&](auto ct) { return run_in<typename decltype(ct)::type>(a, st, result, f); });
    debug_trace::set_last(trace);
    return out;
}

}  // namespace pycauset::map
