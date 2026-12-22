#pragma once
// The lines family (documentation/dev/design/LINES_FAMILY.md): each line of the operand in, one
// line out, an output element depending on the whole input line (a sort, an argsort). One loop
// for every such operation; the operation is the functor `f`, a template argument of the loop.
//
// A functor is a struct with
//     static constexpr bool kPositions;                      // the output: positions (int64) or values (C)
//     static uint64_t out_len(uint64_t n);                    // the output line's length
//     static uint64_t scratch_words(uint64_t n);              // 64-bit words of scratch a line needs
//     template <typename C, typename O>
//     void operator()(C* line, uint64_t n, O* out, uint64_t* scratch) const;  // line may be permuted
//
// Lines along axis 1 are the operand's rows; along axis 0 its columns, read as the rows of its
// transposed view (the value reader reads a transpose by tiles in stored order, math/Access.hpp)
// and written as the rows of a result that is returned transposed (a view: no second pass). Lines
// are read a block at a time through read_rows (every class, view, window, bits), in parallel
// blocks fixed by the shape, so the result does not depend on the thread count. The result is
// dense; half precision is computed in single and narrowed once a line, bool computed as 0 / 1
// bytes and packed.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "Values.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // floats_to_halves

namespace pycauset::lines {

// How an output line in O reaches the result's storage (picked once a call): as it is, narrowed
// to half precision, or packed into bits (O holds 0 / 1 bytes).
enum class Store { Direct, Half, Bits };

namespace detail {

template <typename C, typename O, Store S, typename F>
void run_lines(const MatrixBase& src, void* base, uint64_t words, const F& f) {
    const uint64_t lines = src.rows(), n = src.cols(), m = F::out_len(n);
    constexpr uint64_t kBlock = uint64_t{1} << 16;  // values a block of lines reads
    const uint64_t per = std::clamp<uint64_t>(kBlock / std::max<uint64_t>(n, 1), 1, 64);
    const uint64_t blocks = (lines + per - 1) / per;
    using R = rules::Rules<O>;
    ParallelBlocks(blocks, per * n * 16, [&](size_t b0, size_t b1) {
        core::PoolScratch<C> in(per * n);
        core::PoolScratch<uint64_t> scratch(F::scratch_words(n));
        std::optional<core::PoolScratch<O>> staged;
        if constexpr (S != Store::Direct) staged.emplace(m);
        for (size_t b = b0; b < b1; ++b) {
            const uint64_t l0 = b * per, l1 = std::min(lines, l0 + per);
            read_rows(src, l0, l1, in.get());
            for (uint64_t l = l0; l < l1; ++l) {
                O* out;
                if constexpr (S == Store::Direct) out = static_cast<O*>(base) + l * m;
                else out = staged->get();
                f(in.get() + (l - l0) * n, n, out, scratch.get());
                if constexpr (S == Store::Half) {
                    cpu_detail::floats_to_halves(reinterpret_cast<const float*>(out), static_cast<uint16_t*>(base) + l * m * R::parts,
                                                 m * R::parts);
                } else if constexpr (S == Store::Bits) {
                    uint64_t* w = static_cast<uint64_t*>(base) + l * words;
                    const bool* bytes = reinterpret_cast<const bool*>(out);
                    for (uint64_t c0 = 0; c0 < m; c0 += 64) w[c0 / 64] = pack_bytes(bytes + c0, std::min<uint64_t>(64, m - c0));
                }
            }
        }
    });
}

}  // namespace detail

// f over every line of a along `axis` (1: rows, 0: columns), the result of dtype `out_dt` computed
// in `compute` (out_dt itself, or single precision for a half result, uint8 for a bool one) and
// stored as out_dt; `trace` names the route in the kernel log.
template <typename F>
std::unique_ptr<MatrixBase> run(const MatrixBase& a, int axis, DataType compute, DataType out_dt, const F& f, const char* trace) {
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase* src = &a;
    if (axis == 0) {
        keep = a.transpose();
        src = keep.get();
    }
    const uint64_t lines = src->rows(), m = F::out_len(src->cols());
    std::unique_ptr<MatrixBase> out;
    {
        UninitializedStorage u;  // every line (bool: every word of a line) is written
        out = ObjectFactory::create_matrix(lines, m, out_dt, Structure::DENSE);
    }
    debug_trace::set_last(trace);
    if (lines && m) {
        void* base = nullptr;
        visit_dtype(out_dt, [&](auto tag) {
            using T = typename decltype(tag)::type;
            base = static_cast<DenseMatrix<T>&>(*out).data();
        });
        const uint64_t words = out_dt == DataType::BIT ? static_cast<DenseMatrix<bool>&>(*out).stride_bytes() / 8 : 0;
        const Store s = out_dt == DataType::BIT ? Store::Bits : rules::float_part_bits(out_dt) == 16 ? Store::Half : Store::Direct;
        visit_dtype(compute, [&](auto ct) {
            using C = typename decltype(ct)::type;
            if constexpr (values::is_compute_v<C>) {
                // The functor's output type: positions, or values in the compute type.
                using O = std::conditional_t<F::kPositions, int64_t, C>;
                if (s == Store::Direct) detail::run_lines<C, O, Store::Direct>(*src, base, words, f);
                else if (s == Store::Half) detail::run_lines<C, O, Store::Half>(*src, base, words, f);
                else detail::run_lines<C, O, Store::Bits>(*src, base, words, f);
                return;
            }
            throw std::logic_error(std::string(trace) + ": no kernel for " + dtype_name(compute));
        });
    }
    return axis == 0 ? out->transpose() : std::move(out);
}

}  // namespace pycauset::lines
