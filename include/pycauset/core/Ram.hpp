#pragma once
// A place in memory for a BLAS or LAPACK routine (documentation/dev/design/MEMORY_PLAN.md §3.9).
//
// A BLAS or LAPACK routine works on its arrays as memory: it reads and writes them many times over, in an order of its own.
// Handed a file's mapping it still runs, every page a fault, and the system rereads and rewrites the file behind it. So the
// typed routines (compute/cpu/Blas.hpp) take no bare pointer but a Ram<T>, and a Ram<T> comes only from
//
//   * a buffer of the call's own, out of its plan's grant (core::PoolScratch, core::Line);
//   * a matrix or a vector held in memory for the routine (InMemory.hpp): one the plan made, or an operand loaded;
//   * a piece the stored-rows source handed out (io::RowPiece::block): the tiles' and panels' way, which reads a file as the
//     plan decided;
//   * as_it_lies(): a storage used where it is, a file's mapping too. Each such place is named in the list below with the step
//     of the clean-up that gives it a way to work in pieces. The list only shrinks.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "pycauset/core/BufferPool.hpp"

namespace pycauset::io {
struct RowPiece;
}

namespace pycauset::core {

// The routines that run on a storage as it lies, in memory or not, because they finish there today and have no way to work
// in pieces yet (the maintainer's choice, 29 December 2026: slow calls keep running). The step that removes each entry:
enum class Lies : uint8_t {
    ProductOperands,   // step 6 (tiles): a dense product in one BLAS call a block, its operands in their storage
    ProductResult,     // step 6 (tiles): the same product's result
    DigitProduct,      // step 6 (tiles): an integer product's float64 digits, one digit product and their sums
    TriangularSolve,   // step 5 (slabs): ?trsm on a triangle's dense form, and the solution it overwrites
    CausalPropagator,  // step 5 (slabs): compute_k's dense a I + C, inverted in place
    ProductVectors,    // step 3, F5 part 2 (core::Line): the vectors (or few columns) beside a matrix read in panels, and the product
    DotBlocks,         // step 6 (tiles): blocks of 8,192 values, read once in order, of a dot product or a sum of squares
    KrylovProjection,  // step 7 (sweeps): a small projected eigenproblem in Eigen's own matrix
    kCount
};

// A place in memory that a BLAS / LAPACK routine may read, and write where T is not const. It owns nothing.
template <typename T>
class Ram {
    using Value = std::remove_const_t<T>;

public:
    Ram() = default;
    Ram(std::nullptr_t) {}
    Ram(const PoolScratch<Value>& buffer) : p_(buffer.data()) {}
    template <typename U, typename = std::enable_if_t<std::is_same_v<const U, T>>>
    Ram(const Ram<U>& o) : p_(o.get()) {}

    T* get() const { return p_; }
    T& operator[](std::ptrdiff_t i) const { return p_[i]; }
    Ram operator+(std::ptrdiff_t by) const { return Ram(p_ + by); }
    explicit operator bool() const { return p_ != nullptr; }
    friend bool operator==(const Ram& a, const Ram& b) { return a.p_ == b.p_; }
    // A complex value's real and imaginary parts, side by side.
    template <typename R>
    Ram<std::conditional_t<std::is_const_v<T>, const R, R>> parts() const {
        static_assert(sizeof(T) == 2 * sizeof(R));
        using P = std::conditional_t<std::is_const_v<T>, const R, R>;
        return Ram<P>(reinterpret_cast<P*>(p_));
    }

private:
    template <typename>
    friend class Ram;
    template <typename>
    friend class Held;
    friend struct io::RowPiece;
    template <typename U>
    friend Ram<U> as_it_lies(Lies, U*);
    explicit Ram(T* p) : p_(p) {}
    T* p_ = nullptr;
};

template <typename T>
Ram<T> as_it_lies(Lies, T* p) { return Ram<T>(p); }

}  // namespace pycauset::core
