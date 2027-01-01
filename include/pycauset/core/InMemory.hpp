#pragma once
// A matrix, a row, a vector held in memory for a routine that works on all of it (Ram.hpp; MEMORY_PLAN.md §3.9).
//
// The promise: contiguous private memory, claimed, for as long as the holder lives, and never a file's mapping. A storage that
// is in memory already is used where it is. In place of one that is a file the holder has a buffer out of the call's grant: an
// operand is read into it once (math/Load.hpp), a result is written to its file once, by finish(). The cost of the routine
// counts that buffer in its `work`, so the plan refuses a call it does not fit before any work is done. (A matrix only the
// routine sees is a PoolScratch of that grant and no storage at all.)

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/Ram.hpp"
#include "pycauset/core/Stored.hpp"

namespace pycauset::core {

// The bytes of `m`, a storage of values of `dtype` (another: std::logic_error), when they are private memory; null: a file.
const void* bytes_in_ram(const PersistentObject& m, DataType dtype);
void* bytes_in_ram(PersistentObject& m, DataType dtype);

// What the holders below share: `T` const for an operand, which has nothing to finish.
template <typename T>
class Held {
public:
    using Value = std::remove_const_t<T>;
    Held() = default;
    // Over a storage in memory (storage(), below); over a buffer.
    explicit Held(Ram<T> own) : p_(own) {}
    explicit Held(PoolScratch<Value>&& buffer) : buffer_(std::move(buffer)), p_(buffer_.data()) {}

    T* get() const { return p_.get(); }
    T& operator[](std::ptrdiff_t i) const { return p_[i]; }
    Ram<T> operator+(std::ptrdiff_t by) const { return p_ + by; }
    template <typename U, typename = std::enable_if_t<std::is_same_v<U, T> || std::is_same_v<U, const T>>>
    operator Ram<U>() const { return p_; }
    Ram<T> block() const { return p_; }
    // A storage's own memory, from its first value: null when it is a file, which a caller then reads and writes in pieces.
    static Ram<T> storage(std::conditional_t<std::is_const_v<T>, const PersistentObject, PersistentObject>& m) {
        return Ram<T>(static_cast<T*>(bytes_in_ram(m, MatrixTraits<Value>::data_type)));
    }

protected:
    PoolScratch<Value> buffer_;  // (a file's stand-in; empty: the storage's own memory)
    Ram<T> p_;
};

// A whole dense matrix, row-major.
template <typename T>
class InMemory : public Held<T> {
public:
    using Held<T>::Held;
};

// The matrix `out` (dense, of T, made by the call's plan), all of it to be written: `spare`, a buffer of the routine's that is
// free by now and large enough, is used in a file's stead before a new one is taken.
template <typename T>
class ResultInMemory : public InMemory<T> {
public:
    explicit ResultInMemory(MatrixBase& out, PoolScratch<T>&& spare = {}) : out_(&out) {
        if (const Ram<T> own = Held<T>::storage(out)) {
            static_cast<InMemory<T>&>(*this) = InMemory<T>(own);
            return;
        }
        const uint64_t count = out.rows() * out.cols();
        static_cast<InMemory<T>&>(*this) = InMemory<T>(spare.size() >= count && count ? std::move(spare) : PoolScratch<T>(count));
    }
    // The values are written: into the matrix's file, where it is one.
    void finish() {
        if (this->buffer_.empty()) return;
        const uint64_t w = out_->cols();
        io::write_rows<T>(*out_, w, [&](uint64_t i0, uint64_t i1, T* dst) { std::memcpy(static_cast<void*>(dst), this->get() + i0 * w, (i1 - i0) * w * sizeof(T)); });
        this->buffer_ = {};
    }

private:
    MatrixBase* out_;
};

// The vector `out` (dense, of T, made by the call's plan), all of it to be written and handed on as the result, of any length:
// its buffer, where it is a file, is counted in the plan. The row order of a tall matrix follows its long side, which nothing bounds.
template <typename T>
class VectorInMemory : public Held<T> {
public:
    explicit VectorInMemory(VectorBase& out) : Held<T>(over(out)), out_(&out) {}
    void finish() {
        if (!out_ || this->buffer_.empty()) return;
        io::write_rows<T>(*out_, 1, [&](uint64_t i0, uint64_t i1, T* dst) { std::memcpy(static_cast<void*>(dst), this->get() + i0, (i1 - i0) * sizeof(T)); });
    }

protected:
    VectorInMemory() = default;
    explicit VectorInMemory(Held<T>&& held) : Held<T>(std::move(held)) {}

private:
    static Held<T> over(VectorBase& out) {
        if (const Ram<T> own = Held<T>::storage(out)) return Held<T>(own);
        return Held<T>(PoolScratch<T>(out.size()));
    }
    VectorBase* out_ = nullptr;
};

// One row, a diagonal, the interchanges of a factorization, the eigenvalues: values the routine needs at once. Limited by
// bytes and not by shape: a vector can be as large as the machine (catalog 875: "one row is small" was a vector of 24 GB). A
// routine that meets the limit has to work in pieces. Its length is the side of a square matrix or the shorter side of another,
// whose values the call holds or stores too; one that follows the long side is a VectorInMemory.
inline constexpr uint64_t kMostLineBytes = uint64_t{256} << 20;
[[noreturn]] void refuse_line(uint64_t bytes);

template <typename T>
class Line : public VectorInMemory<T> {
    using Base = VectorInMemory<T>;

public:
    using Value = typename Held<T>::Value;
    Line() = default;
    // An operand's values, where they are (storage(), above) or read into a buffer: math/Load.hpp, load_line.
    Line(Ram<T> own, uint64_t n) : Base(Held<T>(own)), n_(checked(n)) {}
    Line(PoolScratch<Value>&& read, uint64_t n) : Base(Held<T>(std::move(read))), n_(n) {}
    explicit Line(uint64_t n, bool zeroed = false) : Base(Held<T>(PoolScratch<T>(checked(n), zeroed))), n_(n) {}
    // Over a result (VectorInMemory).
    explicit Line(VectorBase& out) : Base(out), n_(checked(out.size())) {}
    uint64_t size() const { return n_; }
    T* begin() const { return this->get(); }
    T* end() const { return this->get() + n_; }

    static uint64_t checked(uint64_t n) {
        if (n > kMostLineBytes / sizeof(T)) [[unlikely]] refuse_line(n * sizeof(T));
        return n;
    }

private:
    uint64_t n_ = 0;
};

}  // namespace pycauset::core
