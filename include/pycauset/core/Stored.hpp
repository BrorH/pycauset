#pragma once
// io::Stored: the one object a call touches stored data through (documentation/dev/design/EXPLICIT_IO.md;
// week-plan/shared-writer.md revision 3). One per storage per call. A producer of stored values asks
// it where a piece goes (write), says when the piece is complete (done) and ends with finish(), on
// the calling thread, after its loop. Its pieces are its own (any rectangle of stored rows, a
// function of shape and dtype only); it never asks for a route, a budget, `is_file_backed()` or the
// write-behind.
//
//     io::Stored r(result, /*whole=*/true);
//     for (piece : the algorithm's pieces) { io::Span s = r.write(piece); compute(s.p); r.done(s); }
//     r.finish();
//
// The typed view rows<T>() addresses a stored row's columns as T* (the families' row writer):
// a piece that ends a packed row's values takes the row's padding with it, and the class's
// structural diagonal is set as the piece holding it is done.
//
// The write route is today's sink (core/RangeWriter.hpp): in RAM the storage's own bytes (no
// copy), a file that fits its mapping, past the memory explicit writes of 8 MiB stripes, each once
// all its bytes are done. `whole`: the call made the storage and writes each stored byte once, all
// through this object (the explicit route is then allowed); else the mapping's bytes, reported to
// the write-behind. (Until the plan opens it, E4: the caller says `whole`.)

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset::io {

// Stored rows [r0, r1), bytes [b0, b1) of each (from the row's first stored byte). b1 = kRowEnd:
// to each row's end, its padding included (whole rows: b0 = 0, of any storage, packed too).
inline constexpr uint64_t kRowEnd = ~uint64_t{0};
struct Piece {
    uint64_t r0, r1, b0 = 0, b1 = kRowEnd;
};

// Where a piece's bytes go: row r's bytes [b0, b1) at p + (r - r0) * (b1 - b0); whole rows: the
// storage's bytes from row r0's first to row r1's (Layout::offset).
struct Span {
    char* p = nullptr;
    Piece piece{};
    uint64_t bytes = 0;      // p's bytes
    bool scattered = false;  // rows not contiguous in the storage: p is a buffer, copied on done()
};

namespace detail {
// The stored rows of `m` over its mapper's data: a dense storage's rows (bits: words), a packed
// triangle's or the symmetric family's rows (padded to 8 bytes), a diagonal's n stored rows of one
// value each (column 0 of stored row i is (i, i)). Values of `elem` bytes (0: bits).
inline access::Layout stored_layout(MatrixBase& m, uint64_t elem) {
    MemoryMapper* mp = m.require_mapper();
    const Structure st = m.get_structure();
    if (st != Structure::DENSE && st != Structure::DIAGONAL) {
        const auto& t = static_cast<const TriangularMatrixBase&>(m);
        return access::packed_layout(t, elem, mp->get_data(), t.layout() ? t.layout()->size_in_bytes : 0, false);
    }
    access::Layout L;
    L.elem = elem, L.base = static_cast<const char*>(mp->get_data());
    L.rows = m.rows(), L.cols = st == Structure::DIAGONAL ? 1 : m.cols();
    L.stride = elem ? L.cols * elem : static_cast<const DenseMatrix<bool>&>(m).stride_bytes();
    L.bytes = L.rows * L.stride;
    L.file = m.is_file_backed();
    return L;
}
// Bytes per stored value of `m`'s dtype; 0 where a bool storage is bits (dense, a triangle).
inline uint64_t stored_elem(const MatrixBase& m) {
    return visit_dtype(m.get_data_type(), [&](auto tag) -> uint64_t {
        using T = typename decltype(tag)::type;
        const Structure st = m.get_structure();
        if (rules::Rules<T>::is_bool && (st == Structure::DENSE || st == Structure::TRIANGULAR)) return 0;
        return sizeof(T);
    });
}
}  // namespace detail

template <typename T>
class Rows;

class Stored {
public:
    Stored(MatrixBase& m, bool whole)
        : m_(m), L_(detail::stored_layout(m, detail::stored_elem(m))), sink_(*m.require_mapper(), whole) {}
    Stored(const Stored&) = delete;
    Stored& operator=(const Stored&) = delete;
    const access::Layout& layout() const { return L_; }

    // Where to put a piece (any thread; pieces never overlap). Its bytes are not cleared.
    Span write(Piece q) {
        Span s{nullptr, q, 0, false};
        if (q.r1 <= q.r0 || q.b1 == q.b0) return s;
        if (q.b1 == kRowEnd) {  // whole rows: contiguous from row r0's first byte
            if (q.b0 != 0) throw std::logic_error("io::Stored: a piece to the rows' end starts at their first byte");
            s.bytes = L_.offset(q.r1) - L_.offset(q.r0);
            s.p = sink_.get(L_.offset(q.r0), s.bytes);
        } else if (q.r1 - q.r0 == 1 || (q.b0 == 0 && !L_.packed() && q.b1 == L_.stride)) {
            s.bytes = (q.r1 - q.r0) * (q.b1 - q.b0);
            s.p = sink_.get(L_.offset(q.r0) + q.b0, s.bytes);
        } else {  // a rectangle: its rows are put one by one on done()
            s.bytes = (q.r1 - q.r0) * (q.b1 - q.b0);
            s.p = static_cast<char*>(core::pool_acquire(static_cast<size_t>(s.bytes), false));
            s.scattered = true;
        }
        return s;
    }
    // The piece write() returned is complete.
    void done(const Span& s) {
        const Piece& q = s.piece;
        if (!s.p) return;
        if (q.b1 == kRowEnd) return sink_.put(s.p, L_.offset(q.r0), s.bytes);
        const uint64_t w = q.b1 - q.b0;
        if (!s.scattered) return sink_.put(s.p, L_.offset(q.r0) + q.b0, s.bytes);
        for (uint64_t r = q.r0; r < q.r1; ++r) {
            const uint64_t pos = L_.offset(r) + q.b0;
            char* o = sink_.get(pos, w);
            std::memcpy(o, s.p + (r - q.r0) * w, static_cast<size_t>(w));
            sink_.put(o, pos, w);
        }
        core::pool_release(s.p, static_cast<size_t>(s.bytes));
    }
    // Writes what is left and waits for every write; on the calling thread, after the loop.
    void finish() { sink_.finish(); }

    // The typed view: stored row i's columns as T* (see the header).
    template <typename T>
    Rows<T> rows();

private:
    template <typename T>
    friend class Rows;
    MatrixBase& m_;
    access::Layout L_;
    core::RangeWriter sink_;
};

// Stored row i's columns as T* (the result's value type: a bool storage of bytes, never bits).
template <typename T>
class Rows {
public:
    explicit Rows(Stored& s) : s_(s), L_(detail::stored_layout(s.m_, sizeof(T))), st_(s.m_.get_structure()) {}
    // Row i's stored columns [j0, j1) (inside its stored part, c0 its first stored column):
    // p[j] is (i, j). A piece that ends a packed row's values takes the row's padding with it.
    T* get(uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) {
        const uint64_t a = at(i, j0, c0);
        return reinterpret_cast<T*>(s_.sink_.get(a, end(i, j1, c0) - a)) - j0;
    }
    void put(T* p, uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) {
        if (j0 <= i && i < j1) structural_diagonal(p[i]);
        const uint64_t a = at(i, j0, c0), e = at(i, j1, c0), pe = end(i, j1, c0);
        if (pe > e) std::memset(reinterpret_cast<char*>(p + j1), 0, static_cast<size_t>(pe - e));  // the padding's zeros
        s_.sink_.put(reinterpret_cast<char*>(p + j0), a, pe - a);
    }
    // `len` values from stored row i's first one, the storage being contiguous from there (whole
    // rows of a dense or packed result, a diagonal's values).
    T* span(uint64_t i, uint64_t len) { return reinterpret_cast<T*>(s_.sink_.get(L_.offset(i), len * sizeof(T))); }
    void put_span(T* p, uint64_t i, uint64_t len) { s_.sink_.put(reinterpret_cast<char*>(p), L_.offset(i), len * sizeof(T)); }
    // `len` values from value q of a contiguous storage (dense rows, a vector).
    T* flat(uint64_t q, uint64_t len) { return reinterpret_cast<T*>(s_.sink_.get(q * sizeof(T), len * sizeof(T))); }
    void put_flat(T* p, uint64_t q, uint64_t len) { s_.sink_.put(reinterpret_cast<char*>(p), q * sizeof(T), len * sizeof(T)); }

private:
    // The result class's structural part of its diagonal, set as the piece holding it is put: an
    // antisymmetric diagonal is 0, a Hermitian one real, a skew-Hermitian one imaginary, whatever
    // the operation gives there (x / 2 of -inf + 0i is -inf + nan i in complex arithmetic; x * inf
    // of a stored 0 is nan). Set in a pass of its own after the loop, it touched a page of every
    // row of a result the write-behind had paged out: `A + A.H` of a 2 GB complex64 file read
    // 5.9 GB, not 2.0 (catalog 578).
    void structural_diagonal(T& d) const {
        if (st_ == Structure::ANTISYMMETRIC) d = T(0);
        else if (st_ == Structure::HERMITIAN || st_ == Structure::SKEW_HERMITIAN)
            d = rules::Rules<T>::hermitian_diagonal(d, st_ == Structure::SKEW_HERMITIAN);
    }
    // Byte offset of (i, j) in stored row i, whose first stored column is c0.
    uint64_t at(uint64_t i, uint64_t j, uint64_t c0) const { return L_.offset(i) + (j - c0) * sizeof(T); }
    // The byte after a piece of row i ending at column j1, the row's padding included where the
    // piece ends a packed row's values (rows are padded to 8 bytes: TriangularMatrix.cpp's layout).
    // Left out, the padding kept every stripe open: `T + T` of a 4.2 GB float32 triangle held the
    // whole result in memory until finish() (an OOM kill past the memory; catalog 595).
    uint64_t end(uint64_t i, uint64_t j1, uint64_t c0) const {
        const uint64_t e = at(i, j1, c0);
        if (!L_.packed() || e != at(i, L_.cols, L_.first(i))) return e;
        return L_.offset(i + 1);  // (the next row's start, or the storage's end)
    }
    Stored& s_;
    access::Layout L_;
    Structure st_;
};

template <typename T>
Rows<T> Stored::rows() {
    return Rows<T>(*this);
}

}  // namespace pycauset::io
