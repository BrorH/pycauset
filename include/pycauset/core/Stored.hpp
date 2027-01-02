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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <algorithm>
#include <atomic>
#include <bit>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset::io {

// Stored rows [r0, r1), bytes [b0, b1) of each (from the row's first stored byte). b1 = kRowEnd:
// to each row's end, its padding included (whole rows: b0 = 0, of any storage, packed too).
inline constexpr uint64_t kRowEnd = ~uint64_t{0};
struct Part {
    uint64_t r0, r1, b0 = 0, b1 = kRowEnd;
};

// Where a piece's bytes go: row r's bytes [b0, b1) at p + (r - r0) * (b1 - b0); whole rows: the
// storage's bytes from row r0's first to row r1's (Layout::offset).
struct Span {
    char* p = nullptr;
    Part part{};
    uint64_t bytes = 0;      // p's bytes
    bool scattered = false;  // rows not contiguous in the storage: p is a buffer, copied on done()
};

template <typename T>
class Rows;
class Bits;

class Stored {
public:
    // whole: the call made m and writes each stored byte once, through this; scattered: its pieces
    // in no order of the storage (core::choose_write_route); read_back: it reads bytes it has done
    // back (Bits::row: RangeWriter::read).
    Stored(MatrixBase& m, bool whole, bool scattered = false, bool read_back = false);
    Stored(VectorBase& v, bool whole, bool scattered = false);  // a vector of values (not bits): n stored rows of one value
    // The writer of a result a BLAS routine writes where it lies, when that is a file, to hand it each part as it is written
    // (none for a view, whose rows are not the storage's).
    static std::optional<Stored> of_file(MatrixBase& m);
    ~Stored();  // a rectangle's buffer never passed to done() (the caller threw) goes back to the pool
    Stored(const Stored&) = delete;
    Stored& operator=(const Stored&) = delete;
    const access::Layout& layout() const { return L_; }

    // Where to put a piece (any thread; pieces never overlap; its bytes are not cleared). A piece
    // outside the storage (rows past its stored rows, bytes past a row's) is a logic_error.
    Span write(Part q);
    // The piece write() returned is complete.
    void done(const Span& s);
    // Writes what is left and waits for every write; on the calling thread, after the loop.
    void finish() { sink_.finish(); }
    // Whether write() is the storage's own bytes (its memory or mapping: not the explicit route's
    // stripes), so a caller may write any part of it before done() (that only accounts the bytes).
    bool direct() const { return !sink_.explicit_route(); }
    // Of a storage whose bytes write() is (direct()): `places` values were written in each of r's runs (any thread).
    // What the write-behind and the I/O check are told of a write of places apart.
    void wrote(const WriteRun& r, uint64_t places) { sink_.wrote(r, places); }
    // The band of the result's rows the caller holds was claimed (access::bands): the writer's
    // bound counts that memory as its own, so a band past the bound's floor is not spilled.
    void hold(const access::Bands& b) {
        if (const uint64_t bytes = b.claim.claimed()) sink_.widen(bytes);
    }
    // A band of rows of `row_bytes` the caller holds open (rows it adds into before it puts them):
    // from `min_rows` (held even when the budget grants less) up to `want_rows` of them, as the
    // budget grants ("io.stored: held rows"); the sink's bound counts the rows. The caller keeps the
    // Bands for its band loop.
    access::Bands held_rows(uint64_t row_bytes, uint64_t min_rows, uint64_t want_rows);

    // The typed view: stored row i's columns as T* (see the header).
    template <typename T>
    Rows<T> rows();
    // The words view of a bool storage of bits (dense, an upper triangle).
    Bits bits();

private:
    template <typename T>
    friend class Rows;
    friend class Bits;
    PersistentObject& m_;
    access::Layout L_;  // access::layout_of: the readers' description of the same storage
    core::RangeWriter sink_;
    std::mutex held_;  // the rectangles' buffers between write() and done()
    std::unordered_map<char*, uint64_t> buffers_;
};

// Where a piece of a stored row lies: its first byte, the byte after its values, and the byte after what is put with
// them (the row's padding, where the piece ends the row's values).
struct Place {
    uint64_t first, values, end;
};

// Stored row i's columns as T* (the result's value type: a bool storage of bytes, never bits).
template <typename T>
class Rows {
public:
    explicit Rows(Stored& s) : s_(s), L_(s.L_), st_(s.m_.get_structure()) {}
    // Row i's stored columns [j0, j1) (inside its stored part, c0 its first stored column):
    // p[j] is (i, j). A piece that ends a packed row's values takes the row's padding with it.
    T* get(uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) { return get(place(i, j0, j1, c0), j0); }
    void put(T* p, uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) { put(p, place(i, j0, j1, c0), i, j0, j1); }
    // The same with the piece's place found once (a loop of short rows): what place() gave, to get and to put.
    T* get(const Place& at, uint64_t j0) { return reinterpret_cast<T*>(s_.sink_.get(at.first, at.end - at.first)) - j0; }
    void put(T* p, const Place& at, uint64_t i, uint64_t j0, uint64_t j1) {
        if (st_ != Structure::DENSE && j0 <= i && i < j1) structural_diagonal(p[i]);
        if (at.end > at.values) std::memset(reinterpret_cast<char*>(p + j1), 0, static_cast<size_t>(at.end - at.values));  // the padding's zeros
        s_.sink_.put(reinterpret_cast<char*>(p + j0), at.first, at.end - at.first);
    }
    // The byte after a piece of row i ending at column j1 is the row's padding's where the piece ends a packed
    // row's values (rows are padded to 8 bytes: TriangularMatrix.cpp's layout).
    // Left out, the padding kept every stripe open: `T + T` of a 4.2 GB float32 triangle held the
    // whole result in memory until finish() (an OOM kill past the memory; catalog 595).
    PYCAUSET_SCALAR_INLINE Place place(uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) const {
        const uint64_t a = L_.offset(i) + (j0 - c0) * sizeof(T), e = a + (j1 - j0) * sizeof(T);
        return {a, e, L_.packed() && j1 == L_.cols ? L_.offset(i + 1) : e};  // (the next row's start, or the storage's end)
    }
    // `len` values from stored row i's first one, the storage being contiguous from there (whole
    // rows of a dense or packed result, a diagonal's values).
    T* span(uint64_t i, uint64_t len) { return reinterpret_cast<T*>(s_.sink_.get(L_.offset(i), len * sizeof(T))); }
    void put_span(T* p, uint64_t i, uint64_t len) { s_.sink_.put(reinterpret_cast<char*>(p), L_.offset(i), len * sizeof(T)); }
    // `len` values from value q of a contiguous storage (dense rows, a vector).
    T* flat(uint64_t q, uint64_t len) { return reinterpret_cast<T*>(s_.sink_.get(q * sizeof(T), len * sizeof(T))); }
    bool direct() const { return s_.direct(); }  // (Stored::direct)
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
    Stored& s_;
    const access::Layout& L_;  // (bytes of T: a bool storage of bytes, never bits)
    Structure st_;
};

template <typename T>
Rows<T> Stored::rows() {
    return Rows<T>(*this);
}

// The one band writer of a result the call made and fills in order of its rows (whole = true):
// fill(i0, i1, dst) writes stored rows [i0, i1), contiguous from row i0's first byte (a dense
// result: row i at dst + (i - i0) * cols; a vector: values [i0, i1); any other storage in its own
// layout, T its unit: a bool matrix's rows of words, row i at dst + (i - i0) * stride / 8; a packed
// row at dst + (offset(i) - offset(i0)) / sizeof(T)), on any thread, as one
// thread's work (a pool call inside runs inline). Bands of at most 4 MiB, at least 4 per thread,
// each a multiple of `unit` rows but the last, in parallel (ParallelBlocks: `row_work` a row). In
// RAM a band is the result's own bytes, no copy; a file past the memory gets each stripe once, as
// an explicit write, never through dirty mapped pages. (Bit results are words, not values of T:
// they go through io::Bits below.)
namespace detail {
template <typename T, typename Out, typename F>
void write_bands(Out& out, uint64_t row_work, uint64_t unit, F&& fill) {
    Stored r(out, /*whole=*/true);
    const uint64_t rows = r.layout().stored_rows();
    if (rows == 0 || r.layout().cols == 0) return;
    const uint64_t row_bytes = std::max<uint64_t>(r.layout().bytes / rows, 1);  // (a packed storage's mean row)
    const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
    const uint64_t u = std::max<uint64_t>(unit, 1);
    const uint64_t want = std::min<uint64_t>((uint64_t{4} << 20) / row_bytes, (rows + 4 * threads - 1) / (4 * threads));
    const uint64_t band = std::min<uint64_t>(rows, std::max<uint64_t>(u, want / u * u));
    const uint64_t bands = (rows + band - 1) / band;
    ParallelBlocks(bands, band * std::max<uint64_t>(row_work, 1), [&](size_t b0, size_t b1) {
        for (size_t b = b0; b < b1; ++b) {
            const uint64_t i0 = b * band, i1 = std::min(rows, i0 + band);
            const Span s = r.write({i0, i1});
            fill(r.layout(), i0, i1, reinterpret_cast<T*>(s.p));
            r.done(s);
        }
    });
    r.finish();
}
}  // namespace detail
template <typename T, typename Out, typename F>
void write_rows(Out& out, uint64_t row_work, uint64_t unit, F&& fill) {
    detail::write_bands<T>(out, row_work, unit, [&](const access::Layout&, uint64_t i0, uint64_t i1, T* dst) { fill(i0, i1, dst); });
}
template <typename T, typename Out, typename F>
void write_rows(Out& out, uint64_t row_work, F&& fill) {
    write_rows<T>(out, row_work, 1, std::forward<F>(fill));
}
// `count` values from value q of a contiguous storage that `s` writes (a vector, dense rows), out of the caller's buffer.
template <typename T>
void put_values(Stored& s, const T* from, uint64_t q, uint64_t count) {
    Rows<T> to = s.rows<T>();
    constexpr uint64_t kPart = (uint64_t{1} << 20) / sizeof(T);
    for (uint64_t a = 0; a < count; a += kPart) {
        const uint64_t len = std::min(kPart, count - a);
        T* const p = to.flat(q + a, len);
        std::copy_n(from + a, len, p);
        to.put_flat(p, q + a, len);
    }
}
// The same, a stored row at a time, in any storage's layout (dense, packed, a diagonal's):
// row(i, p) writes stored row i's values at p (as T: its values, or a bool storage's words), its
// first stored column first; the row's padding after them is zeroed here.
namespace detail {
// The bytes of stored row i's values (bits: whole words), the row's padding after them.
inline uint64_t row_value_bytes(const access::Layout& L, uint64_t i) {
    const uint64_t n = L.cols - L.first(i);
    return L.elem ? n * L.elem : words_of(n) * 8;
}
}  // namespace detail

template <typename T, typename Out, typename F>
void write_each_row(Out& out, uint64_t row_work, F&& row) {
    detail::write_bands<T>(out, row_work, 1, [&](const access::Layout& L, uint64_t i0, uint64_t i1, T* dst) {
        const uint64_t base = L.offset(i0);
        for (uint64_t i = i0; i < i1; ++i) {
            char* p = reinterpret_cast<char*>(dst) + (L.offset(i) - base);
            row(i, reinterpret_cast<T*>(p));
            const uint64_t values = detail::row_value_bytes(L, i);
            const uint64_t end = L.offset(i + 1) - L.offset(i);
            if (end > values) std::memset(p + values, 0, static_cast<size_t>(end - values));
        }
    });
}

// A producer with no operand writing a storage whole (W9: `full`, `ones`, `fill`): the stored
// bytes [0, L.bytes) in chunks, taken in order by the pool's workers (so the sink's open stripes
// stay few: a static split spread them over the file), each put once. body(p, pos, len) writes the
// storage's bytes [pos, pos + len) into p; every chunk starts at a multiple of `align` bytes (an
// element, a word). The chunks are a function of the storage's size only, so the values never
// depend on the route: about 64 of them, a power of two from 64 KiB to 8 MiB (with 1 MiB chunks the
// first touch of a new 512 MB matrix was 1.4x slower, `full` 31 -> 44 ms; 8 MiB, the stripe, within
// noise). The call writes every stored byte: the explicit route for a fresh file past the memory,
// else the mapping's bytes (reported to the write-behind) or RAM's own.
inline uint64_t whole_chunk(uint64_t total, uint64_t align) {
    const uint64_t chunk = std::clamp<uint64_t>(std::bit_floor(std::max<uint64_t>(total / 64, 1)), uint64_t{1} << 16, uint64_t{8} << 20);
    return (chunk + align - 1) / align * align;
}
template <typename F>
void write_whole(MatrixBase& m, uint64_t align, const F& body) {
    Stored s(m, true);
    const uint64_t total = s.layout().bytes;
    if (total == 0) return s.finish();
    const uint64_t chunk = whole_chunk(total, align), count = (total + chunk - 1) / chunk;
    auto raw = s.rows<char>();
    std::atomic<uint64_t> next{0};
    ParallelFor(0, static_cast<size_t>(count), [&](size_t) {
        const uint64_t pos = next.fetch_add(1, std::memory_order_relaxed) * chunk, len = std::min(chunk, total - pos);
        char* p = raw.flat(pos, len);
        body(p, pos, len);
        raw.put_flat(p, pos, len);
    });
    s.finish();
}

// The same by element: f(k) is the k-th stored element (a diagonal's entries).
template <typename T, typename F>
void write_elements(MatrixBase& m, const F& f) {
    write_whole(m, sizeof(T), [&](char* p, uint64_t pos, uint64_t len) {
        T* const d = reinterpret_cast<T*>(p);
        for (uint64_t k = 0, k0 = pos / sizeof(T); k < len / sizeof(T); ++k) d[k] = static_cast<T>(f(k0 + k));
    });
}

// A storage made with no values of its own (pc.zeros, pc.empty, a class's constructor): a new
// storage's bytes are zero (calloc'd RAM, a freshly sized file: the device holds no block of it),
// and those zeros are its whole content. Nothing is written; the ledger counts the content as put
// through the writer (core/IoLedger.hpp), so the call is not taken for one past it. Only for a
// storage the call made and returns as it is: a result whose producer writes its values goes
// through Stored.
void zeros_are_content(const PersistentObject& made);

// fill_whole(m, value, width, put): every stored element of a dense storage written whole becomes
// the `width` bytes at value, put(p, len, value) storing it over len bytes (declared in
// matrix/DenseMatrix.hpp, whose fill() calls it with its typed store).

// A bool storage of bits (dense, an upper triangle) by words: word w of stored row i holds its
// columns [first(i) + 64 w, first(i) + 64 w + 64), bit b column first(i) + 64 w + b. Pieces are
// whole words, so workers writing one row's columns in spans of 64 never share a byte: the same
// sink as every other result (its explicit route past the memory; the bits through the mapping
// wrote a fresh Windows file out of order, its gaps zero filled first).
class Bits {
public:
    explicit Bits(Stored& s) : s_(s), L_(s.L_) {}
    // Words [w0, w1) of stored row i (inside its values' words): p[w] is word w. The piece's last
    // word is cleared (a row's partial last word is written bit by bit); its other bytes are not.
    uint64_t* get(uint64_t i, uint64_t w0, uint64_t w1) { return get(place(i, w0, w1), w0); }
    // The piece get() returned is written; a piece that ends the row's values takes the row's
    // padding words with it, zeroed here.
    void put(uint64_t* p, uint64_t i, uint64_t w0, uint64_t w1) { put(p, place(i, w0, w1), w0); }
    // The same with the piece's place found once, as Rows'.
    uint64_t* get(const Place& at, uint64_t w0) {
        char* p = s_.sink_.get(at.first, at.end - at.first);
        if (at.values > at.first) std::memset(p + (at.values - at.first) - 8, 0, 8);
        return reinterpret_cast<uint64_t*>(p) - w0;
    }
    void put(uint64_t* p, const Place& at, uint64_t w0) {
        char* first = reinterpret_cast<char*>(p + w0);
        if (at.end > at.values) std::memset(first + (at.values - at.first), 0, static_cast<size_t>(at.end - at.values));
        s_.sink_.put(first, at.first, at.end - at.first);
    }
    PYCAUSET_SCALAR_INLINE Place place(uint64_t i, uint64_t w0, uint64_t w1) const {
        const uint64_t row = L_.offset(i), e = row + w1 * 8;
        return {row + w0 * 8, e, w1 == words(i) ? L_.offset(i + 1) : e};
    }
    // `len` words of the storage from its word q (a span of whole rows in the storage's own layout).
    uint64_t* flat(uint64_t q, uint64_t len) { return reinterpret_cast<uint64_t*>(s_.sink_.get(q * 8, len * 8)); }
    void put_flat(uint64_t* p, uint64_t q, uint64_t len) { s_.sink_.put(reinterpret_cast<char*>(p), q * 8, len * 8); }
    // The words of stored row i's values.
    uint64_t words(uint64_t i) const { return detail::row_value_bytes(L_, i) / 8; }
    // Stored row i's value words, put before (a read_back storage; any thread): the storage's own
    // words in memory, else copied into `scratch` (words(i) of them) from the sink.
    const uint64_t* row(uint64_t i, uint64_t* scratch) {
        if (!s_.sink_.explicit_route()) return reinterpret_cast<const uint64_t*>(L_.base + (L_.offset(i) - L_.origin));
        s_.sink_.read(L_.offset(i), words(i) * 8, reinterpret_cast<char*>(scratch));
        return scratch;
    }

private:
    Stored& s_;
    const access::Layout& L_;
};

inline Bits Stored::bits() {
    return Bits(*this);
}

}  // namespace pycauset::io
