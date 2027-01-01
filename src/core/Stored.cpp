#include "pycauset/core/Stored.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryMapper.hpp"

namespace pycauset::io {

namespace {

// Any matrix's stored rows: its class's access::layout_of (the readers' one definition), by its
// structure and dtype. A class without stored rows of its own (an identity, a block matrix) has
// none; a triangle is a TriangularMatrix (never a closure's bit view: the object opens storage).
access::Layout stored_rows_of(const MatrixBase& m) {
    return visit_dtype(m.get_data_type(), [&](auto tag) -> access::Layout {
        using T = typename decltype(tag)::type;
        switch (m.get_structure()) {
            case Structure::DENSE: return access::layout_of(static_cast<const DenseMatrix<T>&>(m));
            case Structure::DIAGONAL: return access::layout_of(static_cast<const DiagonalMatrix<T>&>(m));
            case Structure::TRIANGULAR: return access::layout_of(static_cast<const TriangularMatrix<T>&>(m));
            case Structure::SYMMETRIC:
            case Structure::ANTISYMMETRIC:
            case Structure::HERMITIAN:
            case Structure::SKEW_HERMITIAN: return access::layout_of(static_cast<const SymmetricMatrix<T>&>(m));
            default: break;
        }
        throw std::logic_error("io::Stored: a class without stored rows of its own");
    });
}

// A vector's n values as n stored rows of one value each (a diagonal's layout).
access::Layout stored_values_of(const VectorBase& v) {
    const uint64_t elem = visit_dtype(v.get_data_type(), [](auto tag) -> uint64_t {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_bool) throw std::logic_error("io::Stored: a bit vector (its words keep the mapping)");
        else return sizeof(T);
    });
    const MemoryMapper* mp = v.require_mapper();
    access::Layout L;
    L.elem = elem, L.rows = v.size(), L.cols = 1, L.stride = elem;
    L.base = static_cast<const char*>(mp->get_data(PYCAUSET_READ)), L.bytes = v.size() * elem;
    L.file = v.is_file_backed();
    return L;
}

}  // namespace

void zeros_are_content(const PersistentObject& made) {
    if (const MemoryMapper* mp = made.require_mapper(); mp && mp->get_data_size())
        core::io_ledger::put(mp->get_data(PYCAUSET_READ), mp->get_data_size());
}

std::optional<Stored> Stored::of_file(MatrixBase& m) {
    if (!m.is_file_backed() || m.is_subview()) return std::nullopt;
    return std::optional<Stored>(std::in_place, m, /*whole=*/false);
}

Stored::Stored(MatrixBase& m, bool whole, bool scattered, bool read_back)
    : m_(m), L_(stored_rows_of(m)), sink_(*m.require_mapper(), whole, scattered, read_back) {}
Stored::Stored(VectorBase& v, bool whole, bool scattered)
    : m_(v), L_(stored_values_of(v)), sink_(*v.require_mapper(), whole, scattered) {}

Stored::~Stored() {
    for (const auto& [p, bytes] : buffers_) core::pool_release(p, static_cast<size_t>(bytes));
}

Span Stored::write(Part q) {
    Span s{nullptr, q, 0, false};
    if (q.r1 <= q.r0 || q.b1 <= q.b0) return s;
    const uint64_t n = L_.stored_rows();
    if (q.r1 > n) throw std::logic_error("io::Stored: a piece past the storage's " + std::to_string(n) + " stored rows");
    if (q.b1 == kRowEnd) {  // whole rows: contiguous from row r0's first byte
        if (q.b0 != 0) throw std::logic_error("io::Stored: a piece to the rows' end starts at their first byte");
        s.bytes = L_.offset(q.r1) - L_.offset(q.r0);
        s.p = sink_.get(L_.offset(q.r0), s.bytes);
        return s;
    }
    // Every row of the piece holds bytes [b0, b1) (a packed storage's rows shorten: its last row
    // is the shortest).
    if (q.b1 > L_.offset(q.r1) - L_.offset(q.r1 - 1))
        throw std::logic_error("io::Stored: a piece past a stored row's bytes (row " + std::to_string(q.r1 - 1) + ")");
    s.bytes = (q.r1 - q.r0) * (q.b1 - q.b0);
    if (q.r1 - q.r0 == 1 || (q.b0 == 0 && !L_.packed() && q.b1 == L_.stride)) {
        s.p = sink_.get(L_.offset(q.r0) + q.b0, s.bytes);
    } else {  // a rectangle: its rows are put one by one on done()
        s.p = static_cast<char*>(core::pool_acquire(PYCAUSET_SCRATCH, static_cast<size_t>(s.bytes), false));
        s.scattered = true;
        std::lock_guard<std::mutex> lk(held_);
        buffers_.emplace(s.p, s.bytes);
    }
    return s;
}

void Stored::done(const Span& s) {
    const Part& q = s.part;
    if (!s.p) return;
    if (!s.scattered) return sink_.put(s.p, L_.offset(q.r0) + q.b0, s.bytes);
    const uint64_t w = q.b1 - q.b0;
    for (uint64_t r = q.r0; r < q.r1; ++r) {
        const uint64_t pos = L_.offset(r) + q.b0;
        char* o = sink_.get(pos, w);
        std::memcpy(o, s.p + (r - q.r0) * w, static_cast<size_t>(w));
        sink_.put(o, pos, w);
    }
    {
        std::lock_guard<std::mutex> lk(held_);
        buffers_.erase(s.p);
    }
    core::pool_release(s.p, static_cast<size_t>(s.bytes));
}

access::Bands Stored::held_rows(uint64_t row_bytes, uint64_t min_rows, uint64_t want_rows) {
    row_bytes = std::max<uint64_t>(row_bytes, 1), min_rows = std::max<uint64_t>(min_rows, 1);
    want_rows = std::max(want_rows, min_rows);
    // The least band is the caller's working set, held when the budget grants less (the sink's
    // floor is held the same way): asked as a minimum, it was refused under a tight limit, the
    // sink's own claims taking the room (int8 12 000^2 @ itself under set_memory_limit(768 MB)).
    access::Bands b{0, core::Plan::step("io.stored: held rows", 0, 0, want_rows * row_bytes)};
    b.rows = std::clamp<uint64_t>(b.claim.claimed() / row_bytes, min_rows, want_rows);
    sink_.widen(b.rows * row_bytes);  // (the rows held, the least band too: the bound counts them)
    return b;
}

// The bytes of a storage in RAM of at most one chunk (whole_chunk's least), written in place by one thread: a line sum's
// few values, a scalar as 1 x 1. Null for any other, which goes through the sink.
static char* one_chunk(PersistentObject& o) {
    MemoryMapper& m = *o.require_mapper();
    return m.is_heap() && m.get_data_size() <= (size_t{1} << 16) ? static_cast<char*>(m.get_data(PYCAUSET_RAW)) : nullptr;
}

void fill_whole(MatrixBase& m, const void* value, size_t width, void (*put)(char*, uint64_t, const void*)) {
    if (char* const p = one_chunk(m)) return put(p, stored_rows_of(m).bytes, value);
    write_whole(m, width, [&](char* p, uint64_t, uint64_t len) { put(p, len, value); });
}

void fill_values(VectorBase& v, const void* f, void (*put)(const void*, char*, uint64_t, uint64_t)) {
    v.ensure_unique_whole();
    if (char* const p = one_chunk(v)) return put(f, p, 0, v.size());
    write_rows<char>(v, 1, [&](uint64_t i0, uint64_t i1, char* p) { put(f, p, i0, i1); });
}

}  // namespace pycauset::io
