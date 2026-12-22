#include "pycauset/core/Stored.hpp"

#include <stdexcept>
#include <string>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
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

}  // namespace

Stored::Stored(MatrixBase& m, bool whole) : m_(m), L_(stored_rows_of(m)), sink_(*m.require_mapper(), whole) {}

Stored::~Stored() {
    for (const auto& [p, bytes] : buffers_) core::pool_release(p, static_cast<size_t>(bytes));
}

Span Stored::write(Piece q) {
    Span s{nullptr, q, 0, 0, false};
    if (q.r1 <= q.r0 || q.b1 <= q.b0) return s;
    const uint64_t n = L_.stored_rows();
    if (q.r1 > n) throw std::logic_error("io::Stored: a piece past the storage's " + std::to_string(n) + " stored rows");
    if (q.b1 == kRowEnd) {  // whole rows: contiguous from row r0's first byte
        if (q.b0 != 0) throw std::logic_error("io::Stored: a piece to the rows' end starts at their first byte");
        s.bytes = L_.offset(q.r1) - L_.offset(q.r0);
        s.ld = L_.packed() ? 0 : L_.stride;
        s.p = sink_.get(L_.offset(q.r0), s.bytes);
        return s;
    }
    // Every row of the piece holds bytes [b0, b1) (a packed storage's rows shorten: its last row
    // is the shortest).
    if (q.b1 > L_.offset(q.r1) - L_.offset(q.r1 - 1))
        throw std::logic_error("io::Stored: a piece past a stored row's bytes (row " + std::to_string(q.r1 - 1) + ")");
    const uint64_t w = q.b1 - q.b0;
    s.bytes = (q.r1 - q.r0) * w;
    if (q.r1 - q.r0 == 1 || (q.b0 == 0 && !L_.packed() && q.b1 == L_.stride)) {
        s.ld = q.r1 - q.r0 == 1 ? w : L_.stride;
        s.p = sink_.get(L_.offset(q.r0) + q.b0, s.bytes);
    } else if (!L_.packed() && in_place()) {  // a rectangle of the storage's own bytes
        s.ld = L_.stride;
        s.p = sink_.get(L_.offset(q.r0) + q.b0, (q.r1 - q.r0 - 1) * L_.stride + w);
    } else {  // a rectangle in a buffer: its rows are put one by one on done()
        s.ld = w;
        s.p = static_cast<char*>(core::pool_acquire(static_cast<size_t>(s.bytes), false));
        s.scattered = true;
        std::lock_guard<std::mutex> lk(held_);
        buffers_.emplace(s.p, s.bytes);
    }
    return s;
}

void Stored::done(const Span& s) {
    const Piece& q = s.piece;
    if (!s.p) return;
    // (In place, the writer reports the piece's bytes to the write-behind from its first one.)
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

}  // namespace pycauset::io
