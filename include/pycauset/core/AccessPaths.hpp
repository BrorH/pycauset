#pragma once
// The path table: one place picks how a walk reaches an operand's stored bytes.
//
// A routine says which bytes (the storage and their layout) and the style of its walk; path_of reads
// the table (core/AccessPaths.inc) for the place the bytes are in now, and its answer, a Path, is what
// the stored-rows source and the tile reader (core/StoredRows.hpp) are opened with. Nothing else makes
// a Path of a storage and nothing else chooses a read route (core/ReadRoute.hpp), so a routine cannot
// pick one for itself. The style is how the bytes are walked, never which operation is asking.

#include <cstdint>

#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/math/Access.hpp"

namespace pycauset {
class MatrixBase;
}

namespace pycauset::io {

enum class Style : uint8_t {
    Once,       // the whole operand once, its parts shared out over the threads
    Stream,     // once, front to back, a piece at a time (a copy, a save, a cursor per part)
    Sweeps,     // the whole operand, again and again (a product in an iteration)
    Turned,     // once, by tiles of a storage that is turned or mirrored
    Reached,    // once, by a routine that owns its loop and says where it is (StoredRows::reached)
    Rewritten,  // once, each piece written back where it was read
    Mapped,     // again and again, used where the mapping has them
};

class Path {
public:
    Path() = default;  // bytes of no storage (memory of the routine's own)
    // Whether the walk is cut into pieces: its bytes are read with reads of our own, or come and go in
    // the mapping. Else one piece, used where it is. (Not asked of the styles that are always cut.)
    bool by_pieces() const { return pieces_; }
    // Whether a piece's bytes are read into memory of the walk's (past its resident part).
    bool reads() const { return route_.explicit_route(); }
    // Of a path that reads: the storage's first bytes, still used in the mapping.
    uint64_t resident() const { return route_.resident; }

private:
    friend Path path_of(const MemoryMapper* storage, const access::Layout& L, Style style, uint64_t r0, uint64_t r1);
    friend Path path_of(const MatrixBase* m, const access::Layout& L, Style style, uint64_t r0, uint64_t r1);
    friend class StoredRows;
    friend class HeldPiece;
    friend class HeldTiles;
    friend struct PathOfTest;  // (tests/test_stored_rows.cpp: a file of its own)
    explicit Path(const access::Layout& L) : asked_(true) {  // (used where it is)
        route_.data = L.base ? L.base - L.origin : nullptr, route_.size = L.bytes;
    }
    void of_file(const MemoryMapper* storage, const access::Layout& L, Style style, uint64_t r0, uint64_t r1);  // (the table read)
    void of_file(const MatrixBase* m, const access::Layout& L, Style style, uint64_t r0, uint64_t r1);
    core::ReadRoute route_;
    bool pieces_ = false;
    bool ahead_ = false;   // in the mapping: the next piece asked for, the used ones let go
    bool again_ = false;   // (the walk is made again)
    bool asked_ = false;   // path_of made it
};

// The path of stored rows [r0, r1) (none given: all) of L, whose bytes are `storage`'s (null: of no
// storage). On the calling thread, before the walk; the storage outlives it. Bytes that are not laid out from the
// storage's first one (a stepped window) are used in the mapping.
// Bytes in memory ask nothing.
inline Path path_of(const MemoryMapper* storage, const access::Layout& L, Style style, uint64_t r0 = 0, uint64_t r1 = UINT64_MAX) {
    Path p(L);
    if (L.file) p.of_file(storage, L, style, r0, r1);
    return p;
}
inline Path path_of(const MatrixBase* m, const access::Layout& L, Style style, uint64_t r0 = 0, uint64_t r1 = UINT64_MAX) {
    Path p(L);
    if (L.file) p.of_file(m, L, style, r0, r1);
    return p;
}

}  // namespace pycauset::io
