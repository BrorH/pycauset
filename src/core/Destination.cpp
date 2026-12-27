// The storage a call writes its result into (include/pycauset/core/Destination.hpp).
#include "pycauset/core/Destination.hpp"

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/matrix/BlockMatrix.hpp"

#include <algorithm>
#include <stdexcept>

namespace pycauset::core {

namespace {
thread_local MatrixBase* g_dest = nullptr;
thread_local bool g_taken = false;
thread_local int g_open = 0;  // Destinations alive on this thread
thread_local bool g_fresh = false;  // g_dest is a fresh destination (Destination.hpp)

// Whether a family can write m's values over its own storage: a matrix (a factor or conjugation
// view too: its storage gets the plain values) that holds its storage alone, in its storage's
// orientation and whole, not a loaded snapshot, and a class the families create.
bool writable_in_place(const MatrixBase& m) {
    const Structure s = m.get_structure();
    return m.holds_storage_alone() && !m.shared_mapper()->is_private() && !m.is_subview() && !m.is_transposed() &&
           cls::bit_view(m) == nullptr &&
           s != Structure::IDENTITY && s != Structure::BLOCK && m.write_policy() != PersistentObject::WritePolicy::ReadOnly;
}
// The destination is of the result's class, dtype and shape (take and take_new_storage).
bool same_tag(const MatrixBase& d, uint64_t rows, uint64_t cols, DataType dtype, Structure structure) {
    return d.rows() == rows && d.cols() == cols && d.get_data_type() == dtype && d.get_structure() == structure;
}
}  // namespace

Destination::Destination(MatrixBase& m, Fresh fresh) : prev_(g_dest), prev_taken_(g_taken), prev_fresh_(g_fresh) {
    if (writable_in_place(m)) view_ = m.view_clone();
    g_dest = view_.get();
    g_taken = false;
    g_fresh = g_dest && fresh == Fresh::Yes;
    ++g_open;
}

Destination::~Destination() {
    g_dest = prev_;
    g_taken = prev_taken_;
    g_fresh = prev_fresh_;
    --g_open;
}

std::shared_ptr<MemoryMapper> Destination::take_new_storage(Structure structure, DataType dtype, uint64_t rows,
                                                            uint64_t cols, uint64_t bytes) {
    MatrixBase* d = g_dest;
    if (!d || !g_fresh || g_taken || !same_tag(*d, rows, cols, dtype, structure)) return nullptr;
    auto storage = d->shared_mapper();
    // (A triangle's stored diagonal, a symmetric family's kind: the bytes and the class tell them apart.)
    if (!storage || storage->get_data_size() != bytes || storage->shared_with_fork()) return nullptr;
    g_taken = true;
    return storage;
}

bool Destination::open() { return g_open > 0; }

std::shared_ptr<MemoryMapper> Destination::taken() const { return g_taken ? view_->shared_mapper() : nullptr; }

std::unique_ptr<MatrixBase> Destination::take(uint64_t rows, uint64_t cols, DataType dtype, Structure structure,
                                              bool has_diagonal, bool written_whole,
                                              std::span<const MatrixBase* const> operands) {
    MatrixBase* d = g_dest;
    if (!d || g_taken || !written_whole || !same_tag(*d, rows, cols, dtype, structure)) return nullptr;
    if (structure == Structure::TRIANGULAR && cls::stored_diagonal(*d) != has_diagonal) return nullptr;
    const auto storage = d->shared_mapper();
    // A destination over a file shared across a fork: a new storage, never the file the other
    // process maps (MemoryMapper::shared_with_fork).
    if (storage && storage->shared_with_fork()) return nullptr;
    // A bool result in packed words (dense, a triangle) is written a word (64 elements) at a time.
    // The zip family's word routes that read every operand word for word in the result's layout
    // (C |= D of two causal matrices, Z &= W of two dense ones) read a word before writing it; its
    // other bit routes (an operand read by tiles, a transpose, a structured operand's constant
    // pieces under a dense result, a view over bits, a broadcast) write a word before reading all
    // of it from an operand over the same storage: Z &= D.T, Z ^= C gave all False / Z unchanged
    // (prover 6, W1). There the result takes no storage an operand reads (a new one, which the
    // destination then takes: n^2 / 8 bytes).
    const bool packed = dtype == DataType::BIT && (structure == Structure::DENSE || structure == Structure::TRIANGULAR);
    // Word for word: every operand bits in the result's own layout (no broadcast operand, none of
    // another dtype: M ^= True and C != X of a float triangle X took the other routes and gave
    // wrong bits, slot 13).
    const bool word_for_word = std::all_of(operands.begin(), operands.end(), [&](const MatrixBase* m) {
        return m->get_data_type() == DataType::BIT && !m->is_transposed() && !m->is_subview() && !cls::bit_view(*m) &&
               m->get_structure() == structure && m->rows() == rows && m->cols() == cols &&
               (structure != Structure::TRIANGULAR || cls::stored_diagonal(*m) == has_diagonal);
    });
    bool read_here = false;  // an operand reads the storage the result is written over (A += x)
    for (const MatrixBase* m : operands) {
        // An operand over the same storage reads it where the result writes, or not at all.
        const bool over_bits = cls::bit_view(*m) && cls::bit_view(*m)->bits().shared_mapper() == storage;
        if (over_bits || (m->shared_mapper() == storage && ((packed && !word_for_word) || m->is_subview() ||
                                                            m->is_transposed() || m->rows() != rows || m->cols() != cols)))
            return nullptr;
        read_here = read_here || m->shared_mapper() == storage;
    }
    // Written in place, through the mapping: the operand's reads see each write (an explicit,
    // direct write is not coherent with a mapping's cached pages on Windows). A destination no
    // operand reads (save_npy's payload, out= of new storage) stays fresh: written whole, the sink
    // takes its write handle as a new result's (core/RangeWriter.hpp). Its payload was written
    // through the mapping, past the memory 1.6 times its size (save_npy of a 4.2 GB packed int8
    // symmetric file: 13.9 GB written for 8.5).
    if (read_here) storage->end_fresh();
    g_taken = true;
    auto out = d->view_clone();  // its storage, holding the plain values once written
    out->set_scalar(1.0);
    out->set_conjugated(false);
    return out;
}

Destination::Aside::Aside(Keep keep)
    : held_(g_dest), held_taken_(g_taken), held_fresh_(g_fresh), kept_(keep == Keep::Fresh && g_fresh) {
    if (kept_) {  // nothing set aside: the fresh destination stays the call's
        held_ = nullptr;
        return;
    }
    g_dest = nullptr;
    g_taken = false;
    g_fresh = false;
}

Destination::Aside::~Aside() {
    if (kept_) return;  // (nothing was set aside)
    g_dest = held_;
    g_taken = held_taken_;
    g_fresh = held_fresh_;
}

std::unique_ptr<MatrixBase> Destination::Aside::take(uint64_t rows, uint64_t cols, DataType dtype, Structure structure,
                                                     bool has_diagonal, bool written_whole,
                                                     std::span<const MatrixBase* const> operands) {
    if (!held_ || held_taken_) return nullptr;
    const auto storage = held_->shared_mapper();
    for (const MatrixBase* m : operands) {  // (read whole: any operand over the storage refuses)
        if (m->shared_mapper() == storage || (cls::bit_view(*m) && cls::bit_view(*m)->bits().shared_mapper() == storage))
            return nullptr;
    }
    MatrixBase* inner = g_dest;
    const bool inner_taken = g_taken, inner_fresh = g_fresh;
    g_dest = held_;
    g_taken = false;
    g_fresh = held_fresh_;
    auto out = Destination::take(rows, cols, dtype, structure, has_diagonal, written_whole, {});
    held_taken_ = g_taken;
    g_dest = inner;
    g_taken = inner_taken;
    g_fresh = inner_fresh;
    return out;
}

namespace {
bool take_state(PersistentObject& dest, const PersistentObject& r, bool taken) {
    if (dest.get_rows() != r.get_rows() || dest.get_cols() != r.get_cols()) return false;  // (another layout)
    const auto storage = r.shared_mapper();
    if (storage != dest.shared_mapper()) {
        if (!storage || !dest.shared_mapper()) return false;
        dest.adopt_storage(storage);  // (throws for another size: the caller checked class, dtype and shape)
    } else {
        taken = storage != nullptr;
    }
    if (taken) storage->bump_version();  // a family wrote into the storage dest had: its derived values go
    dest.set_scalar(r.get_scalar());
    dest.set_conjugated(r.is_conjugated());
    dest.set_transposed(r.is_transposed());
    dest.set_view_origin(r.view_origin());
    if (dest.write_policy() == PersistentObject::WritePolicy::Order) dest.set_order_checked(false);
    return true;
}
}  // namespace

bool assign(MatrixBase& dest, const MatrixBase& result, const std::shared_ptr<MemoryMapper>& taken) {
    if (dest.get_structure() == Structure::BLOCK && result.get_structure() == Structure::BLOCK &&
        dest.get_data_type() == result.get_data_type()) {  // a grid takes the result's grid (the class's own state)
        static_cast<BlockMatrix&>(dest).take_grid(static_cast<const BlockMatrix&>(result));
        return true;
    }
    // A family that took the destination wrote the result there: any other object is a route
    // that wrote an intermediate over the destination and may have read it after (a bug).
    if (taken && result.shared_mapper() != taken)
        throw std::logic_error("in place: a result other than the call's was written into the destination");
    if (dest.is_subview() || result.is_subview() || cls::bit_view(dest) || cls::bit_view(result) ||
        dest.get_structure() == Structure::BLOCK || result.get_structure() != dest.get_structure() ||
        result.get_data_type() != dest.get_data_type() || cls::stored_diagonal(dest) != cls::stored_diagonal(result))
        return false;
    return take_state(dest, result, taken != nullptr);
}

bool assign(VectorBase& dest, const VectorBase& result) {
    if (result.get_structure() != dest.get_structure() || result.get_data_type() != dest.get_data_type()) return false;
    return take_state(dest, result, false);
}

}  // namespace pycauset::core
