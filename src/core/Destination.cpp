// The storage a call writes its result into (include/pycauset/core/Destination.hpp), and the storages a call
// declares (core::Stores, MemoryPlan.hpp): a result asks the destination first.
#include "pycauset/core/Destination.hpp"

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/matrix/BlockMatrix.hpp"

#include <algorithm>
#include <limits>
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
// The destination is of the result's class, dtype and shape (claim).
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

bool Destination::open() { return g_open > 0; }

std::shared_ptr<MemoryMapper> Destination::taken() const { return g_taken ? view_->shared_mapper() : nullptr; }

MemoryMapper* Destination::claim(const Shape& shape, How how, std::span<const MatrixBase* const> operands, Reads reads) {
    const auto [rows, cols, dtype, structure, has_diagonal] = shape;
    MatrixBase* d = g_dest;
    // (Values placed among zeros go into a fresh destination, which is zeros, not over the values of another.)
    if (!d || g_taken || (how != How::Once && !g_fresh) || !same_tag(*d, rows, cols, dtype, structure)) return nullptr;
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
    const bool word_for_word = std::all_of(operands.begin(), operands.end(), [&, &shape = shape](const MatrixBase* m) {
        return m->get_data_type() == DataType::BIT && !m->is_transposed() && !m->is_subview() && !cls::bit_view(*m) &&
               same_tag(*m, shape.rows, shape.cols, shape.dtype, shape.structure) &&
               (shape.structure != Structure::TRIANGULAR || cls::stored_diagonal(*m) == shape.has_diagonal);
    });
    bool read_here = false;  // an operand reads the storage the result is written over (A += x)
    for (const MatrixBase* m : operands) {
        // An operand over the same storage reads it where the result writes, or not at all (read whole: never).
        const bool over_bits = cls::bit_view(*m) && cls::bit_view(*m)->bits().shared_mapper() == storage;
        if (over_bits || (m->shared_mapper() == storage && (reads == Reads::Whole || (packed && !word_for_word) || m->is_subview() ||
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
    return storage.get();
}

std::unique_ptr<MatrixBase> Destination::result() {
    if (!g_dest || !g_taken) throw std::logic_error("Destination: a result over a destination no result took");
    auto out = g_dest->view_clone();  // its storage, holding the plain values once written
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

void Stores::add_scratch(uint64_t count, uint64_t size, Per per) {
    const uint64_t each = count > std::numeric_limits<uint64_t>::max() / 4096 / size ? std::numeric_limits<uint64_t>::max() / 4096 : count * size;
    scratch_ += each * (per == Per::Thread && !ThreadPool::on_worker_thread() ? std::max<size_t>(ThreadPool::get_num_threads(), 1) : 1);
}

StoreId Stores::add(const Shape& shape, How how, Store kind, const char* name) {
    if (n_ == kMost) throw std::logic_error("core::Stores: more storages declared than a cost holds");
    at_[n_] = {shape, ObjectFactory::storage_bytes(shape), name, kind, how, false, false, false, -1};
    return {n_++};
}

StoreId Stores::result(const Shape& shape, How how, std::span<const MatrixBase* const> reads, Reads as) {
    const StoreId id = add(shape, how, Store::Result, "result");
    if (Destination::open())
        if (const MemoryMapper* into = Destination::claim(shape, how, reads, as)) {
            at_[id.at].into = true, at_[id.at].into_ram = into->is_heap();
            return id;
        }
    result_bytes += at_[id.at].bytes;
    return id;
}

StoreId Stores::returned(const char* name, const Shape& shape, How how) {
    const StoreId id = add(shape, how, Store::Result, name);
    result_bytes += at_[id.at].bytes;
    return id;
}

void Stores::over(uint64_t bytes, bool in_ram) {
    Declared& d = at_[add(Shape::vector<uint8_t>(bytes), How::Once, Store::Result, "the written matrix").at];
    d.into = true, d.into_ram = in_ram, d.made = true;
}

StoreId Stores::temp(const char* name, const Shape& shape, How how) { return add(shape, how, Store::Temp, name); }

[[noreturn]] static PYCAUSET_NOINLINE void refuse_making(const char* made) {
    if (!made) throw std::logic_error("Plan::make: a storage its cost did not declare");
    throw std::logic_error(std::string("Plan::make: the ") + made + " was made already");
}

inline Stores::Declared& Stores::take(StoreId id) {
    if (id.at < 0 || id.at >= n_) refuse_making(nullptr);
    Declared& d = at_[id.at];
    if (d.made) refuse_making(d.name);
    d.made = true;
    return d;
}

std::unique_ptr<MatrixBase> Stores::build(StoreId id) {
    const Declared& d = take(id);
    if (d.into) return Destination::result();
    if (!Destination::open()) return ObjectFactory::make(d.shape, d.how);
    const Destination::Aside not_the_destination;  // (what did not take it at its declaration is not it)
    return ObjectFactory::make(d.shape, d.how);
}

std::unique_ptr<VectorBase> Stores::build_vector(StoreId id, DataType as) {
    const Declared& d = take(id);
    Shape shape = d.shape;
    if (as != DataType::UNKNOWN && as != shape.dtype) {
        shape.dtype = as;
        if (ObjectFactory::storage_bytes(shape) != d.bytes)
            throw std::logic_error("Plan::make_vector: another dtype than declared, of another size");
    }
    return ObjectFactory::make_vector(shape, d.how);
}

namespace {
bool take_state(PersistentObject& dest, const PersistentObject& r, bool taken) {
    if (dest.get_rows() != r.get_rows() || dest.get_cols() != r.get_cols()) return false;  // (another layout)
    if (Plan::previews()) return true;  // (nothing was computed: dest keeps its values)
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

// Whether the two are whole storages of one class and dtype (a storage of one can be the other's).
static bool same_layout(const MatrixBase& a, const MatrixBase& b) {
    return !a.is_subview() && !b.is_subview() && !cls::bit_view(a) && !cls::bit_view(b) && a.get_structure() != Structure::BLOCK &&
           a.get_structure() == b.get_structure() && a.get_data_type() == b.get_data_type() && cls::stored_diagonal(a) == cls::stored_diagonal(b);
}

bool assign(MatrixBase& dest, const MatrixBase& result, const std::shared_ptr<MemoryMapper>& taken) {
    if (dest.get_structure() == Structure::BLOCK && result.get_structure() == Structure::BLOCK &&
        dest.get_data_type() == result.get_data_type()) {  // a grid takes the result's grid (the class's own state)
        cls::expect<BlockMatrix>(dest).take_grid(cls::expect<BlockMatrix>(result));
        return true;
    }
    // A family that took the destination wrote the result there: any other object is a route
    // that wrote an intermediate over the destination and may have read it after (a bug).
    if (taken && result.shared_mapper() != taken && !Plan::previews())
        throw std::logic_error("in place: a result other than the call's was written into the destination");
    if (!same_layout(dest, result)) return false;
    return take_state(dest, result, taken != nullptr);
}

void hold(MatrixBase& fresh, const MatrixBase& result) {
    const auto to = fresh.shared_mapper(), from = result.shared_mapper();
    if (to == from) return;
    if (!to || !from || !same_layout(fresh, result) || result.rows() != fresh.rows() || result.cols() != fresh.cols() ||
        result.is_transposed() || result.is_conjugated() || result.get_scalar() != 1.0 || to->get_data_size() != from->get_data_size())
        throw std::logic_error("compute_fresh: the result is not of the storage's class, or is a view");
    const Operand read{from.get(), from->get_data_size()};
    EntryCost cost({}, copy_held(*from), Work::wanted);
    cost.storages = {&read, 1};
    const Plan plan = entry_plan(cost);
    copy_into(*to, *from, plan.working());
}

bool assign(VectorBase& dest, const VectorBase& result) {
    if (result.get_structure() != dest.get_structure() || result.get_data_type() != dest.get_data_type()) return false;
    return take_state(dest, result, false);
}

}  // namespace pycauset::core

namespace pycauset {
bool may_defer() { return lazy_enabled().load() && !core::Destination::open(); }
}  // namespace pycauset
