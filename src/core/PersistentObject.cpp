#include <atomic>
#include "pycauset/core/PersistentObject.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/InMemory.hpp"  // bytes_in_ram

#include <stdexcept>
#include <cstring>
#include <string>

#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/core/ParallelUtils.hpp"

PersistentObject::PersistentObject() = default;

PersistentObject::PersistentObject(std::shared_ptr<MemoryMapper> mapper,
                                   pycauset::Structure structure,
                                   pycauset::DataType data_type,
                                   uint64_t rows,
                                   uint64_t cols,
                                   uint64_t seed,
                                   std::complex<double> scalar,
                                   bool is_transposed)
    : mapper_(std::move(mapper)),
      structure_(structure),
      data_type_(data_type),
      rows_(rows),
      cols_(cols),
      seed_(seed),
      scalar_(scalar),
      is_transposed_(is_transposed) {}

PersistentObject::~PersistentObject() = default;

std::string PersistentObject::get_backing_file() const {
    if (mapper_) {
        return mapper_->get_filename();
    }
    return "";
}

bool PersistentObject::is_file_backed() const {
    if (!mapper_) return false;
    const std::string& f = mapper_->get_filename();  // (no copy: every call asks)
    return !f.empty() && f != ":memory:";
}

void PersistentObject::close() {
    if (mapper_) mapper_->refuse_previewed_write();  // (a preview closes nothing it did not make)
    else if (pycauset::core::Plan::previews()) throw pycauset::core::Plan::Previewed{};
    // The storage (and its temporary file, if any) goes with its last owner: other views of
    // it keep it alive.
    mapper_.reset();
    accelerator_.reset();
    closed_ = true;
}

void PersistentObject::ensure_unique() {
    if (!mapper_) return;
    const WriteRun all{0, mapper_->get_data_size(), 0, 1};
    gate({&all, 1}, false);
}

void PersistentObject::ensure_unique(std::span<const WriteRun> runs) {
    if (!mapper_) return;
    gate(runs, false);
}

void PersistentObject::gate(std::span<const WriteRun> runs, bool whole) {
    if (shared_before(runs)) {
        // (The user's object's storage, not the call's that writes an element of it: no part of a plan above.)
        const pycauset::core::Plan::Outside users;
        separate(whole, pycauset::EntryCost({}));
    }
    written(whole);
}

pycauset::core::Plan PersistentObject::open_write(std::span<const WriteRun> runs, uint64_t bytes, bool whole, pycauset::EntryCost cost,
                                                  Left* left, pycauset::core::CopyEdit* edit) {
    const bool own_first = shared_before(runs);
    if (edit && (!own_first || whole || !edit->by_parts())) edit = nullptr;
    // (Written into a copy after it is made: into a file where the copied one is.)
    if (!own_first || !(whole || edit)) cost.over(bytes, mapper_->is_heap());
    std::shared_ptr<MemoryMapper> was = own_first && whole && left ? mapper_ : nullptr;
    pycauset::core::Plan plan = own_first ? separate(whole, std::move(cost), edit) : pycauset::entry_plan(cost);
    if (was) left->of_ = this, left->storage_ = std::move(was);
    written(whole);
    return plan;
}

void PersistentObject::block_write(uint64_t count, uint64_t bits, void (*f)(void*), void* g) {
    const uint64_t size = mapper_->get_data_size();
    const WriteRun all{0, size, 0, 1};
    const uint64_t bytes = mapper_->is_heap() ? std::min(size, count * bits / 8) : all.disk_bytes(count);
    const pycauset::core::Plan plan = open_write({&all, 1}, bytes, false, pycauset::EntryCost({}));
    pycauset::core::RangeWriter to(*mapper_, false);
    f(g);
    to.wrote(all, count);
}

// The write gate's question: whether a write of `runs` must go to a storage of this object's own first.
bool PersistentObject::shared_before(std::span<const WriteRun> runs) {
    if (policy_ == WritePolicy::ReadOnly)
        throw std::invalid_argument(
            "assignment destination is read-only: the causal matrix of a set made from a sprinkle or a "
            "generator (its source); write to a copy (c.C.copy()) and make a new set from it");
    if (policy_ == WritePolicy::Order && !in_checked_write_) order_checked_ = false;
    // A loaded file's write: copy-on-write while what it adds fits the memory budget's room (the
    // room, not the thread's placement request: storage="disk" is for new objects), else first a
    // copy into a file of its own (written back by the write-behind). A write costs what it
    // writes: the written pages of a copy-on-write mapping are private memory that nothing
    // releases (POSIX: MAP_NORESERVE, charged a page at a time as written; Windows charges the
    // whole view to the commit limit when it becomes writable): MemoryMapper::admit_private_write. (Charged the whole file at its first
    // write, one element written into a 17 GB file past the memory copied all of it: 559.)
    // A write into a file-backed storage shared across a fork copies it first, as a storage
    // another object shares does: in the child (the parent's matrix keeps its values) and in
    // the parent after a fork (the child keeps the values it had), as for a matrix in RAM.
    return mapper_.use_count() > 1 || (!mapper_->is_heap() && (mapper_->shared_with_fork() || !mapper_->admit_private_write(runs)));
}

// A storage of its own, declared beside the write's cost and made by its plan: new bytes where the write
// covers every one (a shared storage that is overwritten was copied first, to be overwritten: catalog 881), else a copy.
pycauset::core::Plan PersistentObject::separate(bool whole, pycauset::EntryCost cost, pycauset::core::CopyEdit* edit) {
    const uint64_t size = mapper_->get_data_size();
    if (size == 0) return pycauset::entry_plan(cost);
    const auto id = cost.returned("the written matrix's own storage", pycauset::core::Shape::vector<uint8_t>(size),
                                  pycauset::core::How::Once);
    const pycauset::core::Operand left{mapper_.get(), size};
    const uint64_t own_work = cost.work, held = whole ? 0 : pycauset::core::copy_held(*mapper_);
    if (!whole) cost.storages = {&left, 1};
    if (held) cost.work += held, cost.need = pycauset::Work::wanted;  // (beside the write's own work)
    pycauset::core::Plan plan = pycauset::entry_plan(cost);
    const auto own = plan.make_vector(id)->shared_mapper();
    if (!whole) {
        const uint64_t granted = std::min(plan.working(), held + own_work);
        const uint64_t copys = held ? granted * held / (held + own_work) : 0;  // (each its share of a short grant)
        if (edit) edit->work = granted - copys;
        pycauset::core::copy_into(*own, *mapper_, copys, edit);
    }
    if (pycauset::core::Plan::previews()) throw pycauset::core::Plan::Previewed{};  // (the object keeps its storage)
    adopt_storage(own);
    return plan;
}

void PersistentObject::written(bool whole) {
    // The write gate: every writer calls this before changing bytes, so the derived values
    // of this storage are dropped here (DERIVED_CACHE.md invariant 2). After a copy the new
    // storage has none; the old one keeps its own (its bytes do not change). A whole write
    // through the sink leaves a storage fresh whose mapping was never written
    // (MemoryMapper::bump_version_whole): its new storage here, a new result.
    mapper_->refuse_previewed_write();
    if (whole) mapper_->bump_version_whole(); else mapper_->bump_version();
}

void PersistentObject::ensure_unique_whole() {
    if (!mapper_) return;
    const WriteRun all{0, mapper_->get_data_size(), 0, 1};
    gate({&all, 1}, true);
}

// Placement of a new storage: the plan's (MemoryPlan.hpp: RAM when the call's claim covers it or
// the budget has room for it), otherwise an auto-named temporary file. One rule for new objects
// and copies (a copy of a loaded snapshot went to a file that was never deleted, however small).
// `charged`: the storage is the call's (charged to its plan); a copy made for a write is the
// user's object's, placed by the trivial plan (Plan::Outside), as before the plan existed.
static bool place_in_ram(uint64_t bytes, bool charged) {
    const bool ram = [&] {
        if (charged) return pycauset::core::Plan::place(bytes);
        const pycauset::core::Plan::Outside users;
        return pycauset::core::Plan::place(bytes);
    }();
    if (ram) return true;
    if (pycauset::debug_trace::events_on()) {
        const int64_t request = pycauset::core::budget::thread_request();
        pycauset::debug_trace::event(
            "storage", std::to_string(bytes) + " bytes in a file in the backing directory (" +
                           (request >= 0 && bytes > static_cast<uint64_t>(request)
                                ? "requested: files above " + std::to_string(request) + " bytes"
                                : std::string("not in the memory budget's room")) + ")");
    }
    return false;
}

void PersistentObject::adopt_storage(std::shared_ptr<MemoryMapper> mapper) {
    if (!mapper || (mapper_ && mapper->get_data_size() != mapper_->get_data_size()))
        throw std::logic_error("adopt_storage: a storage of another size");
    mapper->refuse_imagined();
    mapper_ = std::move(mapper);
    accelerator_.reset();
}

// The byte counts are 64-bit products, which wrapped for shapes past 2^64 bytes
// (pc.zeros((2**61,)) allocated 0 bytes; reads were garbage, a write crashed). The stored elements
// times their size, in double (ample at this bound), stay below NumPy's limit, 2^63 bytes, or the
// shape is refused with NumPy's ValueError.
void PersistentObject::refuse_too_big(pycauset::Structure structure, pycauset::DataType data_type, uint64_t rows, uint64_t cols) {
    using S = pycauset::Structure;
    using D = pycauset::DataType;
    // The rulebook's element width; a storage of no dtype (UNKNOWN: a grid's) counts as 64 bits.
    const int width = pycauset::rules::element_bits(data_type);
    if (width == 0 && data_type != D::UNKNOWN)
        throw std::logic_error(std::string("no element width for dtype ") + pycauset::dtype_name(data_type));
    const double bits = width == 0 ? 64 : width;
    const double r = static_cast<double>(rows), c = static_cast<double>(cols);
    double elements = r * c;
    if (structure == S::IDENTITY) elements = 0;
    else if (structure == S::DIAGONAL) elements = r < c ? r : c;
    else if (structure == S::TRIANGULAR || structure == S::SYMMETRIC || structure == S::ANTISYMMETRIC ||
             structure == S::HERMITIAN || structure == S::SKEW_HERMITIAN) elements = r * r / 2;
    if (elements * bits / 8 >= 9223372036854775808.0)
        throw std::invalid_argument(
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.");
}

void PersistentObject::new_storage(pycauset::key::New, uint64_t bytes, const std::string& prefix, uint64_t min_bytes,
                                   pycauset::Structure structure, pycauset::DataType data_type, uint64_t rows, uint64_t cols) {
    bytes = std::max(bytes, min_bytes);
    describe(structure, data_type, rows, cols);
    // A storage past its plan's bound is refused here, before anything is allocated or written.
    const bool use_ram = place_in_ram(bytes, true);
    mapper_ = std::make_shared<MemoryMapper>(
        pycauset::key::NewBytes(), use_ram ? std::string(":memory:") : pycauset::make_unique_storage_file(prefix), bytes);
    if (!use_ram) mapper_->set_temporary(true);

#ifdef _WIN32
    // Prefetch a new file its plan writes through the mapping (it fits in RAM) to populate page
    // tables before it is written (Linux: MAP_POPULATE in MemoryMapper, the same answer).
    if (!use_ram && mapper_->written_mapped()) {
        get_accelerator()->prefetch(0, bytes);
    }
#endif
}

void PersistentObject::open_storage(uint64_t bytes, const std::string& file, uint64_t min_bytes, pycauset::Structure structure,
                                    pycauset::DataType data_type, uint64_t rows, uint64_t cols, size_t offset) {
    bytes = std::max(bytes, min_bytes);
    describe(structure, data_type, rows, cols);
    // No bytes (an identity: its values are its shape and seed): nothing of the file is mapped.
    // The mapper's "size 0" reads as "to the end of the file", so a loaded identity held the file's
    // metadata block as its storage: its pickle and deepcopy were refused ("storage holds 676 bytes,
    // 0 expected"), and on Windows its mapping kept the file from being replaced by the next save.
    // An existing file is a saved snapshot: mapped copy-on-write, so writes never reach it; or, under
    // SectionStorage, a section being written (save's payload: MemoryMapper.hpp).
    using Open = MemoryMapper::Open;
    mapper_ = bytes == 0 ? std::make_shared<MemoryMapper>(pycauset::key::NewBytes(), ":memory:", 0)
                         : std::make_shared<MemoryMapper>(file, bytes, offset,
                                                          pycauset::SectionStorage::active() ? Open::Section : Open::Private);
}

void PersistentObject::describe(pycauset::Structure structure, pycauset::DataType data_type, uint64_t rows, uint64_t cols) {
    accelerator_.reset();
    structure_ = structure;
    data_type_ = data_type;
    rows_ = rows;
    cols_ = cols;
    scalar_ = 1.0;
    is_transposed_ = false;
    seed_ = 0;
}

void PersistentObject::set_scalar(std::complex<double> s) {
    scalar_ = s;
}

uint64_t PersistentObject::next_view_origin() {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

void PersistentObject::set_seed(uint64_t seed) {
    seed_ = seed;
}

bool PersistentObject::is_temporary() const {
    return mapper_ && mapper_->is_temporary();
}

void PersistentObject::set_temporary(bool temp) {
    if (mapper_) mapper_->set_temporary(temp);
}

void PersistentObject::set_transposed(bool transposed) {
    is_transposed_ = transposed;
}

void PersistentObject::set_conjugated(bool conjugated) {
    is_conjugated_ = conjugated;
}

MemoryMapper* PersistentObject::require_mapper() {
    if (!mapper_) {
        throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
    }
    return mapper_.get();
}

void PersistentObject::require_open() const {
    if (closed_) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
}

const MemoryMapper* PersistentObject::require_mapper() const {
    if (!mapper_) {
        throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
    }
    return mapper_.get();
}

pycauset::core::IOAccelerator* PersistentObject::get_accelerator() const {
    if (!accelerator_) {
        if (mapper_) {
            accelerator_ = std::make_unique<pycauset::core::IOAccelerator>(mapper_.get());
        }
    }
    return accelerator_.get();
}

namespace pycauset::core {

static void require_dtype(const PersistentObject& m, DataType dtype) {
    if (m.get_data_type() != dtype) throw std::logic_error("in memory: the storage's values are of another dtype");
}

const void* bytes_in_ram(const PersistentObject& m, DataType dtype) {
    require_dtype(m, dtype);
    return m.is_file_backed() ? nullptr : m.require_mapper()->get_data(PYCAUSET_READ);
}

void* bytes_in_ram(PersistentObject& m, DataType dtype) {
    require_dtype(m, dtype);
    return m.is_file_backed() ? nullptr : m.require_mapper()->get_data(PYCAUSET_RAW);
}

}  // namespace pycauset::core
