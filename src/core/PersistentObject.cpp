#include <atomic>
#include "pycauset/core/PersistentObject.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/IOAccelerator.hpp"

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

pycauset::core::Plan PersistentObject::open_write(std::span<const WriteRun> runs, uint64_t bytes, bool whole, pycauset::EntryCost cost) {
    const bool own_first = shared_before(runs);
    if (!own_first) cost.over(bytes, mapper_->is_heap());
    pycauset::core::Plan plan = own_first ? separate(whole, std::move(cost)) : pycauset::entry_plan(cost);
    written(whole);
    return plan;
}

void PersistentObject::block_write(uint64_t count, uint64_t bits, void (*f)(void*), void* g) {
    const uint64_t size = mapper_->get_data_size();
    const WriteRun all{0, size, 0, 1};
    const pycauset::core::Plan plan = open_write({&all, 1}, std::min(size, count * bits / 8), false, pycauset::EntryCost({}));
    pycauset::core::RangeWriter to(*mapper_, false);
    f(g);
    to.wrote(0, size, count, (bits + 7) / 8);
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
    return mapper_.use_count() > 1 || mapper_->shared_with_fork() || !mapper_->admit_private_write(runs);
}

// A storage of its own, declared beside the write's cost and made by its plan: new bytes where the write
// covers every one (a shared storage that is overwritten was copied first, to be overwritten: catalog 881), else a copy.
pycauset::core::Plan PersistentObject::separate(bool whole, pycauset::EntryCost cost) {
    const uint64_t size = mapper_->get_data_size();
    if (size == 0) return pycauset::entry_plan(cost);
    const auto id = cost.returned("the written matrix's own storage", pycauset::core::Shape::vector<uint8_t>(size),
                                  pycauset::core::How::Once);
    if (!whole) cost.copied = mapper_.get();
    pycauset::core::Plan plan = pycauset::entry_plan(cost);
    const auto own = plan.make_vector(id)->shared_mapper();
    if (!whole) pycauset::core::copy_into(*own, *mapper_, /*written_next=*/true);
    adopt_storage(own);
    return plan;
}

void PersistentObject::written(bool whole) {
    // The write gate: every writer calls this before changing bytes, so the derived values
    // of this storage are dropped here (DERIVED_CACHE.md invariant 2). After a copy the new
    // storage has none; the old one keeps its own (its bytes do not change). A whole write
    // through the sink leaves a storage fresh whose mapping was never written
    // (MemoryMapper::bump_version_whole): its new storage here, a new result.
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

void PersistentObject::initialize_storage(uint64_t size_in_bytes,
                                   const std::string& backing_file,
                                   const std::string& fallback_prefix,
                                   uint64_t min_size_bytes,
                                   pycauset::Structure structure,
                                   pycauset::DataType data_type,
                                   uint64_t rows,
                                   uint64_t cols,
                                   size_t offset,
                                   bool create_new) {
    if (create_new) refuse_too_big(structure, data_type, rows, cols);
    uint64_t final_size = size_in_bytes;
    if (final_size < min_size_bytes) {
        final_size = min_size_bytes;
    }
    
    // A storage the call's plan bounds refuses here, before anything is allocated or written; one
    // its claim covers is placed in RAM (MemoryPlan.hpp). A named file is charged, not placed.
    // A new storage that is the call's fresh destination (a save's payload section): the section
    // itself, so the result is written once, into the file it ends in (core/Destination.hpp).
    if (create_new && (backing_file.empty() || backing_file == ":memory:")) {
        if (auto into = pycauset::core::Destination::take_new_storage(structure, data_type, rows, cols, final_size)) {
            mapper_ = std::move(into);
            accelerator_.reset();
            structure_ = structure;
            data_type_ = data_type;
            rows_ = rows;
            cols_ = cols;
            scalar_ = 1.0;
            is_transposed_ = false;
            seed_ = 0;
            return;
        }
    }
    std::string path;
    bool use_ram = false;
    // An opened storage of no bytes (an identity: its values are its shape
    // and seed) maps nothing of the file. The mapper's "size 0" reads as "to the end of the
    // file", so a loaded identity held the file's metadata block as its storage: its pickle
    // and deepcopy were refused ("storage holds 676 bytes, 0 expected"), and on Windows its
    // mapping kept the file from being replaced by the next save.
    const bool opens_nothing = !create_new && final_size == 0;
    if (opens_nothing) {
        path = ":memory:";  // no bytes: nothing to place, never a file
    } else if (backing_file.empty() || backing_file == ":memory:") {
        use_ram = place_in_ram(final_size, create_new);
        path = use_ram ? std::string(":memory:") : resolve_backing_file("", fallback_prefix);
    } else {
        if (create_new) pycauset::core::Plan::place(final_size);
        path = resolve_backing_file(backing_file, fallback_prefix);
    }

    // An existing file is a saved snapshot: map it copy-on-write, so writes never reach it; or,
    // under SectionStorage, a section being written (save's payload: MemoryMapper.hpp).
    const bool section = !create_new && !opens_nothing && pycauset::SectionStorage::active();
    mapper_ = opens_nothing ? std::make_shared<MemoryMapper>(path, 0, 0, /*create_new=*/true)
                            : std::make_shared<MemoryMapper>(path, final_size, offset, create_new,
                                                             /*private_writes=*/!create_new, section);
    accelerator_.reset();
    // Auto-named files and explicit `.tmp` names are deleted with the storage.
    if (create_new && !use_ram && (backing_file.empty() || backing_file.ends_with(".pycauset-tmp"))) mapper_->set_temporary(true);

#ifdef _WIN32
    // Prefetch a new file its plan writes through the mapping (it fits in RAM) to populate page
    // tables before it is written (Linux: MAP_POPULATE in MemoryMapper, the same answer).
    if (create_new && !use_ram && mapper_->written_mapped()) {
        get_accelerator()->prefetch(0, final_size);
    }
#endif

    // Initialize members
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

std::string PersistentObject::resolve_backing_file(const std::string& requested,
                                           const std::string& fallback_prefix) {
    if (!requested.empty()) {
        return requested;
    }
    return pycauset::make_unique_storage_file(fallback_prefix);
}

pycauset::core::IOAccelerator* PersistentObject::get_accelerator() const {
    if (!accelerator_) {
        if (mapper_) {
            accelerator_ = std::make_unique<pycauset::core::IOAccelerator>(mapper_.get());
        }
    }
    return accelerator_.get();
}


