#pragma once

#include <type_traits>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <complex>

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/core/IOAccelerator.hpp"

namespace pycauset {
struct EntryCost;  // math/EntryPlan.hpp
namespace core {
class Plan;  // MemoryPlan.hpp
class CopyEdit;  // RangeWriter.hpp
}
}  // namespace pycauset

class PersistentObject {
public:
    // The storage; throws std::invalid_argument (ValueError) after close(). Every reader goes
    // through this: the NumPy export dereferenced the mapper directly and segfaulted on a
    // closed matrix.
    MemoryMapper* require_mapper();
    const MemoryMapper* require_mapper() const;

    // Constructor for loading/creating with explicit metadata
    PersistentObject(std::shared_ptr<MemoryMapper> mapper,
                     pycauset::Structure structure,
                     pycauset::DataType data_type,
                     uint64_t rows,
                     uint64_t cols,
                     uint64_t seed = 0,
                     std::complex<double> scalar = 1.0,
                     bool is_transposed = false);

    virtual ~PersistentObject();

    virtual std::unique_ptr<PersistentObject> clone() const = 0;

    std::string get_backing_file() const;
    // Whether the storage is a mapped file (not RAM): kernels that read it in an order the OS's
    // read-ahead does not follow take panels of it, or hints (IOAccelerator.hpp).
    PYCAUSET_DOOR(placement) bool is_file_backed() const;
    void close();
    // Whether close() was called: element reads check it, since a structural zero (and an
    // identity, which stores nothing) reads no storage and would still answer.
    bool is_closed() const { return closed_; }
    void require_open() const;  // throws as require_mapper after close()

    // --- Tiered Storage Management ---
    
    /**
     * @brief Ensures that this object has exclusive access to its storage.
     * If the storage is shared (CoW), this triggers a deep copy.
     */
    void ensure_unique();
    // The same for a write of these byte runs only (MemoryMapper::WriteRun): a loaded file's
    // write is charged the pages it writes (MemoryMapper::private_charge), and the storage is
    // copied first only when that charge does not fit the memory budget.
    void ensure_unique(std::span<const WriteRun> runs);
    // The write gate of a call that writes every stored byte, each once, through the sink
    // (core/Stored.hpp's write_whole): as ensure_unique, but a fresh storage stays fresh, so a new
    // result past the memory filled whole (`full`, `ones`) takes the explicit route.
    void ensure_unique_whole();
    // The write gate of a call that writes `bytes` of this object's storage itself (an assignment), under that call's
    // plan: `cost` is what the write reads and holds. The storage is declared with it, no new bytes; one of its own
    // that the object needs first is made by the plan. `whole`: every stored byte is written, so nothing is copied.
    // The storage such a write left for a new one is put in `left`. `edit`: the write's values, put into the copy as it is
    // made where one is needed (edit->done: nothing is left to write).
    class Left;
    pycauset::core::Plan open_write(std::span<const WriteRun> runs, uint64_t bytes, bool whole, pycauset::EntryCost cost, Left* left = nullptr,
                                    pycauset::core::CopyEdit* edit = nullptr);
    // Gives the object back the storage it left, unless the write ended (done()): stopped half way, by Ctrl-C or an
    // error, the rest of the new one holds no values.
    class Left {
    public:
        Left() = default;
        ~Left() { if (storage_) of_->adopt_storage(std::move(storage_)); }
        Left(const Left&) = delete;
        Left& operator=(const Left&) = delete;
        void done() { storage_.reset(); }

    private:
        friend class PersistentObject;
        PersistentObject* of_ = nullptr;
        std::shared_ptr<MemoryMapper> storage_;
    };
    // f() writes `count` elements of `bits` bits somewhere in the storage (a block write into a structured class), under
    // that write's plan, its bytes reported as they go to a file. One element is a write outside every plan (ensure_unique).
    template <typename F>
    void write_block(uint64_t count, uint64_t bits, F&& f) {
        if (count == 1) return ensure_unique(), f();
        block_write(count, bits, [](void* g) { (*static_cast<std::remove_reference_t<F>*>(g))(); }, &f);
    }

    // Who may write through this object (not inherited by clones: a view (C.T, 2 * C) or copy of
    // it writes to its own copy of the storage, copy on write, never to this one's).
    //  Free: anyone. ReadOnly: nobody (the write gate raises, as NumPy's writeable False): the
    //  matrix of a causal set made from a sprinkle or a generator, whose source is not the
    //  matrix. Order: a causal set made from a matrix, whose source is the matrix: writes are
    //  allowed; a single element written through the set's check (order::edit_violation) keeps
    //  it a known order, any other write marks it unchecked (order_checked() false) until the
    //  set validates it again.
    enum class WritePolicy : uint8_t { Free, ReadOnly, Order };
    void set_write_policy(WritePolicy p) { policy_ = p; }
    WritePolicy write_policy() const { return policy_; }
    bool is_read_only() const { return policy_ == WritePolicy::ReadOnly; }
    // Order policy: whether every write since the last check was a checked one.
    bool order_checked() const { return order_checked_; }
    void set_order_checked(bool checked) { order_checked_ = checked; }
    // A write through this object that keeps the order (the checked element write): while one is
    // open the write gate leaves order_checked() as it is.
    class CheckedWrite {
    public:
        explicit CheckedWrite(PersistentObject& o) : o_(o), was_(o.order_checked_) { o.in_checked_write_ = true; }
        ~CheckedWrite() { o_.in_checked_write_ = false; o_.order_checked_ = was_; }
        CheckedWrite(const CheckedWrite&) = delete;
        CheckedWrite& operator=(const CheckedWrite&) = delete;

    private:
        PersistentObject& o_;
        bool was_;
    };

    // True when this object is its storage's only holder (a write through it copies nothing).
    bool holds_storage_alone() const { return mapper_ && mapper_.use_count() == 1; }

    // Keep the storage without counting as one of its holders. Only for a temporary view written
    // through while the object that holds the storage alone outlives it (a vector's selection
    // written through its 1 x n row, bind_vector.cpp): the view's write gate then copies nothing
    // (as a counted holder it copied the whole vector on every slice write: v[0:2] = 1 of 10^7
    // float64 11.6 ms). A storage with other holders keeps its copy on write: never call this then.
    void hold_storage_uncounted() {
        MemoryMapper* m = mapper_.get();
        mapper_ = std::shared_ptr<MemoryMapper>(m, [](MemoryMapper*) {});
    }

    // The storage itself (shared, copy-on-write). Lets another object view the same bytes
    // with a different shape, e.g. a dense vector as a 1 x n matrix (math/VectorOps.hpp).
    // By value: a caller that releases the GIL keeps the storage alive across a close() from
    // another thread (a reference kept nothing alive).
    std::shared_ptr<MemoryMapper> shared_mapper() const { return mapper_; }

    // Take another storage of the same bytes' layout: the one a write through a view of this
    // object's storage made when it copied it on write (a vector's selection written through its
    // 1 x n row, bind_vector.cpp). Other holders of the old storage keep it.
    void adopt_storage(std::shared_ptr<MemoryMapper> mapper);

    // --- Metadata Accessors ---

    std::complex<double> get_scalar() const { return scalar_; }
    void set_scalar(std::complex<double> s); 
    
    uint64_t get_seed() const { return seed_; }
    void set_seed(uint64_t seed);

    // Which evaluation a lazy-only view comes from (0: none). Two lazy views of one source share
    // its storage where the two eager results are separate storages: `(2 * A) + (2 * A).T` is
    // two matrices, `K + K.T` one, and the transpose-pair rule must tell them apart (the lazy
    // contract, LAZY.md section 2). A view gets a fresh one when it is made
    // (integer scale views, cast views k * C); every clone (transposes, factor views) keeps it.
    uint64_t view_origin() const { return view_origin_; }
    void set_view_origin(uint64_t origin) { view_origin_ = origin; }
    static uint64_t next_view_origin();

    // Whether the storage is deleted with its last owner (auto-named files, copies, RAM). It
    // belongs to the storage, so every view of it agrees (MemoryMapper::is_temporary).
    bool is_temporary() const;
    void set_temporary(bool temp);

    bool is_transposed() const { return is_transposed_; }
    void set_transposed(bool transposed);

    bool is_conjugated() const { return is_conjugated_; }
    void set_conjugated(bool conjugated);

    pycauset::DataType get_data_type() const { return data_type_; }
    pycauset::Structure get_structure() const { return structure_; }

    
    uint64_t get_rows() const { return rows_; }
    uint64_t get_cols() const { return cols_; }

    // Access to IO Accelerator
    pycauset::core::IOAccelerator* get_accelerator() const;

    // Refuses a shape past 2^63 bytes, as NumPy does (a plan asks it with the size: ObjectFactory::storage_bytes).
    static void refuse_too_big(pycauset::Structure structure, pycauset::DataType data_type, uint64_t rows, uint64_t cols);

protected:
    // Default constructor for subclasses that initialize later
    PersistentObject();

    // New storage of `bytes` (at least `min_bytes`), zeros, where the call's plan puts it: RAM, or a temporary file
    // named after `prefix`.
    void new_storage(pycauset::key::New, uint64_t bytes, const std::string& prefix, uint64_t min_bytes,
                     pycauset::Structure structure, pycauset::DataType data_type, uint64_t rows, uint64_t cols);
    // The storage of `bytes` in `file` at `offset`. Of no bytes (an identity, a block matrix): nothing is opened.
    void open_storage(uint64_t bytes, const std::string& file, uint64_t min_bytes, pycauset::Structure structure,
                      pycauset::DataType data_type, uint64_t rows, uint64_t cols, size_t offset = 0);

    void gate(std::span<const WriteRun> runs, bool whole);  // ensure_unique and its whole form
    void block_write(uint64_t count, uint64_t bits, void (*f)(void*), void* g);
    bool shared_before(std::span<const WriteRun> runs);
    pycauset::core::Plan separate(bool whole, pycauset::EntryCost cost, pycauset::core::CopyEdit* edit = nullptr);
    void written(bool whole);

    
    // What it stores, seen plain.
    void describe(pycauset::Structure structure, pycauset::DataType data_type, uint64_t rows, uint64_t cols);

    std::shared_ptr<MemoryMapper> mapper_;
    bool closed_ = false;
    WritePolicy policy_ = WritePolicy::Free;
    bool order_checked_ = true;
    bool in_checked_write_ = false;
    
    // Metadata members
    pycauset::Structure structure_ = pycauset::Structure::UNKNOWN;
    pycauset::DataType data_type_ = pycauset::DataType::UNKNOWN;
    uint64_t rows_ = 0;
    uint64_t cols_ = 0;
    uint64_t seed_ = 0;
    uint64_t view_origin_ = 0;
    std::complex<double> scalar_ = 1.0;
    bool is_transposed_ = false;
    bool is_conjugated_ = false;

    // IO Accelerator
    mutable std::unique_ptr<pycauset::core::IOAccelerator> accelerator_;
};

