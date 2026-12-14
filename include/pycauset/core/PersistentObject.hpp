#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <complex>

#include "pycauset/core/Types.hpp"
#include "pycauset/core/IOAccelerator.hpp"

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

    // A read-only object refuses every write at the write gate (ensure_unique), as a NumPy array
    // with writeable False: a causal set's matrix. Not inherited by clones: a view (C.T, 2 * C)
    // or copy of it writes to its own copy of the storage (copy on write), never to this one's.
    void set_read_only(bool read_only) { read_only_ = read_only; }
    bool is_read_only() const { return read_only_; }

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

protected:
    // Default constructor for subclasses that initialize later
    PersistentObject();

    void initialize_storage(uint64_t size_in_bytes,
                           const std::string& backing_file,
                           const std::string& fallback_prefix,
                           uint64_t min_size_bytes,
                           pycauset::Structure structure,
                           pycauset::DataType data_type,
                           uint64_t rows,
                           uint64_t cols,
                           size_t offset = 0,
                           bool create_new = true);

    void copy_storage_now();  // replace the storage by a private copy (RAM or a temp file)

    
    static std::string resolve_backing_file(const std::string& requested,
                                          const std::string& fallback_prefix);

    std::shared_ptr<MemoryMapper> mapper_;
    bool closed_ = false;
    bool read_only_ = false;
    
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

