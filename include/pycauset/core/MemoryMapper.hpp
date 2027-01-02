#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"

#include <algorithm>
#include <any>
#include <atomic>
#include <functional>
#include <memory>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <span>
#include <vector>

#include "pycauset/core/LazyRecipe.hpp"

namespace pycauset {
// While one of these is alive on a thread, new RAM (:memory:) storage is not zeroed: for a
// result the caller then writes completely (an element-wise or scalar operation's dense
// result). Zeroing a reused 8-16 MB block cost as much as the arithmetic. Scope it to
// the one construction. A storage the call's plan makes asks for it by core::How::Once
// (Plan::make); the scope itself is for the routines not yet on it.
struct UninitializedStorage {
    UninitializedStorage();
    ~UninitializedStorage();
    UninitializedStorage(const UninitializedStorage&) = delete;
    UninitializedStorage& operator=(const UninitializedStorage&) = delete;
    static bool active();
    // For the tests (env PYCAUSET_FILL_NEW=1 too): storage that is not zeroed is filled with a pattern, so a
    // value or a padding byte the caller did not write is seen.
    static void fill(bool on);
};

// While one of these is alive on a thread, an existing file opened as an object's storage
// (PersistentObject's open of a file at an offset) is a section being written, not a saved
// snapshot: mapped shared and writable, the file extended to the section's end first (with the
// disk reserve's check), and its first bytes not read (save's staging container gets its header
// last). Save computes a pending result straight into its payload section this way (530).
struct SectionStorage {
    SectionStorage();
    ~SectionStorage();
    SectionStorage(const SectionStorage&) = delete;
    SectionStorage& operator=(const SectionStorage&) = delete;
    static bool active();
};

// The disk reserve's check for a writer other than a new backing file (MemoryMapper checks its
// own): writing `bytes` more into the open file `os_handle` (a file descriptor on POSIX, the OS
// handle on Windows) must leave the disk reserve free on its disk (5% of the disk, at most
// 10 GiB: a full system disk stops the whole machine). pycauset::storage_error otherwise
// (MemoryError in Python), naming `what`; nothing when the free space cannot be read.
void require_disk_room(int64_t os_handle, uint64_t bytes, const std::string& what);
// The same for `bytes` of new temporary files in the backing directory (get_storage_root), before
// any of them exists: a call's plan asks it for the files it will write past the memory (E6d), so a
// call that writes several refuses before the first, not at its second file, halfway through.
void require_storage_room(uint64_t bytes, const std::string& what);
// Tests only: new backing files sparse (sized, no blocks reserved) and neither room check made
// (require_storage_room, the new file's own), for operands of a previewed call
// (core::Plan::Steps), which unwinds before it reads or writes them: a preview at n = 54,000 in CI,
// whose operand of 23 GB is never touched. A file of it that is written can find the disk full
// (SIGBUS on a mapping). Process-wide; returns the previous setting.
bool set_sparse_files(bool on);
}  // namespace pycauset

// Byte runs a write changes, for the write gate (PersistentObject::ensure_unique): `count` runs of
// `bytes`, `stride` apart, from data byte `offset` (the storage's own layout, every view folded).
struct WriteRun {
    uint64_t offset = 0, bytes = 0, stride = 0, count = 1;

    uint64_t extent() const { return (count - 1) * stride + bytes; }
    // What goes to a file's disk for `places` values written in each run: the pages from a run's first byte to its last
    // (where runs start anywhere in a page: on the average), at most a page a value and the way to the next run.
    // One figure for a write's plan and for what its writer reports: counted a run at a time, so it is the same
    // however the runs are shared out (a part of one run is given its stride too).
    uint64_t disk_bytes(uint64_t places) const {
        constexpr uint64_t kPage = 4096;
        if (places == 0 || bytes == 0 || count == 0) return 0;
        const uint64_t value = std::max<uint64_t>(bytes / places, 1);  // (where they follow one another)
        const uint64_t held = stride % kPage != 0 ? bytes + kPage - std::min(value, kPage)
                                                  : (offset + bytes + kPage - 1) / kPage * kPage - offset / kPage * kPage;
        return count * std::min({held, places * kPage, stride ? stride : bytes});
    }
};

class MemoryMapper {
public:
    // New bytes: RAM (":memory:") or a new file of this name, for PersistentObject alone (key::NewBytes).
    MemoryMapper(pycauset::key::NewBytes, const std::string& filename, size_t data_size);

    // An existing file: data_size bytes (the DATA section) from `offset`. ":memory:" names no file: refused.
    // Shared: writes reach the file.
    // Private: map an existing file copy-on-write. Reads come from the file; a written
    // page becomes private memory; the file never changes. Used for saved snapshots (pc.load).
    // The mapping is read-only until the write gate (bump_version) first opens it: Windows
    // charges a copy-on-write view's every page to the commit limit when it is mapped, so a
    // loaded file that is only read charges nothing (535; a 41.5 GB file took 41.5 GB of commit
    // at each load). A private mapping cannot be remapped.
    // Section: bytes [offset, offset + data_size) of an existing file being written (SectionStorage).
    enum class Open : uint8_t { Shared, Private, Section };
    MemoryMapper(const std::string& filename, size_t data_size, size_t offset = 0, Open open = Open::Shared);
    ~MemoryMapper();

    PYCAUSET_DOOR(raw_write) void* get_data(pycauset::key::Raw);
    PYCAUSET_DOOR(raw_read) const void* get_data(pycauset::key::Read) const;
    
    size_t get_data_size() const;
    size_t get_offset() const { ensure(); return offset_; }
    const std::string& get_filename() const { ensure(); return filename_; }
    bool is_private() const { ensure(); return private_; }
    // The write gate of a copy-on-write (loaded) file (PersistentObject::ensure_unique): whether a
    // write of `runs` may go to its private pages, which it then records as written. A write costs
    // what it writes: the pages of the runs not written before must fit the memory budget (they
    // are memory nothing releases; POSIX's MAP_NORESERVE takes a page when it is first written).
    // Windows charges the whole view to the commit limit when it becomes writable (FILE_MAP_COPY),
    // counted in the process's private memory from then on: its first write needs room for the
    // whole view, as before. False: copy the storage first. True for a shared mapping or RAM storage.
    bool admit_private_write(std::span<const WriteRun> runs);
    bool is_heap() const { ensure(); return heap_; }

    // Explicit reads (core/ReadRoute.hpp). A file of at least core::explicit_read_min_bytes()
    // has a second handle, the same on both systems whatever fitted when it was mapped. Windows:
    // on a volume of sectors up to 4 KiB, ReOpenFile on the mapping's own handle at map time, for
    // overlapped direct (unbuffered) reads. POSIX: a duplicate of the mapping's descriptor for a
    // file that does not fit when mapped (or mode Always); for one that fits, opened on the first
    // ask (one open descriptor per object hit the 1,024 limit; only a file read explicitly holds
    // one), by name, and kept only if it is still the mapped file (a save may rename another file
    // over this one, and the mapping goes on reading the old file): fd + 1 here, for pread.
    // Null where there is none (RAM storage, small files).
    PYCAUSET_DOOR(raw_read) void* read_handle() const {
        ensure();
#ifndef _WIN32
        if (read_lazy_.load(std::memory_order_acquire)) open_read_handle();
#endif
        return hRead_;
    }
    // Why there is no read handle: "small" (below the minimum when mapped, or RAM), "sector size"
    // (Windows: a volume with sectors above 4 KiB), "reopen failed", "renamed since mapped" (POSIX).
    const char* no_read_handle_reason() const { read_handle(); return read_why_; }
    // Explicit writes (core/RangeWriter.hpp): a handle for writing the data straight to the file
    // (Windows: ReOpenFile of the mapping's own handle, overlapped, unbuffered and write-through;
    // POSIX: a file descriptor kept from map time), for the one call that writes a fresh result.
    // Given once: a fresh file (created here, shared, at least explicit_read_min_bytes()) that no
    // write has gone through the write gate yet; null after that and for every other storage.
    // The sink gives it back with release_write_handle when done.
    PYCAUSET_DOOR(raw_write) void* take_write_handle();
    // A handle for writing over the bytes of a file that holds values already, through the file cache (coherent with
    // the mapping: some of its pages may be in memory), given back the same way; null for RAM, a loaded file (its
    // writes never reach it) and, on POSIX, a file with no descriptor open for writing.
    PYCAUSET_DOOR(raw_write) void* write_over_handle() const;
    // A handle that writes the file through the file cache, coherent with the mapping (Windows: the
    // file's own; POSIX: none, the write handle's writes are cached already): a spilled stripe's
    // writes (RangeWriter::spill), whose later pieces go into the mapping.
    void* cached_write_handle() const;
    void release_write_handle(void* handle);
    // The storage is no longer fresh (a destination, a write through the mapping): no write handle.
    bool is_fresh() const { return fresh_.load(std::memory_order_acquire); }
    void end_fresh() { fresh_.store(false, std::memory_order_release); }
    // The write gate of a call that writes every stored byte through the sink (PersistentObject::
    // ensure_unique_whole): the version is bumped, and a fresh storage stays fresh only if no page
    // of its mapping is in memory, so none was written through it (the sink chooses the route).
    // One rule for every writer that fills a new storage through its mapping (a copy, NumPy's
    // import, unpickling): an explicit write over its dirty pages (Windows: write-through) would be
    // overwritten when they are written back (PR 542's review).
    void bump_version_whole();
    // A fresh file (created here, or a section being written) that its call's plan writes through
    // the mapping (core::Plan::writes, asked once when it was mapped): RangeWriter's route.
    bool written_mapped() const { return written_mapped_; }
    // Direct reads bypass the file cache, so the mapping's dirty pages are written to the file
    // first (a shared mapping: a fresh result, element writes; a copy-on-write file has none).
    // At every route choice, not once per version: the version is bumped by the write gate
    // *before* a write's bytes change, so a route chosen between the gate and the write's end
    // recorded a version whose later reads skipped the flush and read the disk without those
    // bytes. A flush of a clean view costs ~3 ms per GiB (Windows runner, 8 GiB: 25 ms; the PC
    // once measured seconds for 62.5 GB, to re-measure). False when pages being written held the
    // flush off (WriteBehind.hpp): the caller reads through the mapping instead.
    bool flush_for_reads() const;
    // Whether a copy-on-write (loaded) file has been written since it was mapped: its written
    // pages are private memory, not in the file, so it must be read through the mapping. Set by
    // bump_version, the write gate every write goes through.
    bool written_since_mapped() const { ensure(); return written_.load(std::memory_order_acquire); }
    // Bytes from the start of the data that the write-behind keeps resident (its first `keep`
    // bytes, counted from the view's base; 0 when none or on POSIX). A snapshot: it only shrinks.
    uint64_t resident_data_bytes() const;

    // Deferred storage. A pending mapper has no storage yet: `producer` builds the
    // eager result's storage the first time anything needs it (every accessor of the storage
    // calls ensure()), once, thread-safely (a producer that throws leaves it pending: the next
    // access tries again), and this mapper adopts it. Realizing does not change the version or
    // the derived values: the values are the same. `recipe` is what node-aware consumers read
    // instead of the elements; it is dropped (and with it the operands) once realized.
    using Producer = std::function<std::shared_ptr<MemoryMapper>()>;
    static std::shared_ptr<MemoryMapper> pending(Producer producer, std::shared_ptr<const pycauset::LazyRecipe> recipe);
    // The storage a previewed step would have made (core::Plan::Steps): its size and whether it is in RAM, with no values.
    // Reading or writing them throws Plan::Previewed. `hold` lives as long as it does.
    static std::shared_ptr<MemoryMapper> imagined(size_t bytes, bool in_ram, std::shared_ptr<void> hold);
    // A preview writes only what it made itself: a small call after an unwound step runs, with what the step would have given.
    void refuse_previewed_write() const;
    bool is_imagined() const;  // in this thread's preview
    void refuse_imagined() const;  // (an object of the user's never takes one either)
    // A lazy result's storage whose computing a preview unwound: imagined until that preview ends, pending as before after it.
    void imagine(size_t bytes, bool in_ram, std::shared_ptr<void> hold, uint64_t preview);
    PYCAUSET_DOOR(pending) bool is_pending() const {
        if (!pending_.load(std::memory_order_acquire)) [[likely]] return false;
        return !is_imagined();
    }
    // A file mapped shared across a fork: a forked child's view of its parent's file-backed
    // storage, or the parent's own storage mapped before a fork since. A write there would
    // reach the other process (a matrix in RAM, or a loaded file's copy-on-write mapping, is
    // each process's own after a fork), so the write gate copies it first, as for a storage
    // another object shares (PersistentObject::ensure_unique, Destination::take): one copy per
    // storage per fork, at its first write.
    bool shared_with_fork() const;
    // Counts a read answered from the recipe instead of the storage (an element of a lazy
    // product: a row times a column); false from read number `limit` + 1 on, when computing the
    // storage once is the cheaper answer. The count belongs to this storage. (It was kept per
    // thread by the storage's address: a new pending storage at a freed one's address inherited
    // its count, and its first element read computed the whole product.)
    bool count_recipe_read(int limit) const { return pending_reads_.fetch_add(1, std::memory_order_relaxed) < limit; }
    PYCAUSET_DOOR(pending) std::shared_ptr<const pycauset::LazyRecipe> recipe() const;
    // The producer run on its own (the runner's way, as a realize runs it): the storage it builds,
    // not adopted. The caller fulfils with it, or with the same values elsewhere (save's file:
    // the product was computed into its section). Null once realized.
    std::shared_ptr<MemoryMapper> produce() const;
    // This pending storage takes `src` (its values, the storage `src`'s alone) as a realize does;
    // nothing when it is realized already.
    void fulfil(std::shared_ptr<MemoryMapper> src) const;
    void ensure() const {
        if (pending_.load(std::memory_order_acquire)) [[unlikely]] realize();
    }
    // ensure, for the values themselves.
    void ensure_values() const {
        if (pending_.load(std::memory_order_acquire)) [[unlikely]] realize_values();
    }
    // How waiting for and computing a pending storage run. The bindings set one that releases
    // Python's GIL: a lazy product computed inside an element read must not freeze the other
    // Python threads, and a thread waiting for another's computation with the GIL held would
    // deadlock against it. Default (no bindings, C++ tests): directly.
    using Runner = void (*)(const std::function<void()>& body);
    static void set_runner(Runner runner);

    // A temporary file (auto-named storage, copy-on-write copies) is deleted when the mapper
    // is destroyed, i.e. when the last object viewing the storage goes (they
    // stayed until the process exited). A file the user named, and a loaded snapshot, stay.
    // RAM storage counts as temporary (it is gone with the mapper anyway).
    bool is_temporary() const { ensure(); return heap_ || unlink_on_close_; }
    // Only the process that made it a temporary file deletes it: a forked child (multiprocessing)
    // that exits destroys its copies of the parent's objects, and deleted the parent's live files.
    // POSIX: the file's name is removed here, at once (nothing reopens it by name: the mapping
    // keeps the data), so the system frees its space when the process ends, however it ends
    // (a killed run left 40-60 GB files). Windows marks a temporary delete pending as it is
    // created (open_file: Windows refuses once the file is mapped): the system deletes it with
    // its last handle, however the process ends, and drops its written pages unwritten. Where
    // that fails, the destructor deletes it and the import's sweep a dead process's.
    void set_temporary(bool temporary);
    // The names of this process's live temporary files (on POSIX no longer in the directory).
    static std::vector<std::string> live_temporary_files();

    // Storage version and derived-value cache (documentation/dev/design/DERIVED_CACHE.md). The storage
    // is the owner: every view of the same payload shares it. `bump_version` runs before any
    // byte can change (PersistentObject::ensure_unique, the write gate of copy-on-write).
    // Each entry carries the version it was computed at and is returned only while that is
    // still the version, so a value computed before a write can never be served after it,
    // whatever the interleaving. Clearing on a bump only frees memory.
    // Versions come from one process-wide counter, so a version never repeats across storages:
    // (storage, version) is identified by the version alone. A copy-on-write copy starts with a
    // fresh one, never the version its source had (a Python staleness pin compared versions of
    // different storages).
    uint64_t version() const { return version_.load(std::memory_order_acquire); }

    void bump_version() {
        fresh_.store(false, std::memory_order_release);  // (take_write_handle: no longer fresh)
        if (private_) {
            if (!writable_.load(std::memory_order_acquire)) make_writable();
            written_.store(true, std::memory_order_release);
        }
        version_.store(next_version(), std::memory_order_release);
        if (has_cache_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(cache_mutex_);
            cache_->clear();
            has_cache_.store(false, std::memory_order_release);
        }
    }
    // A check an entry waits on before it is served: a value saved with a file holds only for
    // the bytes it was computed from, and reading them all at load (2 GB: 1.2 s) was paid by
    // every load, used or not (E6e). It runs once, at the first lookup (or save) of an entry
    // that names it, outside the cache's lock; an entry whose check fails is dropped (recomputed).
    struct CacheCheck {
        std::function<bool()> run;
        std::once_flag once;
        bool ok = false;
        bool passed() {
            std::call_once(once, [this] { ok = run(); run = nullptr; });
            return ok;
        }
    };
    using CacheChecks = std::vector<std::shared_ptr<CacheCheck>>;
    bool cache_get(const std::string& key, std::any& out) const {
        if (!has_cache_.load(std::memory_order_acquire)) return false;
        CacheChecks checks;
        {
            std::lock_guard<std::mutex> lock(cache_mutex_);
            const auto it = cache_->find(key);
            if (it == cache_->end() || it->second.computed_at != version()) return false;
            if (it->second.checks.empty()) {
                out = it->second.value;
                return true;
            }
            checks = it->second.checks;
        }
        if (!cache_checked(key, checks)) return false;
        return cache_get(key, out);
    }
    // Every current entry (for saving them with the file), its checks passed first.
    std::map<std::string, std::any> cache_snapshot() const {
        std::vector<std::pair<std::string, CacheChecks>> waiting;
        {
            std::lock_guard<std::mutex> lock(cache_mutex_);
            if (!cache_) return {};
            for (const auto& [key, entry] : *cache_) {
                if (!entry.checks.empty()) waiting.emplace_back(key, entry.checks);
            }
        }
        for (const auto& [key, checks] : waiting) cache_checked(key, checks);
        std::lock_guard<std::mutex> lock(cache_mutex_);
        std::map<std::string, std::any> out;
        const uint64_t now = version();
        for (const auto& [key, entry] : *cache_) {
            if (entry.computed_at == now) out.emplace(key, entry.value);
        }
        return out;
    }
    // (Nothing on a thread that previews: a value there may be assumed.)
    void cache_put(const std::string& key, uint64_t computed_at, std::any value, CacheChecks checks = {});

    // Bytes of new backing files made so far in the process (temporaries included), for the
    // tests that check an operation writes no O(n^2) file (tests/scale/test_no_quadratic_ram.py).
    static uint64_t files_created_bytes();

private:
    static std::atomic<uint64_t>& files_created_counter();
    // Out of line (MemoryMapper.cpp): one counter per process. An inline function's static is
    // one per DLL on Windows, and versions bumped in the bindings would repeat the core's.
    static uint64_t next_version();
    std::atomic<uint64_t> version_{next_version()};
    std::atomic<bool> has_cache_{false};
    mutable std::mutex cache_mutex_;
    struct CacheEntry {
        uint64_t computed_at;
        std::any value;
        CacheChecks checks;  // none once passed
    };
    // Runs `checks` (outside the lock); then the entry `key` is served (its checks cleared) or
    // dropped. Whether it passed.
    bool cache_checked(const std::string& key, const CacheChecks& checks) const {
        bool ok = true;
        for (const auto& c : checks) ok = c->passed() && ok;
        std::lock_guard<std::mutex> lock(cache_mutex_);
        const auto it = cache_->find(key);
        if (it == cache_->end() || it->second.checks != checks) return ok;
        if (ok) it->second.checks.clear();
        else cache_->erase(it);
        return ok;
    }
    // Made by the first cache_put (has_cache_ is set only after it, so a reader that saw
    // has_cache_ finds a map): most storages never hold a derived value, and an empty std::map
    // allocates in its constructor with MSVC's library.
    mutable std::optional<std::map<std::string, CacheEntry>> cache_;  // (mutable: a failed check drops its entry)

    struct FileHeader {
        char magic[8];      // "PYCAUSET"
        uint32_t version;   // 1
        uint8_t reserved[52];
    };
    static_assert(sizeof(FileHeader) == 64, "FileHeader must be 64 bytes");

    std::string filename_;
    size_t data_size_;
    size_t offset_;
    void* mapped_ptr_; 
    void* base_ptr_; // The actual start of the mapping (aligned)
    
#ifdef _WIN32
    void* hFile_;
    void* hMapping_;
#endif
    mutable void* hRead_ = nullptr;  // explicit-read handle (read_handle(); POSIX: fd + 1)
    mutable const char* read_why_ = "small";  // no_read_handle_reason()
#ifndef _WIN32
    // read_handle()'s first ask opens it: the mapped file's identity, and whether it is still to open.
    void open_read_handle() const;
    mutable std::mutex read_open_m_;
    mutable std::atomic<bool> read_lazy_{false};
    uint64_t file_dev_ = 0, file_ino_ = 0;
#endif
    std::atomic<bool> written_{false};  // written_since_mapped()
    // A private mapping: its pages written so far, a bit each from base_ptr_ (admit_private_write).
    mutable std::mutex written_pages_mutex_;
    std::vector<uint64_t> written_pages_;
    std::atomic<bool> fresh_{false};  // take_write_handle: a new shared file, its handle not taken
    bool written_mapped_ = false;     // written_mapped()
    std::shared_ptr<void> mapped_share_;  // its bytes drawn from its call's plan while Mapped (Plan::writes)
    int write_fd_ = -1;  // POSIX: take_write_handle's descriptor, kept from map time for fresh files
    // POSIX keeps no other descriptor (the mapping keeps the file alive; one open fd per object
    // hit the 1,024 limit): only write_fd_ (fresh files past the memory) and the read handle once asked.
    bool private_ = false;
    bool section_ = false;  // a section of an existing file being written (SectionStorage)
    // A private mapping's writes: open once the write gate has passed (make_writable). Windows
    // then maps a second, copy-on-write view and keeps the read-only one (`ro_view_`) until the
    // storage closes: a reader that took its pointer before the gate goes on reading it.
    std::atomic<bool> writable_{true};
    std::mutex writable_mutex_;
    void* ro_view_ = nullptr;
    void make_writable();
    bool unlink_on_close_ = false;
    long unlink_pid_ = 0;  // the process that deletes the file (set_temporary's)
    long owner_pid_ = 0;   // POSIX: the process that mapped a file shared (0: RAM, private, Windows)
    uint64_t fork_generation_ = 0;  // POSIX: the forks this process had made when it mapped it
    bool unlinked_ = false;  // deleted already: POSIX unlinked, Windows delete pending
    bool heap_ = false;  // :memory: storage from the C heap (no mapping)
    size_t heap_bytes_ = 0;  // its size, for the buffer pool (BufferPool.hpp)

    void open_file(bool create_new);
    void close_file();

    struct PendingTag {};
    explicit MemoryMapper(PendingTag);
    MemoryMapper(const std::string& filename, size_t data_size, size_t offset, Open open, bool create_new);
    void realize() const;
    void realize_now() const;
    void realize_values() const;
    std::shared_ptr<MemoryMapper> run_producer() const;   // null when realized meanwhile
    void take_produced(std::shared_ptr<MemoryMapper> src) const;
    void adopt(MemoryMapper& src);  // takes src's storage (src is left empty)
    mutable std::atomic<bool> pending_{false};
    // The preview it is imagined in (core::Plan::Steps), kAlways for imagined's; 0: none. pending_ stays set with it: an
    // access to any other storage costs nothing more.
    static constexpr uint64_t kAlways = UINT64_MAX;
    uint64_t imagined_ = 0;
    std::shared_ptr<void> imagined_hold_;
    uint64_t made_in_;  // the preview it was made in (0: none)
    mutable std::atomic<int> pending_reads_{0};
    mutable std::once_flag realize_once_;
    mutable std::mutex pending_mutex_;  // producer_ and recipe_
    mutable Producer producer_;
    mutable std::shared_ptr<const pycauset::LazyRecipe> recipe_;
};
