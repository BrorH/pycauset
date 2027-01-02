#include <new>
#include <cstdlib>
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/IoLedger.hpp"

#include <bit>
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/PageRange.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/Destination.hpp"
#include "../compute/cpu/Popcount.hpp"  // (popcount_word: no libgcc call in the baseline build)

uint64_t MemoryMapper::next_version() {  // one counter per process (MemoryMapper.hpp)
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_acq_rel) + 1;
}

namespace {
thread_local int g_uninitialized_depth = 0;
}
pycauset::UninitializedStorage::UninitializedStorage() { ++g_uninitialized_depth; }
pycauset::UninitializedStorage::~UninitializedStorage() { --g_uninitialized_depth; }
bool pycauset::UninitializedStorage::active() { return g_uninitialized_depth > 0; }

namespace {
std::atomic<bool> g_fill_new{std::getenv("PYCAUSET_FILL_NEW") != nullptr};
}
void pycauset::UninitializedStorage::fill(bool on) { g_fill_new.store(on, std::memory_order_relaxed); }
// Heap storage of `bytes`: cleared, or as it comes under UninitializedStorage (a pattern in it while the tests ask).
static void* heap_storage(size_t bytes) {
    const bool cleared = !pycauset::UninitializedStorage::active();
    void* const p = pycauset::core::pool_acquire(PYCAUSET_SCRATCH, bytes, cleared);
    if (p == nullptr) throw std::bad_alloc();
    if (!cleared && g_fill_new.load(std::memory_order_relaxed)) std::memset(p, 0xA5, bytes);
    return p;
}

thread_local int g_section_depth = 0;
pycauset::SectionStorage::SectionStorage() { ++g_section_depth; }
pycauset::SectionStorage::~SectionStorage() { --g_section_depth; }
bool pycauset::SectionStorage::active() { return g_section_depth > 0; }

#include <filesystem>
#include <mutex>
#include <unordered_set>
#include <cerrno>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>  // FSCTL_SET_SPARSE
#include <process.h>  // _getpid
#else
#include <sys/mman.h>
#ifdef __GLIBC__
#include <malloc.h>  // malloc_trim
#endif
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <pthread.h>
#include <cstring>
#include <cerrno>
#include <atomic>

#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif
#endif

MemoryMapper::MemoryMapper(pycauset::key::NewBytes, const std::string& filename, size_t data_size)
    : MemoryMapper(filename, data_size, 0, Open::Shared, /*create_new=*/true) {}

MemoryMapper::MemoryMapper(const std::string& filename, size_t data_size, size_t offset, Open open)
    : MemoryMapper(filename == ":memory:" ? throw std::invalid_argument("\":memory:\" is no file to open") : filename,
                   data_size, offset, open, /*create_new=*/false) {}

MemoryMapper::MemoryMapper(const std::string& filename, size_t data_size, size_t offset, Open open, bool create_new)
    : filename_(filename), data_size_(data_size), offset_(offset), mapped_ptr_(nullptr), base_ptr_(nullptr),
#ifdef _WIN32
      hFile_(INVALID_HANDLE_VALUE), hMapping_(nullptr),
#endif
      private_(open == Open::Private),
      section_(open == Open::Section),
      made_in_(pycauset::core::Plan::preview_id()) {
    // How it is written, once, before it is mapped (pre-faulted, or a write handle kept). A section
    // being saved is written explicitly whether or not it fits: it is synced as soon as it is
    // written and not read back, so its mapping's page faults buy nothing (Linux, 1.15 GB: 1.3-1.8 s
    // mapped, 0.87 s explicit; the Windows runner level at 1.15 and 4.1 GB).
    written_mapped_ = create_new && filename_ != ":memory:" &&
                      pycauset::core::Plan::writes(data_size_, mapped_share_) == pycauset::core::Writes::Mapped;
    open_file(create_new);
    if (!heap_ && filename_ != ":memory:") pycauset::core::io_ledger::file_mapped(mapped_ptr_, data_size_);
    if (create_new && filename_ != ":memory:") {
        files_created_counter().fetch_add(data_size_, std::memory_order_relaxed);
        pycauset::core::io_ledger::created(get_data(PYCAUSET_READ), data_size_);
    }
}

void pycauset::core::io_ledger::add_mapped_read_of(const MemoryMapper* storage, uint64_t bytes) {
    mapped_read(storage->get_data(PYCAUSET_READ), std::min<uint64_t>(bytes, storage->get_data_size()));
}

std::atomic<uint64_t>& MemoryMapper::files_created_counter() {
    static std::atomic<uint64_t> bytes{0};
    return bytes;
}

uint64_t MemoryMapper::files_created_bytes() { return files_created_counter().load(std::memory_order_relaxed); }

#ifdef _WIN32
namespace {
// A failed MapViewOfFile, with Windows' reason: ERROR_COMMITMENT_LIMIT (1455) for a copy-on-write
// view past the commit limit (each page of one is charged when it is mapped).
std::string map_view_error(const std::string& file, size_t bytes, DWORD err) {
    std::string msg = "Failed to map view of file " + file + " (" + std::to_string(bytes) + " bytes): Windows error " +
                      std::to_string(err);
    if (err == ERROR_COMMITMENT_LIMIT || err == ERROR_NOT_ENOUGH_MEMORY)
        msg += " (the system's commit limit: a written copy of a loaded file is charged to it; close other "
               "objects or programs, or enlarge the page file)";
    return msg;
}
}  // namespace
#endif

namespace {
long mapper_process_id() {
#ifdef _WIN32
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(getpid());
#endif
}

#ifndef _WIN32
// This process's id and the forks it has made, kept by fork handlers (MemoryMapper::
// shared_with_fork asks them at every write gate: loads, not system calls).
std::atomic<uint64_t> g_fork_generation{0};
std::atomic<long> g_process_id = [] {
    pthread_atfork(nullptr, [] { g_fork_generation.fetch_add(1, std::memory_order_relaxed); },
                   [] { g_process_id.store(static_cast<long>(getpid()), std::memory_order_relaxed); });
    return static_cast<long>(getpid());
}();
#endif

// A new backing file that could not be given its size: the file is closed and removed, and the
// error raised. No room (a full disk, a quota, a size past the file system's limit) is a
// pycauset::storage_error (MemoryError in Python); anything else a runtime_error.
[[noreturn]] void backing_size_failed(const std::string& filename, size_t bytes, bool no_room, const std::string& why) {
    std::error_code ec;
    std::filesystem::remove(pycauset::path_from_utf8(filename), ec);
    const std::string msg = "Could not size the backing file " + filename + " to " + std::to_string(bytes) + " bytes (" +
                            why + "); set_backing_dir can put the files on a disk with more room";
    if (no_room) throw pycauset::storage_error(msg);
    throw std::runtime_error(msg);
}

// The disk reserve: the free space a new backing file must leave on its disk, for the operating
// system (the page file or swap, temporary files) and other programs. A full system disk stops
// the whole machine, not only PyCauset. 5% of the disk, at most 10 GiB.
uint64_t disk_reserve(uint64_t disk_bytes) { return std::min<uint64_t>(disk_bytes / 20, uint64_t{10} << 30); }
std::string disk_reserve_note(uint64_t free_bytes, uint64_t disk_bytes) {
    return std::to_string(free_bytes) + " bytes free, of which " + std::to_string(disk_reserve(disk_bytes)) +
           " are kept free for the system (5% of the disk, at most 10 GiB)";
}

#ifndef _WIN32
// Whether the file system of `fd` has `bytes` free for this user above the disk reserve (true
// when it cannot tell).
bool fits_free_space(int fd, size_t bytes) {
    struct statvfs v;
    if (fstatvfs(fd, &v) != 0) return true;
    const uint64_t free_bytes = static_cast<uint64_t>(v.f_bavail) * v.f_frsize;
    return free_bytes >= bytes + disk_reserve(static_cast<uint64_t>(v.f_blocks) * v.f_frsize);
}
[[noreturn]] void backing_size_failed(int fd, const std::string& filename, size_t bytes, int err) {
    close(fd);
    std::string why = std::strerror(err);
    if (err == ENOSPC) {
        struct statvfs v;
        if (statvfs(pycauset::path_from_utf8(filename).parent_path().c_str(), &v) == 0)
            why += ": " + disk_reserve_note(static_cast<uint64_t>(v.f_bavail) * v.f_frsize,
                                            static_cast<uint64_t>(v.f_blocks) * v.f_frsize);
    }
    backing_size_failed(filename, bytes, err == ENOSPC || err == EDQUOT || err == EFBIG, why);
}
#endif
}  // namespace

namespace {
// Waits for this process's temporaries still being closed (Closer, below), whose space is
// free only once they are; true when there were any. Every check of the disk's room asks it
// before refusing: the file mapping's did and the save's did not, so a save right after `del`
// of large temporaries was refused for lack of room that came back a moment later.
bool drain_closing_temporaries();
bool disk_room(int64_t os_handle, uint64_t& free_bytes, uint64_t& disk_bytes);
}  // namespace

void pycauset::require_disk_room(int64_t os_handle, uint64_t bytes, const std::string& what) {
    for (bool drained = false;; drained = true) {
        uint64_t free_bytes = 0, disk_bytes = 0;
        if (!disk_room(os_handle, free_bytes, disk_bytes)) return;  // cannot tell
        if (free_bytes >= bytes + disk_reserve(disk_bytes)) return;
        if (!drained && drain_closing_temporaries()) continue;
        throw pycauset::storage_error(what + " needs " + std::to_string(bytes) + " bytes and the disk has " +
                                      disk_reserve_note(free_bytes, disk_bytes) + "; refused before anything was written");
    }
}

static std::atomic<bool> g_sparse_files{false};
bool pycauset::set_sparse_files(bool on) { return g_sparse_files.exchange(on); }

void pycauset::require_storage_room(uint64_t bytes, const std::string& what) {
    if (g_sparse_files.load(std::memory_order_relaxed)) return;
    // (The directory is made with its first file: the nearest one that exists is on its disk.)
    std::error_code ec;
    std::filesystem::path dir = get_storage_root();
    while (!dir.empty() && !std::filesystem::exists(dir, ec)) {
        const auto up = dir.parent_path();
        if (up == dir) break;
        dir = up;
    }
    for (bool drained = false;; drained = true) {
        const std::filesystem::space_info sp = std::filesystem::space(dir.empty() ? "." : dir, ec);
        if (ec || sp.capacity == 0) return;  // cannot tell
        if (sp.available >= bytes + disk_reserve(sp.capacity)) return;
        if (!drained && drain_closing_temporaries()) continue;
        throw pycauset::storage_error(what + " would write about " + std::to_string(bytes) +
                                      " bytes of files past the memory into the backing directory " + utf8_of(dir) +
                                      ", and its disk has " + disk_reserve_note(sp.available, sp.capacity) +
                                      "; refused before anything was written (set_backing_dir can put the files on a "
                                      "disk with more room)");
    }
}

namespace {
#ifdef _WIN32
// The free and total bytes of the disk holding the directory `dir`; false when unknown.
bool disk_room_at(const std::wstring& dir, uint64_t& free_bytes, uint64_t& disk_bytes) {
    ULARGE_INTEGER avail{}, disk{};
    if (!GetDiskFreeSpaceExW(dir.empty() ? L"." : dir.c_str(), &avail, &disk, nullptr)) return false;
    free_bytes = avail.QuadPart;
    disk_bytes = disk.QuadPart;
    return true;
}
#endif
// The free and total bytes of the disk holding the open file `os_handle`; false when unknown.
bool disk_room(int64_t os_handle, uint64_t& free_bytes, uint64_t& disk_bytes) {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const DWORD len = GetFinalPathNameByHandleW(reinterpret_cast<HANDLE>(static_cast<intptr_t>(os_handle)), path.data(),
                                                static_cast<DWORD>(path.size()), FILE_NAME_NORMALIZED);
    if (len == 0 || len >= path.size()) return false;
    path.resize(len);
    return disk_room_at(path.substr(0, path.find_last_of(L"\\") + 1), free_bytes, disk_bytes);
#else
    struct statvfs v;
    if (fstatvfs(static_cast<int>(os_handle), &v) != 0) return false;
    free_bytes = static_cast<uint64_t>(v.f_bavail) * v.f_frsize;
    disk_bytes = static_cast<uint64_t>(v.f_blocks) * v.f_frsize;
#endif
    return true;
}
}  // namespace

// This process's live temporary files (MemoryMapper::live_temporary_files): a multiset, as
// adopt() swaps names between two live mappers.
static std::mutex g_live_temp_mutex;
static std::unordered_multiset<std::string>& live_temp_names() {
    static auto* names = new std::unordered_multiset<std::string>();  // never destroyed: mappers outlive statics at exit
    return *names;
}

#ifdef _WIN32
// Marks the file for deletion now (the classic delete disposition): Windows deletes it when its
// last handle closes, the process's own close or the system's at its exit or kill, so a killed
// process leaves nothing, and its written pages are dropped then, not written to the file. A
// POSIX-semantics delete (FILE_DISPOSITION_FLAG_POSIX_SEMANTICS) removed the name at once but
// left a deleted, mapped file whose close wrote every modified page out first (windows-latest:
// a written 6 GiB temporary 24 s to close, 0.36 s with this; benchmarks/temp_close.py). The
// name stays listed until the close, and it cannot be opened by name again (delete pending;
// ReOpenFile of a handle still works: the explicit read and write handles). Windows refuses the
// disposition on a file already mapped: it is set right after CreateFileW (open_file). Deleting
// takes a handle with DELETE access; every open of the file shares delete. False where it
// cannot (a read-only directory): the name then stays for the destructor and sweeps.
static bool mark_delete_pending(HANDLE file) {
    HANDLE d = ReOpenFile(file, DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
    if (d == INVALID_HANDLE_VALUE) return false;
    FILE_DISPOSITION_INFO info{TRUE};
    const bool ok = SetFileInformationByHandle(d, FileDispositionInfo, &info, sizeof(info)) != 0;
    CloseHandle(d);
    return ok;
}
#endif

void MemoryMapper::set_temporary(bool temporary) {
    ensure();
    if (heap_ || private_ || filename_ == ":memory:" || temporary == unlink_on_close_) return;
    if (!temporary && unlinked_) throw std::logic_error("set_temporary(false): the file's name is already removed");
    unlink_on_close_ = temporary;
    unlink_pid_ = temporary ? mapper_process_id() : 0;
    {
        std::lock_guard<std::mutex> lock(g_live_temp_mutex);
        if (temporary) {
            live_temp_names().insert(filename_);
        } else if (auto it = live_temp_names().find(filename_); it != live_temp_names().end()) {
            live_temp_names().erase(it);
        }
    }
    // The mapping holds the data; the name only lets a killed process leave the file behind.
    // A name that cannot be removed (a read-only directory, a file system without POSIX delete)
    // stays for the destructor and sweeps.
#ifndef _WIN32
    if (temporary && ::unlink(filename_.c_str()) == 0) unlinked_ = true;
#else
    // (A new auto-named file was marked in open_file already: mark_delete_pending.)
    if (temporary && !unlinked_ && hFile_ != INVALID_HANDLE_VALUE && mark_delete_pending(hFile_)) unlinked_ = true;
#endif
}

std::vector<std::string> MemoryMapper::live_temporary_files() {
    std::lock_guard<std::mutex> lock(g_live_temp_mutex);
    return std::vector<std::string>(live_temp_names().begin(), live_temp_names().end());
}

MemoryMapper::~MemoryMapper() {
    close_file();
    if (unlink_on_close_) {
        {
            std::lock_guard<std::mutex> lock(g_live_temp_mutex);
            if (auto it = live_temp_names().find(filename_); it != live_temp_names().end()) live_temp_names().erase(it);
        }
        if (!unlinked_ && unlink_pid_ == mapper_process_id()) {
            // A destructor cannot throw: a file another process holds open stays (the exit
            // sweep of the storage directory gets it).
            std::error_code ec;
            std::filesystem::remove(pycauset::path_from_utf8(filename_), ec);
        }
    }
}

void MemoryMapper::bump_version_whole() {
    const bool fresh = fresh_.load(std::memory_order_acquire);
    bump_version();
    if (fresh && !pycauset::core::any_resident(get_data(PYCAUSET_READ), get_data_size())) fresh_.store(true, std::memory_order_release);
}

void* MemoryMapper::get_data(pycauset::key::Raw) {
    ensure_values();
    refuse_previewed_write();
    return mapped_ptr_;
}

const void* MemoryMapper::get_data(pycauset::key::Read) const {
    ensure_values();
    return mapped_ptr_;
}

size_t MemoryMapper::get_data_size() const {
    ensure();
    return data_size_;
}

// ---- Deferred storage (MemoryMapper.hpp)
MemoryMapper::MemoryMapper(PendingTag)
    : filename_(":memory:"), data_size_(0), offset_(0), mapped_ptr_(nullptr), base_ptr_(nullptr)
#ifdef _WIN32
      , hFile_(INVALID_HANDLE_VALUE), hMapping_(nullptr)
#endif
      , made_in_(pycauset::core::Plan::preview_id())
{}

std::shared_ptr<MemoryMapper> MemoryMapper::pending(Producer producer,
                                                    std::shared_ptr<const pycauset::LazyRecipe> recipe) {
    // One allocation (make_shared cannot call the private constructor itself).
    struct Pending : MemoryMapper {
        Pending() : MemoryMapper(PendingTag{}) {}
    };
    std::shared_ptr<MemoryMapper> out = std::make_shared<Pending>();
    out->producer_ = std::move(producer);
    out->recipe_ = std::move(recipe);
    out->pending_.store(true, std::memory_order_release);
    return out;
}

std::shared_ptr<MemoryMapper> MemoryMapper::imagined(size_t bytes, bool in_ram, std::shared_ptr<void> hold) {
    std::shared_ptr<MemoryMapper> out = pending({}, {});
    out->imagine(bytes, in_ram, std::move(hold), kAlways);
    return out;
}

void MemoryMapper::imagine(size_t bytes, bool in_ram, std::shared_ptr<void> hold, uint64_t preview) {
    data_size_ = bytes, heap_ = in_ram;
    imagined_ = preview;
    imagined_hold_ = std::move(hold);
}

bool MemoryMapper::is_imagined() const {
    return imagined_ == kAlways || (imagined_ != 0 && pycauset::core::Plan::preview_id() == imagined_);
}

void MemoryMapper::cache_put(const std::string& key, uint64_t computed_at, std::any value, CacheChecks checks) {
    if (version() != computed_at || pycauset::core::Plan::previews()) return;  // (changed meanwhile)
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (!cache_) cache_.emplace();
    (*cache_)[key] = CacheEntry{computed_at, std::move(value), std::move(checks)};
    has_cache_.store(true, std::memory_order_release);
}

// (Out of line: a read of values there already saves no register for it.)
PYCAUSET_NOINLINE void MemoryMapper::realize_values() const {
    realize();
    refuse_imagined();
}

void MemoryMapper::refuse_previewed_write() const {
    if (const uint64_t id = pycauset::core::Plan::preview_id(); id && made_in_ != id) throw pycauset::core::Plan::Previewed{};
}

void MemoryMapper::refuse_imagined() const {
    if (is_imagined()) throw pycauset::core::Plan::Previewed{};
}

std::shared_ptr<const pycauset::LazyRecipe> MemoryMapper::recipe() const {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    return recipe_;
}

// One process-wide runner, defined here (not in an inline header: one definition in the engine).
static std::atomic<MemoryMapper::Runner> g_realize_runner{nullptr};

void MemoryMapper::set_runner(Runner runner) {
    g_realize_runner.store(runner, std::memory_order_release);
}

bool pycauset::computed_when_read(const std::shared_ptr<MemoryMapper>& storage) { return storage && storage->is_pending(); }

void MemoryMapper::realize() const {
    if (is_imagined()) return;
    if (pycauset::core::Plan::previews()) {
        pycauset::core::Plan::imagine(*const_cast<MemoryMapper*>(this), [this] { realize_now(); });
        return;
    }
    // The recipe's notice first, on this thread and outside the runner (a causal matrix of points
    // announces building its bits: RelationMatrix.hpp); it may stop the computation.
    if (const auto r = recipe(); r && is_pending()) r->before_realize();
    if (const Runner run = g_realize_runner.load(std::memory_order_acquire)) {
        run([this] { realize_now(); });
        return;
    }
    realize_now();
}

std::shared_ptr<MemoryMapper> MemoryMapper::run_producer() const {
    Producer produce;
    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        produce = producer_;
    }
    if (!produce) return nullptr;  // realized meanwhile
    // (The user's lazy result, not the storage of the operation that reads it: MemoryPlan.hpp.)
    const pycauset::core::Plan::Outside user_storage;
    std::shared_ptr<MemoryMapper> src = produce();  // may throw: then still pending
    if (!src || src.get() == this) throw std::logic_error("deferred storage: the producer returned no storage");
    return src;
}

void MemoryMapper::take_produced(std::shared_ptr<MemoryMapper> src) const {
    if (!src) throw std::logic_error("deferred storage: no storage to take");
    src->refuse_imagined();
    // Adopting takes the storage away from src: it must be src's alone (a cached result's
    // clone shares its storage with the cache entry).
    if (src.use_count() > 1) throw std::logic_error("deferred storage: the produced storage is shared");
    // The object is not const (only this accessor is): the storage is filled in once.
    auto* self = const_cast<MemoryMapper*>(this);
    src->ensure();
    self->data_size_ = 0, self->heap_ = false;  // (a preview's: imagine)
    self->adopt(*src);
    // The derived values the producer measured while writing (a sum's extremes) are this
    // storage's: the values are the same (realizing does not bump the version).
    for (auto& [key, value] : src->cache_snapshot()) self->cache_put(key, self->version(), std::move(value));
    if (const auto r = recipe()) r->realized(*self);
    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        producer_ = nullptr;
        recipe_.reset();  // the operands go
    }
    pending_.store(false, std::memory_order_release);
}

std::shared_ptr<MemoryMapper> MemoryMapper::produce() const {
    if (!is_pending()) return nullptr;
    if (const auto r = recipe()) r->before_realize();
    std::shared_ptr<MemoryMapper> out;
    if (const Runner run = g_realize_runner.load(std::memory_order_acquire)) run([&] { out = run_producer(); });
    else out = run_producer();
    return out;
}

void MemoryMapper::fulfil(std::shared_ptr<MemoryMapper> src) const {
    std::call_once(realize_once_, [&] { take_produced(std::move(src)); });
}

void MemoryMapper::realize_now() const {
    std::call_once(realize_once_, [this] {
        // Nor is it the destination of that operation: a lazy operand of `A += B @ C` computed
        // inside the sum is not written into A.
        const pycauset::core::Destination::Aside not_the_destination;
        take_produced(run_producer());
    });
}

bool MemoryMapper::shared_with_fork() const {
#ifdef _WIN32
    return false;  // (no fork)
#else
    ensure();
    return owner_pid_ != 0 && (owner_pid_ != g_process_id.load(std::memory_order_relaxed) ||
                               fork_generation_ != g_fork_generation.load(std::memory_order_relaxed));
#endif
}

void MemoryMapper::adopt(MemoryMapper& src) {
    std::swap(filename_, src.filename_);
    std::swap(data_size_, src.data_size_);
    std::swap(offset_, src.offset_);
    std::swap(mapped_ptr_, src.mapped_ptr_);
    std::swap(base_ptr_, src.base_ptr_);
#ifdef _WIN32
    std::swap(hFile_, src.hFile_);
    std::swap(hMapping_, src.hMapping_);
#endif
    std::swap(private_, src.private_);
    writable_.store(src.writable_.exchange(writable_.load()));
    std::swap(ro_view_, src.ro_view_);
    std::swap(unlink_on_close_, src.unlink_on_close_);
    std::swap(unlink_pid_, src.unlink_pid_);
    std::swap(owner_pid_, src.owner_pid_);
    std::swap(fork_generation_, src.fork_generation_);
    std::swap(unlinked_, src.unlinked_);
    std::swap(heap_, src.heap_);
    std::swap(heap_bytes_, src.heap_bytes_);
    std::swap(hRead_, src.hRead_);
    std::swap(read_why_, src.read_why_);
#ifndef _WIN32
    read_lazy_.store(src.read_lazy_.exchange(read_lazy_.load()));
    std::swap(file_dev_, src.file_dev_);
    std::swap(file_ino_, src.file_ino_);
#endif
    std::swap(write_fd_, src.write_fd_);
    std::swap(written_mapped_, src.written_mapped_);
    std::swap(mapped_share_, src.mapped_share_);
    fresh_.store(src.fresh_.exchange(fresh_.load()));
    written_.store(src.written_.exchange(written_.load()));
    {
        std::scoped_lock lock(written_pages_mutex_, src.written_pages_mutex_);
        written_pages_.swap(src.written_pages_);
    }
}

// The write gate's first pass over a private mapping: its writes become possible (copies of
// the pages they touch; the file never changes). POSIX: the MAP_PRIVATE mapping is made
// writable in place. Windows: a copy-on-write view of the same section, charged to the commit
// limit now, beside the read-only one (kept until the storage closes, for readers that took its
// pointer before the gate).
void MemoryMapper::make_writable() {
    std::lock_guard<std::mutex> lock(writable_mutex_);
    if (writable_.load(std::memory_order_acquire) || !base_ptr_) return;
    const size_t adjustment = static_cast<size_t>(static_cast<char*>(mapped_ptr_) - static_cast<char*>(base_ptr_));
    const size_t map_size = data_size_ + adjustment;
#ifdef _WIN32
    ULARGE_INTEGER at;
    at.QuadPart = offset_ - adjustment;
    void* view = MapViewOfFile(hMapping_, FILE_MAP_COPY, at.HighPart, at.LowPart, map_size);
    if (view == NULL) throw std::runtime_error(map_view_error(filename_, map_size, GetLastError()));
    // One registration per file range (write_behind_register): the copy-on-write view takes the
    // read-only one's place, whose pages read so far leave the working set now. Both registered,
    // the write-behind counted the file twice (its mapped bytes and the resident parts given).
    // (A reader that took the read-only pointer before the gate still reads through it.)
    ro_view_ = base_ptr_;
    pycauset::core::write_behind_unregister(ro_view_);
    VirtualUnlock(ro_view_, map_size);  // (fails with ERROR_NOT_LOCKED, expected: the documented trim)
    // (So the I/O ledger's: the old view's range, never taken back, cut a later file mapped over it
    // in two, and the bytes past the cut were not counted.)
    pycauset::core::io_ledger::file_unmapped(mapped_ptr_);
    base_ptr_ = view;
    mapped_ptr_ = static_cast<char*>(view) + adjustment;
    pycauset::core::io_ledger::file_mapped(mapped_ptr_, data_size_);
    pycauset::core::write_behind_register(base_ptr_, map_size, false);
#else
    if (mprotect(base_ptr_, map_size, PROT_READ | PROT_WRITE) != 0)
        throw std::runtime_error("mprotect failed: " + std::string(std::strerror(errno)));
#endif
    writable_.store(true, std::memory_order_release);
}

namespace {
// The pages [p0, p1) of a page bitmap: how many are clear, and (mark) set them. Word by word.
uint64_t clear_pages(std::vector<uint64_t>& bits, uint64_t p0, uint64_t p1, bool mark) {
    uint64_t clear = 0;
    while (p0 < p1) {
        const uint64_t w = p0 / 64, b = p0 % 64, n = std::min<uint64_t>(64 - b, p1 - p0);
        const uint64_t m = pycauset::low_bits(n) << b;
        clear += pycauset::cpu_detail::popcount_word(~bits[w] & m);
        if (mark) bits[w] |= m;
        p0 += n;
    }
    return clear;
}

// Each run's pages, counted from the view's base (`lead`: the data's offset in it), to f(p0, p1).
template <typename F>
void each_page_range(std::span<const WriteRun> runs, uint64_t lead, uint64_t limit, uint64_t page, F&& f) {
    for (const WriteRun& r : runs) {
        if (r.bytes == 0) continue;
        for (uint64_t k = 0; k < r.count; ++k) {
            const uint64_t a = lead + r.offset + k * r.stride;
            if (a >= limit) break;
            const uint64_t e = std::min(limit, a + r.bytes);
            f(a / page, (e + page - 1) / page);
        }
    }
}
}  // namespace

bool MemoryMapper::admit_private_write(std::span<const WriteRun> runs) {
    ensure();
    if (!private_ || heap_ || !base_ptr_) return true;
    const uint64_t lead = static_cast<uint64_t>(static_cast<char*>(mapped_ptr_) - static_cast<char*>(base_ptr_));
    const uint64_t page = 4096, limit = data_size_ + lead;
    std::lock_guard<std::mutex> lock(written_pages_mutex_);
    if (written_pages_.empty()) written_pages_.assign(pycauset::words_of((limit + page - 1) / page), 0);
    // Counted before marking: overlapping runs of one call may count a page twice (an upper bound).
    uint64_t pages = 0;
    each_page_range(runs, lead, limit, page, [&](uint64_t p0, uint64_t p1) { pages += clear_pages(written_pages_, p0, p1, false); });
    if (pages == 0) return true;
#ifdef _WIN32
    // The view's whole commit is charged at its first write and counted in the process's private
    // memory from then on (the budget's own figure there): that write needs room for all of it,
    // the later ones nothing more. Page-granular charging needs a view per written range (A13's
    // Windows half, not done).
    if (!writable_.load(std::memory_order_acquire) && !pycauset::core::budget::fits(limit)) return false;
#else
    if (!pycauset::core::budget::fits(std::min(pages * page, limit))) return false;
#endif
    each_page_range(runs, lead, limit, page, [&](uint64_t p0, uint64_t p1) { clear_pages(written_pages_, p0, p1, true); });
    return true;
}

bool MemoryMapper::flush_for_reads() const {
    ensure();
    if (heap_ || private_ || !base_ptr_) return true;
    return pycauset::core::flush_view_for_reads(base_ptr_);
}

void* MemoryMapper::take_write_handle() {
    ensure();
    if (heap_ || private_ || !base_ptr_ || data_size_ < pycauset::core::explicit_read_min_bytes()) return nullptr;
    if (!fresh_.exchange(false, std::memory_order_acq_rel)) return nullptr;
#ifdef _WIN32
    // Direct writes need requests and buffers in whole 4 KiB units (RangeWriter's), as the reads do.
    FILE_STORAGE_INFO info{};
    if (!GetFileInformationByHandleEx(hFile_, FileStorageInfo, &info, sizeof(info)) || info.LogicalBytesPerSector > 4096 ||
        info.PhysicalBytesPerSectorForPerformance > 4096)
        return nullptr;
    HANDLE h = ReOpenFile(hFile_, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH);
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    // The file becomes sparse now, as the sink starts writing it whole. A plain file sized with
    // SetEndOfFile keeps its valid data at its first bytes, and NTFS writes zeros over the whole
    // gap below the first write past them, synchronously: one 4 KiB write at the end of a fresh
    // 4 GiB file took 1.7-3.7 s, and a result cost up to 1.5x its size in writes (PC, 2026-12-23,
    // vdl_probe.py; catalog 537, 580, 594). Marked sparse after sizing, the same write takes 0.00 s,
    // and the sink's writers may go in any order (RangeWriter's kWriters).
    // The open's room check still holds at this point: marking sparse keeps the reserved clusters
    // (probe H, PC: free space unchanged). The first write past the valid data gives back the
    // clusters not written; from then on another writer taking the disk's room makes one of this
    // sink's writes fail (ERROR_DISK_FULL: an io_error, OSError in Python; the result is dropped).
    // A write through the mapping into a hole of a sparse file on a full disk is not an error but
    // an access violation that ends the process (0xC0000006: probe G, CI run 51309981696), so no
    // byte of this file is written through the mapping over a cluster that was not allocated
    // first: the data's partial first and last 4 KiB units (the sink writes them through the
    // mapping, RangeWriter::write) are allocated here, by one cached write each of their bytes
    // (cached writes and the mapping see the same pages); the sink writes every other unit
    // through `h` first (a spilled stripe and one no piece reached too: RangeWriter::spill, finish).
    // A file system without sparse files (FAT, exFAT) keeps the mapped route.
    DWORD ret = 0;
    if (!DeviceIoControl(hFile_, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr)) {
        CloseHandle(h);
        return nullptr;
    }
    constexpr uint64_t unit = 4096;
    const uint64_t a = offset_, b = offset_ + data_size_;
    const auto allocate = [&](uint64_t x0, uint64_t x1) {  // file bytes [x0, x1), inside one unit
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(x0 & 0xFFFFFFFFu);
        ov.OffsetHigh = static_cast<DWORD>(x0 >> 32);
        DWORD done = 0;
        const auto len = static_cast<DWORD>(x1 - x0);
        if (WriteFile(hFile_, static_cast<const char*>(mapped_ptr_) - (a - x0), len, &done, &ov) && done == len) return;
        const DWORD err = GetLastError();
        CloseHandle(h);
        throw pycauset::io_error("explicit write: allocating file bytes " + std::to_string(x0) + "-" + std::to_string(x1) +
                                 " of " + filename_ + " failed (Windows error " + std::to_string(err) + ")");
    };
    const uint64_t a1 = std::min(b, (a + unit - 1) / unit * unit), b0 = std::max(a1, b / unit * unit);
    if (a % unit) allocate(a / unit * unit, a1);
    if (b0 < b) allocate(b0, b);
    return h;
#else
    if (write_fd_ < 0) return nullptr;
    const int fd = write_fd_;
    write_fd_ = -1;
    return reinterpret_cast<void*>(static_cast<intptr_t>(fd) + 1);
#endif
}

void* MemoryMapper::write_over_handle() const {
    ensure();
    if (heap_ || private_ || !base_ptr_ || data_size_ < pycauset::core::explicit_read_min_bytes()) return nullptr;
#ifdef _WIN32
    HANDLE h = nullptr;
    const HANDLE me = GetCurrentProcess();
    return DuplicateHandle(me, hFile_, me, &h, 0, FALSE, DUPLICATE_SAME_ACCESS) ? h : nullptr;
#else
    void* const read = read_handle();
    if (!read) return nullptr;
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(read)) - 1;
    if ((fcntl(fd, F_GETFL) & O_ACCMODE) != O_RDWR) return nullptr;
    const int own = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    return own >= 0 ? reinterpret_cast<void*>(static_cast<intptr_t>(own) + 1) : nullptr;
#endif
}

void* MemoryMapper::cached_write_handle() const {
#ifdef _WIN32
    return hFile_ == INVALID_HANDLE_VALUE ? nullptr : hFile_;
#else
    return nullptr;
#endif
}

void MemoryMapper::release_write_handle(void* handle) {
    if (!handle) return;
#ifdef _WIN32
    CloseHandle(static_cast<HANDLE>(handle));
#else
    close(static_cast<int>(reinterpret_cast<intptr_t>(handle)) - 1);
#endif
}

uint64_t MemoryMapper::resident_data_bytes() const {
    ensure();
    if (heap_ || !base_ptr_) return 0;
    const uint64_t keep = pycauset::core::write_behind_keep(base_ptr_);
    const uint64_t lead = static_cast<uint64_t>(static_cast<const char*>(mapped_ptr_) - static_cast<const char*>(base_ptr_));
    return keep > lead ? std::min<uint64_t>(keep - lead, data_size_) : 0;
}

// A NumPy file opened at an array's payload (`load_npy` / `load_npz` map the array's bytes,
// copy-on-write, instead of copying them): a .npy (NumPy's magic) or a .npz (a zip archive whose
// member is stored uncompressed), and an offset past the 64 bytes read here (NumPy pads its
// header to a multiple of 64). Its header is NumPy's, read by the caller.
static bool npy_payload(const char* magic, size_t offset) {
    return (std::memcmp(magic, "\x93NUMPY", 6) == 0 || std::memcmp(magic, "PK\x03\x04", 4) == 0) && offset >= 64;
}

// mmap offsets must be multiples of this (MapViewOfFile: the allocation granularity).
// Read once: every new storage asks, RAM storage included, and GetSystemInfo is two system
// calls (a sixth of `v + v` on 4-element vectors on Windows).
static size_t get_granularity() {
    static const size_t granularity = [] {
#ifdef _WIN32
        SYSTEM_INFO sysInfo;
        GetSystemInfo(&sysInfo);
        return static_cast<size_t>(sysInfo.dwAllocationGranularity);
#else
        return static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
#endif
    }();
    return granularity;
}

namespace {
// Closing a large temporary still takes a while: Windows unmaps and drops its pages in
// CloseHandle (a written 6 GiB delete-pending file 0.36 s on windows-latest; it was 24 s while a
// POSIX-semantics delete made the close write every modified page out first:
// mark_delete_pending), and Linux gives a deleted file's page cache back in the last munmap
// (a 3.6 GB temporary: 1.5 s on its own, 4-20 s while the disk is busy). So `del` of a large
// result, and Ctrl-C of an operation that had made one (the temporary freed as the exception
// unwinds), waited for it on the caller's thread. A temporary of kAsyncCloseBytes or more
// (marked for deletion: no one can open it by name again) is closed on a thread of its own and `del`
// returns at once. At most kMaxPendingCloses wait; past that the caller closes its own (the disk
// is the limit either way). A new file that finds too little free space waits for them first
// (drain_closing_temporaries).
constexpr uint64_t kAsyncCloseBytes = uint64_t{64} << 20;
constexpr size_t kMaxPendingCloses = 4;
#ifdef _WIN32
struct PendingClose {
    void* view;
    HANDLE read, mapping, file;
    uint64_t resident;  // its pages in memory when offered (held in the budget until closed)
};
void close_now(const PendingClose& c) {
    if (c.view) UnmapViewOfFile(c.view);
    if (c.read) CloseHandle(c.read);
    if (c.mapping) CloseHandle(c.mapping);
    if (c.file != INVALID_HANDLE_VALUE) CloseHandle(c.file);
}
#else
struct PendingClose {
    void* view;
    size_t bytes;
    uint64_t resident;  // its pages in memory when offered (held in the budget until closed)
};
void close_now(const PendingClose& c) {
    if (c.view) munmap(c.view, c.bytes);
}
#endif
struct Closer {
    std::mutex m;
    std::condition_variable work, idle;
    std::deque<PendingClose> queue;
    size_t busy = 0;
    uint64_t holding = 0;  // the pending closes' resident bytes (budget::Held::closing)
    // The thread is the process's that made it: in a forked child (no such thread, perhaps a
    // mutex held at the fork) every close is the caller's own.
    const decltype(mapper_process_id()) pid = mapper_process_id();
    Closer() {
        std::thread([this] {
            pycauset::core::Plan::serve_only();
            for (;;) {
                PendingClose c;
                {
                    std::unique_lock<std::mutex> lk(m);
                    work.wait(lk, [&] { return !queue.empty(); });
                    c = queue.front();
                    queue.pop_front();
                    ++busy;
                }
                close_now(c);
                {
                    std::lock_guard<std::mutex> lk(m);
                    --busy;
                    holding -= c.resident;
                    pycauset::core::budget::hold(pycauset::core::budget::Held::closing, holding);
                }
                idle.notify_all();
            }
        }).detach();
    }
    bool offer(const PendingClose& c) {
        if (mapper_process_id() != pid) return false;
        {
            std::lock_guard<std::mutex> lk(m);
            if (queue.size() + busy >= kMaxPendingCloses) return false;
            queue.push_back(c);
            // Its pages stay in memory until the close: counted as held, so the budget does not
            // see them as free the moment `del` returns.
            holding += c.resident;
            pycauset::core::budget::hold(pycauset::core::budget::Held::closing, holding);
        }
        work.notify_one();
        return true;
    }
    bool pending() {
        if (mapper_process_id() != pid) return false;
        std::lock_guard<std::mutex> lk(m);
        return !queue.empty() || busy != 0;
    }
    void drain() {
        std::unique_lock<std::mutex> lk(m);
        idle.wait(lk, [&] { return queue.empty() && busy == 0; });
    }
};
// Never destroyed: a static destructor that joined the thread at the module's unload would
// deadlock under the loader lock; the process's exit ends the thread and closes what is left.
Closer& closer() {
    static Closer* c = new Closer();
    return *c;
}
bool drain_closing_temporaries() {
    if (!closer().pending()) return false;
    closer().drain();
    return true;
}
}  // namespace

bool pycauset::core::budget::give_back(GiveBack what) {
    if (what == GiveBack::files) {
        if (calls_running()) return false;
        // PyCauset's own mapped file pages (hunt 23: 295 MB of an operand's file left mapped
        // after A.T[p] in a 500 MB cgroup; the next 14 MB export was refused 3 times in 5).
        const bool files = write_behind_give_back();
        if (files) MemoryGovernor::instance().forget_reading();  // (the room is read afresh)
        return files;
    }
    const bool closed = drain_closing_temporaries();
    const bool resident = write_behind_release_resident();
    const size_t pooled = pool_held();
    if (pooled) {
        const size_t limit = pool_limit();
        set_pool_limit(0);  // (frees every block at once; the limit as it was after)
        set_pool_limit(limit);
#ifdef __GLIBC__
        malloc_trim(0);  // (glibc keeps freed heap blocks in the process: given back to the system)
#endif
    }
    if (closed || resident || pooled) MemoryGovernor::instance().forget_reading();  // (the room is read afresh)
    return closed || resident || pooled;
}

#ifdef _WIN32

void MemoryMapper::open_file(bool create_new) {
    if (filename_ == ":memory:") {
        hFile_ = INVALID_HANDLE_VALUE;
        offset_ = 0; // Ignore offset for memory-only
    } else {
        // Ensure directory exists
        const std::filesystem::path path = pycauset::path_from_utf8(filename_);
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }

        DWORD creationDisposition = create_new ? CREATE_ALWAYS : OPEN_EXISTING;

        hFile_ = CreateFileW(
            path.c_str(),
            private_ ? GENERIC_READ : (GENERIC_READ | GENERIC_WRITE),
            // FILE_SHARE_DELETE: a save may rename a new file over one that is mapped here, as on
            // POSIX (the loaded object keeps reading the old file). Without it os.replace raised
            // PermissionError on Windows.
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            NULL,
            creationDisposition,
            FILE_ATTRIBUTE_NORMAL,
            NULL
        );

        if (hFile_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Failed to open file: " + filename_);
        }
        // A new auto-named temporary (StorageUtils: <prefix>_<pid>_<n>.pycauset-tmp) is marked
        // for deletion at once, before it is sized, mapped and computed into: set_temporary,
        // after the mapping, left it unmarked for that time (5 ms for a 200 MB result, 0.45 s
        // with the disk busy), and a process killed then left the file behind. Sizing, mapping,
        // flushing and the explicit read and write handles all work on a delete-pending file.
        if (create_new && filename_.ends_with(".pycauset-tmp") && mark_delete_pending(hFile_)) unlinked_ = true;

        // File Header Logic
        FileHeader header;
        DWORD bytesProcessed = 0;
        
        if (section_) {
            // (A section being written: its file's header comes later.)
        } else if (create_new) {
            std::memcpy(header.magic, "PYCAUSET", 8);
            header.version = 1;
            std::memset(header.reserved, 0, sizeof(header.reserved));
            
            if (!WriteFile(hFile_, &header, sizeof(header), &bytesProcessed, NULL) || bytesProcessed != sizeof(header)) {
                CloseHandle(hFile_);
                throw std::runtime_error("Failed to write file header");
            }
            offset_ += sizeof(FileHeader);
        } else {
            if (!ReadFile(hFile_, &header, sizeof(header), &bytesProcessed, NULL) || bytesProcessed != sizeof(header)) {
                CloseHandle(hFile_);
                throw std::runtime_error("Failed to read file header or file too short");
            }
            if (!npy_payload(header.magic, offset_)) {
                if (std::memcmp(header.magic, "PYCAUSET", 8) != 0) {
                    CloseHandle(hFile_);
                    throw std::runtime_error("Invalid file format (bad magic): " + filename_);
                }
                // Check if it's a Simple Header (all reserved bytes are 0)
                // But only if offset is 0! If caller provided an offset (e.g. 4096 for a snapshot),
                // we trust them and do not skip another header.
                bool is_simple_header = true;
                for (int i = 0; i < 52; ++i) {
                    if (header.reserved[i] != 0) {
                        is_simple_header = false;
                        break;
                    }
                }
                // A container's version is its format revision, checked by container.py.
                if (is_simple_header && header.version != 1) {
                    CloseHandle(hFile_);
                    throw std::runtime_error("Unsupported file version: " + std::to_string(header.version));
                }
            
                if (is_simple_header && offset_ == 0) {
                    offset_ += sizeof(FileHeader);
                } else if (offset_ == 0) {
                    // A container header opened without its payload offset (see the POSIX branch).
                    CloseHandle(hFile_);
                    throw std::runtime_error("Container file opened without a payload offset: " + filename_);
                }
            }
        }
    }

    size_t granularity = get_granularity();
    size_t aligned_offset = (offset_ / granularity) * granularity;
    size_t adjustment = offset_ - aligned_offset;
    size_t map_size = data_size_ + adjustment;

    size_t total_required_size = offset_ + data_size_;
    LARGE_INTEGER liSize;
    liSize.QuadPart = total_required_size;

    if (create_new || section_) {  // (a section: the file extended to its end, as a new file is sized)
        if (hFile_ != INVALID_HANDLE_VALUE) {
            // The free space first: SetEndOfFile refuses a size past NTFS's file limit with
            // ERROR_INVALID_PARAMETER (87), not ERROR_DISK_FULL (causet(n=10**8): 625 TB).
            // The disk reserve is kept free too (disk_reserve). The bytes the file still lacks: a
            // section's file holds the bytes before it already. The file is plain (not sparse):
            // SetEndOfFile reserves its clusters, so a second file is checked against the room
            // this one left. (The explicit write route marks a fresh file sparse when it starts
            // writing it: MemoryMapper::take_write_handle.)
            FILE_STANDARD_INFO held{};
            const uint64_t have = GetFileInformationByHandleEx(hFile_, FileStandardInfo, &held, sizeof(held))
                                      ? static_cast<uint64_t>(held.AllocationSize.QuadPart)
                                      : 0;
            const uint64_t need = total_required_size > have ? total_required_size - have : 0;
            // (By the file's directory, not its handle: a temporary has lost its name already.)
            uint64_t avail = 0, disk = 0;
            const std::wstring dir = pycauset::path_from_utf8(filename_).parent_path().wstring();
            auto too_little = [&] { return disk_room_at(dir, avail, disk) && need + disk_reserve(disk) > avail; };
            // Temporaries still closing (Closer) free their space when done: waited for first.
            const bool sparse = g_sparse_files.load(std::memory_order_relaxed);
            DWORD sparse_ret = 0;
            if (sparse && !DeviceIoControl(hFile_, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &sparse_ret, nullptr)) {
                CloseHandle(hFile_);
                hFile_ = INVALID_HANDLE_VALUE;
                throw std::runtime_error("set_sparse_files: the backing directory's file system has no sparse files");
            }
            bool short_of_space = !sparse && too_little();
            if (short_of_space && drain_closing_temporaries()) short_of_space = too_little();
            if (short_of_space) {
                CloseHandle(hFile_);
                hFile_ = INVALID_HANDLE_VALUE;
                backing_size_failed(filename_, total_required_size, true,
                                    "the disk has " + disk_reserve_note(avail, disk));
            }
            if (!SetFilePointerEx(hFile_, liSize, NULL, FILE_BEGIN)) {
                CloseHandle(hFile_);
                throw std::runtime_error("Failed to set file pointer");
            }
            if (!SetEndOfFile(hFile_)) {
                // In words: it said "Failed to set end of file" (a causal set of n = 10^7 needs
                // 6 TB, more than the disk had).
                const DWORD err = GetLastError();
                CloseHandle(hFile_);
                hFile_ = INVALID_HANDLE_VALUE;
                // ERROR_INVALID_PARAMETER: the only parameter is the size, past the file system's limit.
                const bool full = err == ERROR_DISK_FULL || err == ERROR_HANDLE_DISK_FULL;
                const bool too_big = err == ERROR_INVALID_PARAMETER || err == ERROR_FILE_TOO_LARGE;
                if (section_)  // a save's payload: an OSError, as the POSIX branch's
                    throw pycauset::io_error("Could not extend " + filename_ + " to " +
                                                 std::to_string(total_required_size) + " bytes (Windows error " +
                                                 std::to_string(err) + ")",
                                             full ? ENOSPC : too_big ? EFBIG : 0);
                backing_size_failed(filename_, total_required_size, full || too_big,
                                    full ? std::string("the disk is full")
                                    : too_big ? std::string("past the file system's largest file")
                                              : "Windows error " + std::to_string(err));
            }
            // No SetFileValidData: in an elevated process it marked the new file valid without
            // zeroing it, so the file showed whatever was on the disk (other files' deleted
            // data), and every reader of fresh storage (pc.zeros, results written in part) saw
            // it. NTFS zero-fills on first touch.
        }
    } else {
        if (hFile_ == INVALID_HANDLE_VALUE) {
             if (data_size_ == 0) {
                 throw std::runtime_error("Cannot open existing anonymous mapping without size");
             }
             // For :memory:, total_required_size is just data_size_ (offset is 0)
             liSize.QuadPart = data_size_;
        } else {
            LARGE_INTEGER fileSize;
            if (!GetFileSizeEx(hFile_, &fileSize)) {
                CloseHandle(hFile_);
                throw std::runtime_error("Failed to get file size");
            }
            
            if (data_size_ == 0) {
                // Map from offset to end of file
                if (static_cast<size_t>(fileSize.QuadPart) <= offset_) {
                     CloseHandle(hFile_);
                     throw std::runtime_error("File is too small for offset");
                }
                data_size_ = static_cast<size_t>(fileSize.QuadPart) - offset_;
                // Recalculate map_size if data_size_ changed
                map_size = data_size_ + adjustment;
                liSize.QuadPart = fileSize.QuadPart;
            } else {
                if (static_cast<size_t>(fileSize.QuadPart) < total_required_size) {
                     CloseHandle(hFile_);
                     throw std::runtime_error("File is smaller than expected size");
                }
            }
        }
    }

    if (data_size_ == 0) {
        // Zero-sized mapping requested (e.g. IdentityMatrix).
        // No need to map anything.
        return;
    }

    // Anonymous (:memory:) storage: the C heap, not a pagefile-backed section
    // (CreateFileMappingA(INVALID_HANDLE_VALUE)), which commits a paging-file page on every
    // first write (several ms for an 8 MB result).
    if (hFile_ == INVALID_HANDLE_VALUE) {
        // From the buffer pool (BufferPool.hpp): a recently freed block of the size if there is one.
        base_ptr_ = heap_storage(map_size);
        heap_ = true;
        heap_bytes_ = map_size;
        hMapping_ = NULL;
        mapped_ptr_ = base_ptr_;
        return;
    }
    hMapping_ = CreateFileMappingA(
        hFile_,
        NULL,
        private_ ? PAGE_WRITECOPY : PAGE_READWRITE,
        liSize.HighPart,
        liSize.LowPart,
        NULL
    );

    if (hMapping_ == NULL) {
        if (hFile_ != INVALID_HANDLE_VALUE) CloseHandle(hFile_);
        throw std::runtime_error("Failed to create file mapping");
    }

    ULARGE_INTEGER liOffset;
    liOffset.QuadPart = aligned_offset;

    // A private (copy-on-write) file is mapped read-only until its first write (make_writable).
    base_ptr_ = MapViewOfFile(
        hMapping_,
        private_ ? FILE_MAP_READ : FILE_MAP_ALL_ACCESS,
        liOffset.HighPart,
        liOffset.LowPart,
        map_size
    );

    if (base_ptr_ == NULL) {
        const DWORD err = GetLastError();
        CloseHandle(hMapping_);
        if (hFile_ != INVALID_HANDLE_VALUE) CloseHandle(hFile_);
        throw std::runtime_error(map_view_error(filename_, map_size, err));
    }
    writable_.store(!private_, std::memory_order_release);
    
    mapped_ptr_ = static_cast<char*>(base_ptr_) + adjustment;
    // Pages written or read through the mapping stay in the process until released: the
    // write-behind keeps them from filling the free memory (core/WriteBehind.hpp). A shared
    // mapping's written pages go back to the file, a copy-on-write mapping's to the page file.
    pycauset::core::write_behind_register(base_ptr_, map_size, !private_);
    fresh_.store((create_new || section_) && !private_, std::memory_order_release);  // (take_write_handle)
    // The explicit-read handle (core/ReadRoute.hpp), now, while the file's name is this file.
    // Overlapped (several workers' reads in flight at once: a synchronous handle serializes
    // them), direct (no file-cache work: a cached read of cached pages cost ~1.5 CPU-seconds per
    // GB, taken from the kernels' compute). None: the mapped route.
    if (data_size_ >= pycauset::core::explicit_read_min_bytes()) {
        // Direct reads need requests and buffers in whole sectors: 4 KiB (the stored-rows cursor's unit)
        // covers 512-byte and 4 KiB sectors; a volume with larger ones keeps the mapped route.
        FILE_STORAGE_INFO info{};
        const bool sectors_ok =
            GetFileInformationByHandleEx(hFile_, FileStorageInfo, &info, sizeof(info)) &&
            info.LogicalBytesPerSector <= 4096 && info.PhysicalBytesPerSectorForPerformance <= 4096;
        if (sectors_ok) {
            HANDLE r = ReOpenFile(hFile_, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING);
            hRead_ = r == INVALID_HANDLE_VALUE ? nullptr : r;
            read_why_ = hRead_ ? "" : "reopen failed";
        } else {
            read_why_ = "sector size";
        }
    }
}

void MemoryMapper::close_file() {
    if (!heap_ && mapped_ptr_) pycauset::core::io_ledger::file_unmapped(mapped_ptr_);
    if (heap_) {
        pycauset::core::pool_release(base_ptr_, heap_bytes_);
        base_ptr_ = nullptr;
        mapped_ptr_ = nullptr;
        heap_ = false;
        return;
    }
    if (ro_view_) {  // (unregistered when the copy-on-write view replaced it; before the Closer's
                     // early return, which left it mapped)
        UnmapViewOfFile(ro_view_);
        ro_view_ = nullptr;
    }
    if (base_ptr_ && unlinked_ && data_size_ >= kAsyncCloseBytes) {  // (see Closer)
        pycauset::core::write_behind_unregister(base_ptr_);
        if (closer().offer({base_ptr_, hRead_, hMapping_, hFile_, pycauset::core::resident_bytes(base_ptr_, data_size_)})) {
            base_ptr_ = nullptr;
            mapped_ptr_ = nullptr;
            hRead_ = nullptr;
            hMapping_ = NULL;
            hFile_ = INVALID_HANDLE_VALUE;
            return;
        }
    }
    if (base_ptr_) {
        pycauset::core::write_behind_unregister(base_ptr_);
        // A section being saved is synced next (os.fsync: FlushFileBuffers), which flushes the
        // file's cached data but is documented to need the view's dirty pages flushed first
        // (FlushViewOfFile): a save's mapped bytes reach the disk before the file is renamed.
        if (section_) FlushViewOfFile(base_ptr_, 0);
        UnmapViewOfFile(base_ptr_);
        base_ptr_ = nullptr;
        mapped_ptr_ = nullptr;
    }
    if (hRead_) {
        CloseHandle(hRead_);
        hRead_ = nullptr;
    }
    if (hMapping_) {
        CloseHandle(hMapping_);
        hMapping_ = NULL;
    }
    if (hFile_ != INVALID_HANDLE_VALUE) {
        CloseHandle(hFile_);
        hFile_ = INVALID_HANDLE_VALUE;
    }
}
#else
void MemoryMapper::open_file(bool create_new) {
    int fd = -1;  // closed once mapped: the mapping keeps the file alive
    if (filename_ == ":memory:") {
        // RAM-backed storage is plain private anonymous memory (what malloc uses): no file
        // descriptor, pages faulted lazily on first write, transparent huge pages allowed.
        // The former memfd/shm + MAP_SHARED + MAP_POPULATE path zeroed and faulted every page
        // up front, and shared-memory pages fault slower: allocating a 3000x3000 float64
        // result took 23 ms (NumPy ~8 ms), dominating element-wise ops.
        offset_ = 0;
    } else {
        const std::filesystem::path path = pycauset::path_from_utf8(filename_);
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }

        int flags = (private_ ? O_RDONLY : O_RDWR) | O_CLOEXEC;
        if (create_new) flags |= O_CREAT | O_TRUNC;
        
        fd = open(filename_.c_str(), flags, 0644);
        if (fd == -1) {
            throw std::runtime_error("Failed to open file: " + filename_ + " (" + std::strerror(errno) + ")");
        }
        FileHeader header;
        if (section_) {
            // (A section being written: its file's header comes later.)
        } else if (create_new) {


            std::memcpy(header.magic, "PYCAUSET", 8);
            header.version = 1;
            std::memset(header.reserved, 0, sizeof(header.reserved));
            
            if (write(fd, &header, sizeof(header)) != sizeof(header)) {
                close(fd);
                throw std::runtime_error("Failed to write file header");
            }
            offset_ += sizeof(FileHeader);  // sized below (before mmap, unlike Windows)
        } else {
            if (read(fd, &header, sizeof(header)) != sizeof(header)) {
                close(fd);
                throw std::runtime_error("Failed to read file header or file too short");
            }
            if (!npy_payload(header.magic, offset_)) {
                if (std::memcmp(header.magic, "PYCAUSET", 8) != 0) {
                    close(fd);
                    throw std::runtime_error("Invalid file format (bad magic): " + filename_);
                }
                bool is_simple_header = true;
                for (int i = 0; i < 52; ++i) {
                    if (header.reserved[i] != 0) {
                        is_simple_header = false;
                        break;
                    }
                }
                // A container's version is its format revision, checked by container.py.
                if (is_simple_header && header.version != 1) {
                    close(fd);
                    throw std::runtime_error("Unsupported file version: " + std::to_string(header.version));
                }
            
                if (is_simple_header && offset_ == 0) {
                    offset_ += sizeof(FileHeader);
                } else if (offset_ == 0) {
                    // A container header (non-zero fields after the version) opened without its
                    // payload offset: mapping from byte 0 would read the header as data.
                    close(fd);
                    throw std::runtime_error("Container file opened without a payload offset: " + filename_);
                }
            }
        }
    }

    size_t granularity = get_granularity();
    size_t aligned_offset = (offset_ / granularity) * granularity;
    size_t adjustment = offset_ - aligned_offset;
    size_t map_size = data_size_ + adjustment;

    size_t total_required_size = offset_ + data_size_;

    // File sizing/validation only applies to real files. For :memory:, the shm/memfd
    // in the :memory: branch above is already sized to data_size_ and has no header,
    // so neither the create_new resize nor the load-time fstat checks should run.
    if (filename_ != ":memory:") {
        if (create_new || section_) {  // (a section: the file extended to its end, as a new file is sized)
            if (fd != -1) {
                // Try fallocate first to pre-allocate blocks (avoids fragmentation and some metadata updates)
                // 0 = default mode (allocate and initialize to zero)
                // We could use FALLOC_FL_KEEP_SIZE if we wanted, but we want to set size.
                // Note: fallocate is not standard POSIX, but available on Linux.
                // If it fails (e.g. not supported by FS), fallback to ftruncate.
                // The blocks are reserved, not a sparse size: a sparse file larger than the
                // disk's free space died with SIGBUS at the first write past it.
                // Linux: a check of the free space, then fallocate (ftruncate only where the
                // file system has no fallocate); elsewhere that check and ftruncate.
                // The bytes the file grows by: a section's file already holds what comes before it
                // (a save's header gap, payload and earlier sections).
                struct stat held{};
                const uint64_t had = section_ && fstat(fd, &held) == 0 ? static_cast<uint64_t>(held.st_size) : 0;
                const uint64_t grows = total_required_size > had ? total_required_size - had : 0;
                const auto size_failed = [this](int f, size_t bytes, int err) { backing_size_failed(f, filename_, bytes, err); };
                // A section (a save's payload) that the file system refused to extend: the write
                // into the user's file failed, an OSError with the system's errno (the reserve's
                // check above stays MemoryError, as for every new file).
                const auto extend_failed = [&](int f, size_t bytes, int err) {
                    if (!section_) size_failed(f, bytes, err);
                    close(f);
                    throw pycauset::io_error("Could not extend " + filename_ + " to " + std::to_string(bytes) +
                                             " bytes (" + std::strerror(err) + ")", err);
                };
#ifdef __linux__
                // The free space is checked first: fallocate of more than the disk holds
                // reserved every free block before it failed, so for a moment any other
                // writer to that disk got ENOSPC, and the error then counted 0 bytes free.
                const bool sparse = g_sparse_files.load(std::memory_order_relaxed);
                if (!sparse && !fits_free_space(fd, grows)) drain_closing_temporaries();
                if (!sparse && !fits_free_space(fd, grows)) size_failed(fd, total_required_size, ENOSPC);
                int rc = 0;
                if (sparse) {  // (sized, no blocks)
                    if (ftruncate(fd, total_required_size) == -1) extend_failed(fd, total_required_size, errno);
                } else {
                    do rc = fallocate(fd, 0, 0, total_required_size); while (rc != 0 && errno == EINTR);
                }
                if (rc != 0) {
                    const int err = errno;
                    if (err != EOPNOTSUPP && err != ENOSYS) extend_failed(fd, total_required_size, err);
                    if (ftruncate(fd, total_required_size) == -1) extend_failed(fd, total_required_size, errno);
                }
#else
                const bool sparse = g_sparse_files.load(std::memory_order_relaxed);
                if (!sparse && !fits_free_space(fd, grows)) drain_closing_temporaries();
                if (!sparse && !fits_free_space(fd, grows)) size_failed(fd, total_required_size, ENOSPC);
                if (ftruncate(fd, total_required_size) == -1) extend_failed(fd, total_required_size, errno);
#endif
            }
        } else {
            if (fd != -1) {
                struct stat st;
                if (fstat(fd, &st) == -1) {
                    close(fd);
                    throw std::runtime_error("Failed to stat file");
                }
                
                if (data_size_ == 0) {
                    if (static_cast<size_t>(st.st_size) <= offset_) {
                        close(fd);
                        throw std::runtime_error("File too small for offset");
                    }
                    data_size_ = static_cast<size_t>(st.st_size) - offset_;
                    // Recalculate map_size
                    map_size = data_size_ + adjustment;
                } else {
                    if (static_cast<size_t>(st.st_size) < total_required_size) {
                        close(fd);
                        throw std::runtime_error("File smaller than expected");
                    }
                }
            } else {
                 if (data_size_ == 0) throw std::runtime_error("Anonymous mapping requires size");
            }
        }
    }

    const bool anonymous = (filename_ == ":memory:");
    int map_flags = anonymous ? (MAP_PRIVATE | MAP_ANONYMOUS) : (private_ ? MAP_PRIVATE : MAP_SHARED);

    // mmap with length 0 is invalid (EINVAL).
    if (map_size == 0) {
        if (fd != -1) close(fd);
        return;
    }

    // RAM objects come from the buffer pool: small ones from the C heap (no mmap + munmap per
    // result, ~20 us for a 4 x 4), large ones the system's pages, reused after a free instead of
    // page-faulting a fresh mapping on every result (an 8 MB element-wise result spent ~0.8 ms in
    // page faults, more than the arithmetic).
    if (anonymous) {
        // From the buffer pool (BufferPool.hpp): a recently freed block of the size if there is one,
        // whose pages are already set up (a fresh one faults each page on first write).
        base_ptr_ = heap_storage(map_size);
        heap_ = true;
        heap_bytes_ = map_size;
        mapped_ptr_ = base_ptr_;
#ifdef __linux__
        // Blocks of 32 MiB and more (reused least: the pool keeps at most half its limit per
        // block, and few of a size): ask for transparent huge pages, as
        // NumPy does, so writing them takes a fault per 2 MiB instead of per 4 KiB (a
        // 2048^2 import 7.5 -> 3-5 ms, `C + D` 7.5 -> 2-5 ms). Reused smaller blocks fault no
        // more and gained nothing from the hint (1024^2 `A + B` got slower with it). A
        // first-call slowdown blamed on the hint did not reproduce (A/B).
        if (map_size >= (size_t{32} << 20)) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(base_ptr_);
            const uintptr_t a = (p + 4095) & ~uintptr_t{4095};
            madvise(reinterpret_cast<void*>(a), map_size - (a - p), MADV_HUGEPAGE);
        }
#endif
        return;
    }

#ifdef __linux__
    // A new file is about to be written: pre-fault it, if its plan writes it through the mapping
    // (it fits in RAM). A file larger than RAM would be faulted in whole and push the operands out
    // before the first tile is computed.
    // (Not with every fresh file written explicitly, the tests' mode: its pages are in memory
    // then, and a fresh storage is one with none: bump_version_whole.)
    if (create_new && written_mapped_ && pycauset::core::explicit_writes_mode() != pycauset::core::ExplicitWrites::Always) {
        map_flags |= MAP_POPULATE;
    }
#endif

    // (A private file read-only until its first write: make_writable.) MAP_NORESERVE: the
    // kernel's default overcommit heuristic charges a writable private mapping's whole length
    // to the commit limit when it becomes writable, so with no swap a file larger than the RAM
    // could not be written to (543: "mprotect failed: Cannot allocate memory"); its copied
    // pages are charged as they are written instead.
    if (private_) map_flags |= MAP_NORESERVE;
    base_ptr_ = mmap(NULL, map_size, private_ ? PROT_READ : PROT_READ | PROT_WRITE, map_flags, anonymous ? -1 : fd,
                     aligned_offset);
    if (!private_) {
        owner_pid_ = g_process_id.load(std::memory_order_relaxed);
        fork_generation_ = g_fork_generation.load(std::memory_order_relaxed);
    }
    writable_.store(!private_, std::memory_order_release);
#ifdef __linux__
    // No MADV_HUGEPAGE for anonymous file-less mappings here: RAM objects come from the pool
    // above (which marks blocks of 32 MiB and more); file mappings are page cache.
#endif
    
    const int mmap_errno = errno;
    // A fresh result its plan writes explicitly keeps a descriptor for those writes (take_write_handle);
    // every other file keeps none (one per object hit the 1,024 limit).
    if (base_ptr_ != MAP_FAILED && !anonymous && !private_ && (create_new || section_) &&
        data_size_ >= pycauset::core::explicit_read_min_bytes() &&
        pycauset::core::explicit_writes_mode() != pycauset::core::ExplicitWrites::Off &&
        (pycauset::core::explicit_writes_mode() == pycauset::core::ExplicitWrites::Always ||
         !written_mapped_)) {
        write_fd_ = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        fresh_.store(write_fd_ >= 0, std::memory_order_release);
    }
    // The explicit-read descriptor (core/ReadRoute.hpp), so that every such file has one, as on
    // Windows, whatever fitted when it was mapped (E4 site 28: Linux kept one only for a file past
    // the memory when mapped, so a result mapped while it fit was read through the mapping later
    // and explicitly on Windows). A duplicate of the mapping's now for a file that does not fit
    // (or mode Always); for one that fits, opened by name on its first use (read_handle(): one
    // descriptor per object hit the 1,024 limit), and kept only if it is the mapped file still
    // (its identity taken now: a save may rename another file over the name, and the mapping goes
    // on reading the old one; that file is then read through the mapping). Plain reads through the
    // file cache, coherent with MAP_SHARED (no flush), not O_DIRECT (measured: P16 in perf.md).
    if (base_ptr_ != MAP_FAILED && !anonymous && data_size_ >= pycauset::core::explicit_read_min_bytes()) {
        struct stat id{};
        if (pycauset::core::explicit_reads_mode() == pycauset::core::ExplicitReads::Always ||
            !pycauset::core::budget::fits(map_size)) {
            const int r = fcntl(fd, F_DUPFD_CLOEXEC, 0);
            hRead_ = r >= 0 ? reinterpret_cast<void*>(static_cast<intptr_t>(r) + 1) : nullptr;
            read_why_ = hRead_ ? "" : "reopen failed";
        } else if (fstat(fd, &id) == 0) {
            file_dev_ = static_cast<uint64_t>(id.st_dev), file_ino_ = static_cast<uint64_t>(id.st_ino);
            read_lazy_.store(true);
            read_why_ = "";
        } else {
            read_why_ = "reopen failed";
        }
    }
    close(fd);
    if (base_ptr_ == MAP_FAILED) {
        base_ptr_ = nullptr;
        throw std::runtime_error("mmap failed: " + std::string(std::strerror(mmap_errno)));
    }

    mapped_ptr_ = static_cast<char*>(base_ptr_) + adjustment;
    // Every file mapping registers, once, as on Windows (see there): a shared one as writable, a
    // copy-on-write one (an opened file) to be released only. Linux registered shared ones only,
    // so an opened file's resident pages, outside the available figure (MemoryGovernor), were
    // never given back by the passes and never counted in the files still to come.
    if (!anonymous) pycauset::core::write_behind_register(base_ptr_, map_size, !private_);
}

void MemoryMapper::open_read_handle() const {
    std::lock_guard<std::mutex> lock(read_open_m_);
    if (!read_lazy_.load()) return;
    // By name (the mapping's descriptor was closed: one per object hit the 1,024 limit), checked
    // to be the mapped file still. Plain reads through the file cache, coherent with MAP_SHARED
    // (no flush), not O_DIRECT (measured: P16 in the week plan's perf.md).
    const int r = open(filename_.c_str(), (private_ ? O_RDONLY : O_RDWR) | O_CLOEXEC);  // (a shared file: write_over_handle's too)
    struct stat id{};
    if (r >= 0 && fstat(r, &id) == 0 && static_cast<uint64_t>(id.st_dev) == file_dev_ &&
        static_cast<uint64_t>(id.st_ino) == file_ino_) {
        hRead_ = reinterpret_cast<void*>(static_cast<intptr_t>(r) + 1);
    } else {
        if (r >= 0) close(r);
        read_why_ = r >= 0 ? "renamed since mapped" : "reopen failed";
    }
    read_lazy_.store(false, std::memory_order_release);  // (after hRead_: a reader that sees false sees it)
}

void MemoryMapper::close_file() {
    if (!heap_ && mapped_ptr_) pycauset::core::io_ledger::file_unmapped(mapped_ptr_);
    if (heap_) {
        pycauset::core::pool_release(base_ptr_, heap_bytes_);
        base_ptr_ = nullptr;
        mapped_ptr_ = nullptr;
        heap_ = false;
        return;
    }
    if (write_fd_ >= 0) {
        close(write_fd_);
        write_fd_ = -1;
    }
    if (hRead_) {
        close(static_cast<int>(reinterpret_cast<intptr_t>(hRead_)) - 1);
        hRead_ = nullptr;
    }
    read_lazy_.store(false);
    if (base_ptr_) {
        const size_t granularity = get_granularity();
        const size_t adjustment = offset_ - (offset_ / granularity) * granularity;
        pycauset::core::write_behind_unregister(base_ptr_);
        // A temporary (deleted, or deleted by the destructor right after this) of
        // kAsyncCloseBytes or more is unmapped on the closer's thread (see Closer).
        const bool temporary = unlinked_ || unlink_on_close_;
        if (!(temporary && data_size_ >= kAsyncCloseBytes && closer().offer({base_ptr_, data_size_ + adjustment, pycauset::core::resident_bytes(base_ptr_, data_size_ + adjustment)})))
            munmap(base_ptr_, data_size_ + adjustment);
        base_ptr_ = nullptr;
        mapped_ptr_ = nullptr;
    }
}
#endif

