#pragma once

#include <cstdint>
#include <atomic>
#include <optional>
#include <string>

namespace pycauset {
namespace core {

/**
 * @brief The machine's memory readings and the memory pressure: available RAM, the safety
 * margin (the reserve) and how short of memory the machine is. The memory budget
 * (MemoryBudget.hpp) turns them into the one figure placement and kernels ask.
 *
 * A new object is placed in RAM while the budget has room for it, otherwise in a
 * memory-mapped file. Objects are never moved to disk later: kernels hold raw pointers
 * into their operands' storage. No registry: the OS's available-RAM figure already
 * counts what PyCauset holds.
 */
// Linux cgroup memory limit of this process: the tightest (limit, usage) pair over its cgroup
// and the cgroups above it, v2 (memory.max / memory.current) or v1 (memory.limit_in_bytes /
// memory.usage_in_bytes). None when there is no limit. Containers, Kubernetes and Slurm limit
// memory this way while /proc/meminfo shows the host. The roots are
// parameters for tests.
struct CgroupMemory {
    uint64_t limit;
    uint64_t usage;            // less the clean page cache (counted as room)
    uint64_t reclaimable = 0;  // that clean page cache (file pages less dirty and writeback)
    uint64_t unclean = 0;      // the dirty and under-writeback file pages (in the usage)
};
std::optional<CgroupMemory> read_cgroup_memory(const std::string& self_cgroup_file = "/proc/self/cgroup",
                                               const std::string& cgroup_root = "/sys/fs/cgroup");

// How tight memory is, by the operating system's own measure (MEMORY_SAFETY.md 3.1):
// none: plenty; rising: getting short (do not take more: no resident growth, files for new
// objects); high: short (give memory back, writers wait while PyCauset is what grows).
enum class MemoryPressure : int { none = 0, rising = 1, high = 2 };

// One reading of the machine's memory and of PyCauset's own share of it.
struct PressureReading {
    MemoryPressure level = MemoryPressure::none;
    uint64_t total = 0;          // RAM the process may use (a cgroup's limit included)
    uint64_t available = 0;      // physical memory free for more pages: the OS's available figure
                                 // (the cgroup's room, if tighter), PyCauset's own resident file
                                 // pages outside it on every system (get_available_system_ram)
    uint64_t commit_room = 0;    // memory free for more private allocations: Windows' commit room
                                 // too (at most `available`); `available` elsewhere
    uint64_t floor = 0;          // below it the level is high: the reserve, or the OS's own low level
    uint64_t system_dirty = 0;   // unwritten file data of the machine (Linux Dirty + Writeback,
                                 // Windows the modified page list); 0 when unknown
    double stall = -1;           // share of the last interval some task waited for memory (Linux
                                 // PSI "some", smoothed); -1 without PSI
    double full_stall = -1;      // the same for "full" (every task waited)
    bool os_low = false;         // Windows: the OS's low-memory notification is signalled
    uint64_t process_private = 0;  // PyCauset's process: private (anonymous) resident bytes
                                   // (Linux statm's resident less shared; Windows the private
                                   // working set)
    uint64_t process_file_resident = 0;  // PyCauset's process: resident pages of mapped files, the
                                         // shared rest of its resident set (outside `available`;
                                         // 0 on macOS, no reading)
};

// The process's private memory now (the memory account's check: MEMORY_PLAN.md §10 step 1).
// `committed`: what the OS charges the process for it (Windows PrivateUsage, the commit charge,
// which counts committed pages never touched; Linux RssAnon: Linux charges a page when it is
// touched). `resident`: what of it is in RAM (Windows the private working set; Linux RssAnon).
// 0 where the OS gives no figure (macOS).
struct ProcessPrivate {
    uint64_t committed = 0, resident = 0;
};
ProcessPrivate read_process_private();

// Parses one PSI file ("some avg10=.. avg60=.. avg300=.. total=N" and a "full" line): the two
// totals in microseconds. False when the file is missing or unreadable (a kernel without PSI).
bool read_psi_totals(const std::string& path, uint64_t& some_us, uint64_t& full_us);

class MemoryGovernor {
public:
    static MemoryGovernor& instance();
    ~MemoryGovernor();

    // Delete copy/move
    MemoryGovernor(const MemoryGovernor&) = delete;
    MemoryGovernor& operator=(const MemoryGovernor&) = delete;

    // --- Statistics & Diagnostics ---

    /**
     * @brief Returns the total physical RAM installed on the system.
     */
    uint64_t get_total_system_ram() const;

    /**
     * @brief The physical memory free for more pages, polled from the OS (at most every 20 ms).
     * One meaning on every system: PyCauset's own resident file pages are outside it. Windows'
     * available list never holds a working set's pages; Linux's MemAvailable (and a cgroup's
     * clean page cache) counts them as reclaimable, so they are taken off there. Counted
     * inside on Linux only, the write-behind's and keep_resident's "the resident pages are
     * already outside" counted them twice: the room for a file's pages was its own size larger.
     */
    uint64_t get_available_system_ram() const;
    /**
     * @brief The memory free for more private allocations: at most the available figure, and
     * on Windows the commit room (the commit limit less the commit charge). Placement of
     * PyCauset's own objects and working memory asks this one; file pages charge no commit, so
     * the pressure level, the write-behind and the resident parts go by the available figure.
     */
    uint64_t get_commit_room() const;

    /**
     * @brief Returns the configured safety margin (bytes to leave free for OS).
     */
    uint64_t get_safety_margin() const;

    /**
     * @brief Sets the safety margin.
     * @param bytes Bytes to reserve for the OS/other apps.
     */
    void set_safety_margin(uint64_t bytes);

    /**
     * @brief A fresh reading of the memory pressure (at most every 50 ms; between, the last
     * reading). The write-behind thread reads it every 200-500 ms; others may use `pressure()`.
     */
    PressureReading read_pressure() const;
    /** @brief The next read_pressure() reads the OS again (memory was just given back: budget::give_back). */
    void forget_reading() const;
    /** @brief The level of the last reading (no OS query). */
    MemoryPressure pressure() const { return static_cast<MemoryPressure>(last_level_.load(std::memory_order_relaxed)); }
    /**
     * @brief Tests: force the level every reading reports (-1: the OS decides again), from the
     * next reading on (the cached one is dropped).
     */
    void set_pressure_override(int level);
    /**
     * @brief Tests: the available figure and the commit room read `bytes` (0: the system's again),
     * from the next reading on. A test that needs a given room sets it here: a room derived from
     * the machine's free memory or the process's own moved under it (four sanitizer shards, each
     * with ASan's 128 MB quarantine, against a test's 120 MB room).
     */
    void set_available_override(uint64_t bytes);
    /**
     * @brief Tests: the process's file pages in memory (PressureReading::process_file_resident)
     * read `bytes` (0: the system's again), from the next reading on: past the memory they are all
     * the cache there is (budget::room_giving_back_files), which a test cannot fill for real.
     */
    void set_file_pages_override(uint64_t bytes);

private:
    MemoryGovernor();

    // Internal helper to poll OS memory
    void refresh_system_stats() const;


    std::atomic<uint64_t> safety_margin_{0}; // Default will be set in constructor

    // The level of the last reading (read_pressure() is const: it only refreshes this cache).
    mutable std::atomic<int> last_level_{0};
    std::atomic<int> pressure_override_{-1};
    std::atomic<uint64_t> available_override_{0};
    std::atomic<uint64_t> file_pages_override_{0};

    // Cached system stats
    mutable std::atomic<uint64_t> cached_total_ram_{0};
    mutable std::atomic<uint64_t> cached_available_ram_{0};
    mutable std::atomic<uint64_t> cached_commit_room_{0};
};

} // namespace core
} // namespace pycauset
