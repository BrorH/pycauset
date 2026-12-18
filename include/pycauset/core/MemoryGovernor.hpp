#pragma once

#include <cstdint>
#include <atomic>
#include <optional>
#include <string>

namespace pycauset {
namespace core {

/**
 * @brief The RAM budget and the memory pressure: whether a new object fits in RAM (available
 * RAM minus a safety margin) and how short of memory the machine is.
 *
 * A new object is placed in RAM when it is under the memory threshold and fits, otherwise
 * in a memory-mapped file. Objects are never moved to disk later: kernels hold raw pointers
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
    uint64_t usage;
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
    uint64_t available = 0;      // the OS's available figure (the cgroup's room, if tighter)
    uint64_t floor = 0;          // below it the level is high: the reserve, or the OS's own low level
    uint64_t system_dirty = 0;   // unwritten file data of the machine (Linux Dirty + Writeback,
                                 // Windows the modified page list); 0 when unknown
    double stall = -1;           // share of the last interval some task waited for memory (Linux
                                 // PSI "some", smoothed); -1 without PSI
    double full_stall = -1;      // the same for "full" (every task waited)
    bool os_low = false;         // Windows: the OS's low-memory notification is signalled
    uint64_t process_private = 0;  // PyCauset's process: private (anonymous) resident bytes
                                   // (Windows: its private commit)
    uint64_t process_file_resident = 0;  // PyCauset's process: resident pages of mapped files (they
                                         // are already outside `available`; Linux statm's shared
                                         // pages, Windows the working set above the private commit)
};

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

    /**
     * @brief Whether size_bytes fits in RAM: available RAM (from the OS, which already counts
     * PyCauset's own allocations) minus the safety margin. Placement of a new object and the
     * direct-path checks of kernels ask this; nothing is reserved and nothing is moved.
     */
    bool can_fit_in_ram(size_t size_bytes) const;

    // --- Statistics & Diagnostics ---

    /**
     * @brief Returns the total physical RAM installed on the system.
     */
    uint64_t get_total_system_ram() const;

    /**
     * @brief Returns the currently available physical RAM on the system.
     * This is a dynamic value polled from the OS.
     */
    uint64_t get_available_system_ram() const;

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
    /** @brief The level of the last reading (no OS query). */
    MemoryPressure pressure() const { return static_cast<MemoryPressure>(last_level_.load(std::memory_order_relaxed)); }
    /**
     * @brief Tests: force the level every reading reports (-1: the OS decides again), from the
     * next reading on (the cached one is dropped).
     */
    void set_pressure_override(int level);

private:
    MemoryGovernor();

    // Internal helper to poll OS memory
    void refresh_system_stats() const;


    std::atomic<uint64_t> safety_margin_{0}; // Default will be set in constructor

    // The level of the last reading (read_pressure() is const: it only refreshes this cache).
    mutable std::atomic<int> last_level_{0};
    std::atomic<int> pressure_override_{-1};

    // Cached system stats
    mutable std::atomic<uint64_t> cached_total_ram_{0};
    mutable std::atomic<uint64_t> cached_available_ram_{0};
};

} // namespace core
} // namespace pycauset
